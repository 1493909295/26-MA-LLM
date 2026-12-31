"""单卡单实例 LLM 推理模型（LLMInstance）：动态物理 KV 记账、预测准入与 vLLM 风格 OOM 抢占重算。"""
import math
from typing import Dict, List, Optional, Tuple

import config as conf
from environment.request import Request, RequestQueue


BYTES_PER_GIB = float(1024 ** 3)  # 二进制显存容量换算常数（1 GiB = 1,073,741,824 B）
BYTES_PER_GB = BYTES_PER_GIB  # 向后兼容别名（显存容量统一按二进制 GiB 计量；带宽仍按十进制 1e9 B/s）


class LLMInstance:
    """部署在单张 GPU 上的 LLM 推理实例（单实例单显卡模式）。"""

    RESOURCE_EPS = 1e-6
    TIME_EPS = 1e-9

    def __init__(
        self,
        instance_id: str,
        node_id: str,
        gpu_model: str,
        gpu_spec: Optional[Dict[str, float]] = None,
        model_config: Optional[Dict[str, float]] = None,
        prefill_chunk_size: Optional[int] = None,
        min_prefill_chunk_size: Optional[int] = None,
        kv_admission_quantile: Optional[str] = None,
        kv_overcommit_ratio: Optional[float] = None,
        kv_admission_watermark: Optional[float] = None,
        gpu_memory_utilization: Optional[float] = None,
        runtime_overhead_gb: Optional[float] = None,
        kv_frag_ratio: Optional[float] = None,
    ):
        self.instance_id: str = str(instance_id)
        self.node_id: str = str(node_id)
        self.gpu_model: str = str(gpu_model)

        if gpu_spec is None:
            if self.gpu_model not in conf.GPU_SPECS:
                raise ValueError(f"未知 GPU 型号: {self.gpu_model}")
            gpu_spec = dict(conf.GPU_SPECS[self.gpu_model])
        self.gpu_spec: Dict[str, float] = dict(gpu_spec)
        self.model_config: Dict[str, float] = dict(
            conf.MODEL_CONFIG if model_config is None else model_config
        )
        self.prefill_chunk_size: int = max(
            int(conf.PREFILL_CHUNK_SIZE if prefill_chunk_size is None else prefill_chunk_size),
            1,
        )
        raw_min_chunk = (
            getattr(conf, "MIN_PREFILL_CHUNK_SIZE", 32)
            if min_prefill_chunk_size is None
            else min_prefill_chunk_size
        )
        self.min_prefill_chunk_size: int = min(max(int(raw_min_chunk), 1), self.prefill_chunk_size)
        self.kv_admission_quantile: str = str(
            getattr(conf, "KV_ADMISSION_QUANTILE", "none")
            if kv_admission_quantile is None
            else kv_admission_quantile
        ).strip().lower()
        self.kv_overcommit_ratio: float = max(
            float(
                getattr(conf, "KV_OVERCOMMIT_RATIO", 1.0)
                if kv_overcommit_ratio is None
                else kv_overcommit_ratio
            ),
            1e-3,
        )
        raw_watermark = (
            self.gpu_spec.get("kv_admission_watermark", getattr(conf, "KV_ADMISSION_WATERMARK", 0.05))
            if kv_admission_watermark is None
            else kv_admission_watermark
        )
        self.kv_admission_watermark: float = min(max(float(raw_watermark), 0.0), 0.99)

        # 模型结构常量：单 token KV Cache 占用 kappa = 2 * n_L * d_h * n_kv * b_p
        self.total_params: float = float(self.model_config["total_params"])
        self.num_layers: int = int(self.model_config["num_layers"])
        self.num_q_heads: int = int(self.model_config["num_q_heads"])
        self.num_kv_heads: int = int(self.model_config["num_kv_heads"])
        self.head_dim: int = int(self.model_config["head_dim"])
        self.kv_bytes_per_elem: int = int(self.model_config["kv_bytes_per_elem"])
        self.kv_bytes_per_token: float = float(
            2 * self.num_layers * self.head_dim * self.num_kv_heads * self.kv_bytes_per_elem
        )

        # GPU 硬件与 vLLM 风格物理显存参数（扣除安全利用率、运行时激活/CUDA 开销与分页碎片）
        raw_util = (
            self.gpu_spec.get("gpu_memory_utilization", getattr(conf, "GPU_MEMORY_UTILIZATION", 0.85))
            if gpu_memory_utilization is None
            else gpu_memory_utilization
        )
        raw_overhead = (
            self.gpu_spec.get("runtime_overhead_gb", getattr(conf, "RUNTIME_OVERHEAD_GB", 3.5))
            if runtime_overhead_gb is None
            else runtime_overhead_gb
        )
        raw_frag = (
            self.gpu_spec.get("kv_frag_ratio", getattr(conf, "KV_FRAG_RATIO", 0.05))
            if kv_frag_ratio is None
            else kv_frag_ratio
        )
        self.gpu_memory_utilization: float = float(raw_util)
        self.runtime_overhead_gb: float = float(raw_overhead)
        self.kv_frag_ratio: float = float(raw_frag)
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"实例 {self.instance_id} 的 gpu_memory_utilization 必须位于 (0, 1]，当前为 {self.gpu_memory_utilization}"
            )
        if self.runtime_overhead_gb < 0.0:
            raise ValueError(
                f"实例 {self.instance_id} 的 runtime_overhead_gb 不能为负，当前为 {self.runtime_overhead_gb}"
            )
        if not (0.0 <= self.kv_frag_ratio < 1.0):
            raise ValueError(
                f"实例 {self.instance_id} 的 kv_frag_ratio 必须位于 [0, 1)，当前为 {self.kv_frag_ratio}"
            )

        self.vram_bytes: float = float(self.gpu_spec["vram_gb"]) * BYTES_PER_GIB
        self.usable_vram_bytes: float = self.vram_bytes * self.gpu_memory_utilization
        self.weight_memory_bytes: float = (
            float(self.model_config["weight_memory_gb"]) * BYTES_PER_GIB
        )
        self.runtime_overhead_bytes: float = self.runtime_overhead_gb * BYTES_PER_GIB
        raw_kv_bytes: float = (
            self.usable_vram_bytes - self.weight_memory_bytes - self.runtime_overhead_bytes
        )
        self.total_kv_bytes: float = raw_kv_bytes * (1.0 - self.kv_frag_ratio)
        if self.total_kv_bytes <= 0.0:
            raise ValueError(
                f"实例 {self.instance_id} 的有效显存 ({self.usable_vram_bytes / BYTES_PER_GIB:.2f} GiB, "
                f"标称 {self.gpu_spec['vram_gb']} GiB × {self.gpu_memory_utilization:.2f}) "
                f"不足以承载模型权重 ({self.model_config['weight_memory_gb']} GiB) "
                f"与运行时开销 ({self.runtime_overhead_gb:.2f} GiB)。"
            )
        self.max_kv_tokens: int = int(self.total_kv_bytes // self.kv_bytes_per_token)

        self.peak_flops: float = float(self.gpu_spec["peak_flops_bf16"])
        self.compute_util: float = float(self.gpu_spec["compute_util"])
        self.effective_flops: float = self.peak_flops * self.compute_util

        self.mem_bandwidth_bps: float = float(self.gpu_spec["mem_bandwidth_bps"])
        self.bandwidth_util: float = float(self.gpu_spec["bandwidth_util"])
        self.effective_bandwidth_bps: float = self.mem_bandwidth_bps * self.bandwidth_util
        self.max_batch_size: int = int(self.gpu_spec["max_batch_size"])

        # 运行队列、完成队列与实时物理显存记账
        self.running_queue = RequestQueue()
        self.completed_queue = RequestQueue()
        self.used_kv_bytes: float = 0.0

        # 动态 Token 预算配额状态：活跃 Prefill 权重之和 + 解码保护留白权重 prefill_slack_weight == 1.0
        self.prefill_slack_weight: float = 1.0

        # 事件驱动同步状态：iter_progress_time 记录在途迭代已推进时长，_locked_iter_plan 锁定已发车迭代计划
        self.last_sync_time: float = 0.0
        self.iter_progress_time: float = 0.0
        self._locked_iter_plan: Optional[Tuple[Dict[str, int], List[str], float]] = None
        self.schedule_version: int = 0

        # 统计指标
        self.total_prefill_tokens_processed: int = 0
        self.total_decode_tokens_processed: int = 0
        self.total_busy_time_s: float = 0.0
        self.total_preemptions: int = 0
        self.total_recompute_tokens: int = 0
        self.total_kv_truncations: int = 0

    def configure_kv_policy(
        self,
        kv_admission_quantile: Optional[str] = None,
        kv_overcommit_ratio: Optional[float] = None,
        kv_admission_watermark: Optional[float] = None,
    ) -> None:
        """动态更新入批 KV 准入分位数、超卖比例与防抖动水位线（便于不同实验配置覆写）。"""
        if kv_admission_quantile is not None:
            self.kv_admission_quantile = str(kv_admission_quantile).strip().lower()
        if kv_overcommit_ratio is not None:
            self.kv_overcommit_ratio = max(float(kv_overcommit_ratio), 1e-3)
        if kv_admission_watermark is not None:
            self.kv_admission_watermark = min(max(float(kv_admission_watermark), 0.0), 0.99)

    def reset(self) -> None:
        """清空实例队列与运行态统计，用于新回合重置。"""
        self.running_queue.clear()
        self.completed_queue.clear()
        self.used_kv_bytes = 0.0
        self.prefill_slack_weight = 1.0
        self.last_sync_time = 0.0
        self.iter_progress_time = 0.0
        self._locked_iter_plan = None
        self.schedule_version = 0
        self.total_prefill_tokens_processed = 0
        self.total_decode_tokens_processed = 0
        self.total_busy_time_s = 0.0
        self.total_preemptions = 0
        self.total_recompute_tokens = 0
        self.total_kv_truncations = 0

    # ------------------------ 动态物理 KV 记账与预测准入 ------------------------
    def _recompute_physical_kv_bytes(self) -> None:
        """按运行队列内每条请求实际已生成的 token 重算物理 KV 占用，保证零浮点漂移。"""
        self.used_kv_bytes = self.running_queue.get_total_physical_kv_bytes(self.kv_bytes_per_token)
        self._sanitize_resource_usage()

    def _sanitize_resource_usage(self) -> None:
        if not math.isfinite(self.used_kv_bytes):
            raise RuntimeError(f"实例 {self.instance_id} KV 显存记账异常: {self.used_kv_bytes}")
        if abs(self.used_kv_bytes) <= self.RESOURCE_EPS:
            self.used_kv_bytes = 0.0
        if abs(self.used_kv_bytes - self.total_kv_bytes) <= self.RESOURCE_EPS:
            self.used_kv_bytes = self.total_kv_bytes
        if (
            self.used_kv_bytes < -self.RESOURCE_EPS
            or self.used_kv_bytes > self.total_kv_bytes + self.RESOURCE_EPS
        ):
            raise RuntimeError(
                f"实例 {self.instance_id} 物理 KV Cache 越界: "
                f"used={self.used_kv_bytes:.2f}, total={self.total_kv_bytes:.2f}"
            )
        self.used_kv_bytes = min(max(self.used_kv_bytes, 0.0), self.total_kv_bytes)
        if self.running_queue.is_empty():
            self.used_kv_bytes = 0.0

    def get_available_kv_bytes(self) -> float:
        self._sanitize_resource_usage()
        return max(self.total_kv_bytes - self.used_kv_bytes, 0.0)

    def get_kv_utilization(self) -> float:
        self._sanitize_resource_usage()
        return min(max(self.used_kv_bytes / self.total_kv_bytes, 0.0), 1.0)

    def get_slot_utilization(self) -> float:
        if self.max_batch_size <= 0:
            return 0.0
        return min(max(len(self.running_queue) / float(self.max_batch_size), 0.0), 1.0)

    def get_predicted_reserved_kv_bytes(self) -> float:
        """基于预测上界估算当前在途所有请求的预期峰值 KV 占用（用于准入与观测参考）。"""
        if self.kv_admission_quantile == "none":
            return self.used_kv_bytes
        return sum(
            max(
                r.get_physical_kv_bytes(self.kv_bytes_per_token),
                r.get_predicted_peak_kv_bytes(
                    self.kv_bytes_per_token, bound_key=self.kv_admission_quantile
                ),
            )
            for r in self.running_queue
        )

    def can_fit_resources(self, req: Request) -> Tuple[bool, str]:
        """
        基于预测值的入批基础资源校验（绝不读取 true_output_length）：
        1. 并发槽位上限校验；
        2. 单卡物理上下文硬上限校验（单条请求输入本身超过本卡最大 KV 容量则拒收）；
        3. 空实例无死锁保证（只要单卡物理上装得下即可放行）；
        4. 非空实例下，按 Chunked Prefill 首块物理 KV 校验硬底线与水位线保护；
        5. 非空实例且启用预测分位数准入时，校验在途与新请求的预测峰值和 <= total_kv * overcommit。
        """
        self._sanitize_resource_usage()
        if len(self.running_queue) + 1 > self.max_batch_size:
            return False, "slot_full"

        req_input_kv = float(req.input_length) * self.kv_bytes_per_token
        if req_input_kv > self.total_kv_bytes + self.RESOURCE_EPS:
            return False, "kv_cache_exceeds_instance_capacity"

        # 空卡无条件放行（只要单卡物理容量足以承载该请求输入，防止预测高估或水位线造成队列假死锁）
        if self.running_queue.is_empty():
            return True, "ok"

        # Chunked Prefill 首块物理显存底线（兼顾带已有物理 KV 的预填充请求）
        req_admit_kv = max(
            req.get_physical_kv_bytes(self.kv_bytes_per_token),
            float(min(self.prefill_chunk_size, req.remaining_prefill_tokens())) * self.kv_bytes_per_token,
        )
        existing_step_kv = self._next_step_kv_delta_bytes()
        mid_iter_pending_kv = 0.0
        if self._locked_iter_plan is not None:
            locked_prefill_map = self._locked_iter_plan[0]
            mid_iter_pending_kv = self.kv_bytes_per_token * float(
                sum(
                    min(self.min_prefill_chunk_size, r.remaining_prefill_tokens())
                    for r in self.running_queue
                    if not r.is_prefill_done() and r.request_id not in locked_prefill_map
                )
            )
        if (
            self.used_kv_bytes + req_admit_kv + existing_step_kv + mid_iter_pending_kv
            > self.total_kv_bytes + self.RESOURCE_EPS
        ):
            return False, "kv_cache_insufficient"

        # vLLM 风格入批物理 KV 水位线保护：非空卡预留少量空间给在途 Decode 增长，防止高频抢占抖动
        if self.kv_admission_watermark > 0.0:
            wm_limit = self.total_kv_bytes * (1.0 - self.kv_admission_watermark)
            if (
                self.used_kv_bytes + req_admit_kv + existing_step_kv + mid_iter_pending_kv
                > wm_limit + self.RESOURCE_EPS
            ):
                return False, "kv_cache_watermark_insufficient"

        if self.kv_admission_quantile != "none":
            inflight_est = self.get_predicted_reserved_kv_bytes()
            new_est = req.get_predicted_peak_kv_bytes(
                self.kv_bytes_per_token, bound_key=self.kv_admission_quantile
            )
            limit = self.total_kv_bytes * self.kv_overcommit_ratio
            if inflight_est + new_est > limit + self.RESOURCE_EPS:
                return False, "kv_cache_predicted_insufficient"

        return True, "ok"

    # ------------------------ 物理显存 OOM 抢占重算（vLLM LIFO） ------------------------
    def _next_step_kv_delta_bytes(self) -> float:
        """计算当前运行队列推进下一轮迭代需要新增的物理 KV 字节数。"""
        if self._locked_iter_plan is not None:
            prefill_chunks_by_id, decode_ids, _ = self._locked_iter_plan
            decode_id_set = set(decode_ids)
            delta_tokens = 0
            for req in self.running_queue:
                if req.request_id in prefill_chunks_by_id and not req.is_prefill_done():
                    delta_tokens += min(
                        prefill_chunks_by_id[req.request_id], req.remaining_prefill_tokens()
                    )
                elif (
                    req.request_id in decode_id_set
                    and req.is_prefill_done()
                    and req.remaining_decode_steps() > 0
                ):
                    delta_tokens += 1
            return float(delta_tokens) * self.kv_bytes_per_token

        prefill_plan, decode_reqs = self._plan_next_iteration()
        delta_tokens = sum(chunk for _, chunk in prefill_plan) + len(decode_reqs)
        return float(delta_tokens) * self.kv_bytes_per_token

    def _preempt_until_next_step_fits(self, current_time: float) -> List[Request]:
        """
        物理显存守护不变量：
        若下一轮迭代所需增量会触发物理 OOM，则按 vLLM 默认 LIFO 策略从运行队列队尾
        逐条抢占踢出请求并释放其全部物理 KV，直到下一轮迭代能够安全执行（或仅剩 1 条请求）。
        """
        preempted: List[Request] = []
        while len(self.running_queue) > 1:
            needed = self._next_step_kv_delta_bytes()
            if self.used_kv_bytes + needed <= self.total_kv_bytes + self.RESOURCE_EPS:
                break

            victim = self.running_queue.pop_back()
            if victim is None:
                break
            wasted = victim.prepare_for_recompute(current_time)
            self.total_preemptions += 1
            self.total_recompute_tokens += wasted
            self._recompute_physical_kv_bytes()
            self._renormalize_prefill_weights()
            self.iter_progress_time = 0.0
            self._locked_iter_plan = None
            self.schedule_version += 1
            preempted.append(victim)

        return preempted

    # ------------------------ 动态 Token 预算配额与算子级 Roofline 物理计算 ------------------------
    def _normalize_prefill_weight_values(
        self, raw_weights: List[float], raw_slack: float
    ) -> Tuple[List[float], float]:
        """
        在活跃 Prefill 请求与解码保护留白份额之间执行归一化：
        仅施加极小数值防下溢底线（1e-9），避免高 alpha 入批时粗粒度截断抹平在途请求的相对优先级比例；
        单轮最小 token 推进保障统一由 _allocate_prefill_chunks 中的 min_prefill_chunk_size 负责。
        """
        m_p = len(raw_weights)
        if m_p == 0:
            return [], 1.0
        weight_eps = 1e-9
        slack_w = max(float(raw_slack), 0.0)
        pos_weights = [max(float(w), 0.0) for w in raw_weights]
        total_w = sum(pos_weights) + slack_w
        if total_w <= 0.0:
            uniform_w = 1.0 / float(m_p)
            return [uniform_w for _ in range(m_p)], 0.0

        floored = [max(w / total_w, weight_eps) for w in pos_weights]
        norm_slack = slack_w / total_w
        denom = sum(floored) + norm_slack
        return [w / denom for w in floored], norm_slack / denom

    def _renormalize_prefill_weights(self) -> None:
        """仅对活跃 Prefill 请求与留白份额维护权重和 = 1.0；已进入 Decode 的请求立即释放 Prefill 配额。"""
        prefill_reqs: List[Request] = []
        for req in self.running_queue:
            if not req.is_prefill_done():
                prefill_reqs.append(req)
            else:
                req.compute_weight = 0.0

        if not prefill_reqs:
            self.prefill_slack_weight = 1.0
            return

        norm_w, norm_slack = self._normalize_prefill_weight_values(
            [r.compute_weight for r in prefill_reqs], self.prefill_slack_weight
        )
        for req, w in zip(prefill_reqs, norm_w):
            req.compute_weight = w
        self.prefill_slack_weight = norm_slack

    def _allocate_prefill_chunks(
        self, rem_and_weights: List[Tuple[int, float]], apply_slack: bool = True
    ) -> List[int]:
        """
        工作守恒水填充（Water-Filling）分配单轮活跃 Prefill 分块 token 数 q_i^r：
        - 仅当本轮存在在途 Decode 请求（apply_slack=True）时，按 sum(w_i) = 1 - slack 缩减活跃总预算，
          实现解码保护留白；若无在途 Decode（空卡或纯 Prefill 批，apply_slack=False），自动满额利用 B_max 杜绝空转；
        - 先为每条请求分配保底粒度 min(rem_i, eff_min)，再将剩余预算按权重 w_i 比例水填充；
        - 短请求未用完的配额自动回流重分配给同批其余未饱和 Prefill 请求，杜绝配额空转浪费。
        """
        m_p = len(rem_and_weights)
        if m_p == 0:
            return []

        budget = self.prefill_chunk_size
        rems = [max(int(rem_tok), 1) for rem_tok, _ in rem_and_weights]
        weights = [max(float(weight), 0.0) for _, weight in rem_and_weights]
        eff_min = max(1, min(self.min_prefill_chunk_size, max(budget // m_p, 1)))

        cap = max(budget, m_p)
        if apply_slack:
            active_w_sum = min(max(sum(weights), 0.0), 1.0)
            active_budget = min(
                cap,
                max(m_p * eff_min, int(round(active_w_sum * float(budget)))),
            )
        else:
            active_budget = cap

        # 快速路径：所有活跃 Prefill 剩余总 token 不超过本轮活跃预算，直接一次性全部吃满
        if sum(rems) <= active_budget:
            return rems

        # 第 1 步：保底分配 min(rem_i, eff_min)，确保无请求饿死
        alloc = [min(r, eff_min) for r in rems]
        rem_budget = active_budget - sum(alloc)
        if rem_budget <= 0:
            # 极端情况（budget < m_p 等）回退裁剪至 cap
            excess = sum(alloc) - cap
            while excess > 0:
                best_idx = max(range(m_p), key=lambda i: alloc[i])
                if alloc[best_idx] <= 1:
                    break
                alloc[best_idx] -= 1
                excess -= 1
            return alloc

        # 第 2 步：对剩余预算按权重比例执行工作守恒水填充，短请求饱和后余量自动回流
        active = [idx for idx in range(m_p) if alloc[idx] < rems[idx]]
        while rem_budget > 0 and active:
            w_sum = sum(weights[i] for i in active)
            if w_sum <= 0.0:
                norm_w = {i: 1.0 / float(len(active)) for i in active}
            else:
                norm_w = {i: weights[i] / w_sum for i in active}

            used = 0
            next_active: List[int] = []
            for i in active:
                left_cap = rems[i] - alloc[i]
                give = int(math.floor(rem_budget * norm_w[i]))
                if give >= left_cap:
                    alloc[i] += left_cap
                    used += left_cap
                else:
                    alloc[i] += give
                    used += give
                    next_active.append(i)

            rem_budget -= used
            if used == 0:
                # 剩余零头 token (< len(active)) 按最大小数余量优先、权重次之确定性补齐
                order = sorted(
                    active,
                    key=lambda i: (
                        -(rem_budget * norm_w[i] - math.floor(rem_budget * norm_w[i])),
                        -norm_w[i],
                        i,
                    ),
                )
                for i in order:
                    if rem_budget <= 0:
                        break
                    if alloc[i] < rems[i]:
                        alloc[i] += 1
                        rem_budget -= 1
                break
            active = next_active

        return alloc

    def _plan_next_iteration(self) -> Tuple[List[Tuple[Request, int]], List[Request]]:
        """规划下一轮全新迭代的活跃 Prefill 分块列表与活跃 Decode 请求列表。"""
        prefill_reqs: List[Request] = []
        decode_reqs: List[Request] = []
        for req in self.running_queue:
            if not req.is_prefill_done():
                prefill_reqs.append(req)
            elif req.remaining_decode_steps() > 0:
                decode_reqs.append(req)

        if not prefill_reqs:
            return [], decode_reqs

        chunks = self._allocate_prefill_chunks(
            [(r.remaining_prefill_tokens(), r.compute_weight) for r in prefill_reqs],
            apply_slack=bool(decode_reqs),
        )
        return list(zip(prefill_reqs, chunks)), decode_reqs

    def calc_prefill_flops(self, prefix_len: int) -> float:
        """计算长度 x 的输入前缀累计近似因果计算量 G(x) = 2Px + 2 n_L d_h n_h x^2。"""
        x = float(max(prefix_len, 0))
        return 2.0 * self.total_params * x + (
            2.0 * self.num_layers * self.head_dim * self.num_q_heads * (x * x)
        )

    def _compute_pure_decode_equiv_bytes(
        self, num_decode_reqs: int, total_cached_tokens: int
    ) -> Tuple[float, float]:
        """
        将纯 Decode 单步耗时折算为等效带宽字节数 (base_equiv_bytes, step_delta_equiv_bytes)：
        与算子级两阶段 Roofline 在 Q_r = 0 时严格一致，同时支撑 O(1) 等差数列多步解析跳跃。
        """
        eff_flops = self.effective_flops
        eff_bw = self.effective_bandwidth_bps
        m_f = float(num_decode_reqs)

        linear_equiv_bytes = max(
            self.weight_memory_bytes,
            (2.0 * self.total_params * m_f / eff_flops) * eff_bw,
        )
        per_tok_attn_equiv_bytes = max(
            self.kv_bytes_per_token,
            (4.0 * self.num_layers * self.head_dim * self.num_q_heads / eff_flops) * eff_bw,
        )
        base_bytes = linear_equiv_bytes + per_tok_attn_equiv_bytes * float(total_cached_tokens)
        step_kv_bytes = m_f * per_tok_attn_equiv_bytes
        return base_bytes, step_kv_bytes

    def _compute_iteration_duration_for_states(
        self,
        prefill_chunks: List[Tuple[int, int]],
        decode_cached_tokens: List[int],
    ) -> float:
        """
        工作守恒的算子级两阶段串行 Roofline 单轮融合批处理耗时模型：
        1. 融合线性层与 FFN (GEMM)：批内全部 (Q_r + m_r) 个 token 共享单次模型权重读取；
        2. 注意力阶段：因果掩码 Prefill 自注意力耗时 + Decode PagedAttention 历史 KV 访存耗时。
        - prefill_chunks: [(prefilled_tokens, chunk_tokens), ...]
        - decode_cached_tokens: [L_in + g_ir, ...]
        """
        if not prefill_chunks and not decode_cached_tokens:
            return 0.0

        eff_flops = self.effective_flops
        eff_bw = self.effective_bandwidth_bps

        # 阶段 1：融合线性投影与 FFN GEMM（100% 工作守恒，受单次权重读取带宽下界约束）
        total_prefill_tok = sum(chunk_tok for _, chunk_tok in prefill_chunks)
        total_linear_tok = float(total_prefill_tok + len(decode_cached_tokens))
        linear_flops = 2.0 * self.total_params * total_linear_tok
        t_linear = max(linear_flops / eff_flops, self.weight_memory_bytes / eff_bw)

        # 阶段 2a：因果掩码 Prefill 自注意力（计算量 2 n_L d_h n_h ((p+q)^2 - p^2)，读写前缀与新分块 KV）
        t_attn_pre = 0.0
        if prefill_chunks:
            attn_coeff = 2.0 * self.num_layers * self.head_dim * self.num_q_heads
            attn_pre_flops = attn_coeff * sum(
                float((done_tok + chunk_tok) ** 2 - done_tok ** 2)
                for done_tok, chunk_tok in prefill_chunks
            )
            attn_pre_kv_bytes = self.kv_bytes_per_token * float(
               sum(done_tok + chunk_tok for done_tok, chunk_tok in prefill_chunks)
            )
            t_attn_pre = max(attn_pre_flops / eff_flops, attn_pre_kv_bytes / eff_bw)

        # 阶段 2b：Decode PagedAttention（读取全部在途 Decode 请求的历史缓存 KV）
        t_attn_dec = 0.0
        if decode_cached_tokens:
            total_cached = float(sum(decode_cached_tokens))
            attn_dec_flops = (
                4.0 * self.num_layers * self.head_dim * self.num_q_heads * total_cached
            )
            attn_dec_kv_bytes = self.kv_bytes_per_token * total_cached
            t_attn_dec = max(attn_dec_flops / eff_flops, attn_dec_kv_bytes / eff_bw)

        return t_linear + t_attn_pre + t_attn_dec

    def _finalize_kv_truncated_sole_request(self, finish_time: float) -> List[Request]:
        """
        当实例内仅剩最后 1 条在途请求（m == 1）且物理 KV 已耗尽无法继续推进下一步时，
        按 vLLM finish_reason='length' 语义优雅截断完工并释放全部显存，彻底杜绝 RuntimeError 越界崩溃。
        """
        if len(self.running_queue) != 1:
            return []
        sole = self.running_queue.pop()
        if sole is None:
            return []
        sole.mark_kv_truncated(finish_time)
        self.completed_queue.push(sole)
        self.total_kv_truncations += 1
        self._recompute_physical_kv_bytes()
        self._renormalize_prefill_weights()
        self.iter_progress_time = 0.0
        self._locked_iter_plan = None
        self.schedule_version += 1
        return [sole]

    def _finalize_completed_requests(self, finish_time: float) -> List[Request]:
        completed_now: List[Request] = []
        for req in self.running_queue.to_list():
            if req.is_finished():
                self.running_queue.remove_by_id(req.request_id)
                req.mark_finished(finish_time)
                self.completed_queue.push(req)
                completed_now.append(req)
        if completed_now:
            self._recompute_physical_kv_bytes()
            self._renormalize_prefill_weights()
            self.schedule_version += 1
        return completed_now

    def _advance_pure_decode_steps(
        self, decode_reqs: List[Request], time_budget: float, current_time: float
    ) -> Tuple[float, float, List[Request], List[Request]]:
        """
        当批内无 Prefill 请求且处于全新迭代边界时，用等差数列解析公式 O(1) 推进多步 Decode，
        同时受物理 KV Cache 剩余容量上限 n_kv_cap 约束，到达溢出临界点精确触发抢占。
        """
        m = len(decode_reqs)
        phys_step_kv_bytes = float(m) * self.kv_bytes_per_token
        free_kv = max(self.total_kv_bytes - self.used_kv_bytes, 0.0)

        # 若剩余物理显存不足以推进 1 步：多请求时抢占队尾，仅剩 1 条请求时触发物理上限截断完工
        if free_kv + self.RESOURCE_EPS < phys_step_kv_bytes:
            if m > 1:
                preempted = self._preempt_until_next_step_fits(current_time)
                return current_time, time_budget, [], preempted
            truncated = self._finalize_kv_truncated_sole_request(current_time)
            return current_time, time_budget, truncated, []

        min_rem_steps = min(r.remaining_decode_steps() for r in decode_reqs)
        total_cached = sum(r.input_length + r.decoded_tokens for r in decode_reqs)
        base_bytes, step_equiv_bytes = self._compute_pure_decode_equiv_bytes(m, total_cached)
        eff_bw = self.effective_bandwidth_bps

        # 计算时间预算可推进步数 max_n 与物理显存可承载步数 n_kv_cap（对 m == 1 同样严格生效）
        total_bytes_budget = (time_budget + self.TIME_EPS) * eff_bw
        a = 0.5 * step_equiv_bytes
        b = base_bytes - 0.5 * step_equiv_bytes
        if a > 0.0:
            disc = max(b * b + 4.0 * a * total_bytes_budget, 0.0)
            max_n = int(math.floor((-b + math.sqrt(disc)) / (2.0 * a)))
        else:
            max_n = int(math.floor(total_bytes_budget / max(base_bytes, self.TIME_EPS)))

        n_kv_cap = int(
            math.floor((free_kv + self.RESOURCE_EPS) / max(phys_step_kv_bytes, self.TIME_EPS))
        )
        steps = min(max(max_n, 0), min_rem_steps, max(n_kv_cap, 0))

        if steps > 0:
            used_bytes = steps * base_bytes + 0.5 * steps * (steps - 1) * step_equiv_bytes
            used_time = used_bytes / eff_bw
            current_time += used_time
            time_budget = max(time_budget - used_time, 0.0)
            for r in decode_reqs:
                r.decoded_tokens += steps
            self.total_decode_tokens_processed += steps * m
            self._recompute_physical_kv_bytes()
            completed = self._finalize_completed_requests(current_time)
            preempted = self._preempt_until_next_step_fits(current_time)
            if (
                len(self.running_queue) == 1
                and max(self.total_kv_bytes - self.used_kv_bytes, 0.0) + self.RESOURCE_EPS
                < self.kv_bytes_per_token
            ):
                completed.extend(self._finalize_kv_truncated_sole_request(current_time))
            if completed or preempted or time_budget <= self.TIME_EPS:
                return current_time, time_budget, completed, preempted

        # 剩余不足一步的时间锁定为在途纯 Decode 迭代计划，杜绝后续半轮入批请求搭便车
        rem_decode = [r for r in self.running_queue if r.is_prefill_done() and r.remaining_decode_steps() > 0]
        if time_budget > self.TIME_EPS and rem_decode:
            if (
                len(rem_decode) == 1
                and max(self.total_kv_bytes - self.used_kv_bytes, 0.0) + self.RESOURCE_EPS
                < self.kv_bytes_per_token
            ):
                truncated = self._finalize_kv_truncated_sole_request(current_time)
                return current_time, time_budget, truncated, []
            next_cached = sum(r.input_length + r.decoded_tokens for r in rem_decode)
            next_base_bytes, _ = self._compute_pure_decode_equiv_bytes(len(rem_decode), next_cached)
            next_step_dur = next_base_bytes / eff_bw
            self.iter_progress_time = time_budget
            self._locked_iter_plan = ({}, [r.request_id for r in rem_decode], next_step_dur)
            return current_time + time_budget, 0.0, [], []

        return current_time, 0.0, [], []

    def sync_to(self, target_time: float) -> Tuple[List[Request], List[Request]]:
        """
        将实例运行队列从 last_sync_time 精确推进到 target_time：
        返回 (completed_all, preempted_all)，并保证退出时下一轮迭代 KV 不溢出。
        """
        target_time = float(target_time)
        if target_time < self.last_sync_time - self.TIME_EPS:
            raise ValueError(
                f"实例 {self.instance_id} 同步时刻倒退: "
                f"target={target_time:.6f} < last={self.last_sync_time:.6f}"
            )
        if target_time <= self.last_sync_time + self.TIME_EPS:
            preempted = self._preempt_until_next_step_fits(target_time)
            return [], preempted

        if self.running_queue.is_empty():
            self.last_sync_time = target_time
            self.iter_progress_time = 0.0
            self._locked_iter_plan = None
            return [], []

        completed_all: List[Request] = []
        preempted_all: List[Request] = []
        current_time = self.last_sync_time
        time_budget = target_time - current_time

        # 进入推进前确保下一轮迭代所需 KV 不会触发溢出
        preempted_all.extend(self._preempt_until_next_step_fits(current_time))

        while time_budget > self.TIME_EPS and not self.running_queue.is_empty():
            # 1. 若存在已发车但尚未走完的锁定迭代，优先跑完该轮（中途新接纳请求在下一迭代边界参批）
            if self._locked_iter_plan is not None:
                prefill_chunks_by_id, decode_ids, locked_dur = self._locked_iter_plan
                need = max(locked_dur - self.iter_progress_time, 0.0)
                if time_budget + self.TIME_EPS < need:
                    self.iter_progress_time += time_budget
                    self.total_busy_time_s += time_budget
                    current_time += time_budget
                    time_budget = 0.0
                    break

                current_time += need
                self.total_busy_time_s += need
                time_budget = max(time_budget - need, 0.0)
                self.iter_progress_time = 0.0
                self._locked_iter_plan = None

                decode_id_set = set(decode_ids)
                prefill_finished_any = False
                for req in self.running_queue.to_list():
                    if req.request_id in prefill_chunks_by_id and not req.is_prefill_done():
                        chunk = min(
                            prefill_chunks_by_id[req.request_id], req.remaining_prefill_tokens()
                        )
                        req.prefilled_tokens += chunk
                        self.total_prefill_tokens_processed += chunk
                        if req.is_prefill_done():
                            req.mark_first_token(current_time)
                            req.compute_weight = 0.0
                            prefill_finished_any = True
                    elif (
                        req.request_id in decode_id_set
                        and req.is_prefill_done()
                        and req.remaining_decode_steps() > 0
                    ):
                        req.decoded_tokens += 1
                        self.total_decode_tokens_processed += 1

                if prefill_finished_any:
                    self._renormalize_prefill_weights()
                self._recompute_physical_kv_bytes()
                completed_all.extend(self._finalize_completed_requests(current_time))
                preempted_all.extend(self._preempt_until_next_step_fits(current_time))
                if (
                    len(self.running_queue) == 1
                    and self.used_kv_bytes + self._next_step_kv_delta_bytes()
                    > self.total_kv_bytes + self.RESOURCE_EPS
                ):
                    completed_all.extend(self._finalize_kv_truncated_sole_request(current_time))
                continue

            # 2. 全新迭代边界：先确保下一轮 KV 安全，再按动态 Token 预算或纯 Decode O(1) 推进
            pre_step_preempted = self._preempt_until_next_step_fits(current_time)
            if pre_step_preempted:
                preempted_all.extend(pre_step_preempted)
                continue
            if (
                len(self.running_queue) == 1
                and self.used_kv_bytes + self._next_step_kv_delta_bytes()
                > self.total_kv_bytes + self.RESOURCE_EPS
            ):
                completed_all.extend(self._finalize_kv_truncated_sole_request(current_time))
                continue

            prefill_plan, decode_reqs = self._plan_next_iteration()
            if not prefill_plan:
                if not decode_reqs:
                    break
                prev_t = current_time
                current_time, time_budget, completed, preempted = self._advance_pure_decode_steps(
                    decode_reqs, time_budget, current_time
                )
                self.total_busy_time_s += max(current_time - prev_t, 0.0)
                completed_all.extend(completed)
                preempted_all.extend(preempted)
                continue

            prefill_chunks = [(req.prefilled_tokens, chunk) for req, chunk in prefill_plan]
            decode_cached = [req.input_length + req.decoded_tokens for req in decode_reqs]
            iter_dur = self._compute_iteration_duration_for_states(prefill_chunks, decode_cached)

            if time_budget + self.TIME_EPS < iter_dur:
                self.iter_progress_time = time_budget
                self._locked_iter_plan = (
                    {req.request_id: chunk for req, chunk in prefill_plan},
                    [req.request_id for req in decode_reqs],
                    iter_dur,
                )
                self.total_busy_time_s += time_budget
                current_time += time_budget
                time_budget = 0.0
                break

            current_time += iter_dur
            self.total_busy_time_s += iter_dur
            time_budget = max(time_budget - iter_dur, 0.0)
            self.iter_progress_time = 0.0
            self._locked_iter_plan = None

            prefill_finished_any = False
            for req, chunk in prefill_plan:
                req.prefilled_tokens += chunk
                self.total_prefill_tokens_processed += chunk
                if req.is_prefill_done():
                    req.mark_first_token(current_time)
                    req.compute_weight = 0.0
                    prefill_finished_any = True
            for req in decode_reqs:
                req.decoded_tokens += 1
                self.total_decode_tokens_processed += 1

            if prefill_finished_any:
                self._renormalize_prefill_weights()
            self._recompute_physical_kv_bytes()
            completed_all.extend(self._finalize_completed_requests(current_time))
            preempted_all.extend(self._preempt_until_next_step_fits(current_time))
            if (
                len(self.running_queue) == 1
                and self.used_kv_bytes + self._next_step_kv_delta_bytes()
                > self.total_kv_bytes + self.RESOURCE_EPS
            ):
                completed_all.extend(self._finalize_kv_truncated_sole_request(current_time))

        self.last_sync_time = target_time
        if self.running_queue.is_empty():
            self.iter_progress_time = 0.0
            self._locked_iter_plan = None
        return completed_all, preempted_all

    def predict_next_completion_time(self, current_time: float) -> Optional[float]:
        """
        在不修改真实状态前提下，预测当前运行队列下一次关键事件时刻：
        最早一条请求的预计完成时刻，或更早触发物理显存 OOM 抢占的临界时刻。
        """
        if self.running_queue.is_empty():
            return None

        sim_time = float(current_time)
        sim_iter_progress = self.iter_progress_time
        sim_slack = self.prefill_slack_weight
        # 轻量拷贝每条请求的推演状态：[req_id, in_len, prefilled, decoded, total_decode, weight]
        states = [
            [
                r.request_id,
                r.input_length,
                r.prefilled_tokens,
                r.decoded_tokens,
                r.total_decode_steps,
                r.compute_weight if not r.is_prefill_done() else 0.0,
            ]
            for r in self.running_queue
        ]
        sim_used_kv = self.kv_bytes_per_token * float(sum(s[2] + s[3] for s in states))

        def _sim_next_step_delta_tokens() -> int:
            p_indices = [idx for idx, s in enumerate(states) if s[2] < s[1]]
            d_cnt = sum(1 for s in states if s[2] >= s[1] and s[3] < s[4])
            if not p_indices:
                return d_cnt
            p_chunks = self._allocate_prefill_chunks(
                [(states[idx][1] - states[idx][2], states[idx][5]) for idx in p_indices],
                apply_slack=(d_cnt > 0),
            )
            return sum(p_chunks) + d_cnt

        def _sim_renorm_prefill() -> None:
            nonlocal sim_slack
            p_indices = [idx for idx, s in enumerate(states) if s[2] < s[1]]
            if not p_indices:
                sim_slack = 1.0
                return
            norm_w, sim_slack = self._normalize_prefill_weight_values(
                [states[idx][5] for idx in p_indices], sim_slack
            )
            for idx, w in zip(p_indices, norm_w):
                states[idx][5] = w

        # 若当前存在在途锁定的半轮迭代，先精确推演完这半轮
        if self._locked_iter_plan is not None:
            prefill_chunks_by_id, decode_ids, locked_dur = self._locked_iter_plan
            decode_id_set = set(decode_ids)
            sim_time += max(locked_dur - sim_iter_progress, 0.0)
            sim_iter_progress = 0.0

            delta_tokens = 0
            prefill_done_now = False
            any_finished = False
            for s in states:
                if s[0] in prefill_chunks_by_id and s[2] < s[1]:
                    chunk = min(prefill_chunks_by_id[s[0]], s[1] - s[2])
                    s[2] += chunk
                    delta_tokens += chunk
                    if s[2] >= s[1]:
                        s[5] = 0.0
                        prefill_done_now = True
                elif s[0] in decode_id_set and s[2] >= s[1] and s[3] < s[4]:
                    s[3] += 1
                    delta_tokens += 1
                if s[2] >= s[1] and s[3] >= s[4]:
                    any_finished = True

            if any_finished:
                return sim_time
            if prefill_done_now:
                _sim_renorm_prefill()
            sim_used_kv += float(delta_tokens) * self.kv_bytes_per_token
            next_delta = _sim_next_step_delta_tokens()
            if (
                sim_used_kv + float(next_delta) * self.kv_bytes_per_token
                > self.total_kv_bytes + self.RESOURCE_EPS
            ):
                return sim_time

        while states:
            m = len(states)
            prefill_indices = [idx for idx, s in enumerate(states) if s[2] < s[1]]

            if not prefill_indices:
                # 纯 Decode 阶段：O(1) 计算完成步数与物理 KV 溢出步数，取较小者
                min_rem = min(max(s[4] - s[3], 0) for s in states)
                if min_rem == 0:
                    return sim_time

                phys_step_kv = float(m) * self.kv_bytes_per_token
                free_kv = max(self.total_kv_bytes - sim_used_kv, 0.0)
                if free_kv + self.RESOURCE_EPS < phys_step_kv:
                    return sim_time
                n_kv_cap = int(
                    math.floor((free_kv + self.RESOURCE_EPS) / max(phys_step_kv, self.TIME_EPS))
                )
                target_steps = min(min_rem, max(n_kv_cap, 1))

                total_cached = sum(s[1] + s[3] for s in states)
                base_bytes, step_equiv_bytes = self._compute_pure_decode_equiv_bytes(m, total_cached)
                total_bytes = (
                    target_steps * base_bytes
                    + 0.5 * target_steps * (target_steps - 1) * step_equiv_bytes
                )
                total_dur = total_bytes / self.effective_bandwidth_bps
                return sim_time + total_dur

            # 混合/Prefill 阶段：按动态 Token 预算推进一个分块迭代并检查完成或 OOM
            decode_indices = [
                idx for idx, s in enumerate(states) if s[2] >= s[1] and s[3] < s[4]
            ]
            chunks = self._allocate_prefill_chunks(
                [(states[idx][1] - states[idx][2], states[idx][5]) for idx in prefill_indices],
                apply_slack=bool(decode_indices),
            )
            prefill_chunks = [
                (states[idx][2], chunk) for idx, chunk in zip(prefill_indices, chunks)
            ]
            decode_cached = [states[idx][1] + states[idx][3] for idx in decode_indices]

            iter_dur = self._compute_iteration_duration_for_states(prefill_chunks, decode_cached)
            sim_time += iter_dur

            prefill_done_now = False
            any_finished = False
            for idx, chunk in zip(prefill_indices, chunks):
                states[idx][2] += chunk
                if states[idx][2] >= states[idx][1]:
                    states[idx][5] = 0.0
                    prefill_done_now = True
                    if states[idx][3] >= states[idx][4]:
                        any_finished = True
            for idx in decode_indices:
                states[idx][3] += 1
                if states[idx][3] >= states[idx][4]:
                    any_finished = True

            if any_finished:
                return sim_time
            if prefill_done_now:
                _sim_renorm_prefill()

            delta_tokens = sum(chunks) + len(decode_indices)
            sim_used_kv += float(delta_tokens) * self.kv_bytes_per_token
            # 检查下轮迭代是否将触发 OOM 抢占（m > 1）或单请求物理截断（m == 1）
            next_delta_tokens = _sim_next_step_delta_tokens()
            if (
                sim_used_kv + float(next_delta_tokens) * self.kv_bytes_per_token
                > self.total_kv_bytes + self.RESOURCE_EPS
            ):
                return sim_time

        return None

    # ------------------------ 请求接纳与状态导出 ------------------------
    def admit_request(
        self, req: Request, alpha: float, current_time: float
    ) -> Tuple[bool, str, List[Request], List[Request]]:
        """
        将请求接纳进当前实例运行队列：
        - 先同步至 current_time 并校验容量；
        - 若请求仍需执行 Prefill，则在活跃 Prefill 池与留白份额间按 w_u = alpha, w_i <- (1 - alpha) * w_i 更新配额；
        - 若当前存在在途半轮迭代（_locked_iter_plan 非空），新请求自动在下一迭代边界正式参批，不搭半轮便车。
        """
        completed, preempted = self.sync_to(current_time)
        can_fit, reason = self.can_fit_resources(req)
        if not can_fit:
            return False, reason, completed, preempted

        alpha = float(min(max(alpha, conf.MIN_COMPUTE_SHARE), conf.MAX_COMPUTE_SHARE))
        was_empty = self.running_queue.is_empty()
        if was_empty:
            self.iter_progress_time = 0.0
            self._locked_iter_plan = None

        if req.is_prefill_done():
            req.compute_weight = 0.0
            self.running_queue.push(req)
            self._renormalize_prefill_weights()
        else:
            self._renormalize_prefill_weights()
            # 多 Prefill 共存时对 alpha=1.0 留出极小正缩放因子 (1e-3)，防止永久抹零旧请求相对优先级比例与解码留白
            has_other_prefill = any(not inflight.is_prefill_done() for inflight in self.running_queue)
            eff_alpha = min(alpha, 1.0 - 1e-3) if has_other_prefill else alpha
            for inflight in self.running_queue:
                if not inflight.is_prefill_done():
                    inflight.compute_weight *= 1.0 - eff_alpha
            self.prefill_slack_weight *= 1.0 - eff_alpha
            req.compute_weight = eff_alpha
            self.running_queue.push(req)
            self._renormalize_prefill_weights()

        req.mark_started(current_time, self.instance_id)
        self._recompute_physical_kv_bytes()
        preempted.extend(self._preempt_until_next_step_fits(current_time))
        self.schedule_version += 1
        return True, "ok", completed, preempted

    def get_state_summary(self) -> Dict[str, float]:
        """返回实例级状态摘要，供节点与观测向量构建使用。"""
        running_reqs = self.running_queue.to_list()
        prefill_cnt = sum(1 for r in running_reqs if not r.is_prefill_done())
        decode_cnt = len(running_reqs) - prefill_cnt
        return {
            "kv_util": self.get_kv_utilization(),
            "slot_util": self.get_slot_utilization(),
            "running_count": float(len(running_reqs)),
            "prefill_count": float(prefill_cnt),
            "decode_count": float(decode_cnt),
            "available_kv_gb": self.get_available_kv_bytes() / BYTES_PER_GIB,
            "total_kv_gb": self.total_kv_bytes / BYTES_PER_GIB,
            "max_kv_tokens": float(self.max_kv_tokens),
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "effective_tflops": self.effective_flops / 1e12,
            "effective_bw_gbps": self.effective_bandwidth_bps / 1e9,
            "preemptions": float(self.total_preemptions),
            "kv_truncations": float(self.total_kv_truncations),
        }

    def print_instance_details(self) -> None:
        summary = self.get_state_summary()
        print(
            f"  - 实例 [{self.instance_id}] ({self.gpu_model}) | "
            f"运行={len(self.running_queue)}/{self.max_batch_size} "
            f"(P:{int(summary['prefill_count'])}, D:{int(summary['decode_count'])}) | "
            f"物理KV={summary['kv_util'] * 100:.1f}% "
            f"({summary['available_kv_gb']:.2f}/{summary['total_kv_gb']:.2f} GB, "
            f"上限={self.max_kv_tokens / 1e3:.1f}k tok) | "
            f"抢占={self.total_preemptions}"
        )

    def __repr__(self) -> str:
        return (
            f"LLMInstance(id={self.instance_id}, node={self.node_id}, "
            f"gpu={self.gpu_model}, running={len(self.running_queue)}/{self.max_batch_size})"
        )
