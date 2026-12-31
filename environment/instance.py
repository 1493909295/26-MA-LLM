"""单卡单实例 LLM 推理模型（LLMInstance）：动态物理 KV 记账、预测准入与 vLLM 风格 OOM 抢占重算。"""
import math
from typing import Dict, List, Optional, Tuple

import config as conf
from environment.request import Request, RequestQueue


BYTES_PER_GB = 1e9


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
        self.prefill_chunk_size: int = int(
            conf.PREFILL_CHUNK_SIZE if prefill_chunk_size is None else prefill_chunk_size
        )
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

        self.vram_bytes: float = float(self.gpu_spec["vram_gb"]) * BYTES_PER_GB
        self.usable_vram_bytes: float = self.vram_bytes * self.gpu_memory_utilization
        self.weight_memory_bytes: float = (
            float(self.model_config["weight_memory_gb"]) * BYTES_PER_GB
        )
        self.runtime_overhead_bytes: float = self.runtime_overhead_gb * BYTES_PER_GB
        raw_kv_bytes: float = (
            self.usable_vram_bytes - self.weight_memory_bytes - self.runtime_overhead_bytes
        )
        self.total_kv_bytes: float = raw_kv_bytes * (1.0 - self.kv_frag_ratio)
        if self.total_kv_bytes <= 0.0:
            raise ValueError(
                f"实例 {self.instance_id} 的有效显存 ({self.usable_vram_bytes / BYTES_PER_GB:.2f} GB, "
                f"标称 {self.gpu_spec['vram_gb']} GB × {self.gpu_memory_utilization:.2f}) "
                f"不足以承载模型权重 ({self.model_config['weight_memory_gb']} GB) "
                f"与运行时开销 ({self.runtime_overhead_gb:.2f} GB)。"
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

        # 事件驱动同步状态：iter_progress_time 记录当前未结束迭代已推进的时间
        self.last_sync_time: float = 0.0
        self.iter_progress_time: float = 0.0
        self.schedule_version: int = 0

        # 统计指标
        self.total_prefill_tokens_processed: int = 0
        self.total_decode_tokens_processed: int = 0
        self.total_busy_time_s: float = 0.0
        self.total_preemptions: int = 0
        self.total_recompute_tokens: int = 0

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
        self.last_sync_time = 0.0
        self.iter_progress_time = 0.0
        self.schedule_version = 0
        self.total_prefill_tokens_processed = 0
        self.total_decode_tokens_processed = 0
        self.total_busy_time_s = 0.0
        self.total_preemptions = 0
        self.total_recompute_tokens = 0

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
        2. 物理输入显存硬底线校验；
        3. 空实例无死锁保证（只要物理输入能装下即可放行，确保 100% 请求必能完成）；
        4. 非空实例下，若启用预测分位数准入，则校验在途与新请求的预测峰值和 <= total_kv * overcommit。
        """
        self._sanitize_resource_usage()
        if len(self.running_queue) + 1 > self.max_batch_size:
            return False, "slot_full"

        req_input_kv = float(req.input_length) * self.kv_bytes_per_token
        existing_step_kv = self._next_step_kv_delta_bytes()
        if self.used_kv_bytes + req_input_kv + existing_step_kv > self.total_kv_bytes + self.RESOURCE_EPS:
            return False, "kv_cache_insufficient"

        # 空卡必可放行（防止极端高估预测或水位线导致等待队列永久假死锁）
        if self.running_queue.is_empty():
            return True, "ok"

        # vLLM 风格入批物理 KV 水位线保护：非空卡预留少量空间给在途 Decode 增长，防止高频抢占抖动
        if self.kv_admission_watermark > 0.0:
            wm_limit = self.total_kv_bytes * (1.0 - self.kv_admission_watermark)
            if self.used_kv_bytes + req_input_kv + existing_step_kv > wm_limit + self.RESOURCE_EPS:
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
        delta_tokens = 0
        for req in self.running_queue:
            if not req.is_prefill_done():
                delta_tokens += min(self.prefill_chunk_size, req.remaining_prefill_tokens())
            elif req.remaining_decode_steps() > 0:
                delta_tokens += 1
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
            self._renormalize_running_weights()
            self.iter_progress_time = 0.0
            self.schedule_version += 1
            preempted.append(victim)

        return preempted

    # ------------------------ 连续批处理物理计算 ------------------------
    def calc_prefill_flops(self, prefix_len: int) -> float:
        """计算长度 x 的输入前缀累计近似计算量 G(x) = 2Px + 4 n_L d_h n_h x^2。"""
        x = float(max(prefix_len, 0))
        return 2.0 * self.total_params * x + (
            4.0 * self.num_layers * self.head_dim * self.num_q_heads * (x * x)
        )

    def _compute_iteration_duration_for_states(
        self,
        prefill_items: List[Tuple[int, int, float]],
        decode_cached_tokens: List[int],
    ) -> float:
        """
        根据修正后的物理模型计算单轮混合批处理耗时 T_r = max(Prefill, Decode)：
        - prefill_items: [(prefilled_tokens, chunk_tokens, weight), ...]
        - decode_cached_tokens: [L_in + g_ir, ...]
        """
        max_prefill_t = 0.0
        if prefill_items:
            total_p_weight = sum(item[2] for item in prefill_items)
            if total_p_weight <= 0.0:
                total_p_weight = float(len(prefill_items))
                shares = [1.0 / total_p_weight for _ in prefill_items]
            else:
                shares = [item[2] / total_p_weight for item in prefill_items]

            for (done_tok, chunk_tok, _), share in zip(prefill_items, shares):
                delta_flops = self.calc_prefill_flops(done_tok + chunk_tok) - self.calc_prefill_flops(
                    done_tok
                )
                t_pre = delta_flops / max(share * self.effective_flops, self.TIME_EPS)
                if t_pre > max_prefill_t:
                    max_prefill_t = t_pre

        decode_t = 0.0
        if decode_cached_tokens:
            kv_read_bytes = self.kv_bytes_per_token * float(sum(decode_cached_tokens))
            decode_t = (self.weight_memory_bytes + kv_read_bytes) / self.effective_bandwidth_bps

        return max(max_prefill_t, decode_t)

    def _compute_current_iteration_duration(self) -> float:
        prefill_items: List[Tuple[int, int, float]] = []
        decode_cached_tokens: List[int] = []
        for req in self.running_queue:
            if not req.is_prefill_done():
                chunk = min(self.prefill_chunk_size, req.remaining_prefill_tokens())
                prefill_items.append((req.prefilled_tokens, chunk, max(req.compute_weight, 1e-9)))
            elif req.remaining_decode_steps() > 0:
                decode_cached_tokens.append(req.input_length + req.decoded_tokens)
        return self._compute_iteration_duration_for_states(prefill_items, decode_cached_tokens)

    def _renormalize_running_weights(self) -> None:
        reqs = self.running_queue.to_list()
        if not reqs:
            return
        min_w = max(float(getattr(conf, "MIN_COMPUTE_SHARE", 1e-3)), 1e-6)
        total_w = sum(max(r.compute_weight, 0.0) for r in reqs)
        if total_w <= 0.0:
            uniform_w = 1.0 / float(len(reqs))
            for r in reqs:
                r.compute_weight = uniform_w
        else:
            # 防止大并发槽位下连续接纳导致旧请求权重按 (1-alpha)^k 指数下溢至 1e-9 引发假饿死
            floored = [max(max(r.compute_weight, 0.0) / total_w, min_w) for r in reqs]
            floored_sum = sum(floored)
            for r, w in zip(reqs, floored):
                r.compute_weight = w / floored_sum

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
            self._renormalize_running_weights()
            self.schedule_version += 1
        return completed_now

    def _advance_pure_decode_steps(
        self, decode_reqs: List[Request], time_budget: float, current_time: float
    ) -> Tuple[float, float, List[Request], List[Request]]:
        """
        当批内无 Prefill 请求时，用等差数列解析公式 O(1) 推进多步 Decode，
        同时受物理 KV Cache 剩余容量上限 n_kv_cap 约束，到达溢出临界点精确触发抢占。
        """
        m = len(decode_reqs)
        step_kv_bytes = float(m) * self.kv_bytes_per_token
        free_kv = max(self.total_kv_bytes - self.used_kv_bytes, 0.0)

        # 若剩余物理显存不足以推进 1 步且有多条并发请求，立即抢占队尾请求
        if free_kv + self.RESOURCE_EPS < step_kv_bytes and m > 1:
            preempted = self._preempt_until_next_step_fits(current_time)
            return current_time, time_budget, [], preempted

        min_rem_steps = min(r.remaining_decode_steps() for r in decode_reqs)
        base_bytes = self.weight_memory_bytes + self.kv_bytes_per_token * float(
            sum(r.input_length + r.decoded_tokens for r in decode_reqs)
        )
        eff_bw = self.effective_bandwidth_bps

        # 若当前迭代已有残余推进时间，先补齐当前这一步
        if self.iter_progress_time > self.TIME_EPS:
            first_step_dur = base_bytes / eff_bw
            need = max(first_step_dur - self.iter_progress_time, 0.0)
            if time_budget + self.TIME_EPS < need:
                self.iter_progress_time += time_budget
                return current_time + time_budget, 0.0, [], []
            current_time += need
            time_budget = max(time_budget - need, 0.0)
            self.iter_progress_time = 0.0
            for r in decode_reqs:
                r.decoded_tokens += 1
            self.total_decode_tokens_processed += m
            self._recompute_physical_kv_bytes()
            completed = self._finalize_completed_requests(current_time)
            preempted = self._preempt_until_next_step_fits(current_time)
            return current_time, time_budget, completed, preempted

        # 计算时间预算可推进步数 max_n 与物理显存可承载步数 n_kv_cap
        total_bytes_budget = (time_budget + self.TIME_EPS) * eff_bw
        a = 0.5 * step_kv_bytes
        b = base_bytes - 0.5 * step_kv_bytes
        if a > 0.0:
            disc = max(b * b + 4.0 * a * total_bytes_budget, 0.0)
            max_n = int(math.floor((-b + math.sqrt(disc)) / (2.0 * a)))
        else:
            max_n = int(math.floor(total_bytes_budget / max(base_bytes, self.TIME_EPS)))

        if m > 1:
            n_kv_cap = int(math.floor((free_kv + self.RESOURCE_EPS) / max(step_kv_bytes, self.TIME_EPS)))
            steps = min(max(max_n, 0), min_rem_steps, max(n_kv_cap, 0))
        else:
            steps = min(max(max_n, 0), min_rem_steps)

        if steps > 0:
            used_bytes = steps * base_bytes + 0.5 * steps * (steps - 1) * step_kv_bytes
            used_time = used_bytes / eff_bw
            current_time += used_time
            time_budget = max(time_budget - used_time, 0.0)
            for r in decode_reqs:
                r.decoded_tokens += steps
            self.total_decode_tokens_processed += steps * m
            self._recompute_physical_kv_bytes()
            completed = self._finalize_completed_requests(current_time)
            preempted = self._preempt_until_next_step_fits(current_time)
            if completed or preempted or time_budget <= self.TIME_EPS:
                return current_time, time_budget, completed, preempted

        # 剩余不足一步的时间记录到 iter_progress_time
        self.iter_progress_time += time_budget
        return current_time + time_budget, 0.0, [], []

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
            return [], []

        completed_all: List[Request] = []
        preempted_all: List[Request] = []
        current_time = self.last_sync_time
        time_budget = target_time - current_time

        # 进入推进前确保下一轮迭代所需 KV 不会触发溢出
        preempted_all.extend(self._preempt_until_next_step_fits(current_time))

        while time_budget > self.TIME_EPS and not self.running_queue.is_empty():
            active_reqs = self.running_queue.to_list()
            has_prefill = any(not r.is_prefill_done() for r in active_reqs)

            if not has_prefill:
                prev_t = current_time
                current_time, time_budget, completed, preempted = self._advance_pure_decode_steps(
                    active_reqs, time_budget, current_time
                )
                self.total_busy_time_s += max(current_time - prev_t, 0.0)
                completed_all.extend(completed)
                preempted_all.extend(preempted)
                continue

            # 存在 Prefill 请求：先校验本轮增量是否触发物理 OOM
            pre_step_preempted = self._preempt_until_next_step_fits(current_time)
            if pre_step_preempted:
                preempted_all.extend(pre_step_preempted)
                continue

            iter_dur = self._compute_current_iteration_duration()
            need = max(iter_dur - self.iter_progress_time, 0.0)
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

            # 应用本轮 Prefill 与 Decode 进度，并实时更新物理 KV 显存
            for req in active_reqs:
                if not req.is_prefill_done():
                    chunk = min(self.prefill_chunk_size, req.remaining_prefill_tokens())
                    req.prefilled_tokens += chunk
                    self.total_prefill_tokens_processed += chunk
                    if req.is_prefill_done():
                        req.mark_first_token(current_time)
                elif req.remaining_decode_steps() > 0:
                    req.decoded_tokens += 1
                    self.total_decode_tokens_processed += 1

            self._recompute_physical_kv_bytes()
            completed_all.extend(self._finalize_completed_requests(current_time))
            preempted_all.extend(self._preempt_until_next_step_fits(current_time))

        self.last_sync_time = target_time
        if self.running_queue.is_empty():
            self.iter_progress_time = 0.0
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
        # 轻量拷贝每条请求的推演状态：[in_len, prefilled, decoded, total_decode, weight]
        states = [
            [
                r.input_length,
                r.prefilled_tokens,
                r.decoded_tokens,
                r.total_decode_steps,
                max(r.compute_weight, 1e-9),
            ]
            for r in self.running_queue
        ]
        sim_used_kv = self.kv_bytes_per_token * float(sum(s[1] + s[2] for s in states))

        while states:
            m = len(states)
            prefill_indices = [idx for idx, s in enumerate(states) if s[1] < s[0]]

            if not prefill_indices:
                # 纯 Decode 阶段：O(1) 计算完成步数与物理 KV 溢出步数，取较小者
                min_rem = min(max(s[3] - s[2], 0) for s in states)
                if min_rem == 0:
                    return sim_time

                step_kv = float(m) * self.kv_bytes_per_token
                free_kv = max(self.total_kv_bytes - sim_used_kv, 0.0)
                if m > 1:
                    n_kv_cap = int(math.floor((free_kv + self.RESOURCE_EPS) / max(step_kv, self.TIME_EPS)))
                    target_steps = min(min_rem, max(n_kv_cap, 1))
                else:
                    target_steps = min_rem

                base_bytes = self.weight_memory_bytes + self.kv_bytes_per_token * float(
                    sum(s[0] + s[2] for s in states)
                )
                total_bytes = (
                    target_steps * base_bytes + 0.5 * target_steps * (target_steps - 1) * step_kv
                )
                total_dur = total_bytes / self.effective_bandwidth_bps
                return sim_time + max(total_dur - sim_iter_progress, 0.0)

            # 混合/Prefill 阶段：推进一个 chunk 迭代并检查之后是否触发 OOM
            prefill_items: List[Tuple[int, int, float]] = []
            decode_cached: List[int] = []
            delta_tokens = 0
            for s in states:
                if s[1] < s[0]:
                    chunk = min(self.prefill_chunk_size, s[0] - s[1])
                    prefill_items.append((s[1], chunk, s[4]))
                    delta_tokens += chunk
                elif s[2] < s[3]:
                    decode_cached.append(s[0] + s[2])
                    delta_tokens += 1

            iter_dur = self._compute_iteration_duration_for_states(prefill_items, decode_cached)
            sim_time += max(iter_dur - sim_iter_progress, 0.0)
            sim_iter_progress = 0.0

            for s in states:
                if s[1] < s[0]:
                    s[1] += min(self.prefill_chunk_size, s[0] - s[1])
                elif s[2] < s[3]:
                    s[2] += 1
                if s[1] >= s[0] and s[2] >= s[3]:
                    return sim_time

            sim_used_kv += float(delta_tokens) * self.kv_bytes_per_token
            # 检查下轮迭代是否将触发 OOM 抢占（若是，则 sim_time 即为抢占触发时刻）
            if m > 1:
                next_delta_tokens = 0
                for s in states:
                    if s[1] < s[0]:
                        next_delta_tokens += min(self.prefill_chunk_size, s[0] - s[1])
                    elif s[2] < s[3]:
                        next_delta_tokens += 1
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
        先同步至 current_time，校验基于预测值的容量，再按 w_u = alpha, w_i = (1 - alpha) * a_i0 分配权重。
        物理 KV 占用从当前实际进度开始随 Prefill/Decode 实时增长。
        """
        completed, preempted = self.sync_to(current_time)
        can_fit, reason = self.can_fit_resources(req)
        if not can_fit:
            return False, reason, completed, preempted

        alpha = float(min(max(alpha, conf.MIN_COMPUTE_SHARE), conf.MAX_COMPUTE_SHARE))
        if self.running_queue.is_empty():
            req.compute_weight = 1.0
            self.iter_progress_time = 0.0
            self.running_queue.push(req)
        else:
            self._renormalize_running_weights()
            for inflight in self.running_queue:
                inflight.compute_weight *= 1.0 - alpha
            req.compute_weight = alpha
            self.running_queue.push(req)
            self._renormalize_running_weights()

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
            "available_kv_gb": self.get_available_kv_bytes() / BYTES_PER_GB,
            "total_kv_gb": self.total_kv_bytes / BYTES_PER_GB,
            "max_kv_tokens": float(self.max_kv_tokens),
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "effective_tflops": self.effective_flops / 1e12,
            "effective_bw_gbps": self.effective_bandwidth_bps / 1e9,
            "preemptions": float(self.total_preemptions),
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
