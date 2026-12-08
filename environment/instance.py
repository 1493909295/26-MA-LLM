"""单卡单实例 LLM 推理模型（LLMInstance），内聚运行队列与事件驱动批处理推进。"""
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

        # GPU 硬件与模型显存参数（统一换算为 Byte、FLOP/s、Byte/s）
        self.vram_bytes: float = float(self.gpu_spec["vram_gb"]) * BYTES_PER_GB
        self.weight_memory_bytes: float = (
            float(self.model_config["weight_memory_gb"]) * BYTES_PER_GB
        )
        self.total_kv_bytes: float = self.vram_bytes - self.weight_memory_bytes
        if self.total_kv_bytes <= 0.0:
            raise ValueError(
                f"实例 {self.instance_id} 的显卡显存 ({self.gpu_spec['vram_gb']} GB) "
                f"不足以加载模型权重 ({self.model_config['weight_memory_gb']} GB)。"
            )

        self.peak_flops: float = float(self.gpu_spec["peak_flops_bf16"])
        self.compute_util: float = float(self.gpu_spec["compute_util"])
        self.effective_flops: float = self.peak_flops * self.compute_util

        self.mem_bandwidth_bps: float = float(self.gpu_spec["mem_bandwidth_bps"])
        self.bandwidth_util: float = float(self.gpu_spec["bandwidth_util"])
        self.effective_bandwidth_bps: float = self.mem_bandwidth_bps * self.bandwidth_util
        self.max_batch_size: int = int(self.gpu_spec["max_batch_size"])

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

        # 运行队列、完成队列与实时资源记账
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

    # ------------------------ 资源检查与记账 ------------------------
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
                f"实例 {self.instance_id} KV Cache 越界: "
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

    def can_fit_resources(self, req: Request) -> Tuple[bool, str]:
        """校验槽位上限与峰值 KV Cache 预留容量是否满足接纳条件。"""
        self._sanitize_resource_usage()
        if len(self.running_queue) + 1 > self.max_batch_size:
            return False, "slot_full"
        req_kv = req.get_peak_kv_bytes(self.kv_bytes_per_token)
        if self.used_kv_bytes + req_kv > self.total_kv_bytes + self.RESOURCE_EPS:
            return False, "kv_cache_insufficient"
        return True, "ok"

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
            # 算力份额仅在活跃 Prefill 请求集合 P_r 内归一化
            total_p_weight = sum(item[2] for item in prefill_items)
            if total_p_weight <= 0.0:
                total_p_weight = float(len(prefill_items))
                shares = [1.0 / total_p_weight for _ in prefill_items]
            else:
                shares = [item[2] / total_p_weight for item in prefill_items]

            for (done_tok, chunk_tok, _), share in zip(prefill_items, shares):
                delta_flops = self.calc_prefill_flops(done_tok + chunk_tok) - self.calc_prefill_flops(done_tok)
                t_pre = delta_flops / max(share * self.effective_flops, self.TIME_EPS)
                if t_pre > max_prefill_t:
                    max_prefill_t = t_pre

        decode_t = 0.0
        if decode_cached_tokens:
            # 单步 Decode 共享一次模型权重读取 + 批内全部 Decode 请求的 KV Cache 读取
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
        total_w = sum(max(r.compute_weight, 0.0) for r in reqs)
        if total_w <= 0.0:
            uniform_w = 1.0 / float(len(reqs))
            for r in reqs:
                r.compute_weight = uniform_w
        else:
            for r in reqs:
                r.compute_weight = max(r.compute_weight, 0.0) / total_w

    def _finalize_completed_requests(self, finish_time: float) -> List[Request]:
        completed_now: List[Request] = []
        for req in self.running_queue.to_list():
            if req.is_finished():
                self.running_queue.remove_by_id(req.request_id)
                self.used_kv_bytes -= req.get_peak_kv_bytes(self.kv_bytes_per_token)
                req.mark_finished(finish_time)
                self.completed_queue.push(req)
                completed_now.append(req)
        if completed_now:
            self._sanitize_resource_usage()
            self._renormalize_running_weights()
            self.schedule_version += 1
        return completed_now

    def _advance_pure_decode_steps(
        self, decode_reqs: List[Request], time_budget: float, current_time: float
    ) -> Tuple[float, float, List[Request]]:
        """
        当批内无 Prefill 请求时，用等差数列解析公式 O(1) 推进多步 Decode，
        与逐 token 循环在数学上完全等价。
        """
        m = len(decode_reqs)
        min_rem_steps = min(r.remaining_decode_steps() for r in decode_reqs)
        base_bytes = self.weight_memory_bytes + self.kv_bytes_per_token * float(
            sum(r.input_length + r.decoded_tokens for r in decode_reqs)
        )
        step_inc_bytes = float(m) * self.kv_bytes_per_token
        eff_bw = self.effective_bandwidth_bps

        # 若当前迭代已有残余推进时间，先补齐当前这一步
        if self.iter_progress_time > self.TIME_EPS:
            first_step_dur = base_bytes / eff_bw
            need = max(first_step_dur - self.iter_progress_time, 0.0)
            if time_budget + self.TIME_EPS < need:
                self.iter_progress_time += time_budget
                return current_time + time_budget, 0.0, []
            current_time += need
            time_budget = max(time_budget - need, 0.0)
            self.iter_progress_time = 0.0
            for r in decode_reqs:
                r.decoded_tokens += 1
            self.total_decode_tokens_processed += m
            completed = self._finalize_completed_requests(current_time)
            return current_time, time_budget, completed

        # 等差数列求最多可完整推进的步数 n（不超过 min_rem_steps）
        # S(n) = (n * base_bytes + 0.5 * n * (n - 1) * step_inc_bytes) / eff_bw
        total_bytes_budget = (time_budget + self.TIME_EPS) * eff_bw
        a = 0.5 * step_inc_bytes
        b = base_bytes - 0.5 * step_inc_bytes
        if a > 0.0:
            disc = max(b * b + 4.0 * a * total_bytes_budget, 0.0)
            max_n = int(math.floor((-b + math.sqrt(disc)) / (2.0 * a)))
        else:
            max_n = int(math.floor(total_bytes_budget / max(base_bytes, self.TIME_EPS)))
        steps = min(max(max_n, 0), min_rem_steps)

        if steps > 0:
            used_bytes = steps * base_bytes + 0.5 * steps * (steps - 1) * step_inc_bytes
            used_time = used_bytes / eff_bw
            current_time += used_time
            time_budget = max(time_budget - used_time, 0.0)
            for r in decode_reqs:
                r.decoded_tokens += steps
            self.total_decode_tokens_processed += steps * m
            completed = self._finalize_completed_requests(current_time)
            if completed or time_budget <= self.TIME_EPS:
                return current_time, time_budget, completed

        # 剩余不足一步的时间记录到 iter_progress_time
        self.iter_progress_time += time_budget
        return current_time + time_budget, 0.0, []

    def sync_to(self, target_time: float) -> List[Request]:
        """将实例运行队列从 last_sync_time 精确推进到 target_time，返回新完成的请求。"""
        target_time = float(target_time)
        if target_time < self.last_sync_time - self.TIME_EPS:
            raise ValueError(
                f"实例 {self.instance_id} 同步时刻倒退: "
                f"target={target_time:.6f} < last={self.last_sync_time:.6f}"
            )
        if target_time <= self.last_sync_time + self.TIME_EPS:
            return []

        if self.running_queue.is_empty():
            self.last_sync_time = target_time
            self.iter_progress_time = 0.0
            return []

        completed_all: List[Request] = []
        current_time = self.last_sync_time
        time_budget = target_time - current_time

        while time_budget > self.TIME_EPS and not self.running_queue.is_empty():
            active_reqs = self.running_queue.to_list()
            has_prefill = any(not r.is_prefill_done() for r in active_reqs)

            if not has_prefill:
                prev_t = current_time
                current_time, time_budget, completed = self._advance_pure_decode_steps(
                    active_reqs, time_budget, current_time
                )
                self.total_busy_time_s += max(current_time - prev_t, 0.0)
                completed_all.extend(completed)
                continue

            # 存在 Prefill 请求：按 chunk 迭代推进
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

            # 应用本轮 Prefill 与 Decode 进度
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

            completed_all.extend(self._finalize_completed_requests(current_time))

        self.last_sync_time = target_time
        if self.running_queue.is_empty():
            self.iter_progress_time = 0.0
        return completed_all

    def predict_next_completion_time(self, current_time: float) -> Optional[float]:
        """在不修改真实状态前提下，计算当前运行队列最早一条请求的预计完成时刻。"""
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

        while states:
            prefill_indices = [idx for idx, s in enumerate(states) if s[1] < s[0]]
            if not prefill_indices:
                # 纯 Decode 阶段：O(1) 跳跃到最早完成的请求
                m = len(states)
                min_rem = min(max(s[3] - s[2], 0) for s in states)
                if min_rem == 0:
                    return sim_time
                base_bytes = self.weight_memory_bytes + self.kv_bytes_per_token * float(
                    sum(s[0] + s[2] for s in states)
                )
                step_inc = float(m) * self.kv_bytes_per_token
                total_bytes = (
                    min_rem * base_bytes + 0.5 * min_rem * (min_rem - 1) * step_inc
                )
                total_dur = total_bytes / self.effective_bandwidth_bps
                return sim_time + max(total_dur - sim_iter_progress, 0.0)

            # 混合/Prefill 阶段：推进一个 chunk 迭代
            prefill_items: List[Tuple[int, int, float]] = []
            decode_cached: List[int] = []
            for s in states:
                if s[1] < s[0]:
                    chunk = min(self.prefill_chunk_size, s[0] - s[1])
                    prefill_items.append((s[1], chunk, s[4]))
                elif s[2] < s[3]:
                    decode_cached.append(s[0] + s[2])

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

        return None

    # ------------------------ 请求接纳与状态导出 ------------------------
    def admit_request(
        self, req: Request, alpha: float, current_time: float
    ) -> Tuple[bool, str, List[Request]]:
        """
        将请求接纳进当前实例运行队列：
        先同步至 current_time，校验容量，再按 w_u = alpha, w_i = (1 - alpha) * a_i0 分配权重。
        """
        completed = self.sync_to(current_time)
        can_fit, reason = self.can_fit_resources(req)
        if not can_fit:
            return False, reason, completed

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
        self.used_kv_bytes += req.get_peak_kv_bytes(self.kv_bytes_per_token)
        self._sanitize_resource_usage()
        self.schedule_version += 1
        return True, "ok", completed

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
            "effective_tflops": self.effective_flops / 1e12,
            "effective_bw_gbps": self.effective_bandwidth_bps / 1e9,
        }

    def print_instance_details(self) -> None:
        summary = self.get_state_summary()
        print(
            f"  - 实例 [{self.instance_id}] ({self.gpu_model}) | "
            f"运行={len(self.running_queue)}/{self.max_batch_size} "
            f"(P:{int(summary['prefill_count'])}, D:{int(summary['decode_count'])}) | "
            f"KV={summary['kv_util'] * 100:.1f}% "
            f"({summary['available_kv_gb']:.1f}/{summary['total_kv_gb']:.1f} GB 可用)"
        )

    def __repr__(self) -> str:
        return (
            f"LLMInstance(id={self.instance_id}, node={self.node_id}, "
            f"gpu={self.gpu_model}, running={len(self.running_queue)}/{self.max_batch_size})"
        )
