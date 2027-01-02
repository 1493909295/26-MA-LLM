"""LLM 推理请求实体（Request）与通用队列容器（RequestQueue）。"""
from collections import deque
from typing import Deque, Dict, Iterator, List, Optional


QUANTILE_KEYS = ("q10", "q25", "q50", "q75", "q90", "q95")


class Request:
    """
    描述单条 LLM 推理请求的真实物理属性、预测观测分布、解耦软 SLO、
    路由记录、连续批处理进度以及 OOM 抢占重算状态。

    严格隔离原则：
    - 物理真值字段（true_output_length / total_decode_steps）仅供物理引擎推进与事后结算读取；
    - 预测观测字段（pred_mean / pred_std / pred_quantiles）为调度器唯一可见的长度信息。
    """

    STATUS_CREATED = "CREATED"
    STATUS_IN_TRANSIT = "IN_TRANSIT"
    STATUS_WAITING = "WAITING"
    STATUS_RUNNING = "RUNNING"
    STATUS_COMPLETED = "COMPLETED"

    def __init__(
        self,
        request_id: str,
        input_length: int,
        true_output_length: int,
        ttft_slo_s: float = 2.0,
        tpot_slo_s: float = 0.06,
        pred_mean: Optional[float] = None,
        pred_std: float = 0.0,
        pred_quantiles: Optional[Dict[str, float]] = None,
        req_type: str = "text",
        source_trace_id: Optional[str] = None,
        origin_node_id: Optional[str] = None,
        current_node_id: Optional[str] = None,
    ):
        # 基础标识与输入长度（抢占重算时 input_length 会并入已生成的 decode token，original_input_length 保持不变）
        self.request_id: str = str(request_id)
        self.source_trace_id: Optional[str] = (
            str(source_trace_id) if source_trace_id is not None else None
        )
        self.req_type: str = str(req_type)
        self.original_input_length: int = max(int(input_length), 1)
        self.input_length: int = self.original_input_length

        # 物理真值区（仅物理引擎推进与完成结算读取，严禁调度观测使用）
        self.true_output_length: int = max(int(true_output_length), 1)
        # Prefill 结束即产出第 1 个输出 token，后续还需 true_output_length - 1 步 Decode
        self.total_decode_steps: int = max(self.true_output_length - 1, 0)

        # 预测观测区（调度器唯一可读的输出长度先验）
        resolved_mean = 0.0 if pred_mean is None else max(float(pred_mean), 0.0)
        self.pred_mean: float = resolved_mean
        self.pred_std: float = max(float(pred_std), 0.0)
        if pred_quantiles is None:
            self.pred_quantiles: Dict[str, float] = {k: resolved_mean for k in QUANTILE_KEYS}
        else:
            self.pred_quantiles = {
                k: max(float(pred_quantiles.get(k, resolved_mean)), 0.0) for k in QUANTILE_KEYS
            }

        # 解耦软 SLO 参数（仅依赖输入与服务等级，完全不依赖真实输出长度）
        self.ttft_slo_s: float = max(float(ttft_slo_s), 1e-6)
        self.tpot_slo_s: float = max(float(tpot_slo_s), 1e-6)

        # 位置与路由信息（origin_node_id 固定为首次进入系统的边缘节点）
        self._origin_node_id: Optional[str] = (
            str(origin_node_id) if origin_node_id is not None else None
        )
        self.current_node_id: Optional[str] = (
            str(current_node_id) if current_node_id is not None else self._origin_node_id
        )
        self.assigned_instance_id: Optional[str] = None
        self.routing_hop_count: int = 0
        self.cumulative_transfer_latency_s: float = 0.0
        self.route_path: List[str] = (
            [self._origin_node_id] if self._origin_node_id is not None else []
        )

        # 生命周期时间戳与绝对 TTFT 软截止时刻（单位：秒）
        self.arrive_time: float = 0.0
        self.ttft_slo_deadline: float = self.ttft_slo_s
        self.enqueue_time: Optional[float] = None
        self.start_time: Optional[float] = None
        self.last_start_time: Optional[float] = None
        self.first_token_time: Optional[float] = None
        self.finish_time: Optional[float] = None

        # 连续批处理实时进度、算力权重与抢占重算统计
        self.status: str = self.STATUS_CREATED
        self.prefilled_tokens: int = 0
        self.decoded_tokens: int = 0
        self.generated_output_tokens: int = 0  # 已折叠并入 input_length 的历史累计输出 token 数（纯可观测进度）
        self.compute_weight: float = 0.0
        self.admission_fail_count: int = 0
        self.preemption_count: int = 0
        self.last_preempt_time: Optional[float] = None
        self.recompute_tokens_wasted: int = 0
        self.kv_truncated: bool = False  # 是否因单请求撞及单卡物理 KV 硬上限而提前截断完工（对齐 vLLM finish_reason="length"）

        # 抢占后二次排队与重算 Prefill 耗时精确拆分（用于全生命周期等待统计与纯净解码 TPOT）
        self.pre_ft_requeue_wait_s: float = 0.0
        self.post_ft_requeue_wait_s: float = 0.0
        self.post_ft_recompute_prefill_s: float = 0.0
        self.post_ft_recompute_emitted_tokens: int = 0
        self._awaiting_resume: bool = False
        self._preempted_after_first_token: bool = False
        self._in_post_ft_recompute_prefill: bool = False

    @property
    def origin_node_id(self) -> Optional[str]:
        """请求最初到达的边缘节点 ID，一旦固定不可篡改。"""
        return self._origin_node_id

    def set_origin_node(self, node_id: str) -> None:
        node_str = str(node_id)
        if self._origin_node_id is not None and self._origin_node_id != node_str:
            raise ValueError(
                f"请求 {self.request_id} 的 origin_node_id 已固定为 "
                f"{self._origin_node_id}，不能改写为 {node_str}。"
            )
        self._origin_node_id = node_str
        if self.current_node_id is None:
            self.current_node_id = node_str
        if not self.route_path:
            self.route_path.append(node_str)

    def set_current_node(self, node_id: str) -> None:
        self.current_node_id = str(node_id)

    def record_routing_hop(self, target_node_id: str, latency_s: float) -> None:
        """记录一次真实发生的跨边缘转发事件。"""
        target_str = str(target_node_id)
        self.routing_hop_count += 1
        self.cumulative_transfer_latency_s += max(float(latency_s), 0.0)
        self.current_node_id = target_str
        self.status = self.STATUS_IN_TRANSIT
        self.route_path.append(target_str)

    def set_arrive_time(self, arrive_time: float) -> None:
        """设置系统到达时间，并同步生成与真值无关的绝对 TTFT 软时限。"""
        self.arrive_time = float(arrive_time)
        self.ttft_slo_deadline = self.arrive_time + self.ttft_slo_s

    def mark_enqueued(self, current_time: float) -> None:
        if self.enqueue_time is None:
            self.enqueue_time = float(current_time)
        self.status = self.STATUS_WAITING

    def mark_started(self, current_time: float, instance_id: str) -> None:
        now = float(current_time)
        if self.start_time is None:
            self.start_time = now
        elif self._awaiting_resume and self.last_preempt_time is not None:
            requeue_wait = max(now - self.last_preempt_time, 0.0)
            if self._preempted_after_first_token:
                self.post_ft_requeue_wait_s += requeue_wait
                self._in_post_ft_recompute_prefill = not self.is_prefill_done()
            else:
                self.pre_ft_requeue_wait_s += requeue_wait
            self._awaiting_resume = False

        self.last_start_time = now
        self.assigned_instance_id = str(instance_id)
        self.status = self.STATUS_RUNNING

    def mark_first_token(self, current_time: float) -> None:
        now = float(current_time)
        if self.first_token_time is None:
            self.first_token_time = now
        elif self._in_post_ft_recompute_prefill:
            if self.last_start_time is not None:
                self.post_ft_recompute_prefill_s += max(now - self.last_start_time, 0.0)
            self.post_ft_recompute_emitted_tokens += 1
            self._in_post_ft_recompute_prefill = False

    def mark_finished(self, current_time: float) -> None:
        now = float(current_time)
        self.finish_time = now
        if self.first_token_time is None:
            self.first_token_time = now
        elif self._in_post_ft_recompute_prefill:
            if self.last_start_time is not None:
                self.post_ft_recompute_prefill_s += max(now - self.last_start_time, 0.0)
            self.post_ft_recompute_emitted_tokens += 1
            self._in_post_ft_recompute_prefill = False
        self.status = self.STATUS_COMPLETED

    def mark_kv_truncated(self, current_time: float) -> None:
        """
        因单请求本身触及单卡物理 KV Cache 硬上限（max_kv_tokens）而提前截断完工，
        对齐真实 vLLM 的 finish_reason="length" 行为，防止队列死锁或物理越界崩溃。
        """
        self.kv_truncated = True
        self.mark_finished(current_time)

    def record_admission_failure(self) -> None:
        """记录该请求在阶段三接纳校验失败并退回等待队列的次数。"""
        self.admission_fail_count += 1

    def prepare_for_recompute(self, current_time: float) -> int:
        """
        vLLM 风格 OOM 抢占重算状态回滚：
        - 释放全部已占 KV Cache；
        - 若本轮已完成 Prefill（已产出 1 + decoded_tokens 个输出 token），将其全部折叠并入下一次输入前缀，
          确保恢复后重算 Prefill 直接产出下一枚新 token，总输出数严格等于 true_output_length；
        - 若在首字后重算 Prefill 中途再次被抢占，先结算已消耗的重算 Prefill 时长，保证时间严格守恒；
        - 保留首次出字时刻 first_token_time 与初始到达时刻，重新等待调度执行。
        """
        now = float(current_time)
        wasted_tokens = self.prefilled_tokens + self.decoded_tokens

        # 若在首字后重算 Prefill 中途再次被抢占，先刷新已耗重算时长（未完工不增加产出计数）
        if self._in_post_ft_recompute_prefill and self.last_start_time is not None:
            self.post_ft_recompute_prefill_s += max(now - self.last_start_time, 0.0)
            self._in_post_ft_recompute_prefill = False

        self.preemption_count += 1
        self.last_preempt_time = now
        self.recompute_tokens_wasted += wasted_tokens
        self._awaiting_resume = True
        self._preempted_after_first_token = self.first_token_time is not None

        if self.is_prefill_done():
            produced_in_run = 1 + self.decoded_tokens
            self.generated_output_tokens += produced_in_run
            self.input_length += produced_in_run
            self.total_decode_steps = max(self.total_decode_steps - produced_in_run, 0)

        self.prefilled_tokens = 0
        self.decoded_tokens = 0
        self.compute_weight = 0.0
        self.assigned_instance_id = None
        self.status = self.STATUS_WAITING
        return wasted_tokens

    # ------------------------ 批处理执行进度查询 ------------------------
    def is_prefill_done(self) -> bool:
        return self.prefilled_tokens >= self.input_length

    def remaining_prefill_tokens(self) -> int:
        return max(self.input_length - self.prefilled_tokens, 0)

    def remaining_decode_steps(self) -> int:
        return max(self.total_decode_steps - self.decoded_tokens, 0)

    def is_finished(self) -> bool:
        return self.is_prefill_done() and self.remaining_decode_steps() == 0

    # ------------------------ 物理 KV 与预测 KV 查询 ------------------------
    def get_emitted_output_tokens(self) -> int:
        """返回截至当前已实际向用户产出的可观测输出 token 总数（严格零真值泄露）。"""
        current_run_emitted = (1 + self.decoded_tokens) if self.is_prefill_done() else 0
        return self.generated_output_tokens + current_run_emitted

    def get_predicted_output_length(self, bound_key: str = "q90") -> float:
        """供调度与准入控制读取的原始总预测输出长度标量（绝不接触真实输出长度）。"""
        key = str(bound_key).strip().lower()
        if key == "none":
            return 0.0
        if key == "mean":
            return self.pred_mean
        if key in self.pred_quantiles:
            return self.pred_quantiles[key]
        return self.pred_mean

    def get_remaining_pred_mean(self) -> float:
        """扣减已真实产出输出 token 后的剩余预测输出均值（消除抢占重算后的双重计数）。"""
        return max(self.pred_mean - float(self.get_emitted_output_tokens()), 0.0)

    def get_remaining_pred_quantile(self, bound_key: str = "q90") -> float:
        """扣减已真实产出输出 token 后的剩余预测输出分位数（消除抢占重算后的双重计数）。"""
        return max(
            self.get_predicted_output_length(bound_key) - float(self.get_emitted_output_tokens()),
            0.0,
        )

    def get_physical_kv_bytes(self, kv_bytes_per_token: float) -> float:
        """当前实际已分配并占用的物理 KV Cache 字节数：kappa * (prefilled + decoded)。"""
        return float(kv_bytes_per_token) * float(self.prefilled_tokens + self.decoded_tokens)

    def get_current_kv_bytes(self, kv_bytes_per_token: float) -> float:
        """Decode 单步带宽读取对应的当前已缓存 KV 大小：kappa * (L_in + decoded)。"""
        cached_tokens = self.input_length + self.decoded_tokens
        return float(kv_bytes_per_token) * float(cached_tokens)

    def get_predicted_peak_kv_bytes(
        self, kv_bytes_per_token: float, bound_key: str = "q90"
    ) -> float:
        """
        基于预测输出长度估算的峰值 KV 需求（用于入批基础准入校验）：
        使用 max(original_input + pred_bound, current_input + decoded) 避免抢占后重复计入已生成 token。
        """
        pred_out = self.get_predicted_output_length(bound_key)
        est_total_tokens = max(
            float(self.original_input_length) + pred_out,
            float(self.input_length + self.decoded_tokens),
        )
        return float(kv_bytes_per_token) * est_total_tokens

    # ------------------------ 解耦软 SLO 与时延指标查询 ------------------------
    def get_initial_waiting_time(self) -> Optional[float]:
        """首次入批前的等待时长（含初始跨节点转发时延）。"""
        if self.start_time is None:
            return None
        return self.start_time - self.arrive_time

    def get_requeue_waiting_time(self) -> float:
        """因 OOM 抢占回队经历的全部二次排队总时长（首字前 + 首字后）。"""
        return self.pre_ft_requeue_wait_s + self.post_ft_requeue_wait_s

    def get_recompute_prefill_time(self) -> float:
        """首字产出后因 OOM 抢占重算 Prefill 消耗的总时长。"""
        return self.post_ft_recompute_prefill_s

    def get_waiting_time(self) -> Optional[float]:
        """全生命周期累计等待时长：首次排队等待 + 全部抢占后二次排队等待。"""
        if self.start_time is None:
            return None
        return (
            (self.start_time - self.arrive_time)
            + self.pre_ft_requeue_wait_s
            + self.post_ft_requeue_wait_s
        )

    def get_turnaround_time(self) -> Optional[float]:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrive_time

    def get_ttft(self) -> Optional[float]:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrive_time

    def get_e2e_tpot(self) -> Optional[float]:
        """用户端感知 TPOT（含抢占二次排队与重算停顿）：(finish - first_token) / (emitted_out - 1)。"""
        if self.finish_time is None or self.first_token_time is None:
            return None
        total_out = self.get_emitted_output_tokens() if self.kv_truncated else self.true_output_length
        if total_out <= 1:
            return 0.0
        return max(self.finish_time - self.first_token_time, 0.0) / float(total_out - 1)

    def get_tpot(self) -> Optional[float]:
        """
        纯净解码单步时延 TPOT（秒/token）：
        从 finish_time - first_token_time 中精确剔除首字后二次排队与重算 Prefill 耗时，
        并除以实际执行的纯 Decode 步数，避免排队与重算污染解码速率指标。
        """
        if self.finish_time is None or self.first_token_time is None:
            return None
        total_out = self.get_emitted_output_tokens() if self.kv_truncated else self.true_output_length
        pure_decode_steps = max((total_out - 1) - self.post_ft_recompute_emitted_tokens, 0)
        if pure_decode_steps <= 0:
            return 0.0
        pure_decode_time = max(
            (self.finish_time - self.first_token_time)
            - self.post_ft_requeue_wait_s
            - self.post_ft_recompute_prefill_s,
            0.0,
        )
        return pure_decode_time / float(pure_decode_steps)

    def is_ttft_slo_met(self) -> Optional[bool]:
        ttft = self.get_ttft()
        if ttft is None:
            return None
        return ttft <= self.ttft_slo_s

    def is_tpot_slo_met(self) -> Optional[bool]:
        tpot = self.get_tpot()
        if tpot is None:
            return None
        return tpot <= self.tpot_slo_s

    def is_slo_met(self) -> Optional[bool]:
        """综合软 SLO 达标：需同时满足未发生物理 KV 截断且 TTFT 与 TPOT 双重达标。"""
        if self.kv_truncated:
            return False
        ttft_ok = self.is_ttft_slo_met()
        tpot_ok = self.is_tpot_slo_met()
        if ttft_ok is None or tpot_ok is None:
            return None
        return bool(ttft_ok and tpot_ok)

    def get_ttft_overage_ratio(self) -> float:
        ttft = self.get_ttft()
        if ttft is None:
            return 0.0
        return max(ttft / self.ttft_slo_s - 1.0, 0.0)

    def get_tpot_overage_ratio(self) -> float:
        tpot = self.get_tpot()
        if tpot is None:
            return 0.0
        return max(tpot / self.tpot_slo_s - 1.0, 0.0)

    def get_effective_e2e_slo_s(self) -> float:
        """仅用于请求完成后的事后奖励归一化：等效端到端 SLO = ttft_slo + (L_out - 1) * tpot_slo。"""
        return self.ttft_slo_s + float(max(self.true_output_length - 1, 0)) * self.tpot_slo_s

    def print_request_info(self) -> None:
        start_str = f"{self.start_time:.4f}s" if self.start_time is not None else "未开始"
        finish_str = f"{self.finish_time:.4f}s" if self.finish_time is not None else "未完成"
        print(f"--- 请求 [{self.request_id}] ({self.status}) ---")
        print(
            f"  路由: 源={self.origin_node_id} -> 当前={self.current_node_id} "
            f"| 实例={self.assigned_instance_id} | 跳数={self.routing_hop_count} | 抢占={self.preemption_count}"
        )
        print(
            f"  长度: in={self.input_length}(原{self.original_input_length}), "
            f"true_out={self.true_output_length}, pred_mean={self.pred_mean:.1f}, q90={self.pred_quantiles['q90']:.1f}"
        )
        print(
            f"  时间: arrive={self.arrive_time:.4f}s | start={start_str} | finish={finish_str} | "
            f"TTFT_SLO={self.ttft_slo_s:.2f}s | TPOT_SLO={self.tpot_slo_s * 1000:.0f}ms"
        )

    def __repr__(self) -> str:
        return (
            f"Request(id={self.request_id}, node={self.current_node_id}, "
            f"in={self.input_length}, pred_q90={self.pred_quantiles['q90']:.0f}, status={self.status})"
        )


class RequestQueue:
    """通用请求队列容器（双端 O(1) 操作 + 哈希 O(1) 成员查询），供节点等待队列与实例运行队列复用。"""

    def __init__(self):
        self._queue: Deque[Request] = deque()
        self._id_counts: Dict[str, int] = {}

    def _inc_id(self, request_id: str) -> None:
        self._id_counts[request_id] = self._id_counts.get(request_id, 0) + 1

    def _dec_id(self, request_id: str) -> None:
        cnt = self._id_counts.get(request_id, 0)
        if cnt <= 1:
            self._id_counts.pop(request_id, None)
        else:
            self._id_counts[request_id] = cnt - 1

    def clear(self) -> None:
        self._queue.clear()
        self._id_counts.clear()

    def push(self, req: Request) -> None:
        self._queue.append(req)
        self._inc_id(req.request_id)

    def push_front(self, req: Request) -> None:
        """将高优先或被 OOM 抢占重算的请求 O(1) 插回队首。"""
        self._queue.appendleft(req)
        self._inc_id(req.request_id)

    def pop(self) -> Optional[Request]:
        if not self._queue:
            return None
        req = self._queue.popleft()
        self._dec_id(req.request_id)
        return req

    def pop_back(self) -> Optional[Request]:
        """O(1) 弹出队尾（最新入批）请求，供 vLLM 风格 LIFO OOM 抢占使用。"""
        if not self._queue:
            return None
        req = self._queue.pop()
        self._dec_id(req.request_id)
        return req

    def peek(self) -> Optional[Request]:
        if not self._queue:
            return None
        return self._queue[0]

    def remove_by_id(self, request_id: str) -> Optional[Request]:
        target_id = str(request_id)
        if target_id not in self._id_counts or not self._queue:
            return None
        if self._queue[0].request_id == target_id:
            return self.pop()
        if self._queue[-1].request_id == target_id:
            return self.pop_back()
        for idx, req in enumerate(self._queue):
            if req.request_id == target_id:
                del self._queue[idx]
                self._dec_id(target_id)
                return req
        return None

    def contains(self, request_id: str) -> bool:
        return str(request_id) in self._id_counts

    def is_empty(self) -> bool:
        return len(self._queue) == 0

    def to_list(self) -> List[Request]:
        return list(self._queue)

    def get_total_input_tokens(self) -> int:
        return sum(req.input_length for req in self._queue)

    def get_total_remaining_prefill_tokens(self) -> int:
        return sum(req.remaining_prefill_tokens() for req in self._queue)

    def get_total_remaining_decode_steps(self) -> int:
        return sum(req.remaining_decode_steps() for req in self._queue)

    def get_total_physical_kv_bytes(self, kv_bytes_per_token: float) -> float:
        return sum(req.get_physical_kv_bytes(kv_bytes_per_token) for req in self._queue)

    def get_total_predicted_peak_kv_bytes(
        self, kv_bytes_per_token: float, bound_key: str = "q90"
    ) -> float:
        return sum(
            req.get_predicted_peak_kv_bytes(kv_bytes_per_token, bound_key=bound_key)
            for req in self._queue
        )

    def __len__(self) -> int:
        return len(self._queue)

    def __iter__(self) -> Iterator[Request]:
        return iter(self._queue)

    def print_status(self, title: str = "请求队列") -> None:
        print(f"\n[{title}] 当前长度: {len(self._queue)}")
        if self.is_empty():
            print("  (空)")
        else:
            for idx, req in enumerate(self._queue, start=1):
                print(f"  {idx}. {req}")
