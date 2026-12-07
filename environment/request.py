"""LLM 推理请求实体（Request）与通用队列容器（RequestQueue）。"""
from typing import Iterator, List, Optional


class Request:
    """描述单条 LLM 推理请求的静态属性、路由记录、执行进度与生命周期时间戳。"""

    STATUS_CREATED = "CREATED"
    STATUS_IN_TRANSIT = "IN_TRANSIT"
    STATUS_WAITING = "WAITING"
    STATUS_RUNNING = "RUNNING"
    STATUS_COMPLETED = "COMPLETED"
    STATUS_DROPPED_CUTOFF = "DROPPED_CUTOFF"

    def __init__(
        self,
        request_id: str,
        input_length: int,
        output_length: int,
        ref_duration_s: float,
        slo_time_s: float,
        cutoff_time_s: float,
        req_type: str = "text",
        source_trace_id: Optional[int] = None,
        origin_node_id: Optional[str] = None,
        current_node_id: Optional[str] = None,
    ):
        # 基础静态属性（来自 trace_d_processed.jsonl，单位统一为 token 与秒）
        self.request_id: str = str(request_id)
        self.source_trace_id: Optional[int] = source_trace_id
        self.req_type: str = str(req_type)
        self.input_length: int = max(int(input_length), 1)
        self.output_length: int = max(int(output_length), 1)
        self.ref_duration_s: float = max(float(ref_duration_s), 0.0)
        self.slo_time_s: float = max(float(slo_time_s), 0.0)
        self.cutoff_time_s: float = max(float(cutoff_time_s), self.slo_time_s)

        # Prefill 结束即产出第 1 个输出 token，因此后续还需 output_length - 1 步 Decode
        self.total_decode_steps: int = max(self.output_length - 1, 0)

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

        # 生命周期时间戳与绝对截止时刻（单位：秒）
        self.arrive_time: float = 0.0
        self.slo_deadline: float = self.slo_time_s
        self.cutoff_deadline: float = self.cutoff_time_s
        self.enqueue_time: Optional[float] = None
        self.start_time: Optional[float] = None
        self.first_token_time: Optional[float] = None
        self.finish_time: Optional[float] = None
        self.drop_time: Optional[float] = None
        self.drop_reason: Optional[str] = None

        # 连续批处理实时进度与状态
        self.status: str = self.STATUS_CREATED
        self.prefilled_tokens: int = 0
        self.decoded_tokens: int = 0
        self.compute_weight: float = 0.0
        self.admission_fail_count: int = 0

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
        """设置系统到达时间，并同步生成绝对 SLO 时限与最大容忍时限。"""
        self.arrive_time = float(arrive_time)
        self.slo_deadline = self.arrive_time + self.slo_time_s
        self.cutoff_deadline = self.arrive_time + self.cutoff_time_s

    def mark_enqueued(self, current_time: float) -> None:
        self.enqueue_time = float(current_time)
        self.status = self.STATUS_WAITING

    def mark_started(self, current_time: float, instance_id: str) -> None:
        self.start_time = float(current_time)
        self.assigned_instance_id = str(instance_id)
        self.status = self.STATUS_RUNNING

    def mark_first_token(self, current_time: float) -> None:
        if self.first_token_time is None:
            self.first_token_time = float(current_time)

    def mark_finished(self, current_time: float) -> None:
        self.finish_time = float(current_time)
        if self.first_token_time is None:
            self.first_token_time = self.finish_time
        self.status = self.STATUS_COMPLETED

    def mark_dropped(self, current_time: float, reason: str = "cutoff_expired") -> None:
        self.drop_time = float(current_time)
        self.drop_reason = str(reason)
        self.status = self.STATUS_DROPPED_CUTOFF

    def record_admission_failure(self) -> None:
        """记录该请求在阶段三接纳校验失败并退回等待队列的次数。"""
        self.admission_fail_count += 1

    # ------------------------ 批处理执行进度查询 ------------------------
    def is_prefill_done(self) -> bool:
        return self.prefilled_tokens >= self.input_length

    def remaining_prefill_tokens(self) -> int:
        return max(self.input_length - self.prefilled_tokens, 0)

    def remaining_decode_steps(self) -> int:
        return max(self.total_decode_steps - self.decoded_tokens, 0)

    def is_finished(self) -> bool:
        return self.is_prefill_done() and self.remaining_decode_steps() == 0

    def get_peak_kv_bytes(self, kv_bytes_per_token: float) -> float:
        """按预计峰值预留计算 KV Cache 显存需求：kappa * (L_in + L_out)。"""
        return float(kv_bytes_per_token) * float(self.input_length + self.output_length)

    def get_current_kv_bytes(self, kv_bytes_per_token: float) -> float:
        """当前已缓存 token 对应的 KV Cache 大小（用于 Decode 带宽读取计算）。"""
        cached_tokens = self.input_length + self.decoded_tokens
        return float(kv_bytes_per_token) * float(cached_tokens)

    # ------------------------ 时延与时限指标查询 ------------------------
    def is_expired_cutoff(self, current_time: float) -> bool:
        return float(current_time) > self.cutoff_deadline

    def is_slo_met(self) -> Optional[bool]:
        if self.finish_time is None:
            return None
        return self.finish_time <= self.slo_deadline

    def get_waiting_time(self) -> Optional[float]:
        if self.start_time is None:
            return None
        return self.start_time - self.arrive_time

    def get_turnaround_time(self) -> Optional[float]:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrive_time

    def get_ttft(self) -> Optional[float]:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrive_time

    def print_request_info(self) -> None:
        start_str = f"{self.start_time:.4f}s" if self.start_time is not None else "未开始"
        finish_str = f"{self.finish_time:.4f}s" if self.finish_time is not None else "未完成"
        print(f"--- 请求 [{self.request_id}] ({self.status}) ---")
        print(
            f"  路由: 源={self.origin_node_id} -> 当前={self.current_node_id} "
            f"| 实例={self.assigned_instance_id} | 跳数={self.routing_hop_count}"
        )
        print(
            f"  长度: in={self.input_length}, out={self.output_length} "
            f"| 进度: prefill={self.prefilled_tokens}/{self.input_length}, "
            f"decode={self.decoded_tokens}/{self.total_decode_steps}"
        )
        print(
            f"  时间: arrive={self.arrive_time:.4f}s | start={start_str} | "
            f"finish={finish_str} | SLO={self.slo_deadline:.4f}s | cutoff={self.cutoff_deadline:.4f}s"
        )

    def __repr__(self) -> str:
        return (
            f"Request(id={self.request_id}, node={self.current_node_id}, "
            f"in={self.input_length}, out={self.output_length}, status={self.status})"
        )


class RequestQueue:
    """通用请求队列容器，供节点等待队列、实例运行队列和完成队列复用。"""

    def __init__(self):
        self._queue: List[Request] = []

    def clear(self) -> None:
        self._queue.clear()

    def push(self, req: Request) -> None:
        self._queue.append(req)

    def pop(self) -> Optional[Request]:
        if not self._queue:
            return None
        return self._queue.pop(0)

    def peek(self) -> Optional[Request]:
        if not self._queue:
            return None
        return self._queue[0]

    def remove_by_id(self, request_id: str) -> Optional[Request]:
        target_id = str(request_id)
        for idx, req in enumerate(self._queue):
            if req.request_id == target_id:
                return self._queue.pop(idx)
        return None

    def contains(self, request_id: str) -> bool:
        target_id = str(request_id)
        return any(req.request_id == target_id for req in self._queue)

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

    def get_total_peak_kv_bytes(self, kv_bytes_per_token: float) -> float:
        return sum(req.get_peak_kv_bytes(kv_bytes_per_token) for req in self._queue)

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
