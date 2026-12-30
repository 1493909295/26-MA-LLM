"""边缘节点模型（EdgeNode）：管理本节点等待队列、多卡实例推进与 OOM 抢占回收。"""
from typing import Dict, List, Optional, Tuple

from environment.instance import LLMInstance
from environment.request import Request, RequestQueue


class EdgeNode:
    """边缘节点：包含一个节点级等待队列及多个单卡单实例 LLMInstance。"""

    def __init__(self, node_id: str, arrival_role: str = "medium"):
        self.node_id: str = str(node_id)
        self.arrival_role: str = str(arrival_role)

        # 下属单卡推理实例列表与索引映射
        self.instance_list: List[LLMInstance] = []
        self.instance_map: Dict[str, LLMInstance] = {}

        # 节点级等待队列（软违约模式下无硬超时丢弃队列）
        self.waiting_queue = RequestQueue()

        # 节点级运行统计
        self.completed_count: int = 0
        self.slo_met_count: int = 0
        self.ttft_slo_met_count: int = 0
        self.tpot_slo_met_count: int = 0
        self.preemption_count: int = 0
        self.admission_fail_count: int = 0
        self.max_waiting_queue_length: int = 0

    def reset(self) -> None:
        """重置等待队列、所有下属实例及节点统计指标。"""
        self.waiting_queue.clear()
        self.completed_count = 0
        self.slo_met_count = 0
        self.ttft_slo_met_count = 0
        self.tpot_slo_met_count = 0
        self.preemption_count = 0
        self.admission_fail_count = 0
        self.max_waiting_queue_length = 0
        for inst in self.instance_list:
            inst.reset()

    def add_instance(self, instance: LLMInstance) -> None:
        if instance.instance_id in self.instance_map:
            raise ValueError(f"节点 {self.node_id} 已存在实例 {instance.instance_id}")
        self.instance_list.append(instance)
        self.instance_map[instance.instance_id] = instance

    def get_instance(self, instance_id: str) -> LLMInstance:
        if instance_id not in self.instance_map:
            raise KeyError(f"节点 {self.node_id} 不存在实例 {instance_id}")
        return self.instance_map[instance_id]

    def get_instance_ids(self) -> List[str]:
        return [inst.instance_id for inst in self.instance_list]

    # ------------------------ 实例推进、抢占回收与队列管理 ------------------------
    def record_completed_requests(self, completed_reqs: List[Request]) -> None:
        """汇总已完成请求的综合 SLO 与 TTFT / TPOT 分项达标统计。"""
        for req in completed_reqs:
            self.completed_count += 1
            if req.is_ttft_slo_met():
                self.ttft_slo_met_count += 1
            if req.is_tpot_slo_met():
                self.tpot_slo_met_count += 1
            if req.is_slo_met():
                self.slo_met_count += 1

    def requeue_preempted_requests(
        self, preempted_reqs: List[Request], current_time: float
    ) -> None:
        """将因物理 KV OOM 被实例踢出的请求回收至等待队列队首，等待重算恢复。"""
        for req in preempted_reqs:
            self.preemption_count += 1
            req.set_current_node(self.node_id)
            req.mark_enqueued(current_time)
            self.waiting_queue.push_front(req)
            if len(self.waiting_queue) > self.max_waiting_queue_length:
                self.max_waiting_queue_length = len(self.waiting_queue)

    def sync_all_instances(self, current_time: float) -> Tuple[List[Request], List[Request]]:
        """将本节点所有实例推进至 current_time，汇总完成请求并自动回收 OOM 抢占请求。"""
        completed_all: List[Request] = []
        preempted_all: List[Request] = []
        for inst in self.instance_list:
            completed, preempted = inst.sync_to(current_time)
            if completed:
                self.record_completed_requests(completed)
                completed_all.extend(completed)
            if preempted:
                self.requeue_preempted_requests(preempted, current_time)
                preempted_all.extend(preempted)
        return completed_all, preempted_all

    def enqueue_waiting(self, req: Request, current_time: float) -> None:
        """将确定由本节点处理的请求压入节点等待队列。"""
        req.set_current_node(self.node_id)
        req.mark_enqueued(current_time)
        self.waiting_queue.push(req)
        if len(self.waiting_queue) > self.max_waiting_queue_length:
            self.max_waiting_queue_length = len(self.waiting_queue)

    def remove_waiting_request(self, request_id: str) -> Optional[Request]:
        return self.waiting_queue.remove_by_id(request_id)

    def record_admission_failure(self, req: Request) -> None:
        req.record_admission_failure()
        self.admission_fail_count += 1

    def get_earliest_completion_event(self, current_time: float) -> Optional[Tuple[float, LLMInstance]]:
        """查找本节点所有实例中最早预计完成或触发 OOM 抢占的实例及时刻。"""
        earliest_time: Optional[float] = None
        earliest_inst: Optional[LLMInstance] = None
        for inst in self.instance_list:
            t_done = inst.predict_next_completion_time(current_time)
            if t_done is None:
                continue
            if earliest_time is None or t_done < earliest_time:
                earliest_time = t_done
                earliest_inst = inst
        if earliest_time is None or earliest_inst is None:
            return None
        return earliest_time, earliest_inst

    # ------------------------ 节点负载与观测摘要 ------------------------
    def calculate_node_loads(self) -> Tuple[float, float]:
        """计算节点整体物理 KV Cache 利用率与并发槽位利用率。"""
        total_kv = sum(inst.total_kv_bytes for inst in self.instance_list)
        used_kv = sum(inst.used_kv_bytes for inst in self.instance_list)
        total_slots = sum(inst.max_batch_size for inst in self.instance_list)
        used_slots = sum(len(inst.running_queue) for inst in self.instance_list)

        kv_load = min(max(used_kv / total_kv, 0.0), 1.0) if total_kv > 0.0 else 0.0
        slot_load = min(max(used_slots / float(total_slots), 0.0), 1.0) if total_slots > 0 else 0.0
        return kv_load, slot_load

    def get_node_state(self) -> Dict[str, float]:
        """汇总节点级观测特征字典（仅包含真实系统可采集指标）。"""
        kv_load, slot_load = self.calculate_node_loads()
        total_running = sum(len(inst.running_queue) for inst in self.instance_list)
        total_prefill = sum(
            1 for inst in self.instance_list for r in inst.running_queue if not r.is_prefill_done()
        )
        total_decode = total_running - total_prefill
        completed_f = float(self.completed_count)
        return {
            "kv_load": kv_load,
            "slot_load": slot_load,
            "waiting_len": float(len(self.waiting_queue)),
            "waiting_input_tokens": float(self.waiting_queue.get_total_input_tokens()),
            "running_len": float(total_running),
            "prefill_len": float(total_prefill),
            "decode_len": float(total_decode),
            "slo_rate": (self.slo_met_count / completed_f if self.completed_count > 0 else 1.0),
            "ttft_slo_rate": (
                self.ttft_slo_met_count / completed_f if self.completed_count > 0 else 1.0
            ),
            "tpot_slo_rate": (
                self.tpot_slo_met_count / completed_f if self.completed_count > 0 else 1.0
            ),
            "preemption_count": float(self.preemption_count),
        }

    def print_node_details(self) -> None:
        kv_load, slot_load = self.calculate_node_loads()
        print(f"\n==================== 边缘节点 [{self.node_id}] ({self.arrival_role}) ====================")
        print(
            f"  实例数={len(self.instance_list)} | 等待队列={len(self.waiting_queue)} | "
            f"物理KV负载={kv_load * 100:.1f}% | 槽位负载={slot_load * 100:.1f}% | 抢占={self.preemption_count}"
        )
        for inst in self.instance_list:
            inst.print_instance_details()

    def __repr__(self) -> str:
        kv_load, slot_load = self.calculate_node_loads()
        return (
            f"EdgeNode(id={self.node_id}, instances={len(self.instance_list)}, "
            f"wait={len(self.waiting_queue)}, kv={kv_load:.2f}, slot={slot_load:.2f})"
        )
