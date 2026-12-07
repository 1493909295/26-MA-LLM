"""边缘节点模型（EdgeNode），管理本节点等待队列与下属多张 GPU 实例。"""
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

        # 节点级等待队列与超时丢弃记录
        self.waiting_queue = RequestQueue()
        self.dropped_queue = RequestQueue()

        # 节点级运行统计
        self.completed_count: int = 0
        self.slo_met_count: int = 0
        self.dropped_cutoff_count: int = 0
        self.admission_fail_count: int = 0
        self.max_waiting_queue_length: int = 0

    def reset(self) -> None:
        """重置等待队列、所有下属实例及节点统计指标。"""
        self.waiting_queue.clear()
        self.dropped_queue.clear()
        self.completed_count = 0
        self.slo_met_count = 0
        self.dropped_cutoff_count = 0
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

    # ------------------------ 实例推进与等待队列管理 ------------------------
    def sync_all_instances(self, current_time: float) -> List[Request]:
        """将本节点所有实例推进至 current_time，并汇总完成的请求。"""
        completed_all: List[Request] = []
        for inst in self.instance_list:
            completed = inst.sync_to(current_time)
            if completed:
                for req in completed:
                    self.completed_count += 1
                    if req.is_slo_met():
                        self.slo_met_count += 1
                completed_all.extend(completed)
        return completed_all

    def enqueue_waiting(self, req: Request, current_time: float) -> None:
        """将确定由本节点处理的请求压入节点等待队列。"""
        req.set_current_node(self.node_id)
        req.mark_enqueued(current_time)
        self.waiting_queue.push(req)
        if len(self.waiting_queue) > self.max_waiting_queue_length:
            self.max_waiting_queue_length = len(self.waiting_queue)

    def remove_waiting_request(self, request_id: str) -> Optional[Request]:
        return self.waiting_queue.remove_by_id(request_id)

    def purge_expired_waiting(self, current_time: float) -> List[Request]:
        """清理等待队列中已超过最大容忍时限 cutoff_deadline 的请求。"""
        expired_list: List[Request] = []
        for req in self.waiting_queue.to_list():
            if req.is_expired_cutoff(current_time):
                self.waiting_queue.remove_by_id(req.request_id)
                req.mark_dropped(current_time, reason="waiting_cutoff_expired")
                self.dropped_queue.push(req)
                self.dropped_cutoff_count += 1
                expired_list.append(req)
        return expired_list

    def record_admission_failure(self, req: Request) -> None:
        req.record_admission_failure()
        self.admission_fail_count += 1

    def get_earliest_completion_event(self, current_time: float) -> Optional[Tuple[float, LLMInstance]]:
        """查找本节点所有实例中最早预计完成的实例及完成时刻。"""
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
        """计算节点整体 KV Cache 利用率与并发槽位利用率。"""
        total_kv = sum(inst.total_kv_bytes for inst in self.instance_list)
        used_kv = sum(inst.used_kv_bytes for inst in self.instance_list)
        total_slots = sum(inst.max_batch_size for inst in self.instance_list)
        used_slots = sum(len(inst.running_queue) for inst in self.instance_list)

        kv_load = min(max(used_kv / total_kv, 0.0), 1.0) if total_kv > 0.0 else 0.0
        slot_load = min(max(used_slots / float(total_slots), 0.0), 1.0) if total_slots > 0 else 0.0
        return kv_load, slot_load

    def get_node_state(self) -> Dict[str, float]:
        """汇总节点级观测特征字典。"""
        kv_load, slot_load = self.calculate_node_loads()
        total_running = sum(len(inst.running_queue) for inst in self.instance_list)
        total_prefill = sum(
            1 for inst in self.instance_list for r in inst.running_queue if not r.is_prefill_done()
        )
        total_decode = total_running - total_prefill
        return {
            "kv_load": kv_load,
            "slot_load": slot_load,
            "waiting_len": float(len(self.waiting_queue)),
            "waiting_input_tokens": float(self.waiting_queue.get_total_input_tokens()),
            "running_len": float(total_running),
            "prefill_len": float(total_prefill),
            "decode_len": float(total_decode),
            "slo_rate": (
                self.slo_met_count / float(self.completed_count)
                if self.completed_count > 0
                else 1.0
            ),
        }

    def print_node_details(self) -> None:
        kv_load, slot_load = self.calculate_node_loads()
        print(f"\n==================== 边缘节点 [{self.node_id}] ({self.arrival_role}) ====================")
        print(
            f"  实例数={len(self.instance_list)} | 等待队列={len(self.waiting_queue)} | "
            f"KV负载={kv_load * 100:.1f}% | 槽位负载={slot_load * 100:.1f}%"
        )
        for inst in self.instance_list:
            inst.print_instance_details()

    def __repr__(self) -> str:
        kv_load, slot_load = self.calculate_node_loads()
        return (
            f"EdgeNode(id={self.node_id}, instances={len(self.instance_list)}, "
            f"wait={len(self.waiting_queue)}, kv={kv_load:.2f}, slot={slot_load:.2f})"
        )
