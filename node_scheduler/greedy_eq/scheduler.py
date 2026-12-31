"""贪心最大服务能力均分节点内调度器（GreedyEq）。"""
from typing import Callable, List, Optional, Tuple

from environment.edge_node import EdgeNode
from environment.instance import LLMInstance
from environment.request import Request


def compute_instance_capacity_score(
    inst: LLMInstance,
    max_flops: float,
    max_bw: float,
    capacity_mode: str = "dynamic",
    flops_weight: float = 0.5,
    bw_weight: float = 0.5,
) -> float:
    """
    计算单个实例的服务能力得分：
    - 综合硬件能力 S_s = w_f * (有效算力 / 节点最大算力) + w_b * (有效带宽 / 节点最大带宽)；
    - dynamic 模式：按加入新请求后的均摊能力 S_s / (n_s + 1) 评分；
    - static  模式：直接按静态硬件峰值能力 S_s 评分。
    """
    norm_flops = inst.effective_flops / max(float(max_flops), 1e-9)
    norm_bw = inst.effective_bandwidth_bps / max(float(max_bw), 1e-9)
    hw_score = float(flops_weight) * norm_flops + float(bw_weight) * norm_bw

    if str(capacity_mode).strip().lower() == "static":
        return hw_score
    return hw_score / float(len(inst.running_queue) + 1)


class GreedyEqScheduler:
    """
    GreedyEq 节点内调度器：
    1. 优先将请求放入当前服务能力最大的可容纳实例；
    2. 按活跃 Prefill 请求数传入 alpha = 1 / (|P_r| + 1)，配合 LLMInstance 工作守恒水填充分配：
       无竞争时满额执行，多 Prefill 竞争时公平分摊总预算且自动回收短请求余量。
    """

    def __init__(
        self,
        capacity_mode: str = "dynamic",
        flops_weight: float = 0.5,
        bw_weight: float = 0.5,
    ):
        mode = str(capacity_mode).strip().lower()
        if mode not in ("dynamic", "static"):
            raise ValueError(f"不支持的 capacity_mode={capacity_mode}，可选 'dynamic' 或 'static'。")
        self.capacity_mode: str = mode
        self.flops_weight: float = float(flops_weight)
        self.bw_weight: float = float(bw_weight)

    def select_instance(
        self, node: EdgeNode, req: Request, current_time: float
    ) -> Tuple[str, float]:
        """为待调度请求选择最大服务能力实例，并在活跃 Prefill 请求间公平分配预算份额。"""
        _ = current_time
        instances = node.instance_list
        if not instances:
            raise ValueError(f"边缘节点 {node.node_id} 下没有可用推理实例。")

        max_flops = max(inst.effective_flops for inst in instances)
        max_bw = max(inst.effective_bandwidth_bps for inst in instances)

        # 优先在当前资源可容纳的实例中选择；若全部暂不可容纳，则从全部实例中选最高分交由环境触发失败回退
        feasible = [inst for inst in instances if inst.can_fit_resources(req)[0]]
        candidates = feasible if feasible else instances

        best_inst = max(
            candidates,
            key=lambda inst: (
                compute_instance_capacity_score(
                    inst=inst,
                    max_flops=max_flops,
                    max_bw=max_bw,
                    capacity_mode=self.capacity_mode,
                    flops_weight=self.flops_weight,
                    bw_weight=self.bw_weight,
                ),
                inst.get_available_kv_bytes(),
            ),
        )

        # 仅在当前实例活跃 Prefill 请求间均分单轮 Prefill Token 总预算（无竞争时为 1.0 满额执行）
        active_prefill = sum(1 for r in best_inst.running_queue if not r.is_prefill_done())
        equal_alpha = 1.0 / float(active_prefill + 1)
        return best_inst.instance_id, equal_alpha

    def bind_to_env(
        self,
        env,
        queue_ranker: Optional[Callable[[EdgeNode, float], List[Request]]] = None,
        admission_validator: Optional[Callable[[LLMInstance, Request, float, float], Tuple[bool, str]]] = None,
    ) -> None:
        """一键挂载到 EdgeLLMEnv（等待队列默认 FCFS，未来可与任意 edge_router 或研究点二/三自由配对）。"""
        env.reset_node_schedulers()
        env.set_node_schedulers(
            queue_ranker=queue_ranker,
            instance_selector=self.select_instance,
            admission_validator=admission_validator,
        )
