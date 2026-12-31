"""贴近原生多卡 vLLM 网关的 Least-Loaded 等权节点内执行器（VLLMNativeScheduler）。"""
from typing import Callable, List, Optional, Tuple

from environment.edge_node import EdgeNode
from environment.instance import LLMInstance
from environment.request import Request


class VLLMNativeScheduler:
    """
    贴近真实开源多卡 vLLM 节点的极简确定性执行器：
    1. 队列排序：默认采用原生 vLLM 的 FCFS（OOM 抢占回队请求由 EdgeNode 自动插回队首优先恢复）；
    2. 实例选择（Least-Loaded）：在当前物理可容纳实例中，优先选择并发槽位利用率最低、
       其次剩余物理 KV Cache 最大的单卡 vLLM 实例；
    3. 算力份额：按当前活跃 Prefill 请求数传入 alpha = 1 / (|P_r| + 1)，配合实例内工作守恒
       水填充预算分配（短请求余量自动回流），模拟标准 vLLM 连续批处理的无空转公平切块执行；
    4. 准入机制：配合 config.KV_ADMISSION_QUANTILE = "none"，仅做槽位与物理输入显存检查，
       动态增长 KV 并在真实物理溢出时触发 LIFO 抢占重算。
    """

    def select_instance(
        self, node: EdgeNode, req: Request, current_time: float
    ) -> Tuple[str, float]:
        """选择当前负载最轻的可容纳 vLLM 实例，并在活跃 Prefill 请求间公平分配预算份额。"""
        _ = current_time
        instances = node.instance_list
        if not instances:
            raise ValueError(f"边缘节点 {node.node_id} 下没有可用推理实例。")

        feasible = [inst for inst in instances if inst.can_fit_resources(req)[0]]
        candidates = feasible if feasible else instances

        # Least-Loaded：槽位利用率最低优先，平手时剩余物理 KV 最多优先
        best_inst = min(
            candidates,
            key=lambda inst: (
                inst.get_slot_utilization(),
                -inst.get_available_kv_bytes(),
            ),
        )
        active_prefill = sum(1 for r in best_inst.running_queue if not r.is_prefill_done())
        equal_alpha = 1.0 / float(active_prefill + 1)
        return best_inst.instance_id, equal_alpha

    def bind_to_env(
        self,
        env,
        queue_ranker: Optional[Callable[[EdgeNode, float], List[Request]]] = None,
        admission_validator: Optional[
            Callable[[LLMInstance, Request, float, float], Tuple[bool, str]]
        ] = None,
    ) -> None:
        """一键挂载至 EdgeLLMEnv（等待队列默认 FCFS，适合作为研究内容一跨边缘路由的标准底层执行器）。"""
        env.reset_node_schedulers()
        env.set_node_schedulers(
            queue_ranker=queue_ranker,
            instance_selector=self.select_instance,
            admission_validator=admission_validator,
        )
