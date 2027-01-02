"""基于 PettingZoo AECEnv 的纯事件驱动多边缘 LLM 请求调度仿真环境（软违约 + 动态显存版）。"""
from collections import deque
import copy
import functools
import heapq
import math
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple, Union

from gymnasium import spaces
import networkx as nx
import numpy as np
from pettingzoo import AECEnv

import config as conf
from environment.edge_node import EdgeNode
from environment.env_generate import (
    EnvGenerator,
    UseOldEnv,
    build_or_load_environment,
    generate_requests,
)
from environment.instance import BYTES_PER_GIB, LLMInstance
from environment.request import Request


# 离散事件类型常量（同时间戳优先级：先释放完成/处理抢占，再处理转发抵达，最后处理新到达）
EVENT_REQUEST_ARRIVAL = "REQUEST_ARRIVAL"
EVENT_TRANSFER_ARRIVAL = "TRANSFER_ARRIVAL"
EVENT_INSTANCE_COMPLETION = "INSTANCE_COMPLETION"
EVENT_PRIORITY = {
    EVENT_INSTANCE_COMPLETION: 0,
    EVENT_TRANSFER_ARRIVAL: 1,
    EVENT_REQUEST_ARRIVAL: 2,
}


# 回调类型别名（便于接入阶段二排序、阶段三混合动作 SAC 及反事实校验）
QueueRankerFn = Callable[[EdgeNode, float], List[Request]]
InstanceSelectorFn = Callable[[EdgeNode, Request, float], Tuple[str, float]]
AdmissionValidatorFn = Callable[[LLMInstance, Request, float, float], Tuple[bool, str]]
InstanceFeedbackFn = Callable[[Dict[str, Any]], None]
RequestCompletedFn = Callable[[str, Request, float], None]
RequestPreemptedFn = Callable[[str, Request, float], None]
RoutingQosRewardFn = Callable[[Dict[str, Any], Any], float]


def compute_routing_hop_cost(
    is_forward: bool,
    hop_num: int,
    hop_latency_s: float,
    config=None,
) -> float:
    """计算单跳跨边缘转发的即时开销（基础转发成本 + 归一化传输时延 + 多跳递增惩罚）；留本地返回 0.0。"""
    if not is_forward:
        return 0.0
    cfg = conf if config is None else config
    lat_norm = float(hop_latency_s) / max(float(cfg.TIME_HORIZON_SCALE_S), 1e-6)
    multihop_extra = float(cfg.MASAC_MULTIHOP_PENALTY_COEFF) * (
        max(int(hop_num) - 1, 0) ** float(cfg.MASAC_MULTIHOP_PENALTY_EXP)
    )
    return float(
        float(cfg.MASAC_FORWARD_BASE_PENALTY)
        + float(cfg.MASAC_TRANSFER_LATENCY_WEIGHT) * lat_norm
        + multihop_extra
    )


def compute_routing_qos_reward(outcome_event: Dict[str, Any], config=None) -> float:
    """
    计算请求终局的路由 QoS 奖励（单一真源，同时供 EdgeLLMEnv AEC 标准奖励与 MASACRouter 复用）：
    基础完成收益 - 归一化端到端耗时 - TTFT/TPOT 连续超标代价 - TTFT/TPOT 违约惩罚 - OOM 抢占惩罚。
    """
    cfg = conf if config is None else config
    status = outcome_event.get("status")
    if status == Request.STATUS_COMPLETED:
        turnaround = float(outcome_event.get("turnaround_time_s") or 0.0)
        e2e_slo = max(float(outcome_event.get("effective_e2e_slo_s") or 1.0), 1e-3)
        e2e_ratio = min(turnaround / e2e_slo, 4.0)
        over_ttft = min(float(outcome_event.get("ttft_overage") or 0.0), 3.0)
        over_tpot = min(float(outcome_event.get("tpot_overage") or 0.0), 3.0)
        preempt_cnt = int(outcome_event.get("preemption_count") or 0)

        reward = (
            float(cfg.MASAC_COMPLETION_REWARD)
            - float(cfg.MASAC_LATENCY_COST_WEIGHT) * e2e_ratio
            - float(cfg.MASAC_SLO_OVERAGE_WEIGHT) * (over_ttft + over_tpot)
        )
        if not outcome_event.get("ttft_slo_met", True):
            reward -= float(cfg.MASAC_TTFT_VIOLATION_PENALTY)
        if not outcome_event.get("tpot_slo_met", True):
            reward -= float(cfg.MASAC_TPOT_VIOLATION_PENALTY)
        if preempt_cnt > 0:
            reward -= float(cfg.MASAC_PREEMPTION_PENALTY) * float(preempt_cnt)
        return float(reward)

    return -float(cfg.MASAC_TTFT_VIOLATION_PENALTY + cfg.MASAC_TPOT_VIOLATION_PENALTY)


class EdgeLLMEnv(AECEnv):
    """
    多边缘异构 LLM 推理请求调度仿真环境（继承自 pettingzoo.AECEnv）。

    核心特性：
    - 纯事件驱动推进（heapq 最小堆，内部时间单位为秒）；
    - 全面采用主流软违约（TTFT + TPOT 双达标）机制，无硬超时丢弃，所有请求均完整执行；
    - 观测空间严格零真值泄露：仅暴露预测输出长度分布（mean/q50/q90/std）与解耦 TTFT 松弛量；
    - 物理实例采用动态 KV Cache 记账与 vLLM 风格 OOM 抢占重算，真实反映预测低估代价。
    """

    metadata = {
        "name": "edge_llm_scheduling_v1_soft_slo",
        "render_modes": [],
        "is_parallelizable": False,
    }

    REQ_FEAT_DIM = 8
    NODE_FEAT_DIM = 13
    INST_FEAT_DIM = 7
    TRANSIT_FEAT_DIM = 4
    OUTBOUND_FEAT_DIM = 3
    TIME_EPS = 1e-9
    DEFAULT_MAX_RECENT_FEEDBACKS = 256
    DEFAULT_MAX_PENDING_OUTCOMES = 4096

    def __init__(
        self,
        env_source: Optional[Union[EnvGenerator, UseOldEnv]] = None,
        old_env_path: Optional[str] = None,
        seed: Optional[int] = None,
        config=None,
        save_snapshot: Optional[bool] = None,
        queue_ranker: Optional[QueueRankerFn] = None,
        instance_selector: Optional[InstanceSelectorFn] = None,
        admission_validator: Optional[AdmissionValidatorFn] = None,
        on_instance_feedback: Optional[InstanceFeedbackFn] = None,
        on_request_completed: Optional[RequestCompletedFn] = None,
        on_request_preempted: Optional[RequestPreemptedFn] = None,
        routing_qos_reward_fn: Optional[RoutingQosRewardFn] = None,
    ):
        super().__init__()
        self.config = conf if config is None else config
        self.seed_value = self.config.SEED if seed is None else seed
        self.rng = np.random.default_rng(self.seed_value)

        # 1. 初始化或恢复基础物理环境
        if env_source is not None:
            self.env_source = env_source
        else:
            self.env_source = build_or_load_environment(
                old_env_path=old_env_path,
                config=self.config,
                seed=self.seed_value,
                save_snapshot=save_snapshot,
            )

        if not self.env_source.global_node_list:
            raise ValueError("物理环境缺少边缘节点（global_node_list 为空）。")
        if self.env_source.node_graph is None:
            raise ValueError("物理环境缺少全联通拓扑图（node_graph 为 None）。")

        self.base_nodes: List[EdgeNode] = copy.deepcopy(self.env_source.global_node_list)
        self.base_graph: nx.Graph = copy.deepcopy(self.env_source.node_graph)

        # 动态硬件观测归一化基准（取集群实例与 GPU_SPECS 规格表中的最大值，避免硬编码 80GB 导致特征塌缩）
        all_base_insts = [inst for node in self.base_nodes for inst in node.instance_list]
        self.max_instance_kv_gb: float = max(
            [inst.total_kv_bytes / BYTES_PER_GIB for inst in all_base_insts] or [1.0]
        )
        self.max_instance_tflops: float = max(
            [inst.effective_flops / 1e12 for inst in all_base_insts]
            + [
                float(sp["peak_flops_bf16"]) * float(sp["compute_util"]) / 1e12
                for sp in getattr(self.config, "GPU_SPECS", {}).values()
            ]
            or [1.0]
        )
        self.max_instance_bw_gbps: float = max(
            [inst.effective_bandwidth_bps / 1e9 for inst in all_base_insts]
            + [
                float(sp["mem_bandwidth_bps"]) * float(sp["bandwidth_util"]) / 1e9
                for sp in getattr(self.config, "GPU_SPECS", {}).values()
            ]
            or [1.0]
        )
        edge_latencies = [
            float(d.get("weight", 0.0)) for _, _, d in self.base_graph.edges(data=True)
        ]
        cfg_lat_range = getattr(self.config, "EDGE_LATENCY_RANGE", (0.02, 0.10))
        cfg_max_lat = (
            float(cfg_lat_range[1]) if cfg_lat_range and len(cfg_lat_range) >= 2 else 0.10
        )
        self.max_edge_latency_s: float = max(edge_latencies + [cfg_max_lat, 1e-6])

        # 2. 定义 PettingZoo 智能体与动作/观测空间
        self.edge_node_ids: List[str] = [node.node_id for node in self.base_nodes]
        self.num_edge_nodes: int = len(self.edge_node_ids)
        self.max_inst_per_node: int = max(len(node.instance_list) for node in self.base_nodes)

        self.possible_agents: List[str] = self.edge_node_ids[:]
        self.agents: List[str] = []
        self.agent_name_mapping: Dict[str, int] = {
            agent: idx for idx, agent in enumerate(self.possible_agents)
        }

        # 阶段一路由动作：选择任意一个边缘节点（选自身表示留本地，选其他节点表示转发）
        self.action_dim: int = self.num_edge_nodes
        self.action_to_node_id: Dict[int, str] = {
            idx: node_id for idx, node_id in enumerate(self.edge_node_ids)
        }
        self.node_id_to_action: Dict[str, int] = {
            node_id: idx for idx, node_id in enumerate(self.edge_node_ids)
        }
        self.action_spaces: Dict[str, spaces.Space] = {
            agent: spaces.Discrete(self.action_dim) for agent in self.possible_agents
        }

        # 观测维度：当前请求(8) + 本节点状态(13) + 本节点各实例(K*7) + 链路时延(N) + 本节点自身历史外发(N*3)
        self.topology_feat_dim: int = (self.num_edge_nodes * (self.num_edge_nodes - 1)) // 2
        self.local_obs_dim: int = (
            self.REQ_FEAT_DIM
            + self.NODE_FEAT_DIM
            + self.max_inst_per_node * self.INST_FEAT_DIM
            + self.num_edge_nodes
            + self.num_edge_nodes * self.OUTBOUND_FEAT_DIM
        )
        # 全局状态维度：当前请求(8) + 各节点状态(N*13) + 各实例状态(N*K*7) + 各节点在途请求(N*4) + 全网无向拓扑时延上三角(N*(N-1)/2)
        self.global_state_dim: int = (
            self.REQ_FEAT_DIM
            + self.num_edge_nodes * self.NODE_FEAT_DIM
            + self.num_edge_nodes * self.max_inst_per_node * self.INST_FEAT_DIM
            + self.num_edge_nodes * self.TRANSIT_FEAT_DIM
            + self.topology_feat_dim
        )
        self.observation_spaces: Dict[str, spaces.Space] = {
            agent: spaces.Dict(
                {
                    "observation": spaces.Box(
                        low=-np.inf, high=np.inf, shape=(self.local_obs_dim,), dtype=np.float32
                    ),
                    "action_mask": spaces.MultiBinary(self.action_dim),
                }
            )
            for agent in self.possible_agents
        }
        self.state_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.global_state_dim,), dtype=np.float32
        )

        # 3. 节点内阶段二/阶段三可插拔回调
        self.queue_ranker: QueueRankerFn = (
            self._default_queue_ranker if queue_ranker is None else queue_ranker
        )
        self.instance_selector: InstanceSelectorFn = (
            self._default_instance_selector if instance_selector is None else instance_selector
        )
        self.admission_validator: Optional[AdmissionValidatorFn] = admission_validator
        self.on_instance_feedback: Optional[InstanceFeedbackFn] = on_instance_feedback
        self.on_request_completed: Optional[RequestCompletedFn] = on_request_completed
        self.on_request_preempted: Optional[RequestPreemptedFn] = on_request_preempted
        self.routing_qos_reward_fn: RoutingQosRewardFn = (
            compute_routing_qos_reward if routing_qos_reward_fn is None else routing_qos_reward_fn
        )

        # 4. 运行期状态容器（在 reset 中初始化）
        self.nodes: List[EdgeNode] = []
        self.node_map: Dict[str, EdgeNode] = {}
        self.graph: Optional[nx.Graph] = None
        self.requests: List[Request] = []
        self.request_map: Dict[str, Request] = {}

        self.event_queue: List[Tuple[float, int, int, str, Dict[str, Any]]] = []
        self._event_seq: int = 0
        self.current_time: float = 0.0
        self.episode_idx: int = 0

        self.agent_selection: Optional[str] = None
        self.current_request: Optional[Request] = None
        self.rewards: Dict[str, float] = {a: 0.0 for a in self.possible_agents}
        self._cumulative_rewards: Dict[str, float] = {a: 0.0 for a in self.possible_agents}
        self.terminations: Dict[str, bool] = {a: False for a in self.possible_agents}
        self.truncations: Dict[str, bool] = {a: False for a in self.possible_agents}
        self.infos: Dict[str, Dict[str, Any]] = {a: {} for a in self.possible_agents}

        self.routing_matrix: Dict[str, Dict[str, int]] = {}
        self._request_route_agents: Dict[str, List[str]] = {}
        self._in_transit_by_dst: Dict[str, Dict[str, Tuple[Request, float]]] = {
            nid: {} for nid in self.edge_node_ids
        }
        self.local_outbound_decay_tau_s: float = float(
            getattr(self.config, "LOCAL_OUTBOUND_DECAY_TAU_S", 3.0)
        )
        self._local_outbound_count: np.ndarray = np.zeros(
            (self.num_edge_nodes, self.num_edge_nodes), dtype=np.float64
        )
        self._local_outbound_input: np.ndarray = np.zeros(
            (self.num_edge_nodes, self.num_edge_nodes), dtype=np.float64
        )
        self._local_outbound_pred_out: np.ndarray = np.zeros(
            (self.num_edge_nodes, self.num_edge_nodes), dtype=np.float64
        )
        self._local_outbound_last_t: np.ndarray = np.zeros(
            (self.num_edge_nodes,), dtype=np.float64
        )
        self.max_recent_feedbacks: int = max(
            int(getattr(self.config, "MAX_RECENT_FEEDBACKS", self.DEFAULT_MAX_RECENT_FEEDBACKS)),
            0,
        )
        num_reqs_cfg = int(getattr(self.config, "NUM_REQUESTS", 1000))
        self.max_pending_outcome_events: int = max(
            int(
                getattr(
                    self.config,
                    "MAX_PENDING_OUTCOME_EVENTS",
                    max(self.DEFAULT_MAX_PENDING_OUTCOMES, 2 * num_reqs_cfg),
                )
            ),
            1,
        )
        self.recent_instance_feedbacks: Deque[Dict[str, Any]] = deque(
            maxlen=self.max_recent_feedbacks
        )
        self.pending_outcome_events: Deque[Dict[str, Any]] = deque(
            maxlen=self.max_pending_outcome_events
        )
        self.total_admission_failures: int = 0
        self.has_reset: bool = False

    # ------------------------ PettingZoo 标准空间接口 ------------------------
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Space:
        return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Space:
        return self.action_spaces[agent]

    def set_node_schedulers(
        self,
        queue_ranker: Optional[QueueRankerFn] = None,
        instance_selector: Optional[InstanceSelectorFn] = None,
        admission_validator: Optional[AdmissionValidatorFn] = None,
        on_instance_feedback: Optional[InstanceFeedbackFn] = None,
        on_request_completed: Optional[RequestCompletedFn] = None,
        on_request_preempted: Optional[RequestPreemptedFn] = None,
    ) -> None:
        """动态替换阶段二排序器、阶段三实例选择器、接纳校验器与反馈/完成/抢占回调。"""
        if queue_ranker is not None:
            self.queue_ranker = queue_ranker
        if instance_selector is not None:
            self.instance_selector = instance_selector
        if admission_validator is not None:
            self.admission_validator = admission_validator
        if on_instance_feedback is not None:
            self.on_instance_feedback = on_instance_feedback
        if on_request_completed is not None:
            self.on_request_completed = on_request_completed
        if on_request_preempted is not None:
            self.on_request_preempted = on_request_preempted

    def reset_node_schedulers(self) -> None:
        """恢复环境默认的 FCFS 队列排序与最空闲实例基线策略（清空自定义回调）。"""
        self.queue_ranker = self._default_queue_ranker
        self.instance_selector = self._default_instance_selector
        self.admission_validator = None
        self.on_instance_feedback = None
        self.on_request_completed = None
        self.on_request_preempted = None

    # ------------------------ 默认阶段二 / 阶段三占位策略 ------------------------
    @staticmethod
    def _default_queue_ranker(node: EdgeNode, current_time: float) -> List[Request]:
        """默认等待队列排序：FCFS（后续阶段二可替换为净紧迫度排序）。"""
        _ = current_time
        return node.waiting_queue.to_list()

    def _default_instance_selector(
        self, node: EdgeNode, req: Request, current_time: float
    ) -> Tuple[str, float]:
        """默认实例选择：在可容纳实例中优先选无量纲瓶颈负载率最低者（消除异构显存偏置），平手优先大容量。"""
        _ = current_time
        best_inst = node.instance_list[0]
        best_score = (-1, -2.0, -2.0, -2.0, -1.0)
        for inst in node.instance_list:
            can_fit, _ = inst.can_fit_resources(req)
            kv_util = inst.get_kv_utilization()
            slot_util = inst.get_slot_utilization()
            bottleneck_load = max(kv_util, slot_util)
            score = (
                1 if can_fit else 0,
                -bottleneck_load,
                -kv_util,
                -slot_util,
                inst.get_available_kv_bytes(),
            )
            if score > best_score:
                best_score = score
                best_inst = inst
        active_prefill = sum(1 for r in best_inst.running_queue if not r.is_prefill_done())
        equal_alpha = 1.0 / float(active_prefill + 1)
        return best_inst.instance_id, equal_alpha

    # ------------------------ 拓扑通信与跳数规则 ------------------------
    def get_edge_latency(self, src_node_id: str, dst_node_id: str) -> float:
        """查询两边缘节点间的单跳通信时延（秒）；同节点返回 0.0。"""
        if src_node_id == dst_node_id:
            return 0.0
        if self.graph is None or not self.graph.has_edge(src_node_id, dst_node_id):
            raise KeyError(f"拓扑图中不存在边: {src_node_id} <-> {dst_node_id}")
        return float(self.graph[src_node_id][dst_node_id]["weight"])

    def can_forward_request(self, req: Request) -> bool:
        """根据配置 MAX_ROUTING_HOPS 判断请求是否仍允许跨节点转发。"""
        max_hops = getattr(self.config, "MAX_ROUTING_HOPS", 1)
        if max_hops is None or int(max_hops) < 0:
            return True
        return req.routing_hop_count < int(max_hops)

    def get_action_mask(self, node_id: str, req: Optional[Request]) -> np.ndarray:
        """构造当前智能体的合法路由动作掩码：达到跳数上限时仅允许留本地。"""
        mask = np.zeros(self.action_dim, dtype=np.int8)
        self_idx = self.node_id_to_action[node_id]
        if req is None or not self.can_forward_request(req):
            mask[self_idx] = 1
        else:
            mask[:] = 1
        return mask

    # ------------------------ 离散事件堆与回调管理 ------------------------
    def _push_event(self, event_time: float, event_type: str, payload: Dict[str, Any]) -> None:
        self._event_seq += 1
        priority = EVENT_PRIORITY.get(event_type, 9)
        heapq.heappush(
            self.event_queue, (float(event_time), priority, self._event_seq, event_type, payload)
        )

    def _schedule_instance_completion(self, inst: LLMInstance) -> None:
        """预测实例下一次最早完成或 OOM 抢占时刻，并投递带版本戳的离散事件。"""
        next_done = inst.predict_next_completion_time(self.current_time)
        if next_done is None:
            return
        self._push_event(
            event_time=max(next_done, self.current_time),
            event_type=EVENT_INSTANCE_COMPLETION,
            payload={
                "node_id": inst.node_id,
                "instance_id": inst.instance_id,
                "version": inst.schedule_version,
            },
        )

    def _record_outcome_event(self, node_id: str, req: Request) -> None:
        """
        记录请求的软违约终局事实，同时按标准 PettingZoo AECEnv 协议将终局 QoS 奖励回填至
        该请求经历的全部路由智能体 self.rewards[hop_agent]（并保留 pending_outcome_events 供精确信用分配）。
        """
        outcome_event = {
            "request_id": req.request_id,
            "node_id": str(node_id),
            "status": req.status,
            "time": float(self.current_time),
            "turnaround_time_s": req.get_turnaround_time(),
            "ttft_s": req.get_ttft(),
            "tpot_s": req.get_tpot(),
            "e2e_tpot_s": req.get_e2e_tpot(),
            "ttft_slo_s": float(req.ttft_slo_s),
            "tpot_slo_s": float(req.tpot_slo_s),
            "effective_e2e_slo_s": float(req.get_effective_e2e_slo_s()),
            "ttft_slo_met": req.is_ttft_slo_met(),
            "tpot_slo_met": req.is_tpot_slo_met(),
            "slo_met": req.is_slo_met(),
            "ttft_overage": float(req.get_ttft_overage_ratio()),
            "tpot_overage": float(req.get_tpot_overage_ratio()),
            "preemption_count": int(req.preemption_count),
            "kv_truncated": bool(req.kv_truncated),
            "routing_hop_count": int(req.routing_hop_count),
            "cumulative_transfer_latency_s": float(req.cumulative_transfer_latency_s),
        }
        self.pending_outcome_events.append(outcome_event)

        hop_agents = self._request_route_agents.pop(req.request_id, [])
        if hop_agents:
            qos_reward = float(self.routing_qos_reward_fn(outcome_event, self.config))
            terminal_agent = hop_agents[-1]
            if terminal_agent in self.rewards:
                self.rewards[terminal_agent] += qos_reward

    def pop_outcome_events(self) -> List[Dict[str, Any]]:
        """弹出并返回自上次调用以来产生的所有请求完成终局事件。"""
        if not self.pending_outcome_events:
            return []
        events = list(self.pending_outcome_events)
        self.pending_outcome_events.clear()
        return events

    def pop_recent_feedbacks(self) -> List[Dict[str, Any]]:
        """弹出并返回近期有界缓冲区内累积的实例接纳反馈记录。"""
        if not self.recent_instance_feedbacks:
            return []
        feedbacks = list(self.recent_instance_feedbacks)
        self.recent_instance_feedbacks.clear()
        return feedbacks

    def _notify_completed_requests(self, node_id: str, completed_reqs: List[Request]) -> None:
        if not completed_reqs:
            return
        for done_req in completed_reqs:
            self._record_outcome_event(node_id, done_req)
            if self.on_request_completed is not None:
                self.on_request_completed(node_id, done_req, self.current_time)

    def _notify_preempted_requests(self, node_id: str, preempted_reqs: List[Request]) -> None:
        if not preempted_reqs or self.on_request_preempted is None:
            return
        for p_req in preempted_reqs:
            self.on_request_preempted(node_id, p_req, self.current_time)

    def _sync_single_instance(self, node: EdgeNode, inst: LLMInstance) -> Tuple[List[Request], List[Request]]:
        """推进单个实例至 current_time，同步更新节点统计、回收抢占请求并通知回调。"""
        completed, preempted = inst.sync_to(self.current_time)
        if completed:
            node.record_completed_requests(completed)
            self._notify_completed_requests(node.node_id, completed)
        if preempted:
            node.requeue_preempted_requests(preempted, self.current_time)
            self._notify_preempted_requests(node.node_id, preempted)
        if completed or preempted:
            self._schedule_instance_completion(inst)
        return completed, preempted

    def _sync_all_nodes_to_current_time(self, trigger_dispatch: bool = True) -> List[str]:
        """将所有节点的实例状态同步到 current_time，并在释放显存/发生抢占后按需触发调度。"""
        affected_nodes: List[str] = []
        for node in self.nodes:
            completed, preempted = node.sync_all_instances(self.current_time)
            if completed:
                self._notify_completed_requests(node.node_id, completed)
            if preempted:
                self._notify_preempted_requests(node.node_id, preempted)
            if completed or preempted:
                affected_nodes.append(node.node_id)
                for inst in node.instance_list:
                    self._schedule_instance_completion(inst)
        if trigger_dispatch:
            for node_id in affected_nodes:
                self.dispatch_node_waiting_queue(node_id)
        return affected_nodes

    # ------------------------ 阶段二 + 阶段三调度闭环 ------------------------
    def try_admit_request(
        self, node: EdgeNode, req: Request, instance_id: str, alpha: float
    ) -> Tuple[bool, float, Dict[str, Any]]:
        """
        对阶段三给出的 (instance_id, alpha) 执行校验与接纳：
        - 校验通过：移出等待队列、接纳进实例运行队列并刷新完成/抢占事件；
        - 校验失败：记录失败次数、生成即时失败奖励、请求保留在等待队列中。
        """
        inst = node.get_instance(instance_id)
        self._sync_single_instance(node, inst)

        # 1. 基于预测值的基础硬件资源校验（槽位 + 物理输入底线 + 分位数峰值准入）
        can_fit, reason = inst.can_fit_resources(req)
        # 2. 可选扩展校验钩子（预留给阶段三在途影响反事实校验）
        if can_fit and self.admission_validator is not None:
            can_fit, reason = self.admission_validator(inst, req, alpha, self.current_time)

        if not can_fit:
            node.record_admission_failure(req)
            self.total_admission_failures += 1
            fail_reward = float(self.config.INSTANCE_ADMISSION_FAIL_REWARD)
            feedback = {
                "time": self.current_time,
                "node_id": node.node_id,
                "request_id": req.request_id,
                "instance_id": instance_id,
                "alpha": float(alpha),
                "success": False,
                "reason": reason,
                "reward": fail_reward,
            }
            self.recent_instance_feedbacks.append(feedback)
            if self.on_instance_feedback is not None:
                self.on_instance_feedback(feedback)
            return False, fail_reward, feedback

        # 校验通过：移出等待队列并正式接纳
        node.remove_waiting_request(req.request_id)
        admitted, admit_reason, completed, preempted = inst.admit_request(
            req, alpha, self.current_time
        )
        if completed:
            node.record_completed_requests(completed)
            self._notify_completed_requests(node.node_id, completed)
        if preempted:
            node.requeue_preempted_requests(preempted, self.current_time)
            self._notify_preempted_requests(node.node_id, preempted)

        if not admitted:
            node.waiting_queue.push(req)
            node.record_admission_failure(req)
            self.total_admission_failures += 1
            fail_reward = float(self.config.INSTANCE_ADMISSION_FAIL_REWARD)
            feedback = {
                "time": self.current_time,
                "node_id": node.node_id,
                "request_id": req.request_id,
                "instance_id": instance_id,
                "alpha": float(alpha),
                "success": False,
                "reason": admit_reason,
                "reward": fail_reward,
            }
            self.recent_instance_feedbacks.append(feedback)
            if self.on_instance_feedback is not None:
                self.on_instance_feedback(feedback)
            return False, fail_reward, feedback

        self._schedule_instance_completion(inst)
        feedback = {
            "time": self.current_time,
            "node_id": node.node_id,
            "request_id": req.request_id,
            "instance_id": instance_id,
            "alpha": float(alpha),
            "success": True,
            "reason": "ok",
            "reward": 0.0,
        }
        self.recent_instance_feedbacks.append(feedback)
        if self.on_instance_feedback is not None:
            self.on_instance_feedback(feedback)
        return True, 0.0, feedback

    def _try_admit_fallback(self, node: EdgeNode, req: Request, failed_inst_id: str) -> bool:
        """
        主实例选择器校验失败后的同轮多实例回退：
        按无量纲瓶颈负载率升序静默探测本节点其余未尝试实例（不重复刷爆失败统计与 RL 负反馈），
        若存在同时通过硬件资源与 admission_validator 校验的空闲/可容纳实例，则立刻接纳消除空转。
        """
        other_insts = [inst for inst in node.instance_list if inst.instance_id != failed_inst_id]
        if not other_insts:
            return False

        other_insts.sort(
            key=lambda inst: (
                max(inst.get_kv_utilization(), inst.get_slot_utilization()),
                inst.get_kv_utilization(),
                inst.get_slot_utilization(),
                -inst.get_available_kv_bytes(),
            )
        )

        for alt_inst in other_insts:
            self._sync_single_instance(node, alt_inst)
            can_fit, _ = alt_inst.can_fit_resources(req)
            if not can_fit:
                continue

            active_prefill = sum(1 for r in alt_inst.running_queue if not r.is_prefill_done())
            alt_alpha = 1.0 / float(active_prefill + 1)
            if self.admission_validator is not None:
                val_ok, _ = self.admission_validator(alt_inst, req, alt_alpha, self.current_time)
                if not val_ok:
                    continue

            node.remove_waiting_request(req.request_id)
            admitted, _, completed, preempted = alt_inst.admit_request(
                req, alt_alpha, self.current_time
            )
            if completed:
                node.record_completed_requests(completed)
                self._notify_completed_requests(node.node_id, completed)
            if preempted:
                node.requeue_preempted_requests(preempted, self.current_time)
                self._notify_preempted_requests(node.node_id, preempted)
            if not admitted:
                node.waiting_queue.push(req)
                continue

            self._schedule_instance_completion(alt_inst)
            feedback = {
                "time": self.current_time,
                "node_id": node.node_id,
                "request_id": req.request_id,
                "instance_id": alt_inst.instance_id,
                "alpha": float(alt_alpha),
                "success": True,
                "reason": "ok_fallback",
                "reward": 0.0,
                "fallback": True,
            }
            self.recent_instance_feedbacks.append(feedback)
            if self.on_instance_feedback is not None:
                self.on_instance_feedback(feedback)
            return True

        return False

    def _force_admit_on_empty_node(
        self, node: EdgeNode, ranked_candidates: Optional[List[Request]] = None
    ) -> int:
        """
        全空节点防永久停滞兜底：
        仅当本节点所有实例均空载（无任何在途请求与后续完成事件）但等待队列仍非空时触发。
        空卡不存在任何在途批次干扰，因此绕过 admission_validator 将最高优先物理可容纳请求
        强制派发至最优空卡，确保系统必有完成事件推进、杜绝回合末永久滞留。
        """
        if node.waiting_queue.is_empty():
            return 0
        if any(not inst.running_queue.is_empty() for inst in node.instance_list):
            return 0

        candidates = (
            ranked_candidates
            if ranked_candidates is not None
            else self.queue_ranker(node, self.current_time)
        )
        for req in candidates:
            if not node.waiting_queue.contains(req.request_id):
                continue
            capable = [inst for inst in node.instance_list if inst.can_fit_resources(req)[0]]
            if not capable:
                continue
            best_inst = max(
                capable,
                key=lambda inst: (
                    inst.get_available_kv_bytes(),
                    inst.effective_flops,
                    inst.effective_bandwidth_bps,
                ),
            )
            node.remove_waiting_request(req.request_id)
            admitted, _, completed, preempted = best_inst.admit_request(
                req, 1.0, self.current_time
            )
            if completed:
                node.record_completed_requests(completed)
                self._notify_completed_requests(node.node_id, completed)
            if preempted:
                node.requeue_preempted_requests(preempted, self.current_time)
                self._notify_preempted_requests(node.node_id, preempted)
            if not admitted:
                node.waiting_queue.push(req)
                continue

            self._schedule_instance_completion(best_inst)
            feedback = {
                "time": self.current_time,
                "node_id": node.node_id,
                "request_id": req.request_id,
                "instance_id": best_inst.instance_id,
                "alpha": 1.0,
                "success": True,
                "reason": "ok_empty_node_guard",
                "reward": 0.0,
                "fallback": True,
            }
            self.recent_instance_feedbacks.append(feedback)
            if self.on_instance_feedback is not None:
                self.on_instance_feedback(feedback)
            return 1

        return 0

    def dispatch_node_waiting_queue(self, node_id: str) -> int:
        """
        持续调度指定节点的等待队列，直到队列为空或本轮剩余候选请求在全部实例上均无法接纳：
        - 软违约模式下不丢弃任何物理可容纳的等待请求；
        - 主选择器失败后保留即时失败惩罚，并按配置探测本节点其余空闲/可容纳实例消除浪费；
        - 若全节点所有实例均空载但队列仍非空，触发空节点防停滞兜底，保证零永久卡死。
        """
        node = self.node_map[node_id]
        completed, preempted = node.sync_all_instances(self.current_time)
        if completed:
            self._notify_completed_requests(node_id, completed)
        if preempted:
            self._notify_preempted_requests(node_id, preempted)
        if completed or preempted:
            for inst in node.instance_list:
                self._schedule_instance_completion(inst)

        admitted_count = 0
        failed_in_round: Set[str] = set()
        max_node_kv_tokens = max((inst.max_kv_tokens for inst in node.instance_list), default=0)
        enable_fallback = bool(getattr(self.config, "ENABLE_DISPATCH_FALLBACK", True))
        enable_empty_guard = bool(getattr(self.config, "ENABLE_EMPTY_NODE_GUARD", True))

        ranked_candidates: List[Request] = []
        cursor = 0
        needs_rerank = True

        while not node.waiting_queue.is_empty():
            if needs_rerank:
                ranked_candidates = self.queue_ranker(node, self.current_time)
                cursor = 0
                needs_rerank = False

            next_req: Optional[Request] = None
            while cursor < len(ranked_candidates):
                cand = ranked_candidates[cursor]
                cursor += 1
                if cand.request_id not in failed_in_round and node.waiting_queue.contains(
                    cand.request_id
                ):
                    next_req = cand
                    break
            if next_req is None:
                break

            # 全节点不可容纳死锁熔断：若单条输入本身超出本节点所有实例的物理 KV 上限，优雅截断终结防永久死锁
            if max_node_kv_tokens > 0 and next_req.input_length > max_node_kv_tokens:
                node.remove_waiting_request(next_req.request_id)
                next_req.mark_kv_truncated(self.current_time)
                node.record_completed_requests([next_req])
                self._notify_completed_requests(node_id, [next_req])
                continue

            prev_wait_len = len(node.waiting_queue)
            prev_completed = node.completed_count
            prev_preemptions = node.preemption_count

            inst_id, alpha = self.instance_selector(node, next_req, self.current_time)
            success, _, _ = self.try_admit_request(node, next_req, inst_id, alpha)
            if success:
                admitted_count += 1
                needs_rerank = True
            elif enable_fallback and self._try_admit_fallback(node, next_req, inst_id):
                admitted_count += 1
                needs_rerank = True
            else:
                failed_in_round.add(next_req.request_id)
                if (
                    len(node.waiting_queue) != prev_wait_len
                    or node.completed_count != prev_completed
                    or node.preemption_count != prev_preemptions
                ):
                    needs_rerank = True

        # 第 2 层兜底：若整节点所有实例全空但仍有等待请求，强制派发 1 条防零事件永久停滞
        if (
            enable_empty_guard
            and not node.waiting_queue.is_empty()
            and all(inst.running_queue.is_empty() for inst in node.instance_list)
        ):
            cached_rank = None if needs_rerank else ranked_candidates
            admitted_count += self._force_admit_on_empty_node(node, ranked_candidates=cached_rank)

        return admitted_count

    # ------------------------ PettingZoo AECEnv 核心循环 ------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        """重置物理副本、清空事件堆并生成新回合双字段请求流，推进到首个路由决策事件。"""
        if options and "episode_idx" in options:
            self.episode_idx = int(options["episode_idx"])
        elif self.has_reset:
            self.episode_idx += 1

        if seed is not None:
            episode_seed = int(seed)
        elif getattr(self.config, "VARY_EPISODE_SEED", True):
            episode_seed = int(self.seed_value) + self.episode_idx
        else:
            episode_seed = int(self.seed_value)
        self.rng = np.random.default_rng(episode_seed)

        # 深拷贝干净物理节点与拓扑图，并同步当前 config 的动态 KV 准入、水位线与节点 SLO 滑动窗口策略
        self.nodes = copy.deepcopy(self.base_nodes)
        kv_q = getattr(self.config, "KV_ADMISSION_QUANTILE", "none")
        kv_ratio = getattr(self.config, "KV_OVERCOMMIT_RATIO", 1.0)
        kv_wm = getattr(self.config, "KV_ADMISSION_WATERMARK", 0.05)
        slo_win = int(getattr(self.config, "NODE_SLO_WINDOW_SIZE", 20))
        slo_prior = int(getattr(self.config, "NODE_SLO_PRIOR_COUNT", 5))
        for node in self.nodes:
            node.configure_slo_window(window_size=slo_win, prior_count=slo_prior)
            node.reset()
            for inst in node.instance_list:
                inst.configure_kv_policy(
                    kv_admission_quantile=kv_q,
                    kv_overcommit_ratio=kv_ratio,
                    kv_admission_watermark=kv_wm,
                )
        self.node_map = {node.node_id: node for node in self.nodes}
        self.graph = copy.deepcopy(self.base_graph)

        # 重置事件与 PettingZoo 状态字典
        self.event_queue = []
        self._event_seq = 0
        self.current_time = 0.0
        self.current_request = None
        self.recent_instance_feedbacks.clear()
        self.pending_outcome_events.clear()
        self.total_admission_failures = 0
        self.routing_matrix = {
            src: {dst: 0 for dst in self.edge_node_ids} for src in self.edge_node_ids
        }
        self._request_route_agents = {}
        self._in_transit_by_dst = {nid: {} for nid in self.edge_node_ids}
        self.local_outbound_decay_tau_s = float(
            getattr(self.config, "LOCAL_OUTBOUND_DECAY_TAU_S", 3.0)
        )
        self._local_outbound_count.fill(0.0)
        self._local_outbound_input.fill(0.0)
        self._local_outbound_pred_out.fill(0.0)
        self._local_outbound_last_t.fill(0.0)

        self.agents = self.possible_agents[:]
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {
            a: {"agent_index": self.agent_name_mapping[a], "node_id": a} for a in self.agents
        }

        # 生成本回合请求流并压入外部到达事件
        trace_path = getattr(
            self.config,
            "TRACE_PATH",
            getattr(self.config, "SHAREGPT_TRACE_PATH", self.config.TRACE_D_PATH),
        )
        self.requests = generate_requests(
            num_requests=self.config.NUM_REQUESTS,
            lambda_rate=self.config.LAMBDA_RATE,
            trace_path=trace_path,
            node_ids=self.edge_node_ids,
            arrival_mode=self.config.NODE_ARRIVAL_MODE,
            arrival_role_by_id=self.config.NODE_ARRIVAL_ROLE_BY_ID,
            arrival_role_weights=self.config.NODE_ARRIVAL_ROLE_WEIGHTS,
            rng=self.rng,
            episode_prefix=f"ep{self.episode_idx}",
            config=self.config,
        )
        self.request_map = {req.request_id: req for req in self.requests}
        for req in self.requests:
            self._push_event(
                event_time=req.arrive_time,
                event_type=EVENT_REQUEST_ARRIVAL,
                payload={"request_id": req.request_id, "node_id": req.origin_node_id},
            )

        self.has_reset = True
        self._advance_until_next_decision()

    def _advance_until_next_decision(self) -> None:
        """纯事件驱动推进：自动处理完成/抢占与单跳抵达事件，直到遇到下一个需要路由决策的请求。"""
        enable_empty_guard = bool(getattr(self.config, "ENABLE_EMPTY_NODE_GUARD", True))
        while True:
            while self.event_queue:
                event_time, _, _, event_type, payload = heapq.heappop(self.event_queue)
                self.current_time = max(self.current_time, float(event_time))

                if event_type == EVENT_INSTANCE_COMPLETION:
                    node_id = payload["node_id"]
                    inst_id = payload["instance_id"]
                    version = payload["version"]
                    node = self.node_map[node_id]
                    inst = node.get_instance(inst_id)
                    if version != inst.schedule_version:
                        continue  # 过期预测事件，直接忽略

                    self._sync_single_instance(node, inst)
                    self.dispatch_node_waiting_queue(node_id)
                    continue

                if event_type == EVENT_TRANSFER_ARRIVAL:
                    req = self.request_map[payload["request_id"]]
                    node_id = payload["node_id"]
                    self._in_transit_by_dst[node_id].pop(req.request_id, None)
                    node = self.node_map[node_id]

                    if not self.can_forward_request(req):
                        # 达到跳数上限（含单跳模式）：直接入等待队列并触发阶段二+三调度
                        node.enqueue_waiting(req, self.current_time)
                        self.dispatch_node_waiting_queue(node_id)
                        continue

                    # 允许多跳/无限跳：交由目标边缘节点智能体再次做路由决策
                    self._sync_all_nodes_to_current_time()
                    self.current_request = req
                    self.agent_selection = node_id
                    self._refresh_infos()
                    return

                if event_type == EVENT_REQUEST_ARRIVAL:
                    req = self.request_map[payload["request_id"]]
                    node_id = payload["node_id"]
                    self._sync_all_nodes_to_current_time()
                    self.current_request = req
                    self.agent_selection = node_id
                    self._refresh_infos()
                    return

            # 第 3 层兜底：事件堆耗尽前巡检各节点等待队列，若仍有滞留请求则触发派发并继续推进
            if enable_empty_guard:
                pending_nodes = [n.node_id for n in self.nodes if not n.waiting_queue.is_empty()]
                if pending_nodes:
                    self._sync_all_nodes_to_current_time(trigger_dispatch=False)
                    for nid in pending_nodes:
                        self.dispatch_node_waiting_queue(nid)
                    if self.event_queue:
                        continue
            break

        # 事件队列已耗尽且全网等待队列排空：执行收尾同步并置全体终止
        self._finalize_episode()

    def _finalize_episode(self) -> None:
        """回合收尾：同步残余状态、结算并累加末波终局奖励后置全体智能体终止（无硬超时丢弃）。"""
        self._sync_all_nodes_to_current_time(trigger_dispatch=False)
        self._accumulate_rewards()
        self.rewards = {a: 0.0 for a in self.agents}
        self.current_request = None
        for agent in self.agents:
            self.terminations[agent] = True
        if self.agents:
            self.agent_selection = self.agents[0]
        else:
            self.agent_selection = None
        self._refresh_infos()

    def step(self, action: Optional[int]) -> None:
        """PettingZoo AECEnv 标准 step：执行当前智能体的跨边缘路由动作、推进至下一决策点并累加奖励。"""
        if not self.has_reset:
            raise RuntimeError("调用 step() 前必须先调用 reset()。")
        if self.agent_selection is None:
            return

        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            if self.agents:
                self.agent_selection = self.agents[0]
            else:
                self.agent_selection = None
            return

        self._cumulative_rewards[agent] = 0.0
        self.rewards = {a: 0.0 for a in self.agents}

        if self.current_request is None:
            self._advance_until_next_decision()
            self._accumulate_rewards()
            return

        action_idx = int(action)
        mask = self.get_action_mask(agent, self.current_request)
        if action_idx < 0 or action_idx >= self.action_dim or mask[action_idx] == 0:
            raise ValueError(
                f"智能体 {agent} 执行了非法路由动作 {action_idx}，合法掩码={mask.tolist()}"
            )

        target_node_id = self.action_to_node_id[action_idx]
        req = self.current_request
        self.current_request = None
        self.routing_matrix[agent][target_node_id] += 1
        self._request_route_agents.setdefault(req.request_id, []).append(agent)

        if target_node_id == agent:
            node = self.node_map[agent]
            node.enqueue_waiting(req, self.current_time)
            self.dispatch_node_waiting_queue(agent)
        else:
            latency_s = self.get_edge_latency(agent, target_node_id)
            req.record_routing_hop(target_node_id, latency_s)
            hop_cost = compute_routing_hop_cost(
                is_forward=True,
                hop_num=req.routing_hop_count,
                hop_latency_s=latency_s,
                config=self.config,
            )
            self.rewards[agent] -= hop_cost
            self._record_local_outbound(agent, target_node_id, req, self.current_time)
            arrival_time = self.current_time + latency_s
            self._in_transit_by_dst[target_node_id][req.request_id] = (req, arrival_time)
            self._push_event(
                event_time=arrival_time,
                event_type=EVENT_TRANSFER_ARRIVAL,
                payload={"request_id": req.request_id, "node_id": target_node_id},
            )

        self._advance_until_next_decision()
        self._accumulate_rewards()

    # ------------------------ 零真值泄露的观测与全局状态构造 ------------------------
    def _encode_request_features(self, req: Optional[Request]) -> np.ndarray:
        """
        8 维请求观测特征（严格不接触 true_output_length）：
        [input_len, pred_mean, pred_q50, pred_q90, pred_std, signed_ttft_slack, waited, hops]
        """
        if req is None:
            return np.zeros(self.REQ_FEAT_DIM, dtype=np.float32)
        tok_scale = float(self.config.TOKEN_LENGTH_SCALE)
        t_scale = float(self.config.TIME_HORIZON_SCALE_S)
        signed_ttft_slack = float(
            np.clip((req.ttft_slo_deadline - self.current_time) / t_scale, -2.0, 2.0)
        )
        waited_norm = min(max(self.current_time - req.arrive_time, 0.0) / t_scale, 5.0)
        return np.array(
            [
                req.input_length / tok_scale,
                req.get_remaining_pred_mean() / tok_scale,
                req.get_remaining_pred_quantile("q50") / tok_scale,
                req.get_remaining_pred_quantile("q90") / tok_scale,
                req.pred_std / tok_scale,
                signed_ttft_slack,
                waited_norm,
                float(req.routing_hop_count),
            ],
            dtype=np.float32,
        )

    def _encode_node_features(self, node: EdgeNode) -> np.ndarray:
        """
        13 维节点级观测特征（严格零真值泄露，且 slo_rate 为近期滑动窗口平稳值）：
        [kv_load, slot_load, waiting_len, waiting_input_tokens, running_len, prefill_len, decode_len,
         recent_slo_rate, waiting_pred_out_mean, waiting_pred_out_q90,
         running_rem_prefill_tokens, running_pred_out_mean, running_pred_out_q90]
        """
        st = node.get_node_state()
        q_scale = float(self.config.QUEUE_LENGTH_SCALE)
        tok_scale = float(self.config.TOKEN_LENGTH_SCALE)
        tok_q_scale = tok_scale * q_scale
        return np.array(
            [
                st["kv_load"],
                st["slot_load"],
                st["waiting_len"] / q_scale,
                st["waiting_input_tokens"] / tok_q_scale,
                st["running_len"] / q_scale,
                st["prefill_len"] / q_scale,
                st["decode_len"] / q_scale,
                st["slo_rate"],
                st["waiting_pred_output_mean"] / tok_q_scale,
                st["waiting_pred_output_q90"] / tok_q_scale,
                st["running_rem_prefill_tokens"] / tok_q_scale,
                st["running_pred_output_mean"] / tok_q_scale,
                st["running_pred_output_q90"] / tok_q_scale,
            ],
            dtype=np.float32,
        )

    def _encode_node_instances_features(self, node: EdgeNode) -> np.ndarray:
        feats = np.zeros((self.max_inst_per_node, self.INST_FEAT_DIM), dtype=np.float32)
        kv_scale = max(self.max_instance_kv_gb, 1e-6)
        tflops_scale = max(self.max_instance_tflops, 1e-6)
        bw_scale = max(self.max_instance_bw_gbps, 1e-6)
        for idx, inst in enumerate(node.instance_list):
            s = inst.get_state_summary()
            feats[idx] = np.array(
                [
                    s["kv_util"],
                    s["slot_util"],
                    s["prefill_count"] / max(float(inst.max_batch_size), 1.0),
                    s["decode_count"] / max(float(inst.max_batch_size), 1.0),
                    s["available_kv_gb"] / kv_scale,
                    s["effective_tflops"] / tflops_scale,
                    s["effective_bw_gbps"] / bw_scale,
                ],
                dtype=np.float32,
            )
        return feats.reshape(-1)

    def get_in_transit_summary(self) -> Dict[str, Dict[str, float]]:
        """返回各目标节点当前在途（IN_TRANSIT）请求的只读汇总（严格仅使用可观测/预测字段）。"""
        summary: Dict[str, Dict[str, float]] = {}
        for node_id in self.edge_node_ids:
            items = self._in_transit_by_dst.get(node_id, {})
            input_tokens = sum(float(req.input_length) for req, _ in items.values())
            pred_output_tokens = sum(
                float(req.get_remaining_pred_mean()) for req, _ in items.values()
            )
            min_rem_eta = (
                min(max(float(eta) - self.current_time, 0.0) for _, eta in items.values())
                if items
                else 0.0
            )
            summary[node_id] = {
                "count": float(len(items)),
                "input_tokens": input_tokens,
                "pred_output_tokens": pred_output_tokens,
                "min_remaining_eta_s": min_rem_eta,
            }
        return summary

    def _encode_node_in_transit_features(self, node_id: str) -> np.ndarray:
        """
        4 维目标节点在途请求特征（严格零真值泄露）：
        [count_norm, input_tokens_norm, pred_output_tokens_norm, imminent_arrival_load]
        """
        items = self._in_transit_by_dst.get(node_id, {})
        if not items:
            return np.zeros(self.TRANSIT_FEAT_DIM, dtype=np.float32)

        q_scale = float(self.config.QUEUE_LENGTH_SCALE)
        tok_scale = float(self.config.TOKEN_LENGTH_SCALE)
        lat_scale = max(self.max_edge_latency_s, 1e-6)

        count = len(items)
        input_tokens = 0.0
        pred_output_tokens = 0.0
        imminent_weight = 0.0
        for req, eta in items.values():
            input_tokens += float(req.input_length)
            pred_output_tokens += float(req.get_remaining_pred_mean())
            rem_eta = max(float(eta) - self.current_time, 0.0)
            imminent_weight += float(np.clip(1.0 - rem_eta / lat_scale, 0.0, 1.0))

        return np.array(
            [
                count / q_scale,
                input_tokens / (tok_scale * q_scale),
                pred_output_tokens / (tok_scale * q_scale),
                imminent_weight / q_scale,
            ],
            dtype=np.float32,
        )

    def _encode_topology_latencies(self) -> np.ndarray:
        """编码全网无向拓扑上三角通信时延向量（N*(N-1)/2 维），按最大链路时延归一化。"""
        if self.topology_feat_dim == 0 or self.graph is None:
            return np.zeros(self.topology_feat_dim, dtype=np.float32)
        lat_scale = max(self.max_edge_latency_s, 1e-6)
        vals = [
            self.get_edge_latency(self.edge_node_ids[i], self.edge_node_ids[j]) / lat_scale
            for i in range(self.num_edge_nodes)
            for j in range(i + 1, self.num_edge_nodes)
        ]
        return np.array(vals, dtype=np.float32)

    def _record_local_outbound(
        self, src_node_id: str, dst_node_id: str, req: Request, now: float
    ) -> None:
        """
        记录源节点自身发起的一次跨节点转发（纯本地历史记忆，严格零节点间通信、零真值泄露）：
        先按连续时间指数衰减 exp(-dt / tau) 更新源节点自身整行账本，再累加本次外发工作量。
        """
        if src_node_id == dst_node_id or self.local_outbound_decay_tau_s <= 0.0:
            return
        src_idx = self.agent_name_mapping[src_node_id]
        dst_idx = self.agent_name_mapping[dst_node_id]
        now_f = float(now)
        dt = max(now_f - float(self._local_outbound_last_t[src_idx]), 0.0)
        if dt > 0.0:
            factor = math.exp(-dt / self.local_outbound_decay_tau_s)
            self._local_outbound_count[src_idx] *= factor
            self._local_outbound_input[src_idx] *= factor
            self._local_outbound_pred_out[src_idx] *= factor
        self._local_outbound_last_t[src_idx] = now_f
        self._local_outbound_count[src_idx, dst_idx] += 1.0
        self._local_outbound_input[src_idx, dst_idx] += float(req.input_length)
        self._local_outbound_pred_out[src_idx, dst_idx] += float(req.get_remaining_pred_mean())

    def _encode_local_outbound_features(self, agent: str) -> np.ndarray:
        """
        纯只读编码本节点对各目标节点的近期外发记录（N * 3 维，无副作用、零通信、零真值泄露）：
        每个目标节点 3 维：[decayed_count_norm, decayed_input_tokens_norm, decayed_pred_out_norm]。
        """
        if self.local_outbound_decay_tau_s <= 0.0:
            return np.zeros(self.num_edge_nodes * self.OUTBOUND_FEAT_DIM, dtype=np.float32)

        src_idx = self.agent_name_mapping[agent]
        dt = max(float(self.current_time) - float(self._local_outbound_last_t[src_idx]), 0.0)
        factor = math.exp(-dt / self.local_outbound_decay_tau_s) if dt > 0.0 else 1.0

        q_scale = float(self.config.QUEUE_LENGTH_SCALE)
        tok_q_scale = float(self.config.TOKEN_LENGTH_SCALE) * q_scale

        feats = np.empty((self.num_edge_nodes, self.OUTBOUND_FEAT_DIM), dtype=np.float32)
        feats[:, 0] = (self._local_outbound_count[src_idx] * factor) / q_scale
        feats[:, 1] = (self._local_outbound_input[src_idx] * factor) / tok_q_scale
        feats[:, 2] = (self._local_outbound_pred_out[src_idx] * factor) / tok_q_scale
        return feats.reshape(-1)

    def observe(self, agent: str) -> Dict[str, np.ndarray]:
        """返回指定边缘节点的局部观测向量与合法动作掩码（含纯本地外发记忆，仍严格零节点间通信）。"""
        node = self.node_map[agent]
        req = self.current_request if agent == self.agent_selection else None
        lat_scale = max(self.max_edge_latency_s, 1e-6)

        link_latencies = np.array(
            [self.get_edge_latency(agent, dst) / lat_scale for dst in self.edge_node_ids],
            dtype=np.float32,
        )
        local_obs = np.concatenate(
            [
                self._encode_request_features(req),
                self._encode_node_features(node),
                self._encode_node_instances_features(node),
                link_latencies,
                self._encode_local_outbound_features(agent),
            ]
        ).astype(np.float32)
        return {
            "observation": local_obs,
            "action_mask": self.get_action_mask(agent, req),
        }

    def state(self) -> np.ndarray:
        """返回用于 CTDE Critic 的全局状态向量（含在途请求与全网拓扑时延，同样零真值泄露）。"""
        parts = [self._encode_request_features(self.current_request)]
        for node in self.nodes:
            parts.append(self._encode_node_features(node))
        for node in self.nodes:
            parts.append(self._encode_node_instances_features(node))
        for node_id in self.edge_node_ids:
            parts.append(self._encode_node_in_transit_features(node_id))
        if self.topology_feat_dim > 0:
            parts.append(self._encode_topology_latencies())
        return np.concatenate(parts).astype(np.float32)

    def _refresh_infos(self) -> None:
        for agent in self.agents:
            req = self.current_request if agent == self.agent_selection else None
            self.infos[agent] = {
                "agent_index": self.agent_name_mapping[agent],
                "node_id": agent,
                "current_time": self.current_time,
                "request_id": req.request_id if req is not None else None,
                "action_mask": self.get_action_mask(agent, req),
            }

    # ------------------------ 便捷整回合运行与软违约统计汇总 ------------------------
    def run_episode(
        self,
        router_policy: Optional[Callable[["EdgeLLMEnv", str, Dict[str, np.ndarray]], int]] = None,
        seed: Optional[int] = None,
        episode_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """使用指定跨边缘路由策略跑完一整个回合，便于快速联调与基准对比。"""
        options = {"episode_idx": episode_idx} if episode_idx is not None else None
        self.reset(seed=seed, options=options)

        for agent in self.agent_iter():
            obs, _, termination, truncation, _ = self.last()
            if termination or truncation:
                action = None
            elif router_policy is None:
                action = self.node_id_to_action[agent]  # 默认留本地处理
            else:
                action = int(router_policy(self, agent, obs))
            self.step(action)
            self.pending_outcome_events.clear()

        return self.get_episode_metrics()

    def get_episode_metrics(self) -> Dict[str, Any]:
        """汇总本回合全部关键软 SLO、Goodput、尾延迟与 OOM 抢占统计指标。"""
        total_reqs = len(self.requests)
        completed = [r for r in self.requests if r.status == Request.STATUS_COMPLETED]
        slo_met = [r for r in completed if r.is_slo_met()]
        ttft_met = [r for r in completed if r.is_ttft_slo_met()]
        tpot_met = [r for r in completed if r.is_tpot_slo_met()]

        turnaround_times = [
            r.get_turnaround_time() for r in completed if r.get_turnaround_time() is not None
        ]
        waiting_times = [r.get_waiting_time() for r in completed if r.get_waiting_time() is not None]
        requeue_wait_times = [r.get_requeue_waiting_time() for r in completed]
        recompute_prefill_times = [r.get_recompute_prefill_time() for r in completed]
        ttfts = [r.get_ttft() for r in completed if r.get_ttft() is not None]
        tpots = [r.get_tpot() for r in completed if r.get_tpot() is not None]
        e2e_tpots = [r.get_e2e_tpot() for r in completed if r.get_e2e_tpot() is not None]
        hops = [r.routing_hop_count for r in self.requests]

        total_preemptions = sum(r.preemption_count for r in self.requests)
        preempted_reqs = sum(1 for r in self.requests if r.preemption_count > 0)
        total_kv_truncations = sum(1 for r in self.requests if r.kv_truncated)
        sim_duration = max(float(self.current_time), 1e-6)

        return {
            "episode_idx": self.episode_idx,
            "sim_end_time_s": self.current_time,
            "total_requests": total_reqs,
            "completed_requests": len(completed),
            "completion_rate": len(completed) / float(total_reqs) if total_reqs > 0 else 0.0,
            "slo_satisfaction_rate": len(slo_met) / float(total_reqs) if total_reqs > 0 else 0.0,
            "ttft_slo_rate": len(ttft_met) / float(total_reqs) if total_reqs > 0 else 0.0,
            "tpot_slo_rate": len(tpot_met) / float(total_reqs) if total_reqs > 0 else 0.0,
            "goodput_rps": len(slo_met) / sim_duration,
            "avg_completion_time_s": float(np.mean(turnaround_times)) if turnaround_times else 0.0,
            "avg_waiting_time_s": float(np.mean(waiting_times)) if waiting_times else 0.0,
            "avg_requeue_waiting_time_s": (
                float(np.mean(requeue_wait_times)) if requeue_wait_times else 0.0
            ),
            "avg_recompute_prefill_time_s": (
                float(np.mean(recompute_prefill_times)) if recompute_prefill_times else 0.0
            ),
            "avg_ttft_s": float(np.mean(ttfts)) if ttfts else 0.0,
            "p95_ttft_s": float(np.percentile(ttfts, 95)) if ttfts else 0.0,
            "p99_ttft_s": float(np.percentile(ttfts, 99)) if ttfts else 0.0,
            "avg_tpot_s": float(np.mean(tpots)) if tpots else 0.0,
            "p95_tpot_s": float(np.percentile(tpots, 95)) if tpots else 0.0,
            "p99_tpot_s": float(np.percentile(tpots, 99)) if tpots else 0.0,
            "avg_e2e_tpot_s": float(np.mean(e2e_tpots)) if e2e_tpots else 0.0,
            "avg_routing_hops": float(np.mean(hops)) if hops else 0.0,
            "total_admission_failures": self.total_admission_failures,
            "total_preemptions": int(total_preemptions),
            "total_kv_truncations": int(total_kv_truncations),
            "preempted_request_rate": (
                preempted_reqs / float(total_reqs) if total_reqs > 0 else 0.0
            ),
            "routing_matrix": copy.deepcopy(self.routing_matrix),
            "per_node_completed": {n.node_id: n.completed_count for n in self.nodes},
            "per_node_preemptions": {n.node_id: n.preemption_count for n in self.nodes},
        }

    def render(self) -> None:
        print(f"\n[仿真时钟 t={self.current_time:.4f}s]")
        for node in self.nodes:
            node.print_node_details()

    def close(self) -> None:
        self.event_queue.clear()
