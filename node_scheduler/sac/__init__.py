"""混合动作软演员-评论家（Hybrid-SAC）节点内实例与算力调度器。"""
from node_scheduler.sac.sac_agent import (
    GPUResidentReplayBuffer,
    HybridActor,
    HybridSACAgent,
    TwinHybridQNet,
    resolve_device,
)
from node_scheduler.sac.sac_scheduler import (
    SACNodeScheduler,
    compute_completion_reward,
    compute_failure_reward,
    encode_node_state,
)

__all__ = [
    "resolve_device",
    "HybridActor",
    "TwinHybridQNet",
    "GPUResidentReplayBuffer",
    "HybridSACAgent",
    "SACNodeScheduler",
    "encode_node_state",
    "compute_completion_reward",
    "compute_failure_reward",
]
