"""节点内 Hybrid-SAC 调度器适配器：负责状态编码、奖励计算、延迟终局回填及环境挂载。"""
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

import config as conf
from environment.edge_node import EdgeNode
from environment.instance import BYTES_PER_GIB, LLMInstance
from environment.request import Request
from node_scheduler.sac.sac_agent import (
    GPUResidentReplayBuffer,
    HybridSACAgent,
    resolve_device,
)


CONTEXT_FEAT_DIM = 14
INST_FEAT_DIM = 8


def encode_node_state(
    node: EdgeNode,
    req: Optional[Request],
    current_time: float,
    max_instances: int,
    local_arrival_rate: float,
    config=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    将节点内待调度请求与所有实例状态编码为固定维度数组（严格零真值泄露）：
    - context (14 维): 输入长度 + 预测分布(mean/q50/q90/std) + 有符号 TTFT 松弛量 + 已等时长 +
      失败/抢占次数 + 节点队列/物理KV负载/槽位负载/SLO率/近期到达强度；
    - inst_feats (max_instances x 8): 每张卡的物理KV/槽位利用率、Prefill/Decode 比例、硬件能力与当前可容纳标记；
    - inst_mask (max_instances,): 有效实例掩码（1 表示存在该实例槽位，0 表示填充位）。
    """
    cfg = conf if config is None else config
    tok_scale = float(cfg.TOKEN_LENGTH_SCALE)
    time_scale = float(cfg.TIME_HORIZON_SCALE_S)
    q_scale = float(cfg.QUEUE_LENGTH_SCALE)

    node_st = node.get_node_state()
    if req is not None:
        in_norm = min(req.input_length / tok_scale, 10.0)
        pred_mean_norm = min(req.get_remaining_pred_mean() / tok_scale, 4.0)
        pred_q50_norm = min(req.get_remaining_pred_quantile("q50") / tok_scale, 4.0)
        pred_q90_norm = min(req.get_remaining_pred_quantile("q90") / tok_scale, 4.0)
        pred_std_norm = min(req.pred_std / tok_scale, 4.0)
        signed_ttft_slack = float(
            np.clip((req.ttft_slo_deadline - current_time) / time_scale, -2.0, 2.0)
        )
        waited = min(max(current_time - req.arrive_time, 0.0) / time_scale, 5.0)
        fail_norm = min(req.admission_fail_count / 5.0, 2.0)
        preempt_norm = min(req.preemption_count / 3.0, 2.0)
    else:
        in_norm = pred_mean_norm = pred_q50_norm = pred_q90_norm = pred_std_norm = 0.0
        signed_ttft_slack = waited = fail_norm = preempt_norm = 0.0

    context = np.array(
        [
            in_norm,
            pred_mean_norm,
            pred_q50_norm,
            pred_q90_norm,
            pred_std_norm,
            signed_ttft_slack,
            waited,
            fail_norm,
            preempt_norm,
            min(node_st["waiting_len"] / q_scale, 5.0),
            node_st["kv_load"],
            node_st["slot_load"],
            node_st["slo_rate"],
            min(local_arrival_rate / max(float(cfg.LAMBDA_RATE), 1e-6), 5.0),
        ],
        dtype=np.float32,
    )

    inst_feats = np.zeros((max_instances, INST_FEAT_DIM), dtype=np.float32)
    inst_mask = np.zeros((max_instances,), dtype=np.float32)

    # 动态硬件尺度归一化（综合当前节点实例与 GPU_SPECS 规格表，消除硬编码尺度与 1-kv_util 共线冗余）
    gpu_specs = getattr(cfg, "GPU_SPECS", {})
    model_cfg = getattr(cfg, "MODEL_CONFIG", conf.MODEL_CONFIG)
    weight_gb = float(model_cfg["weight_memory_gb"])
    default_util = float(getattr(cfg, "GPU_MEMORY_UTILIZATION", 0.85))
    default_ov = float(getattr(cfg, "RUNTIME_OVERHEAD_GB", 3.5))
    default_frag = float(getattr(cfg, "KV_FRAG_RATIO", 0.05))

    spec_kv_gbs = [
        max(
            (
                float(sp["vram_gb"]) * float(sp.get("gpu_memory_utilization", default_util))
                - weight_gb
                - float(sp.get("runtime_overhead_gb", default_ov))
            )
            * (1.0 - float(sp.get("kv_frag_ratio", default_frag))),
            1e-6,
        )
        for sp in gpu_specs.values()
    ]
    spec_tflops = [
        float(sp["peak_flops_bf16"]) * float(sp["compute_util"]) / 1e12 for sp in gpu_specs.values()
    ]
    spec_bws = [
        float(sp["mem_bandwidth_bps"]) * float(sp["bandwidth_util"]) / 1e9 for sp in gpu_specs.values()
    ]

    max_kv_gb = max(
        [inst.total_kv_bytes / BYTES_PER_GIB for inst in node.instance_list[:max_instances]]
        + spec_kv_gbs
        or [1.0]
    )
    max_tflops = max(
        [inst.effective_flops / 1e12 for inst in node.instance_list[:max_instances]] + spec_tflops or [1.0]
    )
    max_bw_gbps = max(
        [inst.effective_bandwidth_bps / 1e9 for inst in node.instance_list[:max_instances]] + spec_bws or [1.0]
    )

    for idx, inst in enumerate(node.instance_list[:max_instances]):
        summary = inst.get_state_summary()
        can_fit = 1.0 if (req is not None and inst.can_fit_resources(req)[0]) else 0.0
        max_slots = max(float(inst.max_batch_size), 1.0)
        inst_feats[idx] = np.array(
            [
                summary["kv_util"],
                summary["slot_util"],
                summary["prefill_count"] / max_slots,
                summary["decode_count"] / max_slots,
                summary["available_kv_gb"] / max(max_kv_gb, 1e-6),
                summary["effective_tflops"] / max(max_tflops, 1e-6),
                summary["effective_bw_gbps"] / max(max_bw_gbps, 1e-6),
                can_fit,
            ],
            dtype=np.float32,
        )
        inst_mask[idx] = 1.0

    return context, inst_feats, inst_mask


def compute_completion_reward(req: Request, config=None) -> float:
    """
    请求完成时的软违约平滑终局奖励（注：OOM 抢占惩罚在抢占发生时已即时结算，此处不重复扣除）：
    基础完成收益 - 归一化端到端耗时 - TTFT/TPOT 连续超标代价 - TTFT/TPOT 门槛惩罚。
    """
    cfg = conf if config is None else config
    turnaround = req.get_turnaround_time()
    if turnaround is None:
        return -float(getattr(cfg, "SAC_PREEMPTION_PENALTY", 1.5))

    e2e_slo = max(req.get_effective_e2e_slo_s(), 1e-3)
    e2e_ratio = min(turnaround / e2e_slo, 4.0)
    over_ttft = min(req.get_ttft_overage_ratio(), 3.0)
    over_tpot = min(req.get_tpot_overage_ratio(), 3.0)

    reward = (
        float(cfg.SAC_COMPLETION_REWARD)
        - float(cfg.SAC_LATENCY_COST_WEIGHT) * e2e_ratio
        - float(cfg.SAC_SLO_OVERAGE_WEIGHT) * (over_ttft + over_tpot)
    )
    if not req.is_ttft_slo_met():
        reward -= float(cfg.SAC_TTFT_VIOLATION_PENALTY)
    if not req.is_tpot_slo_met():
        reward -= float(cfg.SAC_TPOT_VIOLATION_PENALTY)
    return float(reward)


def compute_preemption_reward(config=None) -> float:
    """请求在实例运行期间遭遇 OOM 抢占重算时的即时惩罚。"""
    cfg = conf if config is None else config
    return -float(cfg.SAC_PREEMPTION_PENALTY)


def compute_failure_reward(config=None) -> float:
    """阶段三所选实例与算力未能通过接纳校验时的即时惩罚奖励。"""
    cfg = conf if config is None else config
    return float(cfg.INSTANCE_ADMISSION_FAIL_REWARD)


class SACNodeScheduler:
    """
    节点内 Hybrid-SAC 调度器：
    - 可直接通过 bind_to_env(env) 挂载至 EdgeLLMEnv；
    - 等待队列默认使用 FCFS，后续研究点二只需传入 queue_ranker 函数即可无缝替换；
    - 接纳校验默认使用环境基础资源校验，后续研究点三进阶只需传入 admission_validator 函数即可扩展；
    - 支持训练模式与冻结推理模式，方便未来研究点一（edge_router）直接加载配对运行。
    """

    def __init__(
        self,
        max_instances: int,
        config=None,
        device: Optional[torch.device] = None,
        training: bool = True,
        seed: Optional[int] = None,
    ):
        self.config = conf if config is None else config
        self.max_instances = int(max_instances)
        self.device = (
            resolve_device(getattr(self.config, "SAC_DEVICE", "auto")) if device is None else device
        )
        self.training = bool(training)
        self.rng = np.random.default_rng(self.config.SEED if seed is None else seed)

        self.agent = HybridSACAgent(
            context_dim=CONTEXT_FEAT_DIM,
            inst_feat_dim=INST_FEAT_DIM,
            config=self.config,
            device=self.device,
        )
        self.buffer = GPUResidentReplayBuffer(
            capacity=int(self.config.SAC_REPLAY_CAPACITY),
            context_dim=CONTEXT_FEAT_DIM,
            max_inst=self.max_instances,
            inst_feat_dim=INST_FEAT_DIM,
            device=self.device,
            staging_flush_size=int(self.config.SAC_STAGING_FLUSH_SIZE),
        )

        # 环境引用与运行期追踪器
        self._env = None
        self._last_decision_ctx: Optional[Dict[str, Any]] = None
        self._pending_transitions: Dict[str, Dict[str, Any]] = {}
        self._node_arrival_times: Dict[str, Deque[float]] = {}
        self._seen_request_ids: set = set()

        # 训练步数与回合奖励统计
        self.total_decision_steps: int = 0
        self.episode_rewards: List[float] = []
        self.episode_update_metrics: Dict[str, float] = dict(self.agent._last_metrics)

    def set_train_mode(self, training: bool) -> None:
        self.training = bool(training)

    def reset_episode_state(self) -> None:
        """每回合开始前重置回合内临时追踪器（保留经验池与网络参数）。"""
        self._last_decision_ctx = None
        self._pending_transitions.clear()
        self._node_arrival_times.clear()
        self._seen_request_ids.clear()
        self.episode_rewards.clear()

    def _update_and_get_local_arrival_rate(
        self, node_id: str, req_id: str, current_time: float
    ) -> float:
        """维护滑动窗口内的节点近期本地到达强度（请求/秒）。"""
        window_s = max(float(getattr(self.config, "SAC_LOCAL_ARRIVAL_WINDOW_S", 30.0)), 1.0)
        q = self._node_arrival_times.setdefault(node_id, deque())
        if req_id not in self._seen_request_ids:
            self._seen_request_ids.add(req_id)
            q.append(float(current_time))
        cutoff = float(current_time) - window_s
        while q and q[0] < cutoff:
            q.popleft()
        effective_span = min(max(float(current_time), 1.0), window_s)
        return len(q) / effective_span

    def select_instance(
        self, node: EdgeNode, req: Request, current_time: float
    ) -> Tuple[str, float]:
        """EdgeLLMEnv 的 instance_selector 回调：为当前候选请求选择实例与算力份额。"""
        arrival_rate = self._update_and_get_local_arrival_rate(
            node.node_id, req.request_id, current_time
        )
        ctx, inst_feats, inst_mask = encode_node_state(
            node=node,
            req=req,
            current_time=current_time,
            max_instances=self.max_instances,
            local_arrival_rate=arrival_rate,
            config=self.config,
        )

        random_explore = self.training and (
            self.total_decision_steps < int(self.config.SAC_WARMUP_STEPS)
        )
        inst_idx, alpha = self.agent.select_action(
            context=ctx,
            inst_feats=inst_feats,
            inst_mask=inst_mask,
            deterministic=not self.training,
            random_explore=random_explore,
            rng=self.rng,
        )

        # 安全边界保护：确保索引落在当前节点实际实例范围内
        inst_idx = min(max(inst_idx, 0), len(node.instance_list) - 1)
        inst_id = node.instance_list[inst_idx].instance_id

        if self.training:
            self.total_decision_steps += 1
            self._last_decision_ctx = {
                "request_id": req.request_id,
                "node_id": node.node_id,
                "ctx": ctx,
                "inst_feats": inst_feats,
                "inst_mask": inst_mask,
                "inst_idx": inst_idx,
                "alpha": alpha,
            }
        return inst_id, alpha

    def _maybe_train(self) -> None:
        if not self.training:
            return
        if len(self.buffer) < int(self.config.SAC_LEARNING_STARTS):
            return
        train_every = max(int(self.config.SAC_TRAIN_EVERY), 1)
        if self.total_decision_steps % train_every == 0:
            self.episode_update_metrics = self.agent.update_many(
                buffer=self.buffer,
                batch_size=int(self.config.SAC_BATCH_SIZE),
                num_updates=int(self.config.SAC_UPDATES_PER_TRAIN),
            )

    def on_admission_feedback(self, feedback: Dict[str, Any]) -> None:
        """接收环境的接纳校验即时反馈：失败立刻入池惩罚，成功则暂存待请求完成后结算。"""
        if not self.training or self._last_decision_ctx is None:
            return
        decision = self._last_decision_ctx
        self._last_decision_ctx = None
        if decision["request_id"] != feedback["request_id"]:
            return

        if not feedback["success"]:
            reward = float(feedback.get("reward", compute_failure_reward(self.config)))
            self.episode_rewards.append(reward)
            # 失败时状态尚未被该请求消耗，以当前最新节点状态作为 next_state
            node = self._env.node_map[decision["node_id"]] if self._env is not None else None
            if node is not None:
                next_req = node.waiting_queue.peek()
                arrival_rate = len(self._node_arrival_times.get(node.node_id, ())) / max(
                    float(self.config.SAC_LOCAL_ARRIVAL_WINDOW_S), 1.0
                )
                n_ctx, n_inst, n_mask = encode_node_state(
                    node, next_req, float(feedback["time"]), self.max_instances, arrival_rate, self.config
                )
            else:
                n_ctx, n_inst, n_mask = decision["ctx"], decision["inst_feats"], decision["inst_mask"]

            self.buffer.push(
                ctx=decision["ctx"],
                inst=decision["inst_feats"],
                mask=decision["inst_mask"],
                action_inst=decision["inst_idx"],
                action_alpha=decision["alpha"],
                reward=reward,
                next_ctx=n_ctx,
                next_inst=n_inst,
                next_mask=n_mask,
                done=False,
            )
            self._maybe_train()
            return

        # 接纳成功：暂存至 pending_transitions，等待该请求在实例上真正完成时回填终局奖励
        self._pending_transitions[decision["request_id"]] = decision
        self._maybe_train()

    def on_request_completed(self, node_id: str, req: Request, current_time: float) -> None:
        """请求完成回调：计算终局奖励并与当前节点状态组成完整转移写入 GPU 回放池。"""
        if not self.training:
            return
        decision = self._pending_transitions.pop(req.request_id, None)
        if decision is None:
            return

        reward = compute_completion_reward(req, self.config)
        self.episode_rewards.append(reward)

        node = self._env.node_map[node_id] if self._env is not None else None
        if node is not None:
            next_req = node.waiting_queue.peek()
            arrival_rate = len(self._node_arrival_times.get(node_id, ())) / max(
                float(self.config.SAC_LOCAL_ARRIVAL_WINDOW_S), 1.0
            )
            n_ctx, n_inst, n_mask = encode_node_state(
                node, next_req, current_time, self.max_instances, arrival_rate, self.config
            )
        else:
            n_ctx, n_inst, n_mask = decision["ctx"], decision["inst_feats"], decision["inst_mask"]

        self.buffer.push(
            ctx=decision["ctx"],
            inst=decision["inst_feats"],
            mask=decision["inst_mask"],
            action_inst=decision["inst_idx"],
            action_alpha=decision["alpha"],
            reward=reward,
            next_ctx=n_ctx,
            next_inst=n_inst,
            next_mask=n_mask,
            done=False,
        )

    def on_request_preempted(self, node_id: str, req: Request, current_time: float) -> None:
        """OOM 抢占回调：为引发抢占的那次入批决策即时结算负惩罚，避免后续重新入批覆盖记录。"""
        if not self.training:
            return
        decision = self._pending_transitions.pop(req.request_id, None)
        if decision is None:
            return

        reward = compute_preemption_reward(self.config)
        self.episode_rewards.append(reward)

        node = self._env.node_map[node_id] if self._env is not None else None
        if node is not None:
            next_req = node.waiting_queue.peek()
            arrival_rate = len(self._node_arrival_times.get(node_id, ())) / max(
                float(self.config.SAC_LOCAL_ARRIVAL_WINDOW_S), 1.0
            )
            n_ctx, n_inst, n_mask = encode_node_state(
                node, next_req, current_time, self.max_instances, arrival_rate, self.config
            )
        else:
            n_ctx, n_inst, n_mask = decision["ctx"], decision["inst_feats"], decision["inst_mask"]

        self.buffer.push(
            ctx=decision["ctx"],
            inst=decision["inst_feats"],
            mask=decision["inst_mask"],
            action_inst=decision["inst_idx"],
            action_alpha=decision["alpha"],
            reward=reward,
            next_ctx=n_ctx,
            next_inst=n_inst,
            next_mask=n_mask,
            done=False,
        )
        self._maybe_train()

    def on_episode_end(self) -> Dict[str, float]:
        """回合收尾：刷空暂存经验，处理未闭合记录并执行回合末集中 GPU 更新。"""
        if not self.training:
            self.reset_episode_state()
            return dict(self.episode_update_metrics)

        # 软违约无硬丢弃模式下，理论上全部已入批请求都会完成；此处仅作兜底清理
        for decision in self._pending_transitions.values():
            fallback_r = -float(getattr(self.config, "SAC_PREEMPTION_PENALTY", 1.5))
            self.episode_rewards.append(fallback_r)
            self.buffer.push(
                ctx=decision["ctx"],
                inst=decision["inst_feats"],
                mask=decision["inst_mask"],
                action_inst=decision["inst_idx"],
                action_alpha=decision["alpha"],
                reward=fallback_r,
                next_ctx=decision["ctx"],
                next_inst=decision["inst_feats"],
                next_mask=decision["inst_mask"],
                done=True,
            )
        self._pending_transitions.clear()
        self.buffer.flush_to_device()

        end_updates = int(getattr(self.config, "SAC_EPISODE_END_UPDATES", 0))
        if end_updates > 0 and self.buffer.size >= int(self.config.SAC_LEARNING_STARTS):
            self.episode_update_metrics = self.agent.update_many(
                buffer=self.buffer,
                batch_size=int(self.config.SAC_BATCH_SIZE),
                num_updates=end_updates,
            )

        mean_reward = float(np.mean(self.episode_rewards)) if self.episode_rewards else 0.0
        summary = dict(self.episode_update_metrics)
        summary["mean_reward"] = mean_reward
        summary["buffer_size"] = float(self.buffer.size)
        return summary

    def bind_to_env(
        self,
        env,
        queue_ranker: Optional[Callable[[EdgeNode, float], List[Request]]] = None,
        admission_validator: Optional[Callable[[LLMInstance, Request, float, float], Tuple[bool, str]]] = None,
    ) -> None:
        """一键挂载到 EdgeLLMEnv（先清空残留回调，默认 FCFS 队列；后续传研究点二/三函数即可无缝接轨）。"""
        self._env = env
        env.reset_node_schedulers()
        env.set_node_schedulers(
            queue_ranker=queue_ranker,
            instance_selector=self.select_instance,
            admission_validator=admission_validator,
            on_instance_feedback=self.on_admission_feedback,
            on_request_completed=self.on_request_completed,
            on_request_preempted=self.on_request_preempted,
        )

    def save(self, path: str, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        self.agent.save(path, extra_meta=extra_meta)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        env,
        config=None,
        device: Optional[torch.device] = None,
        deterministic: bool = True,
    ) -> "SACNodeScheduler":
        """一键加载已训练好的模型权重（默认冻结推理模式，方便与任意 edge_router 配对）。"""
        scheduler = cls(
            max_instances=env.max_inst_per_node,
            config=config,
            device=device,
            training=not deterministic,
        )
        scheduler.agent.load(checkpoint_path, load_optimizer=False)
        return scheduler
