"""节点间 MASAC 路由器适配器：多跳因果轨迹追踪、延迟终局奖励结算与环境交互。"""
from typing import Any, Dict, List, Optional

import numpy as np
import torch

import config as conf
from environment.request import Request
from edge_router.masac.masac_agent import GPUResidentRoutingBuffer, MASACAgent
from node_scheduler.sac.sac_agent import resolve_device


def compute_routing_reward(
    outcome_event: Dict[str, Any], hop_record: Dict[str, Any], config=None
) -> float:
    """
    计算单跳跨边缘路由动作的综合软违约奖励：
    - 终局服务质量项（沿该请求整条转发链回填）：基础完成收益 - 归一化端到端耗时 -
      TTFT/TPOT 连续超标代价 - TTFT/TPOT 软违约门槛惩罚 - 全程 OOM 抢占惩罚；
    - 本跳转发开销项：若选择转发至其他节点，额外扣除基础转发成本、传输时延惩罚及多跳递增惩罚。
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
    else:
        reward = -float(cfg.MASAC_TTFT_VIOLATION_PENALTY + cfg.MASAC_TPOT_VIOLATION_PENALTY)

    # 叠加本跳跨节点转发开销（留本地时为 0）
    if hop_record["is_forward"]:
        hop_num = int(hop_record["hop_num"])  # 第 1 次转发为 1，第 2 次转发为 2...
        lat_norm = float(hop_record["hop_latency_s"]) / max(float(cfg.TIME_HORIZON_SCALE_S), 1e-6)
        multihop_extra = float(cfg.MASAC_MULTIHOP_PENALTY_COEFF) * (
            max(hop_num - 1, 0) ** float(cfg.MASAC_MULTIHOP_PENALTY_EXP)
        )
        reward -= (
            float(cfg.MASAC_FORWARD_BASE_PENALTY)
            + float(cfg.MASAC_TRANSFER_LATENCY_WEIGHT) * lat_norm
            + multihop_extra
        )

    return float(reward)


class PendingRouteTracker:
    """
    多跳路由因果追踪器（支持单跳、多跳及循环调度）：
    - 按 agent_idx 串接同一智能体相邻两次决策的 next_local_obs / next_global_state；
    - 按 request_id 收集该请求经历的全部路由跳，待请求完成或丢弃时回填终局奖励；
    - 仅当一条记录同时满足 next_ready 且 outcome_ready 时，完整写入 GPU 回放池。
    """

    def __init__(self, buffer: GPUResidentRoutingBuffer, config=None):
        self.buffer = buffer
        self.config = conf if config is None else config
        self._last_hop_by_agent: Dict[int, Dict[str, Any]] = {}
        self._hops_by_request: Dict[str, List[Dict[str, Any]]] = {}
        self.episode_rewards: List[float] = []

    def reset_episode(self) -> None:
        self._last_hop_by_agent.clear()
        self._hops_by_request.clear()
        self.episode_rewards.clear()

    def _try_commit(self, rec: Dict[str, Any]) -> None:
        if rec["committed"] or not (rec["next_ready"] and rec["outcome_ready"]):
            return
        rec["committed"] = True
        self.buffer.push(
            local_obs=rec["local_obs"],
            global_state=rec["global_state"],
            agent_idx=rec["agent_idx"],
            mask=rec["action_mask"],
            action=rec["action"],
            reward=rec["reward"],
            next_local_obs=rec["next_local_obs"],
            next_global_state=rec["next_global_state"],
            next_mask=rec["next_mask"],
            done=rec["done"],
        )

    def record_hop(
        self,
        request_id: str,
        agent_idx: int,
        local_obs: np.ndarray,
        global_state: np.ndarray,
        action_mask: np.ndarray,
        action: int,
        is_forward: bool,
        hop_num: int,
        hop_latency_s: float,
    ) -> None:
        """记录一次路由决策，并自动闭合该智能体上一条决策的 next_state。"""
        lo_copy = np.array(local_obs, dtype=np.float32, copy=True)
        gs_copy = np.array(global_state, dtype=np.float32, copy=True)
        mk_copy = np.array(action_mask, dtype=np.float32, copy=True)

        prev = self._last_hop_by_agent.get(agent_idx)
        if prev is not None and not prev["next_ready"]:
            prev["next_local_obs"] = lo_copy
            prev["next_global_state"] = gs_copy
            prev["next_mask"] = mk_copy
            prev["done"] = False
            prev["next_ready"] = True
            self._try_commit(prev)

        rec = {
            "request_id": str(request_id),
            "agent_idx": int(agent_idx),
            "local_obs": lo_copy,
            "global_state": gs_copy,
            "action_mask": mk_copy,
            "action": int(action),
            "is_forward": bool(is_forward),
            "hop_num": int(hop_num),
            "hop_latency_s": float(hop_latency_s),
            "next_ready": False,
            "next_local_obs": None,
            "next_global_state": None,
            "next_mask": None,
            "done": False,
            "outcome_ready": False,
            "reward": 0.0,
            "committed": False,
        }
        self._last_hop_by_agent[agent_idx] = rec
        self._hops_by_request.setdefault(str(request_id), []).append(rec)

    def resolve_outcomes(self, outcome_events: List[Dict[str, Any]]) -> int:
        """消费环境上报的请求终局事件，向对应请求整条路由链回填奖励。"""
        resolved_hops = 0
        for ev in outcome_events:
            req_id = str(ev["request_id"])
            hops = self._hops_by_request.pop(req_id, None)
            if not hops:
                continue
            for rec in hops:
                reward = compute_routing_reward(ev, rec, self.config)
                rec["reward"] = reward
                rec["outcome_ready"] = True
                self.episode_rewards.append(reward)
                self._try_commit(rec)
                resolved_hops += 1
        return resolved_hops

    def finalize_episode(self) -> float:
        """回合结束时闭合各智能体最后一步（有限请求数截断置 done=False 保留 bootstrap）并清理记录。"""
        # 1. 兜底处理未收到终局事件的残余请求（软违约无丢弃模式下理论上为空）
        fallback_ev = {"status": "UNFINISHED"}
        for req_id in list(self._hops_by_request.keys()):
            for rec in self._hops_by_request.pop(req_id):
                reward = compute_routing_reward(fallback_ev, rec, self.config)
                rec["reward"] = reward
                rec["outcome_ready"] = True
                self.episode_rewards.append(reward)
                self._try_commit(rec)

        # 2. 闭合每个智能体的最后一次路由决策（人为截断，不置 done=True 避免 Critic TD 悬崖）
        for rec in self._last_hop_by_agent.values():
            if not rec["next_ready"]:
                rec["next_local_obs"] = rec["local_obs"]
                rec["next_global_state"] = rec["global_state"]
                rec["next_mask"] = rec["action_mask"]
                rec["done"] = False
                rec["next_ready"] = True
                self._try_commit(rec)

        mean_r = float(np.mean(self.episode_rewards)) if self.episode_rewards else 0.0
        self._last_hop_by_agent.clear()
        return mean_r


class MASACRouter:
    """
    节点间 MASAC 基线路由器：
    - 分散执行：仅依赖本节点局部观测与到其他节点的通信时延，节点间零通信；
    - 集中训练：利用环境提供的全网全局状态训练共享集中式双 Q Critic；
    - 与下层 node_scheduler 完全解耦，可任意配对运行。
    """

    def __init__(
        self,
        env,
        config=None,
        device: Optional[torch.device] = None,
        training: bool = True,
        seed: Optional[int] = None,
    ):
        self.config = conf if config is None else config
        self.device = (
            resolve_device(getattr(self.config, "MASAC_DEVICE", "auto")) if device is None else device
        )
        self.training = bool(training)
        self.rng = np.random.default_rng(self.config.SEED if seed is None else seed)

        self.agent = MASACAgent(
            local_obs_dim=env.local_obs_dim,
            global_state_dim=env.global_state_dim,
            num_agents=env.num_edge_nodes,
            action_dim=env.action_dim,
            config=self.config,
            device=self.device,
        )
        self.buffer = GPUResidentRoutingBuffer(
            capacity=int(self.config.MASAC_REPLAY_CAPACITY),
            local_obs_dim=env.local_obs_dim,
            global_state_dim=env.global_state_dim,
            action_dim=env.action_dim,
            device=self.device,
            staging_flush_size=int(self.config.MASAC_STAGING_FLUSH_SIZE),
        )
        self.tracker = PendingRouteTracker(self.buffer, config=self.config)

        self.total_decision_steps: int = 0
        self.last_update_metrics: Dict[str, float] = dict(self.agent._last_metrics)

    def set_train_mode(self, training: bool) -> None:
        self.training = bool(training)

    def select_action(self, env, agent_id: str, obs_dict: Dict[str, np.ndarray]) -> int:
        """兼容 env.run_episode(router_policy=...) 的单步路由决策入口。"""
        agent_idx = env.agent_name_mapping[agent_id]
        random_explore = self.training and (
            self.total_decision_steps < int(self.config.MASAC_WARMUP_STEPS)
        )
        return self.agent.select_action(
            agent_idx=agent_idx,
            local_obs=obs_dict["observation"],
            action_mask=obs_dict["action_mask"],
            deterministic=not self.training,
            random_explore=random_explore,
            rng=self.rng,
        )

    def _maybe_train(self) -> None:
        if not self.training:
            return
        if len(self.buffer) < int(self.config.MASAC_LEARNING_STARTS):
            return
        train_every = max(int(self.config.MASAC_TRAIN_EVERY), 1)
        if self.total_decision_steps % train_every == 0:
            self.last_update_metrics = self.agent.update_many(
                buffer=self.buffer,
                batch_size=int(self.config.MASAC_BATCH_SIZE),
                num_updates=int(self.config.MASAC_UPDATES_PER_TRAIN),
            )

    def run_episode(
        self,
        env,
        episode_idx: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """在 PettingZoo AECEnv 循环中跑完一个完整回合，训练模式下自动收集多跳经验并集中更新 GPU。"""
        self.tracker.reset_episode()
        options = {"episode_idx": episode_idx} if episode_idx is not None else None
        env.reset(seed=seed, options=options)

        for agent_id in env.agent_iter():
            obs_dict, _, termination, truncation, _ = env.last()
            if termination or truncation:
                env.step(None)
                continue

            action = self.select_action(env, agent_id, obs_dict)

            if self.training and env.current_request is not None:
                req = env.current_request
                agent_idx = env.agent_name_mapping[agent_id]
                target_node_id = env.action_to_node_id[action]
                is_forward = target_node_id != agent_id
                hop_num = req.routing_hop_count + (1 if is_forward else 0)
                hop_latency = env.get_edge_latency(agent_id, target_node_id) if is_forward else 0.0
                global_state = env.state()

                self.tracker.record_hop(
                    request_id=req.request_id,
                    agent_idx=agent_idx,
                    local_obs=obs_dict["observation"],
                    global_state=global_state,
                    action_mask=obs_dict["action_mask"],
                    action=action,
                    is_forward=is_forward,
                    hop_num=hop_num,
                    hop_latency_s=hop_latency,
                )
                self.total_decision_steps += 1

            env.step(action)

            if self.training:
                outcomes = env.pop_outcome_events()
                if outcomes:
                    self.tracker.resolve_outcomes(outcomes)
                self._maybe_train()

        # 回合结束：消费残余终局事件、闭合末步转移并做回合末集中 GPU 更新
        mean_reward = 0.0
        if self.training:
            outcomes = env.pop_outcome_events()
            if outcomes:
                self.tracker.resolve_outcomes(outcomes)
            mean_reward = self.tracker.finalize_episode()
            self.buffer.flush_to_device()

            end_updates = int(getattr(self.config, "MASAC_EPISODE_END_UPDATES", 0))
            if end_updates > 0 and self.buffer.size >= int(self.config.MASAC_LEARNING_STARTS):
                self.last_update_metrics = self.agent.update_many(
                    buffer=self.buffer,
                    batch_size=int(self.config.MASAC_BATCH_SIZE),
                    num_updates=end_updates,
                )

        metrics = env.get_episode_metrics()
        metrics["mean_routing_reward"] = mean_reward
        metrics["buffer_size"] = int(self.buffer.size)
        metrics.update(self.last_update_metrics)
        return metrics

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
    ) -> "MASACRouter":
        router = cls(
            env=env,
            config=config,
            device=device,
            training=not deterministic,
        )
        router.agent.load(checkpoint_path, load_optimizer=False)
        return router
