"""节点间 MASAC 路由器适配器：全网合作式 Semi-MDP 因果追踪、连续时间折扣与 1x 多跳守恒结算。"""
import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch

import config as conf
from environment.edge_llm_env import compute_routing_hop_cost, compute_routing_qos_reward
from environment.request import Request
from edge_router.masac.masac_agent import GPUResidentRoutingBuffer, MASACAgent
from node_scheduler.sac.sac_agent import resolve_device


def compute_routing_reward(
    outcome_event: Dict[str, Any],
    hop_record: Dict[str, Any],
    config=None,
    include_qos: bool = True,
) -> float:
    """
    计算单跳跨边缘路由动作的综合软违约奖励（复用 EdgeLLMEnv 单一真源奖励函数）：
    - 终局服务质量项（仅在最终落位跳 include_qos=True 时结算一次，多跳中间转发跳通过全局合作链 TD 自然折现继承，
      确保全路径总回报严格 1x 守恒、零重复计奖）；
    - 本跳转发开销项：若选择转发至其他节点，扣除基础转发成本、传输时延惩罚及多跳递增惩罚。
    """
    reward = compute_routing_qos_reward(outcome_event, config=config) if include_qos else 0.0
    if hop_record["is_forward"]:
        reward -= compute_routing_hop_cost(
            is_forward=True,
            hop_num=int(hop_record["hop_num"]),
            hop_latency_s=float(hop_record["hop_latency_s"]),
            config=config,
        )
    return float(reward)


class PendingRouteTracker:
    """
    全网时间线合作式 Semi-MDP 路由因果追踪器（支持单跳、多跳及循环调度）：
    - 按全网全局事件时间线串接任意相邻两次决策 (k -> k+1)，记录 next_agent_idx 与连续时间折扣
      eff_gamma = exp(-dt / tau_gamma)，彻底内化跨节点拥塞外部性并统一高低负载节点时间尺度；
    - 按 request_id 收集该请求经历的全部路由跳，待请求完成时仅向最终落位跳结算 1 次终局 QoS，
      中间转发跳仅承担本跳 hop_cost，保证严格 1x 回报守恒；
    - 仅当一条记录同时满足 next_ready 且 outcome_ready 时，完整写入 GPU 回放池。
    """

    def __init__(self, buffer: GPUResidentRoutingBuffer, config=None):
        self.buffer = buffer
        self.config = conf if config is None else config
        self._last_global_hop: Optional[Dict[str, Any]] = None
        self._hops_by_request: Dict[str, List[Dict[str, Any]]] = {}
        self.episode_rewards: List[float] = []

    def reset_episode(self) -> None:
        self._last_global_hop = None
        self._hops_by_request.clear()
        self.episode_rewards.clear()

    def _compute_eff_gamma(self, dt: float) -> float:
        horizon_s = getattr(self.config, "MASAC_DISCOUNT_HORIZON_S", 0.5)
        if horizon_s is None or float(horizon_s) <= 0.0:
            return float(getattr(self.config, "MASAC_GAMMA", 0.90))
        return float(math.exp(-max(float(dt), 0.0) / float(horizon_s)))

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
            next_agent_idx=rec["next_agent_idx"],
            next_mask=rec["next_mask"],
            eff_gamma=rec["eff_gamma"],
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
        decision_time: float = 0.0,
    ) -> None:
        """记录一次全局路由决策，并沿全网时间线闭合上一条全局决策的 next_state 与连续时间折扣。"""
        lo_copy = np.array(local_obs, dtype=np.float32, copy=True)
        gs_copy = np.array(global_state, dtype=np.float32, copy=True)
        mk_copy = np.array(action_mask, dtype=np.float32, copy=True)
        now_f = float(decision_time)

        prev = self._last_global_hop
        if prev is not None and not prev["next_ready"]:
            dt = max(now_f - float(prev["decision_time"]), 0.0)
            prev["next_local_obs"] = lo_copy
            prev["next_global_state"] = gs_copy
            prev["next_agent_idx"] = int(agent_idx)
            prev["next_mask"] = mk_copy
            prev["eff_gamma"] = self._compute_eff_gamma(dt)
            prev["done"] = False
            prev["next_ready"] = True
            self._try_commit(prev)

        rec = {
            "request_id": str(request_id),
            "agent_idx": int(agent_idx),
            "decision_time": now_f,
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
            "next_agent_idx": int(agent_idx),
            "next_mask": None,
            "eff_gamma": self._compute_eff_gamma(0.0),
            "done": False,
            "outcome_ready": False,
            "reward": 0.0,
            "committed": False,
        }
        self._last_global_hop = rec
        self._hops_by_request.setdefault(str(request_id), []).append(rec)

    def resolve_outcomes(self, outcome_events: List[Dict[str, Any]]) -> int:
        """消费环境上报的请求终局事件：中间转发跳仅扣 hop_cost，最终落位跳唯一一次结算终局 QoS。"""
        resolved_hops = 0
        for ev in outcome_events:
            req_id = str(ev["request_id"])
            hops = self._hops_by_request.pop(req_id, None)
            if not hops:
                continue
            last_idx = len(hops) - 1
            for idx, rec in enumerate(hops):
                reward = compute_routing_reward(
                    ev, rec, self.config, include_qos=(idx == last_idx)
                )
                rec["reward"] = reward
                rec["outcome_ready"] = True
                self.episode_rewards.append(reward)
                self._try_commit(rec)
                resolved_hops += 1
        return resolved_hops

    def finalize_episode(self, end_time: Optional[float] = None) -> float:
        """回合结束时闭合残余请求与全网最后一步决策（保留连续时间自然衰减 bootstrap）并清理记录。"""
        # 1. 兜底处理未收到终局事件的残余请求（软违约无丢弃模式下理论上为空）
        fallback_ev = {"status": "UNFINISHED"}
        for req_id in list(self._hops_by_request.keys()):
            hops = self._hops_by_request.pop(req_id)
            last_idx = len(hops) - 1
            for idx, rec in enumerate(hops):
                reward = compute_routing_reward(
                    fallback_ev, rec, self.config, include_qos=(idx == last_idx)
                )
                rec["reward"] = reward
                rec["outcome_ready"] = True
                self.episode_rewards.append(reward)
                self._try_commit(rec)

        # 2. 闭合全网最后一次路由决策（人为有限请求数截断不置 done=True，按回合尾余时间自然衰减）
        rec = self._last_global_hop
        if rec is not None and not rec["next_ready"]:
            dt = (
                max(float(end_time) - float(rec["decision_time"]), 0.0)
                if end_time is not None
                else 0.0
            )
            rec["next_local_obs"] = rec["local_obs"]
            rec["next_global_state"] = rec["global_state"]
            rec["next_agent_idx"] = rec["agent_idx"]
            rec["next_mask"] = rec["action_mask"]
            rec["eff_gamma"] = self._compute_eff_gamma(dt)
            rec["done"] = False
            rec["next_ready"] = True
            self._try_commit(rec)

        mean_r = float(np.mean(self.episode_rewards)) if self.episode_rewards else 0.0
        self._last_global_hop = None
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
        deterministic: Optional[bool] = None,
        eval_temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ):
        self.config = conf if config is None else config
        self.device = (
            resolve_device(getattr(self.config, "MASAC_DEVICE", "auto")) if device is None else device
        )
        self.training = bool(training)
        self.deterministic: bool = (
            bool(getattr(self.config, "MASAC_EVAL_DETERMINISTIC", False))
            if deterministic is None
            else bool(deterministic)
        )
        self.eval_temperature: float = (
            float(getattr(self.config, "MASAC_EVAL_TEMPERATURE", 1.0))
            if eval_temperature is None
            else float(eval_temperature)
        )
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

    def set_eval_mode(
        self,
        deterministic: Optional[bool] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        """切换为冻结评估模式（与是否使用 argmax 解绑），并可重置采样随机种子以保证评估复现。"""
        self.training = False
        if deterministic is not None:
            self.deterministic = bool(deterministic)
        if temperature is not None:
            self.eval_temperature = float(temperature)
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))

    def select_action(self, env, agent_id: str, obs_dict: Dict[str, np.ndarray]) -> int:
        """兼容 env.run_episode(router_policy=...) 的单步路由决策入口。"""
        agent_idx = env.agent_name_mapping[agent_id]
        random_explore = self.training and (
            self.total_decision_steps < int(self.config.MASAC_WARMUP_STEPS)
        )
        use_deterministic = False if self.training else self.deterministic
        temperature = 1.0 if self.training else self.eval_temperature
        return self.agent.select_action(
            agent_idx=agent_idx,
            local_obs=obs_dict["observation"],
            action_mask=obs_dict["action_mask"],
            deterministic=use_deterministic,
            temperature=temperature,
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
                    decision_time=env.current_time,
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
            mean_reward = self.tracker.finalize_episode(end_time=env.current_time)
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
        deterministic: Optional[bool] = None,
        eval_temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> "MASACRouter":
        """加载已训练权重进入冻结评估/部署模式（training 恒为 False，与随机/确定性采样独立控制）。"""
        router = cls(
            env=env,
            config=config,
            device=device,
            training=False,
            deterministic=deterministic,
            eval_temperature=eval_temperature,
            seed=seed,
        )
        router.agent.load(checkpoint_path, load_optimizer=False)
        return router
