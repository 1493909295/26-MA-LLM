"""CTDE 离散 MASAC 核心算法：参数共享局部 Actor、集中式全局双 Q Critic 与 GPU 常驻回放池。"""
import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from node_scheduler.sac.sac_agent import resolve_device


class SharedDiscreteActor(nn.Module):
    """
    参数共享离散策略网络（分散执行）：
    仅接收本节点局部观测 o_i（含本节点状态、链路时延与本节点自身历史外发记录）与节点身份 one-hot e_i，
    不含任何其他节点队列负载或节点间通信信息。
    """

    def __init__(
        self,
        local_obs_dim: int,
        num_agents: int,
        action_dim: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_agents = int(num_agents)
        self.action_dim = int(action_dim)
        self.net = nn.Sequential(
            nn.Linear(local_obs_dim + num_agents, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(
        self,
        local_obs: torch.Tensor,
        agent_onehot: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([local_obs, agent_onehot], dim=-1)
        raw_logits = self.net(x)
        valid = action_mask > 0.5
        masked_logits = raw_logits.masked_fill(~valid, -1e9)
        probs = F.softmax(masked_logits, dim=-1)
        probs = probs * valid.float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_probs = torch.log(probs.clamp(min=1e-8)) * valid.float()
        return probs, log_probs

    @torch.no_grad()
    def sample_single(
        self,
        local_obs: torch.Tensor,
        agent_onehot: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        x = torch.cat([local_obs, agent_onehot], dim=-1)
        raw_logits = self.net(x)
        valid = action_mask > 0.5
        if deterministic:
            masked_logits = raw_logits.masked_fill(~valid, -1e9)
            return int(torch.argmax(masked_logits[0]).item())

        temp = max(float(temperature), 1e-4)
        scaled_logits = (raw_logits / temp).masked_fill(~valid, -1e9)
        probs = F.softmax(scaled_logits, dim=-1) * valid.float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        if rng is not None:
            p = probs[0].detach().cpu().numpy().astype(np.float64)
            p_sum = float(p.sum())
            if p_sum > 0.0 and np.isfinite(p_sum):
                p = p / p_sum
                return int(rng.choice(len(p), p=p))
        return int(torch.multinomial(probs[0], num_samples=1).item())


class GlobalTwinQNet(nn.Module):
    """
    CTDE 集中式全局双 Q Critic：
    训练阶段输入全网全局状态 S 与发起决策的节点身份 one-hot，并行输出所有离散动作的 (Q1, Q2)。
    """

    def __init__(
        self,
        global_state_dim: int,
        num_agents: int,
        action_dim: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        in_dim = global_state_dim + num_agents
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(
        self, global_state: torch.Tensor, agent_onehot: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([global_state, agent_onehot], dim=-1)
        return self.q1(x), self.q2(x)


class GPUResidentRoutingBuffer:
    """
    常驻 GPU 的路由经验回放池 + CPU 暂存批：
    - 写入先在 CPU 暂存，凑够 staging_flush_size 后一次性异步搬入 GPU；
    - 采样直接在 GPU 上索引切片，消除训练期高频 H2D 拷贝。
    """

    def __init__(
        self,
        capacity: int,
        local_obs_dim: int,
        global_state_dim: int,
        action_dim: int,
        device: torch.device,
        staging_flush_size: int = 64,
    ):
        self.capacity = int(capacity)
        self.device = device
        self.staging_flush_size = max(int(staging_flush_size), 1)
        self.ptr = 0
        self.size = 0

        self.local_obs = torch.empty((self.capacity, local_obs_dim), dtype=torch.float32, device=device)
        self.global_state = torch.empty((self.capacity, global_state_dim), dtype=torch.float32, device=device)
        self.agent_idx = torch.empty((self.capacity,), dtype=torch.long, device=device)
        self.mask = torch.empty((self.capacity, action_dim), dtype=torch.float32, device=device)
        self.action = torch.empty((self.capacity,), dtype=torch.long, device=device)
        self.reward = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.next_local_obs = torch.empty((self.capacity, local_obs_dim), dtype=torch.float32, device=device)
        self.next_global_state = torch.empty(
            (self.capacity, global_state_dim), dtype=torch.float32, device=device
        )
        self.next_agent_idx = torch.empty((self.capacity,), dtype=torch.long, device=device)
        self.next_mask = torch.empty((self.capacity, action_dim), dtype=torch.float32, device=device)
        self.eff_gamma = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.done = torch.empty((self.capacity,), dtype=torch.float32, device=device)

        self._staging: List[Tuple] = []

    def push(
        self,
        local_obs: np.ndarray,
        global_state: np.ndarray,
        agent_idx: int,
        mask: np.ndarray,
        action: int,
        reward: float,
        next_local_obs: np.ndarray,
        next_global_state: np.ndarray,
        next_agent_idx: int,
        next_mask: np.ndarray,
        eff_gamma: float,
        done: bool,
    ) -> None:
        self._staging.append(
            (
                local_obs,
                global_state,
                int(agent_idx),
                mask,
                int(action),
                float(reward),
                next_local_obs,
                next_global_state,
                int(next_agent_idx),
                next_mask,
                float(eff_gamma),
                1.0 if done else 0.0,
            )
        )
        if len(self._staging) >= self.staging_flush_size:
            self.flush_to_device()

    def flush_to_device(self) -> None:
        """将 CPU 暂存批一次性打包并异步搬运至 GPU 常驻张量池。"""
        if not self._staging:
            return
        n = len(self._staging)
        cols = list(zip(*self._staging))
        self._staging.clear()

        nb = self.device.type == "cuda"
        lo_t = torch.from_numpy(np.asarray(cols[0], dtype=np.float32)).to(self.device, non_blocking=nb)
        gs_t = torch.from_numpy(np.asarray(cols[1], dtype=np.float32)).to(self.device, non_blocking=nb)
        ai_t = torch.tensor(cols[2], dtype=torch.long).to(self.device, non_blocking=nb)
        mk_t = torch.from_numpy(np.asarray(cols[3], dtype=np.float32)).to(self.device, non_blocking=nb)
        ac_t = torch.tensor(cols[4], dtype=torch.long).to(self.device, non_blocking=nb)
        rw_t = torch.tensor(cols[5], dtype=torch.float32).to(self.device, non_blocking=nb)
        nlo_t = torch.from_numpy(np.asarray(cols[6], dtype=np.float32)).to(self.device, non_blocking=nb)
        ngs_t = torch.from_numpy(np.asarray(cols[7], dtype=np.float32)).to(self.device, non_blocking=nb)
        nai_t = torch.tensor(cols[8], dtype=torch.long).to(self.device, non_blocking=nb)
        nmk_t = torch.from_numpy(np.asarray(cols[9], dtype=np.float32)).to(self.device, non_blocking=nb)
        eg_t = torch.tensor(cols[10], dtype=torch.float32).to(self.device, non_blocking=nb)
        dn_t = torch.tensor(cols[11], dtype=torch.float32).to(self.device, non_blocking=nb)

        if n >= self.capacity:
            off = n - self.capacity
            self.local_obs.copy_(lo_t[off:])
            self.global_state.copy_(gs_t[off:])
            self.agent_idx.copy_(ai_t[off:])
            self.mask.copy_(mk_t[off:])
            self.action.copy_(ac_t[off:])
            self.reward.copy_(rw_t[off:])
            self.next_local_obs.copy_(nlo_t[off:])
            self.next_global_state.copy_(ngs_t[off:])
            self.next_agent_idx.copy_(nai_t[off:])
            self.next_mask.copy_(nmk_t[off:])
            self.eff_gamma.copy_(eg_t[off:])
            self.done.copy_(dn_t[off:])
            self.ptr = 0
            self.size = self.capacity
            return

        end = self.ptr + n
        if end <= self.capacity:
            s = slice(self.ptr, end)
            self.local_obs[s] = lo_t
            self.global_state[s] = gs_t
            self.agent_idx[s] = ai_t
            self.mask[s] = mk_t
            self.action[s] = ac_t
            self.reward[s] = rw_t
            self.next_local_obs[s] = nlo_t
            self.next_global_state[s] = ngs_t
            self.next_agent_idx[s] = nai_t
            self.next_mask[s] = nmk_t
            self.eff_gamma[s] = eg_t
            self.done[s] = dn_t
        else:
            first = self.capacity - self.ptr
            second = n - first
            s1, s2 = slice(self.ptr, self.capacity), slice(0, second)
            self.local_obs[s1], self.local_obs[s2] = lo_t[:first], lo_t[first:]
            self.global_state[s1], self.global_state[s2] = gs_t[:first], gs_t[first:]
            self.agent_idx[s1], self.agent_idx[s2] = ai_t[:first], ai_t[first:]
            self.mask[s1], self.mask[s2] = mk_t[:first], mk_t[first:]
            self.action[s1], self.action[s2] = ac_t[:first], ac_t[first:]
            self.reward[s1], self.reward[s2] = rw_t[:first], rw_t[first:]
            self.next_local_obs[s1], self.next_local_obs[s2] = nlo_t[:first], nlo_t[first:]
            self.next_global_state[s1], self.next_global_state[s2] = ngs_t[:first], ngs_t[first:]
            self.next_agent_idx[s1], self.next_agent_idx[s2] = nai_t[:first], nai_t[first:]
            self.next_mask[s1], self.next_mask[s2] = nmk_t[:first], nmk_t[first:]
            self.eff_gamma[s1], self.eff_gamma[s2] = eg_t[:first], eg_t[first:]
            self.done[s1], self.done[s2] = dn_t[:first], dn_t[first:]

        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """纯设备端随机采样，训练阶段 0 次主机-设备拷贝。"""
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.local_obs[idx],
            self.global_state[idx],
            self.agent_idx[idx],
            self.mask[idx],
            self.action[idx],
            self.reward[idx],
            self.next_local_obs[idx],
            self.next_global_state[idx],
            self.next_agent_idx[idx],
            self.next_mask[idx],
            self.eff_gamma[idx],
            self.done[idx],
        )

    def __len__(self) -> int:
        return self.size + len(self._staging)


class MASACAgent:
    """CTDE 参数共享离散 MASAC 智能体：支持 CPU 轻量推理副本与 GPU 集中多步更新。"""

    def __init__(
        self,
        local_obs_dim: int,
        global_state_dim: int,
        num_agents: int,
        action_dim: int,
        config,
        device: Optional[torch.device] = None,
    ):
        self.local_obs_dim = int(local_obs_dim)
        self.global_state_dim = int(global_state_dim)
        self.num_agents = int(num_agents)
        self.action_dim = int(action_dim)
        self.config = config
        self.device = resolve_device(getattr(config, "MASAC_DEVICE", "auto")) if device is None else device

        hidden_dim = int(config.MASAC_HIDDEN_DIM)
        self.actor = SharedDiscreteActor(
            self.local_obs_dim, self.num_agents, self.action_dim, hidden_dim
        ).to(self.device)
        self.critic = GlobalTwinQNet(
            self.global_state_dim, self.num_agents, self.action_dim, hidden_dim
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        # CPU 轻量推理副本：消除事件仿真单步推理时的 CPU↔GPU 同步乒乓
        self.use_cpu_inference_sync = (
            bool(getattr(config, "MASAC_USE_CPU_INFERENCE_SYNC", True)) and self.device.type != "cpu"
        )
        if self.use_cpu_inference_sync:
            self.inference_actor = copy.deepcopy(self.actor).to(torch.device("cpu"))
            self.inference_actor.eval()
        else:
            self.inference_actor = self.actor

        # 预构建 one-hot 查找表，避免单步推理时重复构造张量
        infer_dev = torch.device("cpu") if self.use_cpu_inference_sync else self.device
        self._infer_agent_eye = torch.eye(self.num_agents, dtype=torch.float32, device=infer_dev)
        self._train_agent_eye = torch.eye(self.num_agents, dtype=torch.float32, device=self.device)

        self.log_alpha = torch.tensor(
            math.log(max(float(config.MASAC_INIT_ALPHA), 1e-6)),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(config.MASAC_ACTOR_LR))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(config.MASAC_CRITIC_LR))
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=float(config.MASAC_ALPHA_LR))

        self.gamma = float(config.MASAC_GAMMA)
        self.tau = float(config.MASAC_TAU)
        self.max_grad_norm = float(config.MASAC_MAX_GRAD_NORM)
        self.policy_update_interval = max(int(config.MASAC_POLICY_UPDATE_INTERVAL), 1)
        self.target_entropy_ratio = float(config.MASAC_TARGET_ENTROPY_RATIO)

        self.use_amp = bool(getattr(config, "MASAC_USE_AMP", False)) and self.device.type == "cuda"
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=self.use_amp) if self.device.type == "cuda" else None
        )

        self.total_updates = 0
        self._last_metrics: Dict[str, float] = {
            "critic_loss": 0.0,
            "actor_loss": 0.0,
            "alpha": float(config.MASAC_INIT_ALPHA),
            "entropy": 0.0,
        }

    def sync_inference_actor(self) -> None:
        """GPU 集中更新完毕后，一次性同步共享 Actor 权重至 CPU 推理副本。"""
        if self.use_cpu_inference_sync:
            with torch.no_grad():
                for p_cpu, p_gpu in zip(self.inference_actor.parameters(), self.actor.parameters()):
                    p_cpu.copy_(p_gpu, non_blocking=False)

    def select_action(
        self,
        agent_idx: int,
        local_obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
        temperature: float = 1.0,
        random_explore: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """分散执行：仅使用本节点局部观测与动作掩码采样目标边缘节点（支持可复现随机分流与温度缩放）。"""
        if random_explore:
            valid = np.flatnonzero(action_mask > 0.5)
            gen = np.random.default_rng() if rng is None else rng
            return int(gen.choice(valid))

        infer_dev = torch.device("cpu") if self.use_cpu_inference_sync else self.device
        obs_t = torch.from_numpy(np.asarray(local_obs, dtype=np.float32)).unsqueeze(0).to(infer_dev)
        mask_t = torch.from_numpy(np.asarray(action_mask, dtype=np.float32)).unsqueeze(0).to(infer_dev)
        onehot_t = self._infer_agent_eye[int(agent_idx)].unsqueeze(0)
        return self.inference_actor.sample_single(
            obs_t,
            onehot_t,
            mask_t,
            deterministic=deterministic,
            temperature=temperature,
            rng=rng,
        )

    def update_many(
        self, buffer: GPUResidentRoutingBuffer, batch_size: int, num_updates: int
    ) -> Dict[str, float]:
        """集中式多步大 Batch GPU 更新：Critic 看全局状态，Actor 仅看局部观测，延迟标量同步。"""
        buffer.flush_to_device()
        if buffer.size < batch_size or num_updates <= 0:
            return dict(self._last_metrics)

        self.actor.train()
        self.critic.train()

        acc_q_loss = torch.zeros((), device=self.device)
        acc_pi_loss = torch.zeros((), device=self.device)
        acc_ent = torch.zeros((), device=self.device)
        pi_updates = 0

        for _ in range(int(num_updates)):
            self.total_updates += 1
            lo, gs, a_idx, mask, act, rew, n_lo, n_gs, n_a_idx, n_mask, eff_gamma, done = (
                buffer.sample(batch_size)
            )
            agent_oh = self._train_agent_eye[a_idx]
            next_agent_oh = self._train_agent_eye[n_a_idx]
            alpha = self.log_alpha.exp().detach()

            # 1. 全网合作式 Semi-MDP 离散 SAC 解析期望 TD 目标与全局 Twin Critic 更新
            with torch.no_grad():
                n_probs, n_log_probs = self.actor(n_lo, next_agent_oh, n_mask)
                tq1, tq2 = self.target_critic(n_gs, next_agent_oh)
                min_tq = torch.minimum(tq1, tq2)
                next_v = (n_probs * (min_tq - alpha * n_log_probs)).sum(dim=-1)
                td_target = rew + eff_gamma * (1.0 - done) * next_v

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                q1_all, q2_all = self.critic(gs, agent_oh)
                q1_taken = q1_all.gather(1, act.unsqueeze(1)).squeeze(1)
                q2_taken = q2_all.gather(1, act.unsqueeze(1)).squeeze(1)
                critic_loss = F.mse_loss(q1_taken, td_target) + F.mse_loss(q2_taken, td_target)

            self.critic_opt.zero_grad(set_to_none=True)
            if self.use_amp and self.scaler is not None:
                self.scaler.scale(critic_loss).backward()
                self.scaler.unscale_(self.critic_opt)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.scaler.step(self.critic_opt)
            else:
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_opt.step()

            acc_q_loss = acc_q_loss + critic_loss.detach()

            # 2. 按间隔更新局部 Actor 与离散熵温度 alpha
            if self.total_updates % self.policy_update_interval == 0:
                pi_updates += 1
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    probs, log_probs = self.actor(lo, agent_oh, mask)
                    with torch.no_grad():
                        q1_cur, q2_cur = self.critic(gs, agent_oh)
                        min_q = torch.minimum(q1_cur, q2_cur)
                    actor_loss = (probs * (alpha * log_probs - min_q)).sum(dim=-1).mean()

                self.actor_opt.zero_grad(set_to_none=True)
                if self.use_amp and self.scaler is not None:
                    self.scaler.scale(actor_loss).backward()
                    self.scaler.unscale_(self.actor_opt)
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    self.scaler.step(self.actor_opt)
                else:
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    self.actor_opt.step()

                # 自适应调节熵温度（按每条样本的合法动作数动态设定目标熵）
                ent = -(probs.detach() * log_probs.detach()).sum(dim=-1)
                target_ent = self.target_entropy_ratio * torch.log(mask.sum(dim=-1).clamp(min=1.0))
                alpha_loss = (self.log_alpha * (ent - target_ent)).mean()
                self.alpha_opt.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.alpha_opt.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(-6.0, 2.0)

                acc_pi_loss = acc_pi_loss + actor_loss.detach()
                acc_ent = acc_ent + ent.mean()

            if self.use_amp and self.scaler is not None:
                self.scaler.update()

            # 3. 软更新目标 Critic
            with torch.no_grad():
                for p_t, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                    p_t.lerp_(p, self.tau)

        self.sync_inference_actor()
        self._last_metrics = {
            "critic_loss": float((acc_q_loss / float(num_updates)).item()),
            "actor_loss": (
                float((acc_pi_loss / float(pi_updates)).item())
                if pi_updates > 0
                else self._last_metrics["actor_loss"]
            ),
            "alpha": float(self.log_alpha.exp().item()),
            "entropy": (
                float((acc_ent / float(pi_updates)).item())
                if pi_updates > 0
                else self._last_metrics["entropy"]
            ),
        }
        return dict(self._last_metrics)

    def save(self, path: str, extra_meta: Optional[Dict] = None) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "local_obs_dim": self.local_obs_dim,
            "global_state_dim": self.global_state_dim,
            "num_agents": self.num_agents,
            "action_dim": self.action_dim,
            "hidden_dim": int(self.config.MASAC_HIDDEN_DIM),
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "target_critic_state_dict": self.target_critic.state_dict(),
            "actor_opt_state_dict": self.actor_opt.state_dict(),
            "critic_opt_state_dict": self.critic_opt.state_dict(),
            "log_alpha": float(self.log_alpha.item()),
            "total_updates": self.total_updates,
            "extra_meta": extra_meta or {},
        }
        torch.save(payload, save_path)

    def load(self, path: str, load_optimizer: bool = False) -> Dict:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor_state_dict"])
        self.critic.load_state_dict(ckpt["critic_state_dict"])
        self.target_critic.load_state_dict(ckpt["target_critic_state_dict"])
        with torch.no_grad():
            self.log_alpha.fill_(float(ckpt.get("log_alpha", math.log(0.2))))
        self.total_updates = int(ckpt.get("total_updates", 0))
        if load_optimizer and "actor_opt_state_dict" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_opt_state_dict"])
            self.critic_opt.load_state_dict(ckpt["critic_opt_state_dict"])
        self.sync_inference_actor()
        return ckpt.get("extra_meta", {})
