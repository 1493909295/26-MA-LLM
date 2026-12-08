"""混合动作 SAC 核心算法、逐实例共享网络与 GPU 常驻经验回放池。"""
import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def resolve_device(device_cfg: str = "auto") -> torch.device:
    """跨平台/跨服务器设备解析：优先选择可用 CUDA GPU，不可用时安全回退至 CPU。"""
    req = str(device_cfg).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif req.startswith("cuda"):
        if torch.cuda.is_available():
            try:
                device = torch.device(req)
                _ = torch.cuda.get_device_properties(device)
            except Exception:
                device = torch.device("cuda:0")
        else:
            print(f"[提示] 请求设备 {device_cfg} 不可用，自动回退至 CPU。")
            device = torch.device("cpu")
    else:
        device = torch.device(req)

    # 在 NVIDIA Ampere/Hopper/Blackwell 等显卡上开启 TF32 加速矩阵乘法
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    return device


class HybridActor(nn.Module):
    """
    分层混合动作策略网络：pi(j, alpha | s) = pi_d(j | s) * pi_c(alpha | s, j)。
    采用逐实例共享编码器，对节点内显卡排列顺序具备置换等变性，泛化至任意随机异构配卡。
    """

    def __init__(
        self,
        context_dim: int,
        inst_feat_dim: int,
        hidden_dim: int = 128,
        min_alpha: float = 1e-3,
        max_alpha: float = 1.0 - 1e-3,
    ):
        super().__init__()
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.alpha_half = 0.5 * (self.max_alpha - self.min_alpha)
        self.alpha_mid = 0.5 * (self.max_alpha + self.min_alpha)
        self.log_alpha_half = math.log(max(self.alpha_half, 1e-8))

        in_dim = context_dim + inst_feat_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        # 对每张实例并行输出：离散选择 logit、连续算力均值 mu、连续算力 log_std
        self.head = nn.Linear(hidden_dim, 3)

    def forward(
        self, context: torch.Tensor, inst_feats: torch.Tensor, inst_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, max_inst, _ = inst_feats.shape
        ctx_expand = context.unsqueeze(1).expand(batch_size, max_inst, -1)
        x = torch.cat([ctx_expand, inst_feats], dim=-1)
        out = self.head(self.encoder(x))

        raw_logits = out[..., 0]
        mu = out[..., 1]
        log_std = torch.clamp(out[..., 2], LOG_STD_MIN, LOG_STD_MAX)

        valid = inst_mask > 0.5
        masked_logits = raw_logits.masked_fill(~valid, -1e9)
        probs = F.softmax(masked_logits, dim=-1)
        # 将无效槽位概率归零后重新归一化，防止数值残差
        probs = probs * valid.float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_probs_d = torch.log(probs.clamp(min=1e-8)) * valid.float()
        return probs, log_probs_d, mu, log_std

    def evaluate_all(
        self,
        context: torch.Tensor,
        inst_feats: torch.Tensor,
        inst_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """重参数化计算全部实例分支的连续算力份额 alpha_j 及其对数概率（含 tanh Jacobian 修正）。"""
        probs, log_probs_d, mu, log_std = self.forward(context, inst_feats, inst_mask)
        std = torch.exp(log_std)
        if deterministic:
            u = mu
        else:
            u = mu + std * torch.randn_like(mu)

        y = torch.tanh(u)
        alpha_all = self.alpha_mid + self.alpha_half * y

        # 高斯对数概率 - tanh 雅可比修正 - 线性缩放修正
        log_prob_gauss = -0.5 * (
            ((u - mu) / (std + 1e-8)).pow(2) + 2.0 * log_std + math.log(2.0 * math.pi)
        )
        log_prob_c_all = log_prob_gauss - torch.log((1.0 - y.pow(2)).clamp(min=1e-6)) - self.log_alpha_half
        valid = (inst_mask > 0.5).float()
        log_prob_c_all = log_prob_c_all * valid
        return probs, log_probs_d, alpha_all, log_prob_c_all

    @torch.no_grad()
    def sample_single(
        self,
        context: torch.Tensor,
        inst_feats: torch.Tensor,
        inst_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[int, float]:
        """单样本分层采样：先按 pi_d 选实例，再取对应分支的连续算力份额 alpha。"""
        probs, _, alpha_all, _ = self.evaluate_all(
            context, inst_feats, inst_mask, deterministic=deterministic
        )
        if deterministic:
            inst_idx = int(torch.argmax(probs[0]).item())
        else:
            inst_idx = int(torch.multinomial(probs[0], num_samples=1).item())
        alpha = float(alpha_all[0, inst_idx].item())
        return inst_idx, alpha


class _SingleHybridQ(nn.Module):
    """单个 Q 网络：融合全局所有实例的聚合摘要与目标实例特征及算力份额，支持单动作与全分支并行估值。"""

    def __init__(self, context_dim: int, inst_feat_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.inst_proj = nn.Sequential(
            nn.Linear(inst_feat_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        branch_in_dim = context_dim + inst_feat_dim + (hidden_dim // 2) + 1
        self.q_mlp = nn.Sequential(
            nn.Linear(branch_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _global_inst_summary(
        self, inst_feats: torch.Tensor, inst_mask: torch.Tensor
    ) -> torch.Tensor:
        proj = self.inst_proj(inst_feats) * inst_mask.unsqueeze(-1)
        denom = inst_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return proj.sum(dim=1) / denom

    def q_all(
        self,
        context: torch.Tensor,
        inst_feats: torch.Tensor,
        inst_mask: torch.Tensor,
        alpha_all: torch.Tensor,
    ) -> torch.Tensor:
        """一次前向并行计算所有实例分支的 Q(s, j, alpha_j)，输出形状 (B, K)。"""
        batch_size, max_inst, _ = inst_feats.shape
        global_sum = self._global_inst_summary(inst_feats, inst_mask)
        ctx_exp = context.unsqueeze(1).expand(batch_size, max_inst, -1)
        sum_exp = global_sum.unsqueeze(1).expand(batch_size, max_inst, -1)
        x = torch.cat([ctx_exp, inst_feats, sum_exp, alpha_all.unsqueeze(-1)], dim=-1)
        return self.q_mlp(x).squeeze(-1)

    def q_taken(
        self,
        context: torch.Tensor,
        inst_feats: torch.Tensor,
        inst_mask: torch.Tensor,
        inst_idx: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        """计算实际执行动作 (inst_idx, alpha) 对应的标量 Q 值，输出形状 (B,)。"""
        global_sum = self._global_inst_summary(inst_feats, inst_mask)
        batch_idx = torch.arange(inst_feats.size(0), device=inst_feats.device)
        chosen_inst = inst_feats[batch_idx, inst_idx]
        x = torch.cat([context, chosen_inst, global_sum, alpha.unsqueeze(-1)], dim=-1)
        return self.q_mlp(x).squeeze(-1)


class TwinHybridQNet(nn.Module):
    """双 Q Critic 网络，缓解价值过估计。"""

    def __init__(self, context_dim: int, inst_feat_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.q1 = _SingleHybridQ(context_dim, inst_feat_dim, hidden_dim)
        self.q2 = _SingleHybridQ(context_dim, inst_feat_dim, hidden_dim)

    def q_all(
        self,
        context: torch.Tensor,
        inst_feats: torch.Tensor,
        inst_mask: torch.Tensor,
        alpha_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.q1.q_all(context, inst_feats, inst_mask, alpha_all),
            self.q2.q_all(context, inst_feats, inst_mask, alpha_all),
        )

    def q_taken(
        self,
        context: torch.Tensor,
        inst_feats: torch.Tensor,
        inst_mask: torch.Tensor,
        inst_idx: torch.Tensor,
        alpha: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.q1.q_taken(context, inst_feats, inst_mask, inst_idx, alpha),
            self.q2.q_taken(context, inst_feats, inst_mask, inst_idx, alpha),
        )


class GPUResidentReplayBuffer:
    """
    常驻目标设备（GPU）的经验回放池 + CPU 暂存批：
    - 写入时先在 CPU 列表暂存，凑够 staging_flush_size 后一次性整块 H2D 搬入 GPU；
    - 采样时直接在 GPU 上索引切片，训练阶段 0 次 CPU↔GPU 拷贝。
    """

    def __init__(
        self,
        capacity: int,
        context_dim: int,
        max_inst: int,
        inst_feat_dim: int,
        device: torch.device,
        staging_flush_size: int = 64,
    ):
        self.capacity = int(capacity)
        self.device = device
        self.staging_flush_size = max(int(staging_flush_size), 1)
        self.ptr = 0
        self.size = 0

        # 预分配 GPU（或 CPU）连续张量，20 万条经验仅占 ~32 MB 显存
        self.ctx = torch.empty((self.capacity, context_dim), dtype=torch.float32, device=device)
        self.inst = torch.empty(
            (self.capacity, max_inst, inst_feat_dim), dtype=torch.float32, device=device
        )
        self.mask = torch.empty((self.capacity, max_inst), dtype=torch.float32, device=device)
        self.action_inst = torch.empty((self.capacity,), dtype=torch.long, device=device)
        self.action_alpha = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.reward = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.next_ctx = torch.empty((self.capacity, context_dim), dtype=torch.float32, device=device)
        self.next_inst = torch.empty(
            (self.capacity, max_inst, inst_feat_dim), dtype=torch.float32, device=device
        )
        self.next_mask = torch.empty((self.capacity, max_inst), dtype=torch.float32, device=device)
        self.done = torch.empty((self.capacity,), dtype=torch.float32, device=device)

        self._staging: List[Tuple] = []

    def push(
        self,
        ctx: np.ndarray,
        inst: np.ndarray,
        mask: np.ndarray,
        action_inst: int,
        action_alpha: float,
        reward: float,
        next_ctx: np.ndarray,
        next_inst: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ) -> None:
        self._staging.append(
            (
                ctx,
                inst,
                mask,
                int(action_inst),
                float(action_alpha),
                float(reward),
                next_ctx,
                next_inst,
                next_mask,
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

        non_block = self.device.type == "cuda"
        ctx_t = torch.from_numpy(np.asarray(cols[0], dtype=np.float32)).to(self.device, non_blocking=non_block)
        inst_t = torch.from_numpy(np.asarray(cols[1], dtype=np.float32)).to(self.device, non_blocking=non_block)
        mask_t = torch.from_numpy(np.asarray(cols[2], dtype=np.float32)).to(self.device, non_blocking=non_block)
        act_i_t = torch.tensor(cols[3], dtype=torch.long).to(self.device, non_blocking=non_block)
        act_a_t = torch.tensor(cols[4], dtype=torch.float32).to(self.device, non_blocking=non_block)
        rew_t = torch.tensor(cols[5], dtype=torch.float32).to(self.device, non_blocking=non_block)
        n_ctx_t = torch.from_numpy(np.asarray(cols[6], dtype=np.float32)).to(self.device, non_blocking=non_block)
        n_inst_t = torch.from_numpy(np.asarray(cols[7], dtype=np.float32)).to(self.device, non_blocking=non_block)
        n_mask_t = torch.from_numpy(np.asarray(cols[8], dtype=np.float32)).to(self.device, non_blocking=non_block)
        done_t = torch.tensor(cols[9], dtype=torch.float32).to(self.device, non_blocking=non_block)

        # 处理循环缓冲区回绕写入（若单批超过容量仅保留最后 capacity 条）
        if n >= self.capacity:
            offset = n - self.capacity
            self.ctx.copy_(ctx_t[offset:])
            self.inst.copy_(inst_t[offset:])
            self.mask.copy_(mask_t[offset:])
            self.action_inst.copy_(act_i_t[offset:])
            self.action_alpha.copy_(act_a_t[offset:])
            self.reward.copy_(rew_t[offset:])
            self.next_ctx.copy_(n_ctx_t[offset:])
            self.next_inst.copy_(n_inst_t[offset:])
            self.next_mask.copy_(n_mask_t[offset:])
            self.done.copy_(done_t[offset:])
            self.ptr = 0
            self.size = self.capacity
            return

        end = self.ptr + n
        if end <= self.capacity:
            s = slice(self.ptr, end)
            self.ctx[s] = ctx_t
            self.inst[s] = inst_t
            self.mask[s] = mask_t
            self.action_inst[s] = act_i_t
            self.action_alpha[s] = act_a_t
            self.reward[s] = rew_t
            self.next_ctx[s] = n_ctx_t
            self.next_inst[s] = n_inst_t
            self.next_mask[s] = n_mask_t
            self.done[s] = done_t
        else:
            first = self.capacity - self.ptr
            second = n - first
            s1, s2 = slice(self.ptr, self.capacity), slice(0, second)
            self.ctx[s1], self.ctx[s2] = ctx_t[:first], ctx_t[first:]
            self.inst[s1], self.inst[s2] = inst_t[:first], inst_t[first:]
            self.mask[s1], self.mask[s2] = mask_t[:first], mask_t[first:]
            self.action_inst[s1], self.action_inst[s2] = act_i_t[:first], act_i_t[first:]
            self.action_alpha[s1], self.action_alpha[s2] = act_a_t[:first], act_a_t[first:]
            self.reward[s1], self.reward[s2] = rew_t[:first], rew_t[first:]
            self.next_ctx[s1], self.next_ctx[s2] = n_ctx_t[:first], n_ctx_t[first:]
            self.next_inst[s1], self.next_inst[s2] = n_inst_t[:first], n_inst_t[first:]
            self.next_mask[s1], self.next_mask[s2] = n_mask_t[:first], n_mask_t[first:]
            self.done[s1], self.done[s2] = done_t[:first], done_t[first:]

        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """纯设备端随机采样，无任何主机-设备数据拷贝。"""
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.ctx[idx],
            self.inst[idx],
            self.mask[idx],
            self.action_inst[idx],
            self.action_alpha[idx],
            self.reward[idx],
            self.next_ctx[idx],
            self.next_inst[idx],
            self.next_mask[idx],
            self.done[idx],
        )

    def __len__(self) -> int:
        return self.size + len(self._staging)


class HybridSACAgent:
    """混合动作 SAC 智能体：支持 CPU 轻量推理副本与 GPU 集中多步更新。"""

    def __init__(
        self,
        context_dim: int,
        inst_feat_dim: int,
        config,
        device: Optional[torch.device] = None,
    ):
        self.context_dim = int(context_dim)
        self.inst_feat_dim = int(inst_feat_dim)
        self.config = config
        self.device = resolve_device(getattr(config, "SAC_DEVICE", "auto")) if device is None else device

        hidden_dim = int(config.SAC_HIDDEN_DIM)
        self.min_alpha = float(config.MIN_COMPUTE_SHARE)
        self.max_alpha = float(config.MAX_COMPUTE_SHARE)

        self.actor = HybridActor(
            context_dim, inst_feat_dim, hidden_dim, self.min_alpha, self.max_alpha
        ).to(self.device)
        self.critic = TwinHybridQNet(context_dim, inst_feat_dim, hidden_dim).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        # 当训练在 GPU 上进行时，维护一个 CPU 推理副本，彻底避免单步仿真时的 CPU↔GPU 同步乒乓
        self.use_cpu_inference_sync = (
            bool(getattr(config, "SAC_USE_CPU_INFERENCE_SYNC", True)) and self.device.type != "cpu"
        )
        if self.use_cpu_inference_sync:
            self.inference_actor = copy.deepcopy(self.actor).to(torch.device("cpu"))
            self.inference_actor.eval()
        else:
            self.inference_actor = self.actor

        # 离散与连续双熵温度参数
        self.log_alpha_d = torch.tensor(
            math.log(max(float(config.SAC_INIT_ALPHA_D), 1e-6)),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.log_alpha_c = torch.tensor(
            math.log(max(float(config.SAC_INIT_ALPHA_C), 1e-6)),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(config.SAC_ACTOR_LR))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(config.SAC_CRITIC_LR))
        self.alpha_d_opt = torch.optim.Adam([self.log_alpha_d], lr=float(config.SAC_ALPHA_LR))
        self.alpha_c_opt = torch.optim.Adam([self.log_alpha_c], lr=float(config.SAC_ALPHA_LR))

        self.gamma = float(config.SAC_GAMMA)
        self.tau = float(config.SAC_TAU)
        self.max_grad_norm = float(config.SAC_MAX_GRAD_NORM)
        self.policy_update_interval = max(int(config.SAC_POLICY_UPDATE_INTERVAL), 1)
        self.target_entropy_ratio_d = float(config.SAC_TARGET_ENTROPY_RATIO_D)
        self.target_entropy_c = float(config.SAC_TARGET_ENTROPY_C)

        self.use_amp = bool(getattr(config, "SAC_USE_AMP", False)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if self.device.type == "cuda" else None

        self.total_updates = 0
        self._last_metrics: Dict[str, float] = {
            "critic_loss": 0.0,
            "actor_loss": 0.0,
            "alpha_d": float(config.SAC_INIT_ALPHA_D),
            "alpha_c": float(config.SAC_INIT_ALPHA_C),
            "entropy_d": 0.0,
            "entropy_c": 0.0,
        }

    def sync_inference_actor(self) -> None:
        """在 GPU 批量更新结束后，一次性同步权重到 CPU 推理副本。"""
        if self.use_cpu_inference_sync:
            with torch.no_grad():
                for p_cpu, p_gpu in zip(self.inference_actor.parameters(), self.actor.parameters()):
                    p_cpu.copy_(p_gpu, non_blocking=False)

    def select_action(
        self,
        context: np.ndarray,
        inst_feats: np.ndarray,
        inst_mask: np.ndarray,
        deterministic: bool = False,
        random_explore: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[int, float]:
        """在轻量推理副本上执行单步混合动作采样（零 GPU 同步）。"""
        if random_explore:
            valid_indices = np.flatnonzero(inst_mask > 0.5)
            gen = np.random.default_rng() if rng is None else rng
            inst_idx = int(gen.choice(valid_indices))
            alpha = float(gen.uniform(self.min_alpha, self.max_alpha))
            return inst_idx, alpha

        infer_dev = torch.device("cpu") if self.use_cpu_inference_sync else self.device
        ctx_t = torch.from_numpy(context).unsqueeze(0).to(infer_dev)
        inst_t = torch.from_numpy(inst_feats).unsqueeze(0).to(infer_dev)
        mask_t = torch.from_numpy(inst_mask).unsqueeze(0).to(infer_dev)
        return self.inference_actor.sample_single(ctx_t, inst_t, mask_t, deterministic=deterministic)

    def update_many(
        self, buffer: GPUResidentReplayBuffer, batch_size: int, num_updates: int
    ) -> Dict[str, float]:
        """
        集中执行 num_updates 次 GPU 梯度更新：
        - 循环前统一刷空 CPU 暂存批至 GPU；
        - 循环内部全在 GPU 上执行且不调用 .item()，彻底消除频繁 CUDA 同步；
        - 循环结束后统一读取一次标量日志并同步 CPU 推理副本。
        """
        buffer.flush_to_device()
        if buffer.size < batch_size or num_updates <= 0:
            return dict(self._last_metrics)

        self.actor.train()
        self.critic.train()

        acc_q_loss = torch.zeros((), device=self.device)
        acc_pi_loss = torch.zeros((), device=self.device)
        acc_ent_d = torch.zeros((), device=self.device)
        acc_ent_c = torch.zeros((), device=self.device)
        pi_updates = 0

        for _ in range(int(num_updates)):
            self.total_updates += 1
            ctx, inst, mask, act_i, act_a, rew, n_ctx, n_inst, n_mask, done = buffer.sample(batch_size)

            alpha_d = self.log_alpha_d.exp().detach()
            alpha_c = self.log_alpha_c.exp().detach()

            # 1. 计算混合动作解析期望 TD 目标并更新双 Q Critic
            with torch.no_grad():
                n_probs, n_log_pd, n_alpha_all, n_log_pc_all = self.actor.evaluate_all(
                    n_ctx, n_inst, n_mask
                )
                tq1, tq2 = self.target_critic.q_all(n_ctx, n_inst, n_mask, n_alpha_all)
                min_tq = torch.minimum(tq1, tq2)
                next_v = (
                    n_probs * (min_tq - alpha_d * n_log_pd - alpha_c * n_log_pc_all)
                ).sum(dim=-1)
                td_target = rew + self.gamma * (1.0 - done) * next_v

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                q1, q2 = self.critic.q_taken(ctx, inst, mask, act_i, act_a)
                critic_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)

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

            # 2. 按间隔更新 Actor 与双熵温度（离散解析求期望 + 连续重参数化）
            if self.total_updates % self.policy_update_interval == 0:
                pi_updates += 1
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    probs, log_pd, alpha_all, log_pc_all = self.actor.evaluate_all(ctx, inst, mask)
                    q1_all, q2_all = self.critic.q_all(ctx, inst, mask, alpha_all)
                    min_q_all = torch.minimum(q1_all, q2_all)
                    actor_loss = (
                        probs * (alpha_d * log_pd + alpha_c * log_pc_all - min_q_all)
                    ).sum(dim=-1).mean()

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

                # 自动调节离散熵温度 alpha_d 与连续熵温度 alpha_c
                ent_d = -(probs.detach() * log_pd.detach()).sum(dim=-1)
                target_ent_d = self.target_entropy_ratio_d * torch.log(
                    mask.sum(dim=-1).clamp(min=1.0)
                )
                alpha_d_loss = (self.log_alpha_d * (ent_d - target_ent_d)).mean()
                self.alpha_d_opt.zero_grad(set_to_none=True)
                alpha_d_loss.backward()
                self.alpha_d_opt.step()

                ent_c = -(probs.detach() * log_pc_all.detach()).sum(dim=-1)
                alpha_c_loss = (self.log_alpha_c * (ent_c - self.target_entropy_c)).mean()
                self.alpha_c_opt.zero_grad(set_to_none=True)
                alpha_c_loss.backward()
                self.alpha_c_opt.step()

                # 限制温度在合理正区间，防止极端震荡
                with torch.no_grad():
                    self.log_alpha_d.clamp_(-6.0, 2.0)
                    self.log_alpha_c.clamp_(-6.0, 2.0)

                acc_pi_loss = acc_pi_loss + actor_loss.detach()
                acc_ent_d = acc_ent_d + ent_d.mean()
                acc_ent_c = acc_ent_c + ent_c.mean()

            if self.use_amp and self.scaler is not None:
                self.scaler.update()

            # 3. 软更新目标 Critic 网络
            with torch.no_grad():
                for p_t, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                    p_t.lerp_(p, self.tau)

        # 整批 GPU 更新完毕后，仅同步一次标量指标与推理副本权重
        self.sync_inference_actor()
        self._last_metrics = {
            "critic_loss": float((acc_q_loss / float(num_updates)).item()),
            "actor_loss": float((acc_pi_loss / float(pi_updates)).item()) if pi_updates > 0 else self._last_metrics["actor_loss"],
            "alpha_d": float(self.log_alpha_d.exp().item()),
            "alpha_c": float(self.log_alpha_c.exp().item()),
            "entropy_d": float((acc_ent_d / float(pi_updates)).item()) if pi_updates > 0 else self._last_metrics["entropy_d"],
            "entropy_c": float((acc_ent_c / float(pi_updates)).item()) if pi_updates > 0 else self._last_metrics["entropy_c"],
        }
        return dict(self._last_metrics)

    def save(self, path: str, extra_meta: Optional[Dict] = None) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "context_dim": self.context_dim,
            "inst_feat_dim": self.inst_feat_dim,
            "hidden_dim": int(self.config.SAC_HIDDEN_DIM),
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "target_critic_state_dict": self.target_critic.state_dict(),
            "actor_opt_state_dict": self.actor_opt.state_dict(),
            "critic_opt_state_dict": self.critic_opt.state_dict(),
            "log_alpha_d": float(self.log_alpha_d.item()),
            "log_alpha_c": float(self.log_alpha_c.item()),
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
            self.log_alpha_d.fill_(float(ckpt.get("log_alpha_d", math.log(0.2))))
            self.log_alpha_c.fill_(float(ckpt.get("log_alpha_c", math.log(0.2))))
        self.total_updates = int(ckpt.get("total_updates", 0))
        if load_optimizer and "actor_opt_state_dict" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_opt_state_dict"])
            self.critic_opt.load_state_dict(ckpt["critic_opt_state_dict"])
        self.sync_inference_actor()
        return ckpt.get("extra_meta", {})
