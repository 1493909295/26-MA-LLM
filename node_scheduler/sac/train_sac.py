"""节点内 Hybrid-SAC 调度器独立训练与基线评估脚本。"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

# 确保从任意路径或服务器直接运行本脚本时都能正确导入根目录 config 和 environment
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

import config as base_conf
from environment import EdgeLLMEnv
from node_scheduler.sac.sac_agent import resolve_device
from node_scheduler.sac.sac_scheduler import SACNodeScheduler


def build_sac_train_config(
    overrides: Optional[Dict[str, Any]] = None,
) -> SimpleNamespace:
    """
    基于全局 config.py 构造节点内 SAC 独立训练配置：
    - 强制使用 medium 等效到达率（模拟未来跨边缘路由器均衡后的单节点实际负载）；
    - 允许通过命令行参数按需覆写回合数、设备、种子或旧环境快照路径。
    """
    data = {k: getattr(base_conf, k) for k in dir(base_conf) if k.isupper()}
    if overrides:
        data.update(overrides)

    # 计算 medium 等效全网到达率：若未显式指定 SAC_TRAIN_LAMBDA_RATE，则按 medium 角色权重折算
    data["NODE_ARRIVAL_MODE"] = str(data.get("SAC_TRAIN_ARRIVAL_MODE", "uniform"))
    explicit_lambda = data.get("SAC_TRAIN_LAMBDA_RATE", None)
    if explicit_lambda is not None:
        data["LAMBDA_RATE"] = float(explicit_lambda)
    else:
        role_map = data["NODE_ARRIVAL_ROLE_BY_ID"]
        role_weights = data["NODE_ARRIVAL_ROLE_WEIGHTS"]
        num_nodes = int(data["NUM_EDGE_NODES"])
        total_w = sum(
            float(role_weights.get(role_map.get(f"Edge-{i}", "medium"), 1.0))
            for i in range(1, num_nodes + 1)
        )
        medium_w = float(role_weights.get("medium", 2.0))
        if total_w > 0.0:
            data["LAMBDA_RATE"] = float(data["LAMBDA_RATE"]) * (num_nodes * medium_w / total_w)

    return SimpleNamespace(**data)


def _resolve_env_path(raw_path: Optional[str]) -> Optional[str]:
    """跨平台路径解析：支持绝对路径或相对项目根目录的快照路径。"""
    if raw_path is None:
        return None
    p = Path(raw_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return str(p)


def _create_run_dir(result_root: str, algo_name: str = "sac") -> Path:
    """按 '算法+时间' 命名规则创建本次实验结果目录及 checkpoints 子目录。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(result_root) / f"{algo_name}_{timestamp}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def _format_eta(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.0f}s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.1f}m"
    return f"{seconds / 3600.0:.1f}h"


def evaluate_policy(
    env: EdgeLLMEnv,
    eval_episodes: int,
    seed_base: int,
    scheduler: Optional[SACNodeScheduler] = None,
) -> Dict[str, float]:
    """在相同测试种子下运行冻结策略或环境默认基线，返回多回合平均指标。"""
    if scheduler is None:
        env.reset_node_schedulers()
    else:
        scheduler.set_train_mode(False)
        scheduler.bind_to_env(env)

    records: List[Dict[str, Any]] = []
    for idx in range(int(eval_episodes)):
        if scheduler is not None:
            scheduler.reset_episode_state()
        metrics = env.run_episode(router_policy=None, seed=seed_base + idx, episode_idx=idx)
        records.append(metrics)

    return {
        "slo_satisfaction_rate": float(np.mean([r["slo_satisfaction_rate"] for r in records])),
        "ttft_slo_rate": float(np.mean([r["ttft_slo_rate"] for r in records])),
        "tpot_slo_rate": float(np.mean([r["tpot_slo_rate"] for r in records])),
        "goodput_rps": float(np.mean([r["goodput_rps"] for r in records])),
        "avg_ttft_s": float(np.mean([r["avg_ttft_s"] for r in records])),
        "p95_ttft_s": float(np.mean([r["p95_ttft_s"] for r in records])),
        "avg_tpot_s": float(np.mean([r["avg_tpot_s"] for r in records])),
        "avg_completion_time_s": float(np.mean([r["avg_completion_time_s"] for r in records])),
        "avg_waiting_time_s": float(np.mean([r["avg_waiting_time_s"] for r in records])),
        "avg_preemptions": float(np.mean([r["total_preemptions"] for r in records])),
        "avg_admission_failures": float(np.mean([r["total_admission_failures"] for r in records])),
    }


def train_sac(
    episodes: Optional[int] = None,
    old_env_path: Optional[str] = None,
    device_str: Optional[str] = None,
    seed: Optional[int] = None,
    save_env_snapshot: Optional[bool] = None,
) -> Path:
    """执行节点内 Hybrid-SAC 独立训练、周期保存检查点并在结束后与基线对比评估。"""
    overrides: Dict[str, Any] = {}
    if episodes is not None:
        overrides["SAC_EPISODES"] = int(episodes)
    if device_str is not None:
        overrides["SAC_DEVICE"] = str(device_str)
    if seed is not None:
        overrides["SEED"] = int(seed)
    if old_env_path is not None:
        overrides["OLD_ENV_PATH"] = _resolve_env_path(old_env_path)
    elif base_conf.OLD_ENV_PATH is not None:
        overrides["OLD_ENV_PATH"] = _resolve_env_path(base_conf.OLD_ENV_PATH)

    cfg = build_sac_train_config(overrides)
    np.random.seed(int(cfg.SEED))
    torch.manual_seed(int(cfg.SEED))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.SEED))

    device = resolve_device(cfg.SAC_DEVICE)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    # 1. 创建结果输出目录（命名规则：sac_YYYYMMDD_HHMMSS）
    run_dir = _create_run_dir(cfg.NODE_SCHEDULER_RESULT_DIR, algo_name="sac")
    ckpt_dir = run_dir / "checkpoints"

    # 2. 初始化物理环境与节点内 SAC 调度器
    env = EdgeLLMEnv(
        old_env_path=cfg.OLD_ENV_PATH,
        seed=int(cfg.SEED),
        config=cfg,
        save_snapshot=save_env_snapshot,
    )
    env_snapshot_dir = getattr(env.env_source, "last_saved_dir", None) or getattr(
        env.env_source, "env_keep_path", None
    )

    scheduler = SACNodeScheduler(
        max_instances=env.max_inst_per_node,
        config=cfg,
        device=device,
        training=True,
        seed=int(cfg.SEED),
    )
    scheduler.bind_to_env(env)  # 等待队列默认 FCFS，请求默认留本地

    # 保存本次训练配置快照，确保论文实验完全可复现
    snapshot_meta = {
        "algorithm": "Hybrid-SAC (Node Scheduler)",
        "queue_policy": "FCFS",
        "router_policy": "Local-Only",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "gpu_name": gpu_name,
        "env_snapshot_path": str(env_snapshot_dir) if env_snapshot_dir else None,
        "num_edge_nodes": env.num_edge_nodes,
        "max_inst_per_node": env.max_inst_per_node,
        "arrival_mode": cfg.NODE_ARRIVAL_MODE,
        "lambda_rate_global": cfg.LAMBDA_RATE,
        "lambda_rate_per_node": cfg.LAMBDA_RATE / max(env.num_edge_nodes, 1),
        "num_requests_per_ep": cfg.NUM_REQUESTS,
        "episodes": cfg.SAC_EPISODES,
        "batch_size": cfg.SAC_BATCH_SIZE,
        "hidden_dim": cfg.SAC_HIDDEN_DIM,
        "seed": cfg.SEED,
    }
    (run_dir / "config_snapshot.json").write_text(
        json.dumps(snapshot_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 84)
    print("  节点内混合动作 SAC 调度器独立训练启动")
    print("=" * 84)
    print(f"  运行系统 / 设备 : {platform.system()} | {device} ({gpu_name})")
    print(f"  物理环境快照    : {env_snapshot_dir or '内存临时生成'}")
    print(
        f"  到达负载配置    : medium 均等模式 | 全网 λ={cfg.LAMBDA_RATE:.2f} req/s "
        f"(单节点 {cfg.LAMBDA_RATE / env.num_edge_nodes:.2f} req/s) | 每回合 {cfg.NUM_REQUESTS} 请求"
    )
    print(
        f"  训练节奏设置    : {cfg.SAC_EPISODES} 回合 | Batch={cfg.SAC_BATCH_SIZE} | "
        f"CPU推理同步={scheduler.agent.use_cpu_inference_sync}"
    )
    print(f"  结果保存目录    : {run_dir}")
    print("=" * 84)

    csv_path = run_dir / "train_metrics.csv"
    csv_fields = [
        "episode",
        "slo_satisfaction_rate",
        "ttft_slo_rate",
        "tpot_slo_rate",
        "goodput_rps",
        "avg_ttft_s",
        "p95_ttft_s",
        "avg_tpot_s",
        "avg_completion_time_s",
        "avg_waiting_time_s",
        "total_preemptions",
        "admission_failures",
        "mean_reward",
        "critic_loss",
        "actor_loss",
        "alpha_d",
        "alpha_c",
        "entropy_d",
        "entropy_c",
        "buffer_size",
        "ep_wall_time_s",
    ]

    best_score = -1e9
    best_ckpt_path = ckpt_dir / "best.pt"
    train_start_t = time.perf_counter()

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()

        total_eps = int(cfg.SAC_EPISODES)
        log_interval = max(int(cfg.SAC_LOG_INTERVAL), 1)
        ckpt_interval = max(int(cfg.SAC_CHECKPOINT_INTERVAL), 1)

        for ep in range(1, total_eps + 1):
            ep_t0 = time.perf_counter()
            scheduler.reset_episode_state()
            ep_metrics = env.run_episode(router_policy=None, episode_idx=ep - 1)
            sac_stats = scheduler.on_episode_end()
            ep_dt = time.perf_counter() - ep_t0

            row = {
                "episode": ep,
                "slo_satisfaction_rate": round(ep_metrics["slo_satisfaction_rate"], 6),
                "ttft_slo_rate": round(ep_metrics["ttft_slo_rate"], 6),
                "tpot_slo_rate": round(ep_metrics["tpot_slo_rate"], 6),
                "goodput_rps": round(ep_metrics["goodput_rps"], 4),
                "avg_ttft_s": round(ep_metrics["avg_ttft_s"], 6),
                "p95_ttft_s": round(ep_metrics["p95_ttft_s"], 6),
                "avg_tpot_s": round(ep_metrics["avg_tpot_s"], 6),
                "avg_completion_time_s": round(ep_metrics["avg_completion_time_s"], 6),
                "avg_waiting_time_s": round(ep_metrics["avg_waiting_time_s"], 6),
                "total_preemptions": int(ep_metrics["total_preemptions"]),
                "admission_failures": int(ep_metrics["total_admission_failures"]),
                "mean_reward": round(sac_stats.get("mean_reward", 0.0), 6),
                "critic_loss": round(sac_stats.get("critic_loss", 0.0), 6),
                "actor_loss": round(sac_stats.get("actor_loss", 0.0), 6),
                "alpha_d": round(sac_stats.get("alpha_d", 0.0), 6),
                "alpha_c": round(sac_stats.get("alpha_c", 0.0), 6),
                "entropy_d": round(sac_stats.get("entropy_d", 0.0), 6),
                "entropy_c": round(sac_stats.get("entropy_c", 0.0), 6),
                "buffer_size": int(sac_stats.get("buffer_size", 0)),
                "ep_wall_time_s": round(ep_dt, 4),
            }
            writer.writerow(row)
            csv_file.flush()

            # 以软 SLO 达标率与平均奖励综合选优保存 best.pt（跳过纯随机 warmup 前期）
            score = ep_metrics["slo_satisfaction_rate"] * 2.0 + sac_stats.get("mean_reward", 0.0)
            is_best = False
            if scheduler.total_decision_steps >= int(cfg.SAC_WARMUP_STEPS) and score > best_score:
                best_score = score
                scheduler.save(str(best_ckpt_path), extra_meta={"episode": ep, "score": score})
                is_best = True

            if ep % ckpt_interval == 0:
                ckpt_path = ckpt_dir / f"ckpt_ep{ep:04d}.pt"
                scheduler.save(str(ckpt_path), extra_meta={"episode": ep})

            if ep % log_interval == 0 or ep == total_eps:
                elapsed = time.perf_counter() - train_start_t
                eta = (elapsed / ep) * (total_eps - ep)
                best_tag = " *BEST*" if is_best else ""
                print(
                    f"[Ep {ep:03d}/{total_eps:03d}] "
                    f"SLO={ep_metrics['slo_satisfaction_rate'] * 100:5.1f}% "
                    f"(TTFT={ep_metrics['ttft_slo_rate'] * 100:4.1f}% TPOT={ep_metrics['tpot_slo_rate'] * 100:4.1f}%) | "
                    f"GP={ep_metrics['goodput_rps']:4.1f}/s | "
                    f"抢占={row['total_preemptions']:3d} | "
                    f"奖励={row['mean_reward']:+6.3f} | "
                    f"Q_L={row['critic_loss']:.4f} Pi_L={row['actor_loss']:+.3f} | "
                    f"Buf={row['buffer_size']:6d} | "
                    f"{ep_dt:.2f}s (ETA {_format_eta(eta)}){best_tag}"
                )

    final_ckpt_path = ckpt_dir / "final.pt"
    scheduler.save(str(final_ckpt_path), extra_meta={"episode": int(cfg.SAC_EPISODES)})
    if not best_ckpt_path.exists():
        scheduler.save(str(best_ckpt_path), extra_meta={"episode": int(cfg.SAC_EPISODES)})

    # 3. 冻结权重评估并与环境默认基线策略对比
    eval_seed = int(cfg.SEED) + 10000
    eval_eps = int(cfg.SAC_EVAL_EPISODES)
    eval_sched = SACNodeScheduler.from_checkpoint(
        str(best_ckpt_path), env=env, config=cfg, device=device, deterministic=True
    )
    sac_eval = evaluate_policy(env, eval_episodes=eval_eps, seed_base=eval_seed, scheduler=eval_sched)
    base_eval = evaluate_policy(env, eval_episodes=eval_eps, seed_base=eval_seed, scheduler=None)

    eval_summary = {
        "eval_episodes": eval_eps,
        "eval_seed_base": eval_seed,
        "checkpoint": str(best_ckpt_path),
        "hybrid_sac": sac_eval,
        "baseline_least_kv": base_eval,
    }
    (run_dir / "eval_summary.json").write_text(
        json.dumps(eval_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 84)
    print(f"  训练完成！冻结评估对比 ({eval_eps} 回合，同种子同物理环境)")
    print("-" * 84)
    print(
        f"  Hybrid-SAC (best) : SLO={sac_eval['slo_satisfaction_rate'] * 100:5.1f}% "
        f"(TTFT={sac_eval['ttft_slo_rate'] * 100:4.1f}% TPOT={sac_eval['tpot_slo_rate'] * 100:4.1f}%) | "
        f"GP={sac_eval['goodput_rps']:4.1f}/s | P95_TTFT={sac_eval['p95_ttft_s']:5.2f}s | "
        f"均TPOT={sac_eval['avg_tpot_s'] * 1000:4.1f}ms | 均抢占={sac_eval['avg_preemptions']:.1f}"
    )
    print(
        f"  默认基线 (最空闲卡): SLO={base_eval['slo_satisfaction_rate'] * 100:5.1f}% "
        f"(TTFT={base_eval['ttft_slo_rate'] * 100:4.1f}% TPOT={base_eval['tpot_slo_rate'] * 100:4.1f}%) | "
        f"GP={base_eval['goodput_rps']:4.1f}/s | P95_TTFT={base_eval['p95_ttft_s']:5.2f}s | "
        f"均TPOT={base_eval['avg_tpot_s'] * 1000:4.1f}ms | 均抢占={base_eval['avg_preemptions']:.1f}"
    )
    print(f"  模型与日志已保存  : {run_dir}")
    print("=" * 84)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="节点内 Hybrid-SAC 调度器独立训练脚本")
    parser.add_argument("--episodes", type=int, default=None, help="覆盖训练总回合数")
    parser.add_argument("--old-env", type=str, default=None, help="指定复用已有物理环境快照目录")
    parser.add_argument("--device", type=str, default=None, help="指定训练设备，如 auto / cuda:0 / cpu")
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子")
    args = parser.parse_args()

    train_sac(
        episodes=args.episodes,
        old_env_path=args.old_env,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
