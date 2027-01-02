"""节点间 MASAC 基线路由器独立训练与多基线对比评估脚本。"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

# 确保从任意路径或服务器运行本脚本时都能正确导入根目录 config 与各子包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

import config as base_conf
from edge_router.masac.masac_router import MASACRouter
from environment import EdgeLLMEnv
from node_scheduler.greedy_eq import GreedyEqScheduler
from node_scheduler.sac import SACNodeScheduler, resolve_device
from node_scheduler.vllm_native import VLLMNativeScheduler


def _resolve_project_path(raw_path: Optional[str]) -> Optional[str]:
    if raw_path is None:
        return None
    p = Path(raw_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return str(p)


def _build_masac_config(overrides: Optional[Dict[str, Any]] = None) -> SimpleNamespace:
    data = {k: getattr(base_conf, k) for k in dir(base_conf) if k.isupper()}
    if overrides:
        data.update(overrides)
    if data.get("OLD_ENV_PATH") is not None:
        data["OLD_ENV_PATH"] = _resolve_project_path(data["OLD_ENV_PATH"])
    if data.get("EDGE_ROUTER_NODE_SAC_CKPT") is not None:
        data["EDGE_ROUTER_NODE_SAC_CKPT"] = _resolve_project_path(data["EDGE_ROUTER_NODE_SAC_CKPT"])
    return SimpleNamespace(**data)


def attach_node_scheduler(env: EdgeLLMEnv, cfg: SimpleNamespace, device: torch.device) -> str:
    """
    依据配置文件中的 EDGE_ROUTER_NODE_SCHEDULER 参数，为环境挂载对应的底层节点内执行器。
    支持：vllm_native / greedy_eq / sac（冻结加载预训练权重） / default（环境自带最空闲卡基线）。
    """
    name = str(getattr(cfg, "EDGE_ROUTER_NODE_SCHEDULER", "vllm_native")).strip().lower()
    if name == "vllm_native":
        sched = VLLMNativeScheduler()
        sched.bind_to_env(env)
        return "vLLM-Native(Least-Loaded)"

    if name == "greedy_eq":
        mode = str(getattr(cfg, "EDGE_ROUTER_GREEDY_EQ_MODE", "dynamic"))
        sched = GreedyEqScheduler(capacity_mode=mode)
        sched.bind_to_env(env)
        return f"GreedyEq({mode})"

    if name == "sac":
        ckpt = getattr(cfg, "EDGE_ROUTER_NODE_SAC_CKPT", None)
        if not ckpt or not Path(ckpt).exists():
            raise FileNotFoundError(
                f"已配置 EDGE_ROUTER_NODE_SCHEDULER='sac'，但找不到有效权重文件: {ckpt}。"
                "请在 config.py 设置 EDGE_ROUTER_NODE_SAC_CKPT 或通过 --node-ckpt 传入。"
            )
        sched = SACNodeScheduler.from_checkpoint(
            checkpoint_path=str(ckpt), env=env, config=cfg, device=device, deterministic=True
        )
        sched.bind_to_env(env)
        return f"Hybrid-SAC(frozen:{Path(ckpt).name})"

    if name == "default":
        env.reset_node_schedulers()
        return "Default(Least-KV)"

    raise ValueError(
        f"不支持的 EDGE_ROUTER_NODE_SCHEDULER={name}，可选 'vllm_native' / 'greedy_eq' / 'sac' / 'default'。"
    )


def _create_run_dir(result_root: str, algo_name: str = "masac") -> Path:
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


def evaluate_router_policy(
    env: EdgeLLMEnv,
    eval_episodes: int,
    seed_base: int,
    router_policy: Optional[Callable[[EdgeLLMEnv, str, Dict[str, np.ndarray]], int]],
) -> Dict[str, Any]:
    """在相同测试种子、同物理环境、同底层节点调度器下评估指定路由策略。"""
    records: List[Dict[str, Any]] = []
    agg_matrix = {src: {dst: 0 for dst in env.edge_node_ids} for src in env.edge_node_ids}

    for idx in range(int(eval_episodes)):
        metrics = env.run_episode(router_policy=router_policy, seed=seed_base + idx, episode_idx=idx)
        records.append(metrics)
        for src in env.edge_node_ids:
            for dst in env.edge_node_ids:
                agg_matrix[src][dst] += metrics["routing_matrix"][src][dst]

    avg_matrix = {
        src: {dst: round(agg_matrix[src][dst] / float(eval_episodes), 1) for dst in env.edge_node_ids}
        for src in env.edge_node_ids
    }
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
        "avg_routing_hops": float(np.mean([r["avg_routing_hops"] for r in records])),
        "avg_routing_matrix": avg_matrix,
    }


def _print_routing_matrix(matrix: Dict[str, Dict[str, float]], node_ids: List[str]) -> None:
    col_w = 9
    header = "  " + f"{'源/目标':<8}" + "".join(f"{nid:>{col_w}}" for nid in node_ids)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for src in node_ids:
        cells = "".join(f"{matrix[src][dst]:>{col_w}.1f}" for dst in node_ids)
        print(f"  {src:<8}{cells}")


def train_masac(
    episodes: Optional[int] = None,
    old_env_path: Optional[str] = None,
    node_scheduler_name: Optional[str] = None,
    node_sac_ckpt: Optional[str] = None,
    max_hops: Optional[int] = None,
    device_str: Optional[str] = None,
    seed: Optional[int] = None,
    save_env_snapshot: Optional[bool] = None,
) -> Path:
    """执行节点间 MASAC 基线训练，并在结束后与全留本地、随机路由基线做同条件对比。"""
    overrides: Dict[str, Any] = {}
    if episodes is not None:
        overrides["MASAC_EPISODES"] = int(episodes)
    if old_env_path is not None:
        overrides["OLD_ENV_PATH"] = old_env_path
    if node_scheduler_name is not None:
        overrides["EDGE_ROUTER_NODE_SCHEDULER"] = str(node_scheduler_name)
    if node_sac_ckpt is not None:
        overrides["EDGE_ROUTER_NODE_SAC_CKPT"] = str(node_sac_ckpt)
    if max_hops is not None:
        overrides["MAX_ROUTING_HOPS"] = None if int(max_hops) < 0 else int(max_hops)
    if device_str is not None:
        overrides["MASAC_DEVICE"] = str(device_str)
    if seed is not None:
        overrides["SEED"] = int(seed)

    cfg = _build_masac_config(overrides)
    np.random.seed(int(cfg.SEED))
    torch.manual_seed(int(cfg.SEED))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.SEED))

    device = resolve_device(cfg.MASAC_DEVICE)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    # 1. 创建结果目录（命名规则：masac_YYYYMMDD_HHMMSS）
    run_dir = _create_run_dir(cfg.EDGE_ROUTER_RESULT_DIR, algo_name="masac")
    ckpt_dir = run_dir / "checkpoints"

    # 2. 初始化物理环境并按 config 挂载底层节点内调度器
    env = EdgeLLMEnv(
        old_env_path=cfg.OLD_ENV_PATH,
        seed=int(cfg.SEED),
        config=cfg,
        save_snapshot=save_env_snapshot,
    )
    node_sched_desc = attach_node_scheduler(env, cfg, device)
    env_snapshot_dir = getattr(env.env_source, "last_saved_dir", None) or getattr(
        env.env_source, "env_keep_path", None
    )

    router = MASACRouter(env=env, config=cfg, device=device, training=True, seed=int(cfg.SEED))

    # 保存配置快照便于复现
    snapshot_meta = {
        "algorithm": "MASAC (CTDE Shared-Actor Baseline, No-Comm)",
        "node_scheduler": node_sched_desc,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "gpu_name": gpu_name,
        "env_snapshot_path": str(env_snapshot_dir) if env_snapshot_dir else None,
        "num_edge_nodes": env.num_edge_nodes,
        "max_routing_hops": cfg.MAX_ROUTING_HOPS,
        "arrival_mode": cfg.NODE_ARRIVAL_MODE,
        "lambda_rate": cfg.LAMBDA_RATE,
        "num_requests_per_ep": cfg.NUM_REQUESTS,
        "episodes": cfg.MASAC_EPISODES,
        "batch_size": cfg.MASAC_BATCH_SIZE,
        "hidden_dim": cfg.MASAC_HIDDEN_DIM,
        "eval_deterministic": bool(getattr(cfg, "MASAC_EVAL_DETERMINISTIC", False)),
        "eval_temperature": float(getattr(cfg, "MASAC_EVAL_TEMPERATURE", 1.0)),
        "discount_horizon_s": getattr(cfg, "MASAC_DISCOUNT_HORIZON_S", 0.5),
        "local_outbound_decay_tau_s": float(getattr(cfg, "LOCAL_OUTBOUND_DECAY_TAU_S", 3.0)),
        "seed": cfg.SEED,
    }
    (run_dir / "config_snapshot.json").write_text(
        json.dumps(snapshot_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    hop_desc = "无限跳(开放循环)" if cfg.MAX_ROUTING_HOPS is None else (
        "单跳(锁定节点)" if int(cfg.MAX_ROUTING_HOPS) == 1 else f"最多{cfg.MAX_ROUTING_HOPS}跳(开放循环)"
    )
    print("=" * 88)
    print("  节点间基线 MASAC（CTDE 无通信）路由器训练启动")
    print("=" * 88)
    print(f"  运行系统 / 设备 : {platform.system()} | {device} ({gpu_name})")
    print(f"  物理环境快照    : {env_snapshot_dir or '内存临时生成'}")
    print(f"  底层节点调度器  : {node_sched_desc} | 跳数策略: {hop_desc}")
    print(
        f"  负载配置        : mode={cfg.NODE_ARRIVAL_MODE} | λ={cfg.LAMBDA_RATE:.2f} req/s | "
        f"每回合 {cfg.NUM_REQUESTS} 请求"
    )
    print(
        f"  训练节奏        : {cfg.MASAC_EPISODES} 回合 | Batch={cfg.MASAC_BATCH_SIZE} | "
        f"CPU推理同步={router.agent.use_cpu_inference_sync}"
    )
    print(f"  结果保存目录    : {run_dir}")
    print("=" * 88)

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
        "avg_routing_hops",
        "mean_routing_reward",
        "critic_loss",
        "actor_loss",
        "alpha",
        "entropy",
        "buffer_size",
        "ep_wall_time_s",
    ]

    best_score = -1e9
    best_ckpt_path = ckpt_dir / "best.pt"
    train_t0 = time.perf_counter()

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()

        total_eps = int(cfg.MASAC_EPISODES)
        log_interval = max(int(cfg.MASAC_LOG_INTERVAL), 1)
        ckpt_interval = max(int(cfg.MASAC_CHECKPOINT_INTERVAL), 1)

        for ep in range(1, total_eps + 1):
            ep_t0 = time.perf_counter()
            ep_m = router.run_episode(env=env, episode_idx=ep - 1)
            ep_dt = time.perf_counter() - ep_t0

            row = {
                "episode": ep,
                "slo_satisfaction_rate": round(ep_m["slo_satisfaction_rate"], 6),
                "ttft_slo_rate": round(ep_m["ttft_slo_rate"], 6),
                "tpot_slo_rate": round(ep_m["tpot_slo_rate"], 6),
                "goodput_rps": round(ep_m["goodput_rps"], 4),
                "avg_ttft_s": round(ep_m["avg_ttft_s"], 6),
                "p95_ttft_s": round(ep_m["p95_ttft_s"], 6),
                "avg_tpot_s": round(ep_m["avg_tpot_s"], 6),
                "avg_completion_time_s": round(ep_m["avg_completion_time_s"], 6),
                "avg_waiting_time_s": round(ep_m["avg_waiting_time_s"], 6),
                "total_preemptions": int(ep_m["total_preemptions"]),
                "avg_routing_hops": round(ep_m["avg_routing_hops"], 4),
                "mean_routing_reward": round(ep_m["mean_routing_reward"], 6),
                "critic_loss": round(ep_m["critic_loss"], 6),
                "actor_loss": round(ep_m["actor_loss"], 6),
                "alpha": round(ep_m["alpha"], 6),
                "entropy": round(ep_m["entropy"], 6),
                "buffer_size": int(ep_m["buffer_size"]),
                "ep_wall_time_s": round(ep_dt, 4),
            }
            writer.writerow(row)
            csv_file.flush()

            score = ep_m["slo_satisfaction_rate"] * 2.5 + ep_m["mean_routing_reward"]
            is_best = False
            if router.total_decision_steps >= int(cfg.MASAC_WARMUP_STEPS) and score > best_score:
                best_score = score
                router.save(str(best_ckpt_path), extra_meta={"episode": ep, "score": score})
                is_best = True

            if ep % ckpt_interval == 0:
                router.save(str(ckpt_dir / f"ckpt_ep{ep:04d}.pt"), extra_meta={"episode": ep})

            if ep % log_interval == 0 or ep == total_eps:
                elapsed = time.perf_counter() - train_t0
                eta = (elapsed / ep) * (total_eps - ep)
                best_tag = " *BEST*" if is_best else ""
                print(
                    f"[Ep {ep:03d}/{total_eps:03d}] "
                    f"SLO={ep_m['slo_satisfaction_rate'] * 100:5.1f}% "
                    f"(TTFT={ep_m['ttft_slo_rate'] * 100:4.1f}% TPOT={ep_m['tpot_slo_rate'] * 100:4.1f}%) | "
                    f"GP={ep_m['goodput_rps']:4.1f}/s | 抢占={row['total_preemptions']:3d} | "
                    f"跳={ep_m['avg_routing_hops']:.2f} | "
                    f"奖={row['mean_routing_reward']:+6.3f} | "
                    f"Q_L={row['critic_loss']:.4f} Pi_L={row['actor_loss']:+.3f} | "
                    f"α={row['alpha']:.3f} | Buf={row['buffer_size']:6d} | "
                    f"{ep_dt:.2f}s (ETA {_format_eta(eta)}){best_tag}"
                )

    router.save(str(ckpt_dir / "final.pt"), extra_meta={"episode": int(cfg.MASAC_EPISODES)})
    if not best_ckpt_path.exists():
        router.save(str(best_ckpt_path), extra_meta={"episode": int(cfg.MASAC_EPISODES)})

    # 3. 同物理环境、同底层调度器、同测试种子对比评估
    eval_seed = int(cfg.SEED) + 20000
    eval_eps = int(cfg.MASAC_EVAL_EPISODES)
    eval_det = bool(getattr(cfg, "MASAC_EVAL_DETERMINISTIC", False))
    eval_temp = float(getattr(cfg, "MASAC_EVAL_TEMPERATURE", 1.0))

    eval_router = MASACRouter.from_checkpoint(
        str(best_ckpt_path),
        env=env,
        config=cfg,
        device=device,
        deterministic=eval_det,
        eval_temperature=eval_temp,
        seed=eval_seed,
    )
    masac_eval = evaluate_router_policy(
        env, eval_episodes=eval_eps, seed_base=eval_seed, router_policy=eval_router.select_action
    )

    # 诊断对照：与主评估互补的确定性 argmax 评估（量化展示 POMDP 下随机混合分流的必要性）
    argmax_router = MASACRouter.from_checkpoint(
        str(best_ckpt_path),
        env=env,
        config=cfg,
        device=device,
        deterministic=True,
        seed=eval_seed,
    )
    masac_argmax_eval = (
        masac_eval
        if eval_det
        else evaluate_router_policy(
            env,
            eval_episodes=eval_eps,
            seed_base=eval_seed,
            router_policy=argmax_router.select_action,
        )
    )

    local_eval = evaluate_router_policy(
        env, eval_episodes=eval_eps, seed_base=eval_seed, router_policy=None
    )

    rand_rng = np.random.default_rng(eval_seed)

    def random_router_policy(_env, _agent, obs):
        valid = np.flatnonzero(obs["action_mask"] > 0.5)
        return int(rand_rng.choice(valid))

    random_eval = evaluate_router_policy(
        env, eval_episodes=eval_eps, seed_base=eval_seed, router_policy=random_router_policy
    )

    eval_summary = {
        "eval_episodes": eval_eps,
        "eval_seed_base": eval_seed,
        "eval_deterministic": eval_det,
        "eval_temperature": eval_temp,
        "node_scheduler": node_sched_desc,
        "checkpoint": str(best_ckpt_path),
        "masac": masac_eval,
        "masac_argmax": masac_argmax_eval,
        "local_only": local_eval,
        "random_routing": random_eval,
    }
    (run_dir / "eval_summary.json").write_text(
        json.dumps(eval_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    primary_label = "MASAC (argmax) " if eval_det else "MASAC (随机分流)"
    print("\n" + "=" * 88)
    print(f"  训练完成！冻结评估对比 ({eval_eps} 回合，同种子同环境，底层: {node_sched_desc})")
    print("-" * 88)
    eval_rows = [(primary_label, masac_eval)]
    if not eval_det:
        eval_rows.append(("MASAC (argmax) ", masac_argmax_eval))
    eval_rows.extend(
        [
            ("全留本地 (基线) ", local_eval),
            ("随机路由 (基线) ", random_eval),
        ]
    )
    for label, res in eval_rows:
        print(
            f"  {label}: SLO={res['slo_satisfaction_rate'] * 100:5.1f}% "
            f"(TTFT={res['ttft_slo_rate'] * 100:4.1f}% TPOT={res['tpot_slo_rate'] * 100:4.1f}%) | "
            f"GP={res['goodput_rps']:4.1f}/s | P95_TTFT={res['p95_ttft_s']:5.2f}s | "
            f"均TPOT={res['avg_tpot_s'] * 1000:4.1f}ms | 均抢占={res['avg_preemptions']:.1f} | "
            f"均跳={res['avg_routing_hops']:.2f}"
        )
    print(f"\n  [{primary_label.strip()} 平均路由决策矩阵（行=源节点，列=目标节点）]")
    _print_routing_matrix(masac_eval["avg_routing_matrix"], env.edge_node_ids)
    print(f"\n  模型与日志已保存: {run_dir}")
    print("=" * 88)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="节点间 MASAC 基线路由器训练脚本")
    parser.add_argument("--episodes", type=int, default=None, help="覆盖训练总回合数")
    parser.add_argument("--old-env", type=str, default=None, help="指定复用已有物理环境快照目录")
    parser.add_argument(
        "--node-scheduler",
        type=str,
        default=None,
        choices=("vllm_native", "greedy_eq", "sac", "default"),
        help="覆盖 config.py 中的底层节点内执行器类型",
    )
    parser.add_argument("--node-ckpt", type=str, default=None, help="当底层为 sac 时的预训练权重路径")
    parser.add_argument(
        "--max-hops", type=int, default=None, help="覆盖最大跳数：1 单跳，>=2 多跳含循环，-1 无限跳"
    )
    parser.add_argument("--device", type=str, default=None, help="指定训练设备，如 auto / cuda:0 / cpu")
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子")
    args = parser.parse_args()

    train_masac(
        episodes=args.episodes,
        old_env_path=args.old_env,
        node_scheduler_name=args.node_scheduler,
        node_sac_ckpt=args.node_ckpt,
        max_hops=args.max_hops,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
