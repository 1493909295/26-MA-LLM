"""GreedyEq 节点内调度器独立评估脚本（支持与 Hybrid-SAC 同物理环境、同种子对比）。"""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

# 确保从任意路径运行本脚本都能正确导入根目录 config 和 environment
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config as base_conf
from environment import EdgeLLMEnv
from node_scheduler.greedy_eq.scheduler import GreedyEqScheduler


def _resolve_env_path(raw_path: Optional[str]) -> Optional[str]:
    if raw_path is None:
        return None
    p = Path(raw_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return str(p)


def _build_eval_config(
    arrival_mode: str = "medium",
    lambda_rate: Optional[float] = None,
    num_requests: Optional[int] = None,
    old_env_path: Optional[str] = None,
) -> SimpleNamespace:
    """构造评估配置：medium 模式与 train_sac.py 保持完全一致的等效到达率计算。"""
    data = {k: getattr(base_conf, k) for k in dir(base_conf) if k.isupper()}
    if num_requests is not None:
        data["NUM_REQUESTS"] = int(num_requests)
    if old_env_path is not None:
        data["OLD_ENV_PATH"] = _resolve_env_path(old_env_path)
    elif data.get("OLD_ENV_PATH") is not None:
        data["OLD_ENV_PATH"] = _resolve_env_path(data["OLD_ENV_PATH"])

    mode = str(arrival_mode).strip().lower()
    if mode == "medium":
        data["NODE_ARRIVAL_MODE"] = "uniform"
        if lambda_rate is not None:
            data["LAMBDA_RATE"] = float(lambda_rate)
        elif data.get("SAC_TRAIN_LAMBDA_RATE") is not None:
            data["LAMBDA_RATE"] = float(data["SAC_TRAIN_LAMBDA_RATE"])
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
    else:
        data["NODE_ARRIVAL_MODE"] = mode
        if lambda_rate is not None:
            data["LAMBDA_RATE"] = float(lambda_rate)

    return SimpleNamespace(**data)


def evaluate_greedy_eq(
    old_env_path: Optional[str] = None,
    episodes: int = 5,
    capacity_mode: str = "dynamic",
    arrival_mode: str = "medium",
    lambda_rate: Optional[float] = None,
    num_requests: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, float]:
    """在指定物理环境与多回合种子下评估 GreedyEq，并在终端打印统计结果。"""
    cfg = _build_eval_config(
        arrival_mode=arrival_mode,
        lambda_rate=lambda_rate,
        num_requests=num_requests,
        old_env_path=old_env_path,
    )
    eval_seed_base = (int(cfg.SEED) + 10000) if seed is None else int(seed)

    env = EdgeLLMEnv(
        old_env_path=cfg.OLD_ENV_PATH,
        seed=int(cfg.SEED),
        config=cfg,
        save_snapshot=False,
    )
    scheduler = GreedyEqScheduler(capacity_mode=capacity_mode)
    scheduler.bind_to_env(env)

    records: List[Dict[str, Any]] = []
    for idx in range(int(episodes)):
        metrics = env.run_episode(router_policy=None, seed=eval_seed_base + idx, episode_idx=idx)
        records.append(metrics)

    summary = {
        "slo_satisfaction_rate": float(np.mean([r["slo_satisfaction_rate"] for r in records])),
        "ttft_slo_rate": float(np.mean([r["ttft_slo_rate"] for r in records])),
        "tpot_slo_rate": float(np.mean([r["tpot_slo_rate"] for r in records])),
        "goodput_rps": float(np.mean([r["goodput_rps"] for r in records])),
        "avg_completion_time_s": float(np.mean([r["avg_completion_time_s"] for r in records])),
        "avg_waiting_time_s": float(np.mean([r["avg_waiting_time_s"] for r in records])),
        "avg_ttft_s": float(np.mean([r["avg_ttft_s"] for r in records])),
        "p95_ttft_s": float(np.mean([r["p95_ttft_s"] for r in records])),
        "avg_tpot_s": float(np.mean([r["avg_tpot_s"] for r in records])),
        "avg_preemptions": float(np.mean([r["total_preemptions"] for r in records])),
        "avg_admission_failures": float(np.mean([r["total_admission_failures"] for r in records])),
    }

    print("=" * 84)
    print(f"  GreedyEq ({capacity_mode}) 评估结果 | {episodes} 回合均值")
    print("-" * 84)
    print(f"  物理环境   : {cfg.OLD_ENV_PATH or '内存新生成'}")
    print(
        f"  负载配置   : mode={arrival_mode} | λ={cfg.LAMBDA_RATE:.2f} req/s | "
        f"每回合 {cfg.NUM_REQUESTS} 请求 | seed_base={eval_seed_base}"
    )
    print(
        f"  核心指标   : SLO={summary['slo_satisfaction_rate'] * 100:5.1f}% "
        f"(TTFT={summary['ttft_slo_rate'] * 100:4.1f}% TPOT={summary['tpot_slo_rate'] * 100:4.1f}%) | "
        f"GP={summary['goodput_rps']:4.1f}/s | P95_TTFT={summary['p95_ttft_s']:5.2f}s | "
        f"均TPOT={summary['avg_tpot_s'] * 1000:4.1f}ms | 均抢占={summary['avg_preemptions']:.1f}"
    )
    print("=" * 84)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="GreedyEq 节点内调度器独立评估脚本")
    parser.add_argument("--old-env", type=str, default=None, help="指定复用已有物理环境快照目录")
    parser.add_argument("--episodes", type=int, default=5, help="评估回合数")
    parser.add_argument(
        "--mode", type=str, default="dynamic", choices=("dynamic", "static"), help="服务能力评估模式"
    )
    parser.add_argument(
        "--arrival-mode",
        type=str,
        default="medium",
        choices=("medium", "uniform", "heterogeneous"),
        help="请求到达模式",
    )
    parser.add_argument("--lambda-rate", type=float, default=None, help="覆盖全网到达率 (req/s)")
    parser.add_argument("--num-requests", type=int, default=None, help="覆盖每回合请求数")
    parser.add_argument("--seed", type=int, default=None, help="覆盖评估起始随机种子")
    args = parser.parse_args()

    evaluate_greedy_eq(
        old_env_path=args.old_env,
        episodes=args.episodes,
        capacity_mode=args.mode,
        arrival_mode=args.arrival_mode,
        lambda_rate=args.lambda_rate,
        num_requests=args.num_requests,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
