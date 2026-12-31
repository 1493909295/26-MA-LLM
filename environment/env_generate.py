"""物理环境生成、快照持久化/恢复（EnvGenerator / UseOldEnv）与双字段工作负载生成。"""
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd

import config as conf
from environment.edge_node import EdgeNode
from environment.instance import LLMInstance
from environment.request import QUANTILE_KEYS, Request


_GAUSS_Z_SCORES = {
    "q10": -1.28155,
    "q25": -0.67449,
    "q50": 0.0,
    "q75": 0.67449,
    "q90": 1.28155,
    "q95": 1.64485,
}


# ============================= 离线轨迹加载与请求流生成 =============================
@lru_cache(maxsize=4)
def load_trace_dataset(trace_path: str) -> Tuple[Dict[str, Any], ...]:
    """
    读取并缓存双字段 JSONL 轨迹数据集（默认 sharegpt_qwen25_7b_lengths.jsonl）：
    - 自动跳过 true_output_length 为空的超长过滤记录；
    - 校验必要字段（input_length、true_output_length/output_length）。
    """
    path = Path(trace_path)
    if not path.exists():
        raise FileNotFoundError(f"工作负载数据集不存在: {trace_path}")

    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as source:
        for line_no, raw in enumerate(source, start=1):
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            if "input_length" not in item:
                raise ValueError(f"{path.name} 第 {line_no} 行缺少必要字段: input_length")

            true_out = item.get("true_output_length", item.get("output_length"))
            if true_out is None:
                continue  # 跳过因输入超限未推理的记录

            if int(item["input_length"]) <= 0 or int(true_out) <= 0:
                continue
            records.append(item)

    if not records:
        raise ValueError(f"工作负载数据集无有效样本: {trace_path}")
    return tuple(records)


def _compute_node_arrival_probs(
    node_ids: Sequence[str],
    arrival_mode: str,
    arrival_role_by_id: Dict[str, str],
    arrival_role_weights: Dict[str, float],
) -> np.ndarray:
    """根据配置的到达模式与角色权重计算各边缘节点的初始到达分流概率。"""
    num_nodes = len(node_ids)
    if num_nodes == 0:
        raise ValueError("node_ids 不能为空，无法分配请求到达概率。")

    mode = str(arrival_mode).strip().lower()
    if mode == "uniform":
        return np.full(num_nodes, 1.0 / float(num_nodes), dtype=np.float64)

    weights = []
    for node_id in node_ids:
        role = arrival_role_by_id.get(node_id, "medium")
        w = float(arrival_role_weights.get(role, 1.0))
        weights.append(max(w, 0.0))
    weight_arr = np.asarray(weights, dtype=np.float64)
    total = float(weight_arr.sum())
    if total <= 0.0:
        return np.full(num_nodes, 1.0 / float(num_nodes), dtype=np.float64)
    return weight_arr / total


def _build_observed_prediction(
    rec: Dict[str, Any],
    true_out: int,
    pred_mode: str,
    noise_rng: np.random.Generator,
    noise_std: float,
    bias_factor: float,
) -> Tuple[float, float, Dict[str, float]]:
    """
    根据 PRED_OBS_MODE 生成调度器可见的预测输出长度分布（与真实到达流完全解耦）：
    - real_qrf       : 使用数据集中实测的开源 JITServe QRF 预测值；
    - oracle         : 理论上限，全部填入真实输出长度（零不确定性）；
    - gaussian_noise : 在真值上注入受控乘性高斯噪声 N(0, sigma^2)；
    - bias           : 在真值上施加系统性高低估偏移 beta * true_out；
    - coarse_3bin    : 极弱 3 档粗粒度预测（短/中/长三档）；
    - none           : 无长度预测下界（全部置 0.0）。
    """
    mode = str(pred_mode).strip().lower()
    true_f = float(true_out)

    if mode == "real_qrf":
        pm = rec.get("pred_mean")
        ps = rec.get("pred_std")
        pq = rec.get("pred_quantiles")
        mean_val = max(float(pm), 0.0) if pm is not None else true_f
        std_val = max(float(ps), 0.0) if ps is not None else 0.0
        if isinstance(pq, dict):
            quantiles = {
                k: max(float(pq.get(k, mean_val)), 0.0) for k in QUANTILE_KEYS
            }
        else:
            quantiles = {k: mean_val for k in QUANTILE_KEYS}
        return mean_val, std_val, quantiles

    if mode == "oracle":
        return true_f, 0.0, {k: true_f for k in QUANTILE_KEYS}

    if mode == "gaussian_noise":
        sigma = max(float(noise_std), 0.0)
        delta = float(noise_rng.normal(0.0, sigma)) if sigma > 0.0 else 0.0
        p_mean = float(np.clip(true_f * (1.0 + delta), 1.0, 4096.0))
        p_std = p_mean * sigma
        quantiles = {
            k: float(np.clip(p_mean + _GAUSS_Z_SCORES[k] * p_std, 1.0, 4096.0))
            for k in QUANTILE_KEYS
        }
        return p_mean, p_std, quantiles

    if mode == "bias":
        beta = max(float(bias_factor), 0.0)
        p_mean = float(np.clip(true_f * beta, 1.0, 4096.0))
        return p_mean, 0.0, {k: p_mean for k in QUANTILE_KEYS}

    if mode == "coarse_3bin":
        if true_out < 256:
            p_mean, lo, hi = 128.0, 32.0, 256.0
        elif true_out < 768:
            p_mean, lo, hi = 512.0, 256.0, 768.0
        else:
            p_mean, lo, hi = 1200.0, 768.0, 1800.0
        p_std = 0.25 * (hi - lo)
        quantiles = {
            "q10": lo,
            "q25": lo + 0.25 * (hi - lo),
            "q50": p_mean,
            "q75": lo + 0.75 * (hi - lo),
            "q90": hi,
            "q95": hi,
        }
        return p_mean, p_std, quantiles

    if mode == "none":
        return 0.0, 0.0, {k: 0.0 for k in QUANTILE_KEYS}

    raise ValueError(
        f"不支持的 PRED_OBS_MODE={pred_mode}，可选: "
        "real_qrf / oracle / gaussian_noise / bias / coarse_3bin / none"
    )


def generate_requests(
    num_requests: int,
    lambda_rate: float,
    trace_path: str,
    node_ids: Sequence[str],
    arrival_mode: str = "heterogeneous",
    arrival_role_by_id: Optional[Dict[str, str]] = None,
    arrival_role_weights: Optional[Dict[str, float]] = None,
    rng: Optional[np.random.Generator] = None,
    episode_prefix: str = "",
    config=None,
) -> List[Request]:
    """
    从双字段轨迹数据集抽样生成单个回合的泊松到达请求流：
    - 先固定抽样到达时刻、源节点与真实轨迹，再独立生成预测观测分布，确保不同 PRED_OBS_MODE 下
      同种子请求流严格对齐（便于预测误差敏感性对比实验）；
    - 按解耦公式分配 TTFT / TPOT 软 SLO（完全不依赖未知的真实输出长度）。
    """
    cfg = conf if config is None else config
    num_requests = int(num_requests)
    lambda_rate = float(lambda_rate)
    if num_requests <= 0:
        return []
    if lambda_rate <= 0.0:
        raise ValueError(f"LAMBDA_RATE 必须大于 0，当前为 {lambda_rate}")

    records = load_trace_dataset(trace_path)
    generator = np.random.default_rng() if rng is None else rng

    role_map = cfg.NODE_ARRIVAL_ROLE_BY_ID if arrival_role_by_id is None else arrival_role_by_id
    role_weights = (
        cfg.NODE_ARRIVAL_ROLE_WEIGHTS if arrival_role_weights is None else arrival_role_weights
    )
    node_probs = _compute_node_arrival_probs(node_ids, arrival_mode, role_map, role_weights)

    # 1. 先抽样与预测模式无关的到达过程与真实请求样本（保证跨模式严格同流）
    sampled_indices = generator.integers(low=0, high=len(records), size=num_requests)
    inter_arrivals = generator.exponential(scale=1.0 / lambda_rate, size=num_requests)
    arrival_times = np.cumsum(inter_arrivals)
    origin_indices = generator.choice(len(node_ids), size=num_requests, p=node_probs)

    # 2. 为预测噪声派生独立子 RNG，避免噪声采样扰乱后续外部随机数状态
    noise_seed = int(generator.integers(0, 2**31 - 1))
    noise_rng = np.random.default_rng(noise_seed)

    pred_mode = str(getattr(cfg, "PRED_OBS_MODE", "real_qrf"))
    noise_std = float(getattr(cfg, "PRED_NOISE_STD", 0.30))
    bias_factor = float(getattr(cfg, "PRED_BIAS_FACTOR", 1.0))
    ttft_base = float(getattr(cfg, "TTFT_SLO_BASE_S", 2.0))
    ttft_per_tok = float(getattr(cfg, "TTFT_SLO_PER_TOKEN_S", 0.001))
    tpot_slo = float(getattr(cfg, "TPOT_SLO_S", 0.06))

    prefix = f"{episode_prefix}__" if episode_prefix else ""
    requests: List[Request] = []
    for idx in range(num_requests):
        rec = records[int(sampled_indices[idx])]
        origin_node = str(node_ids[int(origin_indices[idx])])
        req_id = f"{prefix}req_{idx:06d}"

        in_len = max(int(rec["input_length"]), 1)
        true_out = max(int(rec.get("true_output_length", rec.get("output_length"))), 1)
        pred_mean, pred_std, pred_quantiles = _build_observed_prediction(
            rec=rec,
            true_out=true_out,
            pred_mode=pred_mode,
            noise_rng=noise_rng,
            noise_std=noise_std,
            bias_factor=bias_factor,
        )
        ttft_slo_s = ttft_base + ttft_per_tok * float(in_len)
        source_id = rec.get("source_id", rec.get("request_id"))

        req = Request(
            request_id=req_id,
            input_length=in_len,
            true_output_length=true_out,
            ttft_slo_s=ttft_slo_s,
            tpot_slo_s=tpot_slo,
            pred_mean=pred_mean,
            pred_std=pred_std,
            pred_quantiles=pred_quantiles,
            req_type=str(rec.get("type", "text")),
            source_trace_id=str(source_id) if source_id is not None else None,
            origin_node_id=origin_node,
            current_node_id=origin_node,
        )
        req.set_arrive_time(float(arrival_times[idx]))
        requests.append(req)

    requests.sort(key=lambda r: r.arrive_time)
    return requests


# ============================= 物理环境生成与持久化 =============================
class EnvGenerator:
    """负责根据 config.py 生成多边缘节点、异构单卡实例及全联通随机通信时延图。"""

    def __init__(self, config=None):
        self.config = conf if config is None else config
        self.num_edge_nodes: int = int(self.config.NUM_EDGE_NODES)
        self.gpus_per_node: int = int(self.config.GPUS_PER_NODE)
        self.edge_latency_range: Tuple[float, float] = tuple(self.config.EDGE_LATENCY_RANGE)
        self.env_keep_path: str = str(self.config.ENV_KEEP_PATH)

        self.global_node_list: List[EdgeNode] = []
        self.node_graph: Optional[nx.Graph] = None
        self.last_saved_dir: Optional[str] = None

    def _sample_node_gpu_models(self, rng: np.random.Generator) -> List[str]:
        """按 GPUS_PER_NODE 从 GPU_SPECS 中随机为当前边缘节点分配显卡型号，构造异构节点。"""
        if self.gpus_per_node <= 0:
            raise ValueError(f"GPUS_PER_NODE 必须大于 0，当前为 {self.gpus_per_node}")

        gpu_pool = list(self.config.GPU_SPECS.keys())
        if not gpu_pool:
            raise ValueError("config.GPU_SPECS 不能为空，无法随机分配显卡。")

        weight_map = getattr(self.config, "GPU_SAMPLING_WEIGHTS", None)
        if weight_map:
            weights = np.array(
                [max(float(weight_map.get(model, 0.0)), 0.0) for model in gpu_pool],
                dtype=np.float64,
            )
            total_w = float(weights.sum())
            probs = weights / total_w if total_w > 0.0 else None
        else:
            probs = None

        sampled_indices = rng.choice(len(gpu_pool), size=self.gpus_per_node, replace=True, p=probs)
        return [gpu_pool[int(idx)] for idx in sampled_indices]

    def generate_environment(
        self,
        edge_latency_range: Optional[Tuple[float, float]] = None,
        seed: Optional[int] = None,
        save_snapshot: Optional[bool] = None,
    ) -> Tuple[List[EdgeNode], nx.Graph]:
        """生成多边缘异构节点（每节点随机配卡、单卡单实例）以及全联通对称随机时延图。"""
        if edge_latency_range is not None:
            self.edge_latency_range = (float(edge_latency_range[0]), float(edge_latency_range[1]))
        low, high = self.edge_latency_range
        if low < 0.0 or high < low:
            raise ValueError(f"无效的通信时延范围 EDGE_LATENCY_RANGE={self.edge_latency_range}")

        rng = np.random.default_rng(self.config.SEED if seed is None else seed)
        self.global_node_list = []
        self.node_graph = nx.Graph()

        # 1. 创建边缘节点，并为每个节点随机分配 GPUS_PER_NODE 张异构显卡（单卡单实例）
        role_map = getattr(self.config, "NODE_ARRIVAL_ROLE_BY_ID", {})
        for node_idx in range(1, self.num_edge_nodes + 1):
            node_id = f"Edge-{node_idx}"
            arrival_role = str(role_map.get(node_id, "medium"))
            node = EdgeNode(node_id=node_id, arrival_role=arrival_role)

            gpu_models = self._sample_node_gpu_models(rng)
            for gpu_idx, gpu_model in enumerate(gpu_models, start=1):
                inst = LLMInstance(
                    instance_id=f"{node_id}-GPU-{gpu_idx}",
                    node_id=node_id,
                    gpu_model=gpu_model,
                    gpu_spec=self.config.GPU_SPECS[gpu_model],
                    model_config=self.config.MODEL_CONFIG,
                    prefill_chunk_size=self.config.PREFILL_CHUNK_SIZE,
                    min_prefill_chunk_size=getattr(self.config, "MIN_PREFILL_CHUNK_SIZE", 32),
                    kv_admission_quantile=getattr(self.config, "KV_ADMISSION_QUANTILE", "none"),
                    kv_overcommit_ratio=getattr(self.config, "KV_OVERCOMMIT_RATIO", 1.0),
                    kv_admission_watermark=getattr(self.config, "KV_ADMISSION_WATERMARK", 0.05),
                )
                node.add_instance(inst)

            self.global_node_list.append(node)
            self.node_graph.add_node(node.node_id, node_instance=node)

        # 2. 构建全联通图并从设定范围内随机采样节点间对称通信时延（单位：秒）
        for i in range(self.num_edge_nodes):
            for j in range(i + 1, self.num_edge_nodes):
                latency_s = round(float(rng.uniform(low, high)), 6)
                self.node_graph.add_edge(
                    self.global_node_list[i].node_id,
                    self.global_node_list[j].node_id,
                    weight=latency_s,
                )

        should_save = (
            bool(getattr(self.config, "SAVE_GENERATED_ENV", True))
            if save_snapshot is None
            else bool(save_snapshot)
        )
        if should_save:
            self.keep_environment_state()

        return self.global_node_list, self.node_graph

    def keep_environment_state(self) -> str:
        """将生成的节点、实例和全联通时延图持久化至 env_keep 目录，便于后续复现。"""
        folder_name = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        target_dir = os.path.join(self.env_keep_path, folder_name)
        os.makedirs(target_dir, exist_ok=True)

        node_records = []
        for node in self.global_node_list:
            links = []
            if self.node_graph is not None and node.node_id in self.node_graph:
                for neighbor in sorted(self.node_graph.neighbors(node.node_id)):
                    weight = self.node_graph[node.node_id][neighbor].get("weight", 0.0)
                    links.append(f"{neighbor}({weight:.6f}s)")
            node_records.append(
                {
                    "node_id": node.node_id,
                    "arrival_role": node.arrival_role,
                    "edge_topology_links": "; ".join(links),
                }
            )
        pd.DataFrame(node_records).to_csv(
            os.path.join(target_dir, "edge_nodes.csv"), index=False, encoding="utf-8-sig"
        )

        instance_records = []
        for node in self.global_node_list:
            for inst in node.instance_list:
                instance_records.append(
                    {
                        "instance_id": inst.instance_id,
                        "node_id": node.node_id,
                        "gpu_model": inst.gpu_model,
                        "model_name": inst.model_config.get("model_name", "unknown"),
                    }
                )
        pd.DataFrame(instance_records).to_csv(
            os.path.join(target_dir, "instances.csv"), index=False, encoding="utf-8-sig"
        )

        info_path = os.path.join(target_dir, "env_information.txt")
        with open(info_path, "w", encoding="utf-8") as f:
            f.write("================ LLM 边缘调度环境快照 ================\n")
            f.write(f"生成时间         : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"边缘节点数量     : {len(self.global_node_list)} 个\n")
            f.write(f"实例化显卡总数   : {len(instance_records)} 张\n")
            f.write(f"部署模型         : {self.config.MODEL_CONFIG['model_name']}\n")
            f.write(f"节点间时延范围   : {self.edge_latency_range} s\n")
            f.write(
                f"显存扣减参数     : util={getattr(self.config, 'GPU_MEMORY_UTILIZATION', 0.85):.2f}, "
                f"overhead={getattr(self.config, 'RUNTIME_OVERHEAD_GB', 3.5):.2f} GB, "
                f"frag={getattr(self.config, 'KV_FRAG_RATIO', 0.05):.2f}, "
                f"watermark={getattr(self.config, 'KV_ADMISSION_WATERMARK', 0.05):.2f}\n"
            )
            f.write("=====================================================\n")

        self.last_saved_dir = target_dir
        return target_dir


class UseOldEnv:
    """从 env_keep 快照目录恢复完全一致的边缘节点、异构实例和全联通通信时延图。"""

    def __init__(self, target_env_folder: str, config=None):
        self.config = conf if config is None else config
        self.env_keep_path: str = str(target_env_folder)
        self.num_edge_nodes: int = 0
        self.edge_latency_range: Optional[Tuple[float, float]] = None
        self.global_node_list: List[EdgeNode] = []
        self.node_graph: nx.Graph = nx.Graph()
        self.load_environment()

    def load_environment(self) -> None:
        if not os.path.exists(self.env_keep_path):
            raise FileNotFoundError(f"找不到指定的历史环境目录: {self.env_keep_path}")

        info_path = os.path.join(self.env_keep_path, "env_information.txt")
        if os.path.exists(info_path):
            with open(info_path, "r", encoding="utf-8") as f:
                content = f.read()
                lat_match = re.search(r"节点间时延范围\s*:\s*\((.*?)\)", content)
                if lat_match:
                    self.edge_latency_range = tuple(map(float, lat_match.group(1).split(",")))

        # 1. 恢复边缘节点
        node_df = pd.read_csv(os.path.join(self.env_keep_path, "edge_nodes.csv"))
        node_map: Dict[str, EdgeNode] = {}
        for _, row in node_df.iterrows():
            node_id = str(row["node_id"])
            role = str(row.get("arrival_role", "medium"))
            node = EdgeNode(node_id=node_id, arrival_role=role)
            self.global_node_list.append(node)
            node_map[node_id] = node
            self.node_graph.add_node(node_id, node_instance=node)

        # 2. 恢复全联通通信时延边
        for _, row in node_df.iterrows():
            src_id = str(row["node_id"])
            links_str = str(row.get("edge_topology_links", ""))
            if not links_str or links_str == "nan":
                continue
            for link in links_str.split(";"):
                link = link.strip()
                if not link:
                    continue
                match = re.match(r"^(.*?)\(([\d\.]+)s\)$", link)
                if match:
                    dst_id = match.group(1).strip()
                    weight = float(match.group(2))
                    self.node_graph.add_edge(src_id, dst_id, weight=weight)

        # 3. 恢复单卡单实例并挂载到所属节点
        inst_df = pd.read_csv(os.path.join(self.env_keep_path, "instances.csv"))
        for _, row in inst_df.iterrows():
            node_id = str(row["node_id"])
            gpu_model = str(row["gpu_model"])
            inst = LLMInstance(
                instance_id=str(row["instance_id"]),
                node_id=node_id,
                gpu_model=gpu_model,
                gpu_spec=self.config.GPU_SPECS[gpu_model],
                model_config=self.config.MODEL_CONFIG,
                prefill_chunk_size=self.config.PREFILL_CHUNK_SIZE,
                min_prefill_chunk_size=getattr(self.config, "MIN_PREFILL_CHUNK_SIZE", 32),
                kv_admission_quantile=getattr(self.config, "KV_ADMISSION_QUANTILE", "none"),
                kv_overcommit_ratio=getattr(self.config, "KV_OVERCOMMIT_RATIO", 1.0),
                kv_admission_watermark=getattr(self.config, "KV_ADMISSION_WATERMARK", 0.05),
            )
            if node_id not in node_map:
                raise ValueError(f"实例 {inst.instance_id} 指向不存在的节点: {node_id}")
            node_map[node_id].add_instance(inst)

        self.num_edge_nodes = len(self.global_node_list)


def build_or_load_environment(
    old_env_path: Optional[str] = None,
    config=None,
    seed: Optional[int] = None,
    save_snapshot: Optional[bool] = None,
) -> Union[EnvGenerator, UseOldEnv]:
    """
    统一环境构建入口：
    - 若指定了 old_env_path（或 config.OLD_ENV_PATH 非空），则从快照目录加载旧环境；
    - 否则按 config 参数调用 EnvGenerator 随机配卡生成新的异构边缘环境。
    """
    cfg = conf if config is None else config
    resolved_path = old_env_path if old_env_path is not None else getattr(cfg, "OLD_ENV_PATH", None)
    if resolved_path is not None:
        return UseOldEnv(target_env_folder=str(resolved_path), config=cfg)

    generator = EnvGenerator(config=cfg)
    generator.generate_environment(
        edge_latency_range=cfg.EDGE_LATENCY_RANGE,
        seed=seed,
        save_snapshot=save_snapshot,
    )
    return generator
