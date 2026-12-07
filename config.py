"""多边缘异构 LLM 推理请求调度仿真环境的全局配置文件。"""
from pathlib import Path


# ============================= 路径与数据配置 =============================
BASE_DIR = str(Path(__file__).resolve().parent)  # 项目根目录，作为数据与输出路径基准。
TRACE_D_PATH = str(Path(BASE_DIR) / "dataset/trace_d_processed.jsonl")  # 工作负载数据集路径（当前仅使用 trace_d）。
ENV_KEEP_PATH = str(Path(BASE_DIR) / "environment/env_keep")  # 物理环境快照持久化根目录。
OLD_ENV_PATH = None  # 历史物理环境快照目录；None 表示生成新环境，填写快照目录则直接加载旧环境。
SAVE_GENERATED_ENV = True  # 生成新环境时是否自动持久化保存快照至 ENV_KEEP_PATH，供后续复现。


# ============================= 拓扑与节点配置 =============================
NUM_EDGE_NODES = 5  # 边缘节点总数（全联通拓扑）。
GPUS_PER_NODE = 3  # 每个边缘节点默认部署的 GPU 数量（单卡单实例模式）。
EDGE_LATENCY_RANGE = (0.02, 0.10)  # 边缘节点间全联通通信时延采样范围（秒，即 20~100 ms）。
MAX_ROUTING_HOPS = 1  # 最大跨节点转发跳数：1 表示单跳，大于 1 表示有限多跳，None 表示无限跳。
SIMULATION_TIME_UNIT = "s"  # 内部仿真统一时间单位：秒（加载毫秒 trace 时自动除以 1000）。


# ============================= GPU 静态硬件规格 =============================
GPU_SPECS = {  # 仿真支持的异构单卡硬件规格表（供实例部署与物理推进查询）。
    "A100_80GB_SXM": {  # NVIDIA A100 80GB SXM 单卡规格。
        "vram_gb": 80.0,  # 标称显存容量（GB）。
        "peak_flops_bf16": 312e12,  # BF16 稠密峰值算力（FLOP/s，312 TFLOPS）。
        "mem_bandwidth_bps": 2039e9,  # 标称显存带宽（Byte/s，2039 GB/s）。
        "compute_util": 0.45,  # Prefill 阶段有效算力利用率（MFU，0~1）。
        "bandwidth_util": 0.70,  # Decode 阶段有效显存带宽利用率（0~1）。
        "max_batch_size": 16,  # 单实例最大同时在途请求槽位数 K_s。
    },
    "H100_80GB_SXM": {  # NVIDIA H100 80GB SXM 单卡规格。
        "vram_gb": 80.0,  # 标称显存容量（GB）。
        "peak_flops_bf16": 989.5e12,  # BF16 稠密峰值算力（FLOP/s，989.5 TFLOPS）。
        "mem_bandwidth_bps": 3350e9,  # 标称显存带宽（Byte/s，3350 GB/s）。
        "compute_util": 0.45,  # Prefill 阶段有效算力利用率（MFU，0~1）。
        "bandwidth_util": 0.70,  # Decode 阶段有效显存带宽利用率（0~1）。
        "max_batch_size": 24,  # 单实例最大同时在途请求槽位数 K_s。
    },
    "L40S": {  # NVIDIA L40S 48GB 单卡规格。
        "vram_gb": 48.0,  # 标称显存容量（GB）。
        "peak_flops_bf16": 362.05e12,  # BF16 稠密峰值算力（FLOP/s，362.05 TFLOPS）。
        "mem_bandwidth_bps": 864e9,  # 标称显存带宽（Byte/s，864 GB/s）。
        "compute_util": 0.45,  # Prefill 阶段有效算力利用率（MFU，0~1）。
        "bandwidth_util": 0.70,  # Decode 阶段有效显存带宽利用率（0~1）。
        "max_batch_size": 12,  # 单实例最大同时在途请求槽位数 K_s。
    },
}

GPU_SAMPLING_WEIGHTS = {  # 生成新环境为节点随机配卡时各显卡型号的相对抽样权重（等权即均匀随机）。
    "A100_80GB_SXM": 1.0,  # A100 80GB SXM 被随机抽中的相对权重。
    "H100_80GB_SXM": 1.0,  # H100 80GB SXM 被随机抽中的相对权重。
    "L40S": 1.0,  # L40S 被随机抽中的相对权重。
}


# ============================= LLM 模型静态参数 =============================
MODEL_CONFIG = {  # 单卡单实例部署的大语言模型静态结构参数（默认 Qwen2.5-7B-Instruct）。
    "model_name": "Qwen2.5-7B-Instruct",  # 模型名称标识。
    "total_params": 7.61e9,  # 模型总参数量 P（个）。
    "num_layers": 28,  # Transformer 层数 n_L。
    "num_q_heads": 28,  # 每层查询注意力头数 n_h。
    "num_kv_heads": 4,  # 每层键值注意力头数 n_kv（GQA 结构）。
    "head_dim": 128,  # 单个注意力头的向量维度 d_h。
    "weight_memory_gb": 15.22,  # 模型权重显存占用（GB，同时作为 Decode 单步共享权重读取量）。
    "kv_bytes_per_elem": 2,  # 单个 Key 或 Value 缓存元素的字节数 b_p（BF16/FP16 为 2 字节）。
}


# ============================= 连续批处理执行参数 =============================
PREFILL_CHUNK_SIZE = 512  # Chunked Prefill 每轮单请求允许处理的最大输入 token 数 b。
DEFAULT_COMPUTE_SHARE = 0.5  # 非 RL 基准策略接纳新请求时使用的默认初始算力份额 alpha（0~1）。
MIN_COMPUTE_SHARE = 1e-3  # 算力份额 alpha 下界裁剪值，防止除零。
MAX_COMPUTE_SHARE = 1.0 - 1e-3  # 算力份额 alpha 上界裁剪值，避免挤占在途权重归零。


# ============================= 工作负载与到达分布 =============================
NUM_REQUESTS = 500  # 每回合从 trace_d 中抽样生成的请求总数。
LAMBDA_RATE = 2.0  # 全局泊松到达率（请求/秒）；各边缘节点按到达权重分流。
NODE_ARRIVAL_MODE = "heterogeneous"  # 到达分配模式：heterogeneous 按角色权重分配，uniform 均匀分配。
NODE_ARRIVAL_ROLE_BY_ID = {  # 各边缘节点的到达负载等级（对齐开题实验设定）。
    "Edge-1": "high",  # Edge-1 为高到达率节点。
    "Edge-2": "high",  # Edge-2 为高到达率节点。
    "Edge-3": "medium",  # Edge-3 为中等到达率节点。
    "Edge-4": "low",  # Edge-4 为低到达率节点。
    "Edge-5": "low",  # Edge-5 为低到达率节点。
}
NODE_ARRIVAL_ROLE_WEIGHTS = {  # 不同到达等级的相对分流权重（非绝对到达率）。
    "low": 1.0,  # 低到达等级相对权重。
    "medium": 2.0,  # 中到达等级相对权重。
    "high": 3.0,  # 高到达等级相对权重。
}


# ============================= 观测归一化与奖励配置 =============================
QUEUE_LENGTH_SCALE = 20.0  # 观测特征中等待队列长度的归一化尺度。
TOKEN_LENGTH_SCALE = 4096.0  # 观测特征中请求输入/输出 token 长度的归一化尺度。
TIME_HORIZON_SCALE_S = 60.0  # 观测特征中剩余时限与时延的归一化时间尺度（秒）。
INSTANCE_ADMISSION_FAIL_REWARD = -1.0  # 阶段三所选实例与算力策略校验失败时的即时惩罚奖励。


# ============================= 随机种子与复现控制 =============================
SEED = 42  # 拓扑生成、请求采样与到达过程的基础随机种子。
VARY_EPISODE_SEED = True  # 是否按回合号递增随机种子，使各回合产生不同但可复现的请求流。
