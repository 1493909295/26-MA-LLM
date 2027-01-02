"""多边缘异构 LLM 推理请求调度仿真环境的全局配置文件。"""
from pathlib import Path


# ============================= 路径与数据配置 =============================
BASE_DIR = str(Path(__file__).resolve().parent)  # 项目根目录，作为数据与输出路径基准。
SHAREGPT_TRACE_PATH = str(
    Path(BASE_DIR) / "dataset/sharegpt/sharegpt_qwen25_7b_lengths.jsonl"
)  # ShareGPT + Qwen2.5-7B 实测与 QRF 预测双字段工作负载数据集路径。
TRACE_PATH = SHAREGPT_TRACE_PATH  # 默认工作负载数据集路径。
TRACE_D_PATH = str(Path(BASE_DIR) / "dataset/trace_d_processed.jsonl")  # 历史遗留 trace_d 数据集路径（仅作兼容留存）。
ENV_KEEP_PATH = str(Path(BASE_DIR) / "environment/env_keep")  # 物理环境快照持久化根目录。
RESULT_DIR = str(Path(BASE_DIR) / "result")  # 实验结果与训练模型输出根目录。
EDGE_ROUTER_RESULT_DIR = str(Path(BASE_DIR) / "result/edge_router")  # 节点间（边缘路由层）模型与训练日志目录。
NODE_SCHEDULER_RESULT_DIR = str(Path(BASE_DIR) / "result/node_scheduler")  # 节点内调度层模型与训练日志目录。
OLD_ENV_PATH = None  # 历史物理环境快照目录；None 表示生成新环境，填写快照目录则直接加载旧环境。
SAVE_GENERATED_ENV = True  # 生成新环境时是否自动持久化保存快照至 ENV_KEEP_PATH，供后续复现。


# ============================= 拓扑与节点配置 =============================
NUM_EDGE_NODES = 5  # 边缘节点总数（全联通拓扑）。
GPUS_PER_NODE = 3  # 每个边缘节点默认部署的 GPU 数量（单卡单实例模式）。
EDGE_LATENCY_RANGE = (0.02, 0.10)  # 边缘节点间全联通通信时延采样范围（秒，即 20~100 ms）。
MAX_ROUTING_HOPS = 1  # 最大跨节点转发跳数：1 表示单跳，大于 1 表示有限多跳，None 表示无限跳。
SIMULATION_TIME_UNIT = "s"  # 内部仿真统一时间单位：秒（加载毫秒 trace 时自动除以 1000）。


# ============================= GPU 静态硬件规格 =============================
# 默认 vLLM 物理显存扣减与防抖动水位线参数（可被 GPU_SPECS 中单卡字段覆写）
GPU_MEMORY_UTILIZATION = 0.85  # 显存安全利用率上限（对齐 vLLM gpu_memory_utilization）。
RUNTIME_OVERHEAD_GB = 3.5  # CUDA 上下文、PyTorch 分配器、前向激活值工作区与 CUDA Graph 开销（GB）。
KV_FRAG_RATIO = 0.05  # PagedAttention 分页块对齐与内部碎片损耗比例（0~1）。
KV_ADMISSION_WATERMARK = 0.05  # 非空实例新请求入批预留的物理 KV 水位线（防止 100% 满载下高频抢占抖动）。

GPU_SPECS = {  # 仿真支持的异构边缘单卡硬件规格表（24GB 级边缘推理卡，适配 Qwen2.5-7B 物理显存约束）。
    "RTX_4090_24GB": {  # NVIDIA RTX 4090 24GB 边缘高性能卡规格。
        "vram_gb": 24.0,  # 标称显存容量（GB）。
        "peak_flops_bf16": 330.0e12,  # BF16 稠密峰值算力（FLOP/s，330 TFLOPS）。
        "mem_bandwidth_bps": 1008e9,  # 标称显存带宽（Byte/s，1008 GB/s）。
        "compute_util": 0.45,  # Prefill 阶段有效算力利用率（MFU，0~1）。
        "bandwidth_util": 0.70,  # Decode 阶段有效显存带宽利用率（0~1）。
        "gpu_memory_utilization": 0.85,  # 显存安全利用率系数。
        "runtime_overhead_gb": 3.5,  # 运行时非 KV 显存开销（GB）。
        "kv_frag_ratio": 0.05,  # PagedAttention 碎片损耗比例。
        "max_batch_size": 128,  # 单实例最大同时在途请求槽位数 K_s（不早于 KV 容量形成人为瓶颈）。
    },
    "A10G_24GB": {  # NVIDIA A10G 24GB 边缘主流推理卡规格。
        "vram_gb": 24.0,  # 标称显存容量（GB）。
        "peak_flops_bf16": 125.0e12,  # BF16 稠密峰值算力（FLOP/s，125 TFLOPS）。
        "mem_bandwidth_bps": 600e9,  # 标称显存带宽（Byte/s，600 GB/s）。
        "compute_util": 0.45,  # Prefill 阶段有效算力利用率（MFU，0~1）。
        "bandwidth_util": 0.70,  # Decode 阶段有效显存带宽利用率（0~1）。
        "gpu_memory_utilization": 0.85,  # 显存安全利用率系数。
        "runtime_overhead_gb": 3.5,  # 运行时非 KV 显存开销（GB）。
        "kv_frag_ratio": 0.05,  # PagedAttention 碎片损耗比例。
        "max_batch_size": 96,  # 单实例最大同时在途请求槽位数 K_s。
    },
    "L4_24GB": {  # NVIDIA L4 24GB 低功耗边缘推理卡规格。
        "vram_gb": 24.0,  # 标称显存容量（GB）。
        "peak_flops_bf16": 121.0e12,  # BF16 稠密峰值算力（FLOP/s，121 TFLOPS）。
        "mem_bandwidth_bps": 300e9,  # 标称显存带宽（Byte/s，300 GB/s）。
        "compute_util": 0.45,  # Prefill 阶段有效算力利用率（MFU，0~1）。
        "bandwidth_util": 0.70,  # Decode 阶段有效显存带宽利用率（0~1）。
        "gpu_memory_utilization": 0.85,  # 显存安全利用率系数。
        "runtime_overhead_gb": 3.5,  # 运行时非 KV 显存开销（GB）。
        "kv_frag_ratio": 0.05,  # PagedAttention 碎片损耗比例。
        "max_batch_size": 72,  # 单实例最大同时在途请求槽位数 K_s（二进制 GiB 下满足 KV 可达性）。
    },
}

GPU_SAMPLING_WEIGHTS = {  # 生成新环境为节点随机配卡时各显卡型号的相对抽样权重（等权即均匀随机）。
    "RTX_4090_24GB": 1.0,  # RTX 4090 24GB 被随机抽中的相对权重。
    "A10G_24GB": 1.0,  # A10G 24GB 被随机抽中的相对权重。
    "L4_24GB": 1.0,  # L4 24GB 被随机抽中的相对权重。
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
PREFILL_CHUNK_SIZE = 1024  # 单轮融合迭代允许注入的最大 Prefill Token 总预算 B_max。
MIN_PREFILL_CHUNK_SIZE = 32  # 单条活跃 Prefill 请求每轮保底处理的最小分块粒度 q_min（对齐分页块整数倍）。
DEFAULT_COMPUTE_SHARE = 1.0  # 非 RL 基准策略在无其他 Prefill 竞争时使用的默认满额配额份额 alpha。
MIN_COMPUTE_SHARE = 0.03  # 连续配额份额 alpha 下界裁剪值（约对应 MIN_PREFILL_CHUNK_SIZE / PREFILL_CHUNK_SIZE）。
MAX_COMPUTE_SHARE = 1.0  # 连续配额份额 alpha 上界裁剪值（1.0 表示允许占满单轮 Prefill 预算 B_max）。


# ============================= 软违约 SLO、动态显存与预测模式配置 =============================
TTFT_SLO_BASE_S = 1.0  # 首 Token 响应时限基础项（秒）；设 PER_TOKEN=0.0 即退化为纯常数 TTFT SLO。
TTFT_SLO_PER_TOKEN_S = 0.0005  # 首 Token 响应时限随输入长度放宽的斜率（秒/token）。
TPOT_SLO_S = 0.045  # 每生成 Token 平均时延上限（秒/token，0.045s 对应约 22.2 tok/s，适配 24GB 边缘卡带宽）。

KV_ADMISSION_QUANTILE = "none"  # 入批基础 KV 准入模式：none 对齐原生 vLLM（仅查槽位与物理输入显存）；可选 q95 / q90 / q75 / q50 / mean。
KV_OVERCOMMIT_RATIO = 1.0  # 预测显存准入允许的超卖比例（1.0 表示不主动超卖，>1.0 允许适度超卖）。
PREEMPTION_MODE = "recompute"  # 物理显存溢出时的抢占策略（当前采用 vLLM 默认重算模式 recompute）。

PRED_OBS_MODE = "real_qrf"  # 观测与准入使用的预测模式：real_qrf / oracle / gaussian_noise / bias / coarse_3bin / none。
PRED_NOISE_STD = 0.30  # 当 PRED_OBS_MODE="gaussian_noise" 时注入的乘性高斯噪声标准差 sigma。
PRED_BIAS_FACTOR = 1.0  # 当 PRED_OBS_MODE="bias" 时施加的系统性偏移系数 beta（<1 低估，>1 高估）。


# ============================= 工作负载与到达分布 =============================
NUM_REQUESTS = 1000  # 每回合从默认数据集抽样生成的请求总数。
LAMBDA_RATE = 45.0  # 全局泊松到达率（请求/秒）；各边缘节点按到达权重分流。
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
NODE_SLO_WINDOW_SIZE = 20  # 节点观测中近期 SLO 达标率的滑动窗口大小（最近 W 条已完成请求）。
NODE_SLO_PRIOR_COUNT = 5  # 节点 SLO 滑动窗口冷启动平滑伪样本数 m（样本数 < m 时以乐观先验补足，满 m 条后无偏）。
LOCAL_OUTBOUND_DECAY_TAU_S = 3.0  # 局部观测中本节点自身历史外发记录的连续时间指数衰减常数（秒，<=0 关闭）。
INSTANCE_ADMISSION_FAIL_REWARD = -1.0  # 阶段三所选实例与算力策略校验失败时的即时惩罚奖励。
ENABLE_DISPATCH_FALLBACK = True  # 主实例选择器校验失败后，是否在同一派发轮次内顺延探测本节点其余空闲/可容纳实例。
ENABLE_EMPTY_NODE_GUARD = True  # 全节点所有实例均空载但等待队列非空时，是否强制兜底派发首条物理可容纳请求防永久停滞。


# ============================= 随机种子与复现控制 =============================
SEED = 42  # 拓扑生成、请求采样与到达过程的基础随机种子。
VARY_EPISODE_SEED = True  # 是否按回合号递增随机种子，使各回合产生不同但可复现的请求流。


# ============================= 节点内 SAC 调度器配置 =============================
SAC_DEVICE = "auto"  # 训练设备：auto 自动优先选 CUDA GPU，可显式设为 cuda:0 / cpu / mps。
SAC_USE_AMP = False  # CUDA 上是否开启自动混合精度（小 MLP 默认关闭以保证数值稳健，大模型可开启）。
SAC_USE_CPU_INFERENCE_SYNC = True  # 是否使用 CPU 轻量推理副本执行单步选动作，消除仿真循环内 CPU↔GPU 同步开销。
SAC_STAGING_FLUSH_SIZE = 64  # CPU 暂存经验达到该条数时整块搬运至 GPU 常驻回放池，减少 H2D 传输次数。
SAC_TRAIN_ARRIVAL_MODE = "uniform"  # 节点内 SAC 独立训练时的到达分配模式：uniform 表示各节点均等采用 medium 到达率。
SAC_TRAIN_LAMBDA_RATE = None  # 节点内 SAC 独立训练时的全网到达率（请求/秒）；None 表示按 medium 节点等效到达率自动折算。
SAC_LOCAL_ARRIVAL_WINDOW_S = 30.0  # 计算节点近期本地到达强度的滑动时间窗口长度（秒）。

SAC_HIDDEN_DIM = 128  # Hybrid-SAC Actor 与双 Q Critic 的隐藏层维度。
SAC_GAMMA = 0.98  # 节点内调度决策的未来回报折扣系数。
SAC_TAU = 0.005  # 目标 Critic 网络软更新比例（Polyak 平均系数）。
SAC_ACTOR_LR = 3e-4  # Actor 网络学习率。
SAC_CRITIC_LR = 3e-4  # 双 Q Critic 网络学习率。
SAC_ALPHA_LR = 3e-4  # 离散与连续熵温度参数（alpha_d / alpha_c）的学习率。
SAC_INIT_ALPHA_D = 0.2  # 离散分支（实例选择）熵温度初值。
SAC_INIT_ALPHA_C = 0.2  # 连续分支（算力份额）熵温度初值。
SAC_TARGET_ENTROPY_RATIO_D = 0.35  # 离散分支目标熵占 log(有效实例数) 的比例。
SAC_TARGET_ENTROPY_C = -0.5  # 连续分支（1 维算力份额）的目标熵。
SAC_MAX_GRAD_NORM = 5.0  # Actor 与 Critic 反向传播的梯度范数裁剪上限。
SAC_POLICY_UPDATE_INTERVAL = 2  # 每更新多少次 Critic，更新一次 Actor 与双熵温度。

SAC_EPISODES = 200  # 节点内 SAC 独立训练的总回合数。
SAC_REPLAY_CAPACITY = 100000  # GPU 常驻经验回放池最大容量（条）。
SAC_BATCH_SIZE = 512  # 每次 GPU 梯度更新采样的批量大小（增大 batch 以提升 GPU 利用率）。
SAC_WARMUP_STEPS = 1000  # 训练初期采用随机探索采样动作的总决策步数。
SAC_LEARNING_STARTS = 1024  # 经验池累计达到该条数后开始执行网络参数更新。
SAC_TRAIN_EVERY = 32  # 每新增多少次决策触发一次 GPU 集中更新（减少仿真与训练频繁切换）。
SAC_UPDATES_PER_TRAIN = 8  # 每次触发训练时在 GPU 上连续执行的梯度更新次数。
SAC_EPISODE_END_UPDATES = 16  # 每回合结束时额外执行的集中 GPU 更新次数。
SAC_LOG_INTERVAL = 1  # 每隔多少回合在终端打印一次训练进度摘要。
SAC_CHECKPOINT_INTERVAL = 50  # 每隔多少回合保存一次周期检查点模型。
SAC_EVAL_EPISODES = 5  # 训练结束后冻结权重评估与基线对比的测试回合数。

SAC_COMPLETION_REWARD = 2.5  # 请求在实例上成功完成时获得的一次性基础正奖励。
SAC_LATENCY_COST_WEIGHT = 0.5  # 请求端到端完成时长相对等效 SLO 预算比值的惩罚权重。
SAC_SLO_OVERAGE_WEIGHT = 1.0  # TTFT / TPOT 连续超标程度的平滑惩罚权重（防违约摆烂、压缩尾延迟）。
SAC_TTFT_VIOLATION_PENALTY = 1.0  # 请求发生 TTFT 软违约时扣除的门槛惩罚。
SAC_TPOT_VIOLATION_PENALTY = 1.0  # 请求发生 TPOT 软违约时扣除的门槛惩罚。
SAC_PREEMPTION_PENALTY = 1.5  # 请求在实例上遭遇单次 OOM 抢占重算时的即时惩罚。


# ============================= 节点间路由底层配对配置 =============================
EDGE_ROUTER_NODE_SCHEDULER = "vllm_native"  # 路由层训练/评估时搭配的节点内执行器：可选 vllm_native / greedy_eq / sac / default。
EDGE_ROUTER_GREEDY_EQ_MODE = "dynamic"  # 当选用 greedy_eq 时的实例服务能力模式：dynamic（动态均摊）或 static（静态峰值）。
EDGE_ROUTER_NODE_SAC_CKPT = None  # 当选用 sac 时加载的冻结节点内模型权重路径（相对项目根目录或绝对路径）。


# ============================= 节点间 MASAC 基线配置 =============================
MASAC_DEVICE = "auto"  # MASAC 训练设备：auto 自动优先选 CUDA GPU，可显式设为 cuda:0 / cpu / mps。
MASAC_USE_AMP = False  # CUDA 上是否开启自动混合精度（小 MLP 默认关闭以保证数值稳健）。
MASAC_USE_CPU_INFERENCE_SYNC = True  # 是否使用 CPU 轻量推理副本执行单步路由决策，消除仿真循环内 CPU↔GPU 同步开销。
MASAC_STAGING_FLUSH_SIZE = 64  # CPU 暂存路由经验达到该条数时整块搬运至 GPU 常驻回放池，减少 H2D 传输次数。

MASAC_HIDDEN_DIM = 256  # 共享离散 Actor 与集中式全局 Twin Q Critic 的隐藏层维度。
MASAC_GAMMA = 0.90  # 固定步长折扣系数回退值（仅当 MASAC_DISCOUNT_HORIZON_S 为 None 或 <=0 时启用）。
MASAC_DISCOUNT_HORIZON_S = 0.5  # 全网合作式 Semi-MDP 连续时间指数折扣常数 tau_gamma（秒）：eff_gamma = exp(-dt / tau_gamma)。
MASAC_TAU = 0.005  # 目标 Critic 网络软更新比例（Polyak 平均系数）。
MASAC_ACTOR_LR = 3e-4  # 共享 Actor 网络学习率。
MASAC_CRITIC_LR = 3e-4  # 集中式双 Q Critic 网络学习率。
MASAC_ALPHA_LR = 3e-4  # 离散策略熵温度参数 alpha 的学习率。
MASAC_INIT_ALPHA = 0.2  # 离散策略熵温度初值，控制初期探索强度。
MASAC_TARGET_ENTROPY_RATIO = 0.30  # 目标策略熵占 log(合法动作数) 的比例。
MASAC_MAX_GRAD_NORM = 5.0  # Actor 与 Critic 反向传播的梯度范数裁剪上限。
MASAC_POLICY_UPDATE_INTERVAL = 2  # 每更新多少次 Critic，更新一次 Actor 与熵温度 alpha。

MASAC_EPISODES = 400  # 节点间 MASAC 训练总回合数。
MASAC_REPLAY_CAPACITY = 200000  # GPU 常驻路由经验回放池最大容量（条）。
MASAC_BATCH_SIZE = 512  # 每次 GPU 梯度更新采样的批量大小（增大 batch 拉高 GPU 利用率）。
MASAC_WARMUP_STEPS = 2000  # 训练初期采用合法动作均匀随机探索的总路由决策步数。
MASAC_LEARNING_STARTS = 2048  # 经验池累计达到该条数后开始执行网络参数更新。
MASAC_TRAIN_EVERY = 32  # 每新增多少次路由决策触发一次 GPU 集中更新。
MASAC_UPDATES_PER_TRAIN = 8  # 每次触发训练时在 GPU 上连续执行的梯度更新次数。
MASAC_EPISODE_END_UPDATES = 16  # 每回合结束时额外执行的集中 GPU 更新次数。
MASAC_LOG_INTERVAL = 1  # 每隔多少回合在终端打印一次训练进度摘要。
MASAC_CHECKPOINT_INTERVAL = 200  # 每隔多少回合保存一次周期检查点模型。
MASAC_EVAL_EPISODES = 5  # 训练结束后冻结权重评估与基线对比的测试回合数。
MASAC_EVAL_DETERMINISTIC = False  # 冻结评估时是否使用确定性 argmax；False 表示按混合策略 pi(a|o) 可复现随机分流（推荐，避免 POMDP 单节点踩踏）。
MASAC_EVAL_TEMPERATURE = 1.0  # 冻结随机评估时的 softmax 温度系数（1.0 为与训练一致的原分布，<1.0 适度锐化）。

MASAC_COMPLETION_REWARD = 0.5  # 请求最终成功完成时回填给路由决策链的基础正奖励（零中心化防 Q 值虚高）。
MASAC_LATENCY_COST_WEIGHT = 0.5  # 请求端到端完成时长相对等效 SLO 预算比值的惩罚权重。
MASAC_SLO_OVERAGE_WEIGHT = 1.0  # TTFT / TPOT 连续超标程度的平滑惩罚权重（防违约摆烂、压缩尾延迟）。
MASAC_TTFT_VIOLATION_PENALTY = 1.0  # 请求发生 TTFT 软违约时扣除的门槛惩罚。
MASAC_TPOT_VIOLATION_PENALTY = 1.0  # 请求发生 TPOT 软违约时扣除的门槛惩罚。
MASAC_PREEMPTION_PENALTY = 1.5  # 请求全程每遭遇 1 次 OOM 抢占重算扣除的显存超卖惩罚。
MASAC_FORWARD_BASE_PENALTY = 0.10  # 每次跨边缘节点转发的基础开销惩罚。
MASAC_TRANSFER_LATENCY_WEIGHT = 1.0  # 单跳跨节点传输时延相对时间尺度归一化后的惩罚权重。
MASAC_MULTIHOP_PENALTY_COEFF = 0.08  # 第 k 跳额外多跳惩罚 coeff * (k - 1)^exp 的系数（抑制无意义循环兜圈）。
MASAC_MULTIHOP_PENALTY_EXP = 2.0  # 多跳递增惩罚指数 exp（2.0 表示二次递增）。


