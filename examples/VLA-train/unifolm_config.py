# -*- coding: utf-8 -*-
"""
unifolm_config.py —— UnifoLM-WLA(基于 UnifoLM-ER-1 的 QwenMMDiT 动作专家)模型与训练的全部"可调参数"。

使用方法:
    1. 直接修改下面 UnifolmConfig 里的默认值, 然后运行 train.py;
    2. 或者在命令行临时覆盖, 例如:
         python train.py --batch_size 4 --steps 30000

末端执行器(EEF)与 state/action 维度表(state_dim/action_dim 填 0 时自动推算):
    eef                  每侧维度 d   unitree/lerobot (state=action)   mcap (state / action)
    dex1 / dex1_internal      1              16                            51 / 84
    dex3                      7              28                            51 / 96
    inspire_ftp / inspire_dfx 6              26                            51 / 94
    brainco                   6              26                            51 / 94
  unitree / lerobot: state = action = [左臂 7, 右臂 7, 左手 d, 右手 d] = 14 + 2d
  mcap(全身遥操作):  state  = 51 维统一布局(末端位姿由 29 关节经正运动学 FK 算出, 见下), 和 d 无关
                     action = [82 维全身动捕指令, 手 2d] = 82 + 2d
  mcap 的 51 维 state 布局(wla_v1, 对齐 ER-1 预训练的状态格式, 详见 fk.py / data_process_mcap.py):
    [0:9] 左末端 xyz+rot6d | [9:10] 左夹爪 | [10:16] 左手 6 | [16:25] 右末端 xyz+rot6d
    [25:26] 右夹爪 | [26:32] 右手 6 | [32:35] 腰 3 | [35:38] 躯干 3(G1 没有, 恒 0)
    [38:39] Base 高度 | [39:45] 左腿 6 | [45:51] 右腿 6
"""

from dataclasses import dataclass, field, asdict, fields


# 每侧末端执行器的自由度(手指/夹爪的电机数)。state/action 里左右手各占这么多维。
EEF_DIM_PER_SIDE = {
    "dex1": 1,            # 旧版外接夹爪(每侧 1 个电机, 弧度)
    "dex1_internal": 1,   # 新版内置夹爪(数据格式和 dex1 完全一样, 仅推理时的驱动接口不同)
    "dex3": 7,            # Dex3-1 三指灵巧手(每侧 7 个电机, 弧度)
    "inspire_ftp": 6,     # 因时灵巧手 FTP 版(每侧 6 维, 归一化 0~1, 1=张开)
    "inspire_dfx": 6,     # 因时灵巧手 DFX 版(数据格式和 inspire_ftp 一样, 仅驱动接口不同)
    "brainco": 6,         # 强脑 BrainCo 灵巧手(每侧 6 维, 归一化 0~1, 0=张开)
}

WBC_STATE_DIM = 51

# 模型实际用到的 3 路相机: 数据集相机名 -> prompt 里的角色名(role)。
MODEL_CAMERAS = ("cam_left_high", "cam_left_wrist", "cam_right_wrist")
IMAGE_ROLES = ("head_left", "cam_wrist_left", "cam_wrist_right")


def eef_dims(eef: str, dataset_type: str) -> tuple[int, int]:
    """按文件开头的维度表计算 (state_dim, action_dim)。"""
    d = EEF_DIM_PER_SIDE[eef]
    if dataset_type == "mcap":    # 全身遥操作: state = 51 维统一布局(FK 后), action = 全身指令 82 + 手 2d
        return WBC_STATE_DIM, 82 + 2 * d
    return 14 + 2 * d, 14 + 2 * d # 普通机器人: state = action = 双臂 14 + 手 2d


@dataclass
class UnifolmConfig:
    # =============================== 1. 数据相关 ===============================
    dataset_root: str = "/home/tony/pick_bottle"
    dataset_type: str = "unitree"      # "unitree" / "lerobot" / "mcap"

    # (lerobot / mcap 格式用) 抽帧缓存目录。留空 "" 表示放在 dataset_root 下面
    # (mcap 用独立的 frames_wla/ 目录: 它的 state 含 FK 结果, 和其它算法的缓存不通用)。
    frame_cache_dir: str = ""

    # 数据集里的相机名(和其它算法保持一致的 4 路)。模型实际只用其中 3 路(MODEL_CAMERAS):
    # cam_left_high(头部左目) + cam_left_wrist + cam_right_wrist, 对齐 ER-1 预训练的 3 相机 prompt。
    camera_names: tuple = (
        "cam_left_high",    # 头部双目相机的左眼
        "cam_right_high",   # 头部双目相机的右眼(本算法不用, 保留字段以兼容数据集/相机服务)
        "cam_left_wrist",   # 左手腕相机
        "cam_right_wrist",  # 右手腕相机
    )

    # 任务描述(语言指令)。留空 "" 表示用数据集里记录的任务文本(text.goal)。
    task_prompt: str = ""

    # 末端执行器(EEF)类型: dex1 / dex1_internal / dex3 / inspire_ftp / inspire_dfx / brainco。
    # 它决定 state/action 里"手"部分的维度(见文件开头的维度表), 数据加载器会校验数据集和这里是否一致。
    eef: str = "dex1"

    # 状态/动作维度。默认 0 = 按 eef 和 dataset_type 自动推算(见文件开头的维度表);
    # 填非 0 值则以手动填的为准。程序会自动和数据集核对, 不一致会报错提醒。
    state_dim: int = 0
    action_dim: int = 0

    # 控制模式, 决定 prompt 里的 "Control Mode:" 行(和 ER-1 预训练的 prompt 分布保持一致):
    #   normal(unitree/lerobot 数据) -> "Control Mode: Arms: EE"
    #   wbc(mcap 数据)               -> "Control Mode: Arms: EE, LOW BODY: JOINT"
    # 留空 "" = 由 dataset_type 自动推导(mcap -> wbc, 其它 -> normal), 一般不要手动填。
    control_mode: str = ""

    # =============================== 2. 基座模型 ===============================
    base_model_path: str = "/path/to/base_models/UnifoLM-ER-1"
    # 是否加载基座权重
    load_base_weights: bool = True

    # =============================== 3. 模型结构 ===============================
    chunk_size: int = 30            # 一次预测未来多少步动作(action_horizon)
    n_action_steps: int = 30        # 每次推理后真正执行多少步, 必须 <= chunk_size(部署时可调小)
    # 模型输入图像分辨率 (高, 宽)。数据加载器把 3 路相机图都 resize 到这个尺寸再喂给模型。
    image_size: tuple = (336, 448)

    # ---- MMDiT 动作头结构(DiT-B, 对齐原工程 QwenMMDiT 的默认配置, 一般不要改) ----
    dit_num_layers: int = 16        # 双流 transformer 块数
    dit_num_heads: int = 12         # 注意力头数
    dit_head_dim: int = 64          # 每个头的维度(inner_dim = 12*64 = 768)
    dit_output_dim: int = 1024      # DiT 输出特征维度(action_decoder 的输入)
    dit_hidden_size: int = 1024     # action_decoder 中间层宽度
    dit_max_seq_len: int = 1024     # 动作位置编码表的长度上限(>= chunk_size 即可)

    # ---- 流匹配相关(照抄原工程) ----
    num_inference_timesteps: int = 4    # 推理时欧拉积分的步数(原工程 4 步)
    repeated_diffusion_steps: int = 4   # 训练时每个样本采样几个不同的噪声/时间(原工程 8, 为省显存默认 4)
    gradient_checkpointing: bool = True  # 激活重计算: 节省 10+ 倍激活显存, 多卡吞吐反升(推荐 True)
    noise_beta_alpha: float = 1.5       # 训练时间 t 的 Beta 分布参数(偏向高噪声端)
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999              # t 的上限(避免 t=1)
    num_timestep_buckets: int = 1000    # 时间 t 离散成多少个桶(DiT 的时间编码用整数桶)

    # ---- state 数据增强 ----
    state_aug_zero_prob: float = 0.1    # 10% 概率把 state 和 state_mask 整体置零(让模型别过度依赖 state)
    state_aug_noise_prob: float = 0.3   # 30% 概率给 state 的有效维度加高斯噪声
    state_aug_noise_std: float = 0.1    # 噪声标准差(作用在归一化后的 state 上)

    # =============================== 4. 训练相关 ===============================
    # VLM(ER-1, 40 亿参数)永远冻结(bf16); 只训练 MMDiT 动作头 + RobotStateProjector(fp32)。
    batch_size: int = 4             # 每次迭代用多少个样本(24GB 4090 可以用 4; 本机 8GB 跑不动真 VLM 训练)
    num_workers: int = 4            # DataLoader 读数据的子进程数
    steps: int = 30_000             # 总训练步数(迭代次数), 不是 epoch 数
    lr: float = 1e-4                # 峰值学习率(AdamW, 只训练 DiT + projector)
    min_lr: float = 1e-6            # 余弦退火的最低学习率
    lr_warmup_steps: int = 1000
    adam_betas: tuple = (0.9, 0.95)
    adam_eps: float = 1e-8
    weight_decay: float = 1e-8
    grad_clip_norm: float = 1.0     # 梯度裁剪阈值
    seed: int = 42                  # 随机种子
    log_freq: int = 100             # 每多少步打印一次日志
    save_freq: int = 5_000          # 每多少步保存一次模型
    output_dir: str = "outputs/unifolm_g1"   # 日志和模型保存目录
    device: str = "cuda"            # 训练设备, 本工程要求 GPU

    # =============================== 5. 真机部署 ===============================
    image_host: str = "192.168.123.164"   # 机器人上运行 image_server 的 IP
    image_request_port: int = 60000       # (deploy.py) image_server 用来回复相机配置的端口
    control_frequency: float = 30.0       # 推理/控制频率(Hz), 一般与数据采集频率一致
    # ---- 以下仅全身遥操作运控机器人(deploy_wbc.py)使用 ----
    wbc_image_port: int = 5555           # 全身遥操作版 image_server 的 ZMQ 端口(5555 四拼接流; 5556~5558 为分路流)
    wbc_publish_frequency: float = 60.0   # 82 维动作指令(rt/fsm/teleop/cmd)的发送频率, 官方建议 60Hz
    # G1 处于"运动模式"(站立/行走控制器运行中)时, 需要把 arm_motion_mode 设为 True,
    # 手臂指令会发到 rt/arm_sdk 话题; 处于"调试模式"时设为 False, 发到 rt/lowcmd。
    arm_motion_mode: bool = False
    # 网卡名, 例如 "eth0"/"enp3s0"。None 表示让 DDS 自动选择。
    network_interface: str | None = None
    # G1 的 URDF 文件, 用于计算重力补偿力矩和 wbc 的正运动学(需要安装 pinocchio: pip install pin)。
    urdf_path: str = "assets/g1_body29_hand14.urdf"

    # -------------------------------------------------------------------------
    def __post_init__(self):
        """参数合法性检查(只检查最容易填错的几项)。"""
        if self.dataset_type not in ("unitree", "lerobot", "mcap"):
            raise ValueError(f'dataset_type 只能是 "unitree" / "lerobot" / "mcap", 现在是 {self.dataset_type!r}')
        if self.eef not in EEF_DIM_PER_SIDE:
            raise ValueError(f"eef 只能是 {' / '.join(EEF_DIM_PER_SIDE)}, 现在是 {self.eef!r}")
        # control_mode 留空时由 dataset_type 自动推导
        if not self.control_mode:
            self.control_mode = "wbc" if self.dataset_type == "mcap" else "normal"
        if self.control_mode not in ("normal", "wbc"):
            raise ValueError(f'control_mode 只能是 "normal" / "wbc"(或留空自动推导), 现在是 {self.control_mode!r}')
        # state_dim / action_dim 填 0 时按 eef 和 dataset_type 自动推算
        auto_state, auto_action = eef_dims(self.eef, self.dataset_type)
        if self.state_dim == 0:
            self.state_dim = auto_state
        if self.action_dim == 0:
            self.action_dim = auto_action
        if self.n_action_steps > self.chunk_size:
            raise ValueError(f"n_action_steps({self.n_action_steps}) 不能大于 chunk_size({self.chunk_size})")
        if self.chunk_size > self.dit_max_seq_len:
            raise ValueError(f"chunk_size({self.chunk_size}) 不能大于 dit_max_seq_len({self.dit_max_seq_len})")
        # tuple 在从 json 读回时会变成 list, 这里统一转成 tuple
        self.camera_names = tuple(self.camera_names)
        self.adam_betas = tuple(self.adam_betas)
        self.image_size = tuple(int(x) for x in self.image_size)
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError("image_size 必须是 (高, 宽) 两个正整数, 例如 --image_size 336,448")
        missing = [cam for cam in MODEL_CAMERAS if cam not in self.camera_names]
        if missing:
            raise ValueError(f"camera_names 必须包含模型要用的 3 路相机 {MODEL_CAMERAS}, 缺少 {missing}")

    def to_dict(self) -> dict:
        """转成普通字典, 方便保存到 checkpoint / json 里。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "UnifolmConfig":
        """从字典恢复配置(部署时从 checkpoint 里读回训练时的配置)。"""
        valid_keys = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**d)


def infer_dataset_type(dataset_root: str) -> str:
    """根据目录结构判断数据集格式: 有 meta/info.json 是 lerobot, 有 *.mcap 文件是 mcap, 否则当作 unitree。"""
    import os, glob
    if os.path.isfile(os.path.join(dataset_root, "meta", "info.json")):
        return "lerobot"
    if glob.glob(os.path.join(dataset_root, "*.mcap")) or glob.glob(os.path.join(dataset_root, "*", "*.mcap")):
        return "mcap"
    return "unitree"


def add_config_args(parser):
    """
    把 UnifolmConfig 里的每个字段都注册成命令行参数, 例如 --batch_size 4 --steps 30000。
    bool 类型用 --load_base_weights true/false 这种写法。
    """
    import typing
    import argparse

    def str2bool(s):
        v = str(s).strip().lower()
        if v in ("1", "true", "yes", "y"):
            return True
        if v in ("0", "false", "no", "n"):
            return False
        raise argparse.ArgumentTypeError(f"布尔参数只能写 true/false, 现在是 {s!r}")

    def base_type(tp):
        # 把 "float | None" 这种写法还原成 float
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return args[0] if args else tp

    parser.add_argument("--image_size", type=str, default=None,
                        help="模型输入图像分辨率 高,宽 例如 --image_size 336,448")
    for f in fields(UnifolmConfig):
        if f.name in ("camera_names", "image_size", "adam_betas"):
            continue  # 这些请直接在文件里改; image_size 上面单独处理
        tp = base_type(f.type)
        if tp is bool:
            parser.add_argument(f"--{f.name}", type=str2bool, default=None, help=f"默认 {f.default}")
        elif tp is int:
            parser.add_argument(f"--{f.name}", type=int, default=None, help=f"默认 {f.default}")
        elif tp is float:
            parser.add_argument(f"--{f.name}", type=float, default=None, help=f"默认 {f.default}")
        else:
            parser.add_argument(f"--{f.name}", type=str, default=None, help=f"默认 {f.default}")
    return parser


def overrides_from_args(args) -> dict:
    """收集命令行里显式给出(不是 None)的配置项, 返回字典。"""
    overrides = {}
    for f in fields(UnifolmConfig):
        value = getattr(args, f.name, None)
        if value is not None:
            overrides[f.name] = value
    if isinstance(overrides.get("image_size"), str):
        text = overrides["image_size"]
        try:
            overrides["image_size"] = tuple(int(x) for x in text.split(","))
        except ValueError:
            raise ValueError(f"--image_size 必须写成 高,宽 例如 336,448, 现在是 {text!r}")
    return overrides


def config_from_args(args) -> UnifolmConfig:
    """用命令行里显式给出的参数覆盖默认配置, 没给的保持默认。"""
    return UnifolmConfig(**overrides_from_args(args))


if __name__ == "__main__":
    # 直接运行本文件可以打印当前默认配置
    import json
    print(json.dumps(UnifolmConfig().to_dict(), indent=2, ensure_ascii=False))