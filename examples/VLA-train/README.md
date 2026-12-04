# 基于 UnifoLM-WLA 的 VLA 模型训练

## 1. 概要

本项目基于 UnifoLM-ER-1 基座模型，提供了针对Unitree G1双足机器人与Unitree G1D轮式机器人的动作专家训练方案，适配Dex3-1、Dex1-1、强脑Revo2等多种不同末端。通过数据采集软件采集到相应任务数据集后，可通过本项目进行训练和微调，得到在相应任务上能力有所提升的VLA模型。

## 2. 状态与动作布局

本项目支持在Unitree G1与Unitree G1D上采集的半身操作（即双臂+末端）数据进行训练，同时也支持Unitree G1全身遥操作数据的训练。您可以在G1 29dof双足机器人上升级1.5.8版本以上的固件，即可使用我们官方的全身遥操作运控（fsm_id=505）。

半身操作

状态
| 索引 | 内容 | 来源 |
|---|---|---|
| [0:7] | 左手手臂7个关节位置 | 通过读取rt/lowstate采集得到 |
| [7:14]| 右手手臂7个关节位置 | 通过读取rt/lowstate采集得到 |
| [14:] | 末端关节位置 | 通过相应末端SDK采集得到 |

动作
| 索引 | 内容 | 执行方法 |
|---|---|---|
| [0:7] | 左手手臂7个关节位置控制指令 | 通过rt/low_cmd控制 |
| [7:14]| 右手手臂7个关节位置控制指令 | 通过rt/low_cmd控制 |
| [14:] | 末端关节位置控制指令 | 通过相应末端SDK控制 |

全身遥操作

状态
| 索引 | 内容 | 来源 |
|---|---|---|
| [0:9] / [16:25] | 左/右末端 xyz + rot6d(旋转矩阵前两列) | 29 个关节角 -> pinocchio FK -> 腕部位姿|
| [9:10] / [25:26] | 左/右夹爪 | 数据里的 hand_state(dex1 系) |
| [10:16] / [26:32] | 左/右五指手 6 维 | inspire/brainco 的 6 维; dex3 取后 6 关节 |
| [32:35] | 腰 3 关节 | 通过读取rt/lowstate采集得到 |
| [35:38] | 占位 | 占位, mask=0 |
| [38:39] | Base 高度 | mcap 数据集中的 root z |
| [39:45] / [45:51] | 左/右腿 6 关节 | 通过读取rt/lowstate采集得到 |

动作
| 索引 | 内容 | 执行方法 |
|---|---|---|
| [0:82] | 全身遥操作运控控制指令 | 通过rt/fsm/teleop/cmd控制 |
| [82:]| 末端关节位置控制指令 | 通过相应末端SDK控制 |


## 3. 快速开始

```bash
# 0. 下载基座模型(约 8.9GB)
mkdir base_models && cd base_models
for f in config.json generation_config.json model.safetensors.index.json \
         preprocessor_config.json processor_config.json tokenizer.json tokenizer_config.json \
         model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  wget -c "https://hf-mirror.com/unitreerobotics/UnifoLM-ER-1/resolve/main/$f"
done

# 1. 数据集格式校验
# 项目支持unitree、lerobot3.0、mcap三种数据集格式。其中unitree格式数据集可通过xr_teleoperate项目采集得到，mcap格式可通过数采版G1配套数采软件得到
python check_dataset.py --dataset_type unitree --dataset_root /path/to/dataset

# 2. 训练

# 半身操作训练
python train.py --dataset_root /path/to/数据集 --dataset_type unitree --eef dex1 --base_model_path /path/to/base_models/UnifoLM-ER-1
# 多卡训练可加上--gpus "0 1 2 3" ...
# 指定参数文件可加上--config unifolm-vla.config

# 全身遥操作训练
python data_process_mcap.py --extract --dataset_root /path/to/dataset --eef dex1 #数据集预处理，提高DataLoader加载速度
python train.py --dataset_root /path/to/dataset --dataset_type mcap --eef dex1

# 本项目通过4*RTX4090 48GB显卡进行训练，用户可根据实际需求选择不同硬件配置

# 3. 推理
# 半身操作推理
python deploy.py --ckpt outputs/xxx/checkpoints/last.pt --mode real
# 全身操作推理
python deploy_wbc.py --ckpt outputs/xxx/checkpoints/last.pt --mode real
```

## 4. 项目文件说明

| 文件 | 用途 |
| --- | --- |
| unifolm_config.py | 全部可调参数(dataclass), state/action 维度按 eef 自动推算 |
| tokenizer_qwen3.py | BPE 分词器(读基座目录 tokenizer.json), 含 prompt 模板拼接 |
| qwen3_vl.py | Qwen3-VL-4B(视觉塔 24 层 + deepstack + 语言塔 36 层 + M-RoPE) |
| fk.py | pinocchio 正运动学: 29 关节 -> 左右腕末端 xyz+rot6d |
| modeling.py | 状态投影器 + MMDiT 动作头 + 流匹配 + UnifolmPolicy |
| data_process_*.py | 三种数据格式加载(unitree / lerobot / mcap) |
| train.py | 训练(支持 --gpus 多卡 / --config 参数文件 / --resume 续训) |
| deploy.py | 真机推理（半身操作） |
| deploy_wbc.py | 真机推理（全身操作） |

