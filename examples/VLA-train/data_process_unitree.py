# -*- coding: utf-8 -*-
"""
data_process_unitree.py —— 读取宇树遥操作(xr_teleoperate)直接录制的 JSON 格式数据集,

unitree 格式数据集的目录长这样(以 pick_bottle 为例):
    pick_bottle/
    ├── episode_0000/
    │   ├── data.json          # 这条轨迹每一帧的关节状态、动作、图片文件名
    │   ├── colors/            # 图片: 000000_color_0.jpg, ... (帧编号_相机编号)
    │   ├── depths/            # 深度图(本工程不用)
    │   └── audios/            # 音频(本工程不用)
    ├── episode_0001/
    └── ...

data.json 的结构(只画出我们用到的部分):
    {
      "info": {"image": {"width": 640, "height": 480, "fps": 30.0}, ...},
      "text": {"goal": "Pick the bottle on the table.", ...},       # 任务描述(VLA 的语言指令!)
      "data": [ {"idx": 0, "colors": {...}, "states": {...}, "actions": {...}}, ... ]
    }

状态/动作向量的拼法和 LeRobot 格式完全一致, 总维度 = 14 + 2d, 随末端类型 eef 而变(维度表见 unifolm_config.py 开头):
    [左臂 7 个关节, 右臂 7 个关节, 左手 d 维, 右手 d 维]   (dex1/dex1_internal d=1, dex3 d=7, inspire_ftp/inspire_dfx/brainco d=6)

和 pi0/gr00t 的加载器唯一的区别: unifolm-vla 的模型只用 3 路相机(顺序固定, 对应 prompt 里的名字):
    cam_left_high -> head_left(头部左眼), cam_left_wrist(左腕), cam_right_wrist(右腕)
数据集里 color_1(头部右眼)有记录但不参与训练。图像在 __getitem__ 里就缩放到 cfg.image_size(336, 448)。

一个训练样本(Dataset.__getitem__ 返回的字典):
    images        : uint8 张量, 形状 (3, 3, H, W), RGB, 取值 0~255, 3 路相机按上面的固定顺序
    state         : float32 张量, 形状 (state_dim,), 当前时刻机器人关节角度
    action        : float32 张量, 形状 (chunk_size, action_dim), 从当前帧开始的未来 chunk_size 步动作
    action_is_pad : bool 张量, 形状 (chunk_size,), True 表示该步超出轨迹末尾, 是补齐出来的
    task          : 字符串, 这条轨迹的任务描述(unifolm-vla 是视觉-语言-动作模型, 语言指令是输入的一部分)
"""

import os
import json
import glob
import argparse

import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

from unifolm_config import UnifolmConfig, EEF_DIM_PER_SIDE, MODEL_CAMERAS


# 状态 / 动作由 data.json 里这几个部分的 qpos 依次拼接而成(顺序很重要)
STATE_PARTS = ["left_arm", "right_arm", "left_ee", "right_ee"]
ACTION_PARTS = ["left_arm", "right_arm", "left_ee", "right_ee"]

# 相机名 -> data.json 里的相机编号。模型只用其中 3 路(MODEL_CAMERAS)。
CAMERA_TO_COLOR = {
    "cam_left_high": "color_0",    # 头部双目相机的左眼(prompt 里的 head_left)
    "cam_right_high": "color_1",   # 头部双目相机的右眼(本算法不用)
    "cam_left_wrist": "color_2",   # 左手腕相机
    "cam_right_wrist": "color_3",  # 右手腕相机
}


# =============================================================================
# 1. 读取所有轨迹的 data.json
# =============================================================================
def find_episode_folders(dataset_root: str) -> list[str]:
    """
    找出所有 episode_xxxx 文件夹, 按名字排序(check_dataset.py 也用这个函数, 保证检查和训练找到的是同一批)。
    只看文件夹: 同名的文件(例如 episode_0003_backup.tar.gz)不算。
    """
    folders = [d for d in sorted(glob.glob(os.path.join(dataset_root, "episode_*"))) if os.path.isdir(d)]
    if len(folders) == 0:   # 也兼容 dataset_root/任务名/episode_xxxx 这种多一层的目录
        folders = [d for d in sorted(glob.glob(os.path.join(dataset_root, "*", "episode_*"))) if os.path.isdir(d)]
    return folders


def find_episode_dirs(dataset_root: str) -> list[str]:
    """找出所有可以训练的轨迹目录(里面有 data.json 的 episode_xxxx 文件夹)。"""
    dirs = [d for d in find_episode_folders(dataset_root) if os.path.isfile(os.path.join(d, "data.json"))]
    if len(dirs) == 0:
        raise FileNotFoundError(f"在 {dataset_root} 下没有找到任何 episode_xxxx/data.json")
    return dirs


def read_fps_and_task(data: dict) -> tuple[float, str]:
    """从 data.json 读出采集频率(info.image.fps, 没有时默认 30)和任务描述(text.goal, 没有时为空)。"""
    try:
        fps = float(data.get("info", {}).get("image", {}).get("fps", 30.0))
        task = data.get("text", {}).get("goal", "")
    except (AttributeError, TypeError, ValueError) as e:
        raise ValueError(f"info.image.fps 或 text.goal 格式不对: {e}")
    if not fps > 0:
        raise ValueError(f"info.image.fps 必须大于 0, 现在是 {fps}")
    if not isinstance(task, str):
        raise ValueError(f"text.goal 必须是字符串, 现在是 {task!r}")
    return fps, task


def extract_vector(frame: dict, key: str, parts: list[str]) -> np.ndarray:
    """
    从一帧的 "states" 或 "actions" 里, 把 parts 指定的各部分的 qpos 拼成一个一维向量。
    例如 parts = ["left_arm", "right_arm", "left_ee", "right_ee"], dex1 夹爪时 -> 7 + 7 + 1 + 1 = 16 维,
    dex3 灵巧手时 -> 7 + 7 + 7 + 7 = 28 维(left_ee/right_ee 的维度随末端类型 eef 而变)。
    """
    pieces = []
    for part in parts:
        qpos = frame.get(key, {}).get(part, {}).get("qpos")
        if qpos is None:
            raise ValueError(f"第 {frame.get('idx')} 帧的 {key}.{part}.qpos 为空")
        pieces.append(np.asarray(qpos, dtype=np.float32).reshape(-1))
    return np.concatenate(pieces)


def load_unitree_dataset(dataset_root: str):
    """
    读取全部轨迹, 返回:
        episodes : DataFrame, 每行一条轨迹: episode_index, length, dataset_from_index, dataset_to_index, task, episode_dir
        frames   : DataFrame, 每行一帧: episode_index, frame_index, observation.state, action, 以及每个相机的图片路径
        fps      : 采集频率
    字段名刻意和 LeRobot 格式保持一致, 方便对照学习。
    """
    episode_rows, frame_rows = [], []
    fps = None
    global_index = 0
    ep_idx = 0
    for ep_dir in find_episode_dirs(dataset_root):
        try:
            with open(os.path.join(ep_dir, "data.json"), "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"{ep_dir}/data.json 不是完整的 JSON(录制可能被中断了), 请删除或修复这条轨迹: {e}")
        try:
            episode_fps, task = read_fps_and_task(data)
        except ValueError as e:
            raise ValueError(f"{ep_dir}/data.json 内容不符合预期: {e}")
        if fps is None:
            fps = episode_fps
        frames = sorted(data["data"], key=lambda fr: fr.get("idx", 0))   # 按帧编号排序, 保险起见
        if len(frames) == 0:
            print(f"[load_unitree_dataset] 警告: {ep_dir} 没有任何帧, 跳过")
            continue
        try:
            for k, frame in enumerate(frames):
                row = {
                    "episode_index": ep_idx,
                    "frame_index": k,
                    "observation.state": extract_vector(frame, "states", STATE_PARTS),
                    "action": extract_vector(frame, "actions", ACTION_PARTS),
                }
                for cam, color in CAMERA_TO_COLOR.items():
                    if color in frame["colors"]:
                        row[f"image_path.{cam}"] = os.path.join(ep_dir, frame["colors"][color])
                frame_rows.append(row)
        except (KeyError, ValueError, TypeError) as e:
            raise ValueError(f"{ep_dir}/data.json 内容不符合预期: {e}")
        episode_rows.append({
            "episode_index": ep_idx,
            "length": len(frames),
            "dataset_from_index": global_index,
            "dataset_to_index": global_index + len(frames),
            "task": task,
            "episode_dir": ep_dir,
        })
        global_index += len(frames)
        ep_idx += 1
    if len(episode_rows) == 0:
        raise ValueError(f"{dataset_root} 下的轨迹都是空的")
    return pd.DataFrame(episode_rows), pd.DataFrame(frame_rows), fps


# =============================================================================
# 2. 归一化统计量
# =============================================================================
def compute_norm_stats(states: np.ndarray, actions: np.ndarray) -> dict:
    """
    计算 state 和 action 每一维的统计量。unifolm-vla 用 1%/99% 分位数(minmax_q)归一化;
    均值/标准差和 min/max 也一并算出来存进 checkpoint, 方便离线分析。
    """
    return {
        "state_mean": states.mean(axis=0), "state_std": states.std(axis=0),
        "state_min": states.min(axis=0), "state_max": states.max(axis=0),
        "state_q01": np.quantile(states, 0.01, axis=0).astype(np.float32),
        "state_q99": np.quantile(states, 0.99, axis=0).astype(np.float32),
        "action_mean": actions.mean(axis=0), "action_std": actions.std(axis=0),
        "action_min": actions.min(axis=0), "action_max": actions.max(axis=0),
        "action_q01": np.quantile(actions, 0.01, axis=0).astype(np.float32),
        "action_q99": np.quantile(actions, 0.99, axis=0).astype(np.float32),
    }


# =============================================================================
# 3. PyTorch Dataset
# =============================================================================
class UnifolmDataset(Dataset):
    """
    把 unitree JSON 数据集包装成 PyTorch Dataset。对外接口和 data_process_lerobot.UnifolmDataset 完全一样:
    __len__      = 数据集总帧数, 每一帧都可以作为一个训练样本的"当前时刻"。
    __getitem__  = 取第 idx 帧作为当前观测, 再取它后面 chunk_size 步动作作为预测目标, 附带任务文本。
    """

    def __init__(self, cfg: UnifolmConfig):
        self.cfg = cfg
        print(f"[UnifolmDataset] 正在读取 {cfg.dataset_root} 下的 data.json ...")
        self.episodes, self.frames, self.fps = load_unitree_dataset(cfg.dataset_root)

        # 把 pandas 列转成 numpy 数组, 训练时按下标取值更快
        self.states = np.stack(self.frames["observation.state"].to_numpy()).astype(np.float32)   # (N, state_dim)
        self.actions = np.stack(self.frames["action"].to_numpy()).astype(np.float32)             # (N, action_dim)
        self.episode_index = self.frames["episode_index"].to_numpy().astype(np.int64)             # (N,)
        self.frame_index = self.frames["frame_index"].to_numpy().astype(np.int64)                 # (N,) 轨迹内帧编号
        self.image_paths = {cam: self.frames[f"image_path.{cam}"].to_numpy() for cam in MODEL_CAMERAS
                            if f"image_path.{cam}" in self.frames}

        # 每条轨迹的 [起始帧, 结束帧) 全局下标, 和每一帧对应的任务文本
        ep_sorted = self.episodes.set_index("episode_index")
        self.ep_start = ep_sorted.loc[self.episode_index, "dataset_from_index"].to_numpy()
        self.ep_end = ep_sorted.loc[self.episode_index, "dataset_to_index"].to_numpy()
        self.frame_task = ep_sorted.loc[self.episode_index, "task"].to_numpy()        # (N,) 字符串

        # 校验数据集的末端维度和配置里的 eef 是否一致: 每侧末端维度 = (state 总维度 - 双臂 14) / 2
        expect_ee = EEF_DIM_PER_SIDE[cfg.eef]
        if self.states.shape[1] != 14 + 2 * expect_ee:
            matched = [name for name, d in EEF_DIM_PER_SIDE.items() if 14 + 2 * d == self.states.shape[1]]
            hint = f", 这个维度对应 --eef {' 或 '.join(matched)}" if matched else ""
            raise ValueError(
                f"配置里 eef={cfg.eef!r} 要求每侧末端 {expect_ee} 维(state 共 {14 + 2 * expect_ee} 维), "
                f"但数据集的 state 是 {self.states.shape[1]} 维(每侧末端 {(self.states.shape[1] - 14) // 2} 维){hint}")
        # 核对维度和相机
        if self.states.shape[1] != cfg.state_dim or self.actions.shape[1] != cfg.action_dim:
            raise ValueError(
                f"配置里 state_dim={cfg.state_dim}, action_dim={cfg.action_dim}, "
                f"但数据集里是 state {self.states.shape[1]} 维, action {self.actions.shape[1]} 维, 请修改 unifolm_config.py"
            )
        missing = [cam for cam in MODEL_CAMERAS if cam not in self.image_paths]
        if missing:
            raise KeyError(f"数据集里没有相机 {missing}; 可用的相机有 {list(self.image_paths)} "
                           f"(对应关系见 data_process_unitree.CAMERA_TO_COLOR)")
        for cam in MODEL_CAMERAS:   # 某些帧缺少这路相机的图片时, 列里会是 NaN, 这里提前报错
            if self.frames[f"image_path.{cam}"].isna().any():
                bad = self.frames[self.frames[f"image_path.{cam}"].isna()].iloc[0]
                raise FileNotFoundError(f"轨迹 {int(bad.episode_index)} 第 {int(bad.frame_index)} 帧缺少相机 {cam} 的图片")

        if not (np.isfinite(self.states).all() and np.isfinite(self.actions).all()):
            bad = np.where(~np.isfinite(self.states).all(axis=1) | ~np.isfinite(self.actions).all(axis=1))[0][0]
            raise ValueError(f"轨迹 {int(self.episode_index[bad])} 第 {int(self.frame_index[bad])} 帧的 state/action 含有 NaN 或 inf")
        self.stats = compute_norm_stats(self.states, self.actions)
        # 记录第 0 条轨迹的第一帧状态, 部署时可以先让机器人回到这个"起始姿态"
        self.stats["init_state"] = self.states[0].copy()
        # normal 机器人的 state 全部维度有效(wbc 的 51 维 state 才有无效槽位), mask 全 1
        self.state_mask = np.ones(cfg.state_dim, dtype=np.float32)
        self.stats["state_mask"] = self.state_mask.copy()

        print(f"[UnifolmDataset] 轨迹数 {len(self.episodes)}, 总帧数 {len(self)}, fps {self.fps}, "
              f"state {self.states.shape[1]} 维, action {self.actions.shape[1]} 维, 相机 {list(MODEL_CAMERAS)}, "
              f"任务: {self.episodes['task'].iloc[0]!r}")

    def __len__(self):
        return len(self.frames)

    def load_image(self, camera: str, idx: int) -> np.ndarray:
        """读取第 idx 帧某个相机的图片, 缩放到 cfg.image_size, 返回 RGB 的 uint8 数组 (H, W, 3)。"""
        path = self.image_paths[camera][idx]
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(f"读取图片失败: {path}")
        h, w = self.cfg.image_size
        if bgr.shape[:2] != (h, w):
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> dict:
        chunk = self.cfg.chunk_size
        start, end = int(self.ep_start[idx]), int(self.ep_end[idx])

        # ---- 动作块: 取 idx, idx+1, ..., idx+chunk-1 这些帧的 action ----
        # 超过轨迹末尾的部分, 用最后一帧的动作补齐, 并在 action_is_pad 里标记为 True
        future = np.arange(idx, idx + chunk)
        action_is_pad = future >= end
        future = np.clip(future, start, end - 1)
        action = self.actions[future]                      # (chunk, action_dim)

        # ---- 当前观测: 3 路相机按固定顺序(head_left, 左腕, 右腕) ----
        state = self.states[idx]                           # (state_dim,)
        images = np.stack([self.load_image(cam, idx) for cam in MODEL_CAMERAS])  # (3, H, W, 3)
        images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()            # (3, 3, H, W) uint8

        return {
            "images": images,                                        # uint8, 0~255, 预处理在 GPU 上做
            "state": torch.from_numpy(state),
            "action": torch.from_numpy(action),
            "action_is_pad": torch.from_numpy(action_is_pad),
            "task": str(self.frame_task[idx]),                       # 任务文本(语言指令)
        }


def make_dataloader(cfg: UnifolmConfig, shuffle: bool = True):
    """创建训练用的 DataLoader。返回 (dataset, dataloader)。"""
    dataset = UnifolmDataset(cfg)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=True,            # 加速 CPU -> GPU 的数据拷贝
        drop_last=False,
        persistent_workers=cfg.num_workers > 0,
    )
    return dataset, dataloader


# =============================================================================
# 4. 命令行入口: 读一个样本, 检查数据是否正常
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="unitree JSON 数据集检查工具")
    parser.add_argument("--dataset_root", type=str, default=None, help="数据集目录, 默认用 unifolm_config.py 里的")
    parser.add_argument("--eef", type=str, default=None,
                        help="末端执行器类型(dex1/dex1_internal/dex3/inspire_ftp/inspire_dfx/brainco), 默认用 unifolm_config.py 里的")
    args = parser.parse_args()

    cfg_kwargs = {}
    if args.dataset_root:
        cfg_kwargs["dataset_root"] = args.dataset_root
    if args.eef:
        cfg_kwargs["eef"] = args.eef
    cfg = UnifolmConfig(**cfg_kwargs)

    ds = UnifolmDataset(cfg)
    sample = ds[len(ds) // 2]
    print("样本内容:")
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:14s} 形状 {tuple(v.shape)}  类型 {v.dtype}")
        else:
            print(f"  {k:14s} {v!r}")
    print("归一化统计量 state_q01:", np.round(ds.stats["state_q01"], 3))
    print("归一化统计量 state_q99:", np.round(ds.stats["state_q99"], 3))
    # 把当前样本的几张图拼在一起保存, 方便肉眼检查
    tiles = [sample["images"][i].permute(1, 2, 0).numpy()[:, :, ::-1] for i in range(len(MODEL_CAMERAS))]
    cv2.imwrite("sample_images.jpg", np.concatenate(tiles, axis=1))
    print("已保存示例图片到 sample_images.jpg")
