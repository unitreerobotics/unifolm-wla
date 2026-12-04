# -*- coding: utf-8 -*-
"""
data_process_lerobot.py —— 读取 LeRobot v3 格式的数据集, 构建 PyTorch 的 Dataset / DataLoader。

LeRobot v3 数据集的目录长这样(以 pick_bottle 为例):
    pick_bottle/
    ├── meta/
    │   ├── info.json                     # 总体信息: fps、帧数、各字段形状
    │   ├── tasks.parquet                 # 任务描述文字
    │   └── episodes/chunk-000/file-000.parquet   # 每一条轨迹(episode)的起止帧编号等
    ├── data/chunk-000/file-000.parquet   # 每一帧的 observation.state / action / 时间戳
    └── videos/observation.images.<相机名>/chunk-000/file-000.mp4   # 多条轨迹首尾相接存成一个 mp4

为什么要先抽帧?
    训练时需要"随机"读取任意一帧图像, 而 mp4 视频只能从关键帧开始顺序解码, 随机读非常慢。
    所以我们先用 extract_frames() 把所有视频顺序解码一遍, 存成 JPEG 图片(只需做一次),
    之后 Dataset 直接用 cv2.imread 读图片, 又快又简单。抽帧结果和其它算法共用(frames/ 目录,
    图片内容完全相同), 已经给别的算法抽过帧就不用再抽。

一个训练样本(Dataset.__getitem__ 返回的字典), 和 data_process_unitree.py 完全一样:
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


# =============================================================================
# 1. 读取数据集的元信息和逐帧数据
# =============================================================================
def load_lerobot_metadata(dataset_root: str):
    """
    读取 meta/info.json 和 episodes 表, 返回 (info 字典, episodes 表 DataFrame)。
    episodes 表每一行是一条轨迹, 常用列:
        episode_index        轨迹编号
        length               这条轨迹有多少帧
        dataset_from_index   这条轨迹在全部帧里的起始下标(含)
        dataset_to_index     这条轨迹在全部帧里的结束下标(不含)
        tasks                这条轨迹的任务描述(字符串列表)
        videos/<相机>/chunk_index, file_index, from_timestamp   这条轨迹在哪个 mp4 的第几秒开始
    """
    with open(os.path.join(dataset_root, "meta", "info.json"), "r", encoding="utf-8") as f:
        info = json.load(f)

    ep_files = sorted(glob.glob(os.path.join(dataset_root, "meta", "episodes", "chunk-*", "file-*.parquet")))
    if len(ep_files) == 0:
        raise FileNotFoundError(f"在 {dataset_root}/meta/episodes 下没有找到 parquet 文件")
    episodes = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True)
    # 丢掉我们用不到的统计列(stats/...), 让表更清爽
    episodes = episodes[[c for c in episodes.columns if not c.startswith("stats/")]]
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    # 每条轨迹的任务描述: v3 格式里是字符串列表(一般只有一条), 这里取第一条, 和 lerobot 读法一致
    if "tasks" in episodes.columns:
        episodes["task"] = episodes["tasks"].map(
            lambda t: str(t[0]) if isinstance(t, (list, np.ndarray)) and len(t) > 0 else "")
    else:
        episodes["task"] = ""
    return info, episodes


def load_lerobot_frames(dataset_root: str):
    """
    读取 data/ 下所有 parquet, 拼成一个按全局帧下标排序的 DataFrame。
    每一行是一帧, 常用列: observation.state, action, timestamp, frame_index, episode_index, index
    """
    data_files = sorted(glob.glob(os.path.join(dataset_root, "data", "chunk-*", "file-*.parquet")))
    if len(data_files) == 0:
        raise FileNotFoundError(f"在 {dataset_root}/data 下没有找到 parquet 文件")
    frames = pd.concat([pd.read_parquet(p) for p in data_files], ignore_index=True)
    frames = frames.sort_values("index").reset_index(drop=True)
    return frames


def get_frame_cache_dir(cfg: UnifolmConfig) -> str:
    """抽帧结果存放目录: 没指定就放在数据集目录下的 frames/ 子目录(和其它算法共用, 图片内容相同)。"""
    return cfg.frame_cache_dir if cfg.frame_cache_dir else os.path.join(cfg.dataset_root, "frames")


def frame_image_path(cache_dir: str, camera: str, episode_index: int, frame_index: int) -> str:
    """某一帧图片的文件名, 例如 frames/cam_left_high/episode_000003/frame_000120.jpg"""
    return os.path.join(cache_dir, camera, f"episode_{episode_index:06d}", f"frame_{frame_index:06d}.jpg")


# =============================================================================
# 2. 视频抽帧(只需要运行一次)
# =============================================================================
def extract_frames(cfg: UnifolmConfig, jpeg_quality: int = 95, overwrite: bool = False):
    """
    把 videos/ 里每个相机的 mp4 顺序解码成 JPEG 图片, 保存到帧缓存目录。

    LeRobot v3 把多条轨迹首尾相接存在同一个 mp4 里, episodes 表记录了每条轨迹
    在视频里的起始时间 from_timestamp。因为轨迹在视频里是按顺序连续排列的,
    所以我们按顺序解码, 依次把帧分配给各条轨迹即可。
    只抽模型用到的 3 路相机(MODEL_CAMERAS); 如果别的算法已经抽过 4 路, 直接复用。
    """
    import av  # PyAV, 能解码 AV1 编码的视频(OpenCV 一般不行)
    from tqdm import tqdm

    info, episodes = load_lerobot_metadata(cfg.dataset_root)
    cache_dir = get_frame_cache_dir(cfg)
    fps = float(info["fps"])

    for cam in MODEL_CAMERAS:
        key = f"observation.images.{cam}"
        if key not in info["features"]:
            raise KeyError(f"数据集中没有相机 {key}, 可用的相机有: "
                           f"{[k for k in info['features'] if k.startswith('observation.images.')]}")

        # 同一个相机的轨迹可能分散在多个 mp4 文件里, 按 (chunk, file) 分组
        chunk_col, file_col, ts_col = f"videos/{key}/chunk_index", f"videos/{key}/file_index", f"videos/{key}/from_timestamp"
        for (chunk_idx, file_idx), group in episodes.groupby([chunk_col, file_col], sort=True):
            group = group.sort_values(ts_col)
            video_path = os.path.join(
                cfg.dataset_root,
                info["video_path"].format(video_key=key, chunk_index=int(chunk_idx), file_index=int(file_idx)),
            )

            # 检查是否已经抽过帧(每条轨迹的目录里图片数量和 length 一致就跳过)
            already_done = all(
                len(glob.glob(os.path.join(cache_dir, cam, f"episode_{int(ep.episode_index):06d}", "*.jpg"))) == int(ep.length)
                for ep in group.itertuples()
            )
            if already_done and not overwrite:
                print(f"[extract_frames] {cam} {os.path.basename(video_path)} 已抽帧, 跳过")
                continue

            # 建立"视频里第 k 帧 -> (轨迹编号, 轨迹内帧编号, 预期时间戳)"的对应表
            targets = []
            for ep in group.itertuples():
                ep_from_ts = float(group.loc[ep.Index, ts_col])   # 这条轨迹在视频里的起始时间(秒)
                for k in range(int(ep.length)):
                    targets.append((int(ep.episode_index), k, ep_from_ts + k / fps))
                os.makedirs(os.path.join(cache_dir, cam, f"episode_{int(ep.episode_index):06d}"), exist_ok=True)

            print(f"[extract_frames] 正在解码 {video_path} -> {len(targets)} 帧")
            container = av.open(video_path)
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"  # 多线程解码更快
            tolerance = 0.5 / fps        # 时间戳允许的误差: 半帧
            n_decoded, n_skipped, n_extra = 0, 0, 0
            with tqdm(total=len(targets), desc=f"{cam}", unit="帧") as bar:
                for frame in container.decode(stream):
                    if n_decoded >= len(targets):
                        n_extra += 1          # 视频比 episodes 表多出来的帧, 不保存
                        continue
                    ep_idx, k, expected_ts = targets[n_decoded]
                    t = float(frame.pts * stream.time_base)   # 这一帧在视频里的时间(秒)
                    if t < expected_ts - tolerance:
                        n_skipped += 1        # 比预期早的多余帧(例如重复帧), 跳过
                        continue
                    if t > expected_ts + tolerance:
                        raise RuntimeError(
                            f"{video_path} 第 {n_decoded} 帧时间戳 {t:.4f}s 与 episodes 表预期 {expected_ts:.4f}s 不一致, "
                            f"视频可能缺帧或被重新编码过, 请检查数据集。")
                    bgr = frame.to_ndarray(format="bgr24")  # OpenCV 保存图片要用 BGR 顺序
                    ok = cv2.imwrite(frame_image_path(cache_dir, cam, ep_idx, k), bgr,
                                     [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                    if not ok:
                        raise RuntimeError(f"保存图片失败: {frame_image_path(cache_dir, cam, ep_idx, k)} (磁盘满了?)")
                    n_decoded += 1
                    bar.update(1)
            container.close()

            if n_decoded != len(targets) or n_skipped or n_extra:
                print(f"[extract_frames] 警告: {video_path} 保存 {n_decoded}/{len(targets)} 帧, "
                      f"跳过 {n_skipped} 帧, 多出 {n_extra} 帧; 正常情况下三者应为 全部/0/0, 请检查数据集。")

    print(f"[extract_frames] 全部完成, 图片保存在 {cache_dir}")


# =============================================================================
# 3. 归一化统计量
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
# 4. PyTorch Dataset
# =============================================================================
class UnifolmDataset(Dataset):
    """
    把 LeRobot 数据集包装成 PyTorch Dataset。对外接口和 data_process_unitree.UnifolmDataset 完全一样。
    __len__      = 数据集总帧数, 每一帧都可以作为一个训练样本的"当前时刻"。
    __getitem__  = 取第 idx 帧作为当前观测, 再取它后面 chunk_size 步动作作为预测目标, 附带任务文本。
    """

    def __init__(self, cfg: UnifolmConfig):
        self.cfg = cfg
        self.info, self.episodes = load_lerobot_metadata(cfg.dataset_root)
        self.frames = load_lerobot_frames(cfg.dataset_root)
        self.cache_dir = get_frame_cache_dir(cfg)
        self.fps = float(self.info["fps"])

        # 把 pandas 列转成 numpy 数组, 训练时按下标取值更快
        self.states = np.stack(self.frames["observation.state"].to_numpy()).astype(np.float32)   # (N, state_dim)
        self.actions = np.stack(self.frames["action"].to_numpy()).astype(np.float32)             # (N, action_dim)
        self.episode_index = self.frames["episode_index"].to_numpy().astype(np.int64)             # (N,)
        self.frame_index = self.frames["frame_index"].to_numpy().astype(np.int64)                 # (N,) 轨迹内帧编号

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
        # 核对维度
        if self.states.shape[1] != cfg.state_dim or self.actions.shape[1] != cfg.action_dim:
            raise ValueError(
                f"配置里 state_dim={cfg.state_dim}, action_dim={cfg.action_dim}, "
                f"但数据集里是 state {self.states.shape[1]} 维, action {self.actions.shape[1]} 维, 请修改 unifolm_config.py"
            )
        # 核对是否已经抽帧(只检查模型用到的 3 路相机)
        first_img = frame_image_path(self.cache_dir, MODEL_CAMERAS[0], int(self.episode_index[0]), int(self.frame_index[0]))
        if not os.path.exists(first_img):
            raise FileNotFoundError(
                f"找不到图片 {first_img}\n请先运行:  python data_process_lerobot.py --extract   把视频抽成图片。"
            )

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
        """读取第 idx 帧(全局下标)某个相机的图片, 缩放到 cfg.image_size, 返回 RGB 的 uint8 数组 (H, W, 3)。"""
        path = frame_image_path(self.cache_dir, camera, int(self.episode_index[idx]), int(self.frame_index[idx]))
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
            "images": images,                                # uint8, 0~255, 预处理在 GPU 上做
            "state": torch.from_numpy(state),
            "action": torch.from_numpy(action),
            "action_is_pad": torch.from_numpy(action_is_pad),
            "task": str(self.frame_task[idx]),               # 任务文本(语言指令)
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
# 5. 命令行入口
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="数据预处理工具")
    parser.add_argument("--dataset_root", type=str, default=None, help="数据集目录, 默认用 unifolm_config.py 里的")
    parser.add_argument("--extract", action="store_true", help="把视频抽成 JPEG 图片(训练前必须做一次)")
    parser.add_argument("--overwrite", action="store_true", help="抽帧时覆盖已有图片")
    parser.add_argument("--check", action="store_true", help="读一个样本, 检查数据是否正常")
    parser.add_argument("--eef", type=str, default=None,
                        help="末端执行器类型(dex1/dex1_internal/dex3/inspire_ftp/inspire_dfx/brainco), 默认用 unifolm_config.py 里的")
    args = parser.parse_args()

    cfg_kwargs = {}
    if args.dataset_root:
        cfg_kwargs["dataset_root"] = args.dataset_root
    if args.eef:
        cfg_kwargs["eef"] = args.eef
    cfg = UnifolmConfig(**cfg_kwargs)
    cfg.dataset_type = "lerobot"

    if args.extract:
        extract_frames(cfg, overwrite=args.overwrite)

    if args.check or not args.extract:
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
