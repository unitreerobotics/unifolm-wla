# -*- coding: utf-8 -*-
"""
data_process_mcap.py —— 读取全身遥操作运控(wbc_nx)录制的 mcap 格式数据集, 构建 PyTorch 的 Dataset / DataLoader。

mcap 格式数据集的目录长这样:
    make_sandwich_dataset/
    ├── episode_0000.mcap
    ├── episode_0001.mcap
    └── ...

每个 .mcap 文件里有两个话题(topic), 内容都是 JSON:
    /episode/meta        第一条是任务信息 {"info": {...}, "text": {"goal": "..."}}, 最后一条是帧数统计
    /whole_body/frame    每一帧一条, 结构如下(只画出我们用到的部分):
        {
          "idx": 0, "sample_time_ns": ...,
          "colors": {"color_0": {"data": "<base64 编码的 JPEG>", "width": 640, ...}, "color_1": ..., "color_2": ..., "color_3": ...},
          "states": {
              "robot_q_current": [36 个数],   # 0~2 遥操作重定向后的根部位置 xyz([2] 是高度), 3~6 imu 相对首帧的姿态四元数 wxyz, 7~35 全身 29 个关节电机的角度
              "hand_state": [h 个数]          # 左、右末端的状态, 左手在前; h 随末端 eef 而变: dex1/dex1_internal h=2, dex3 h=14, inspire/brainco h=12
          },
          "actions": {
              "frame": [82 个数],             # 下发给机器人的 82 维全身动捕指令(24 个关节坐标 + 根部四元数 + 左右手腕各 3 个量)
              "hand_cmd": [h 个数]            # 左、右末端的控制指令, 维度同 hand_state
          }
        }

末端类型(eef)记录在 /episode/meta 的 info.robot("<机器人编号> <eef>", 例如 "8730 dex1_internal")里;
wbc_nx 把 inspire_ftp 记作 "inspire", 解析不到时按 hand_state 的长度推断(2->dex1_internal, 14->dex3, 12->inspire_ftp)。

本工程 unifolm-vla 的 state / action 这样拼(布局 "wla_v1", 对齐 ER-1 预训练的状态格式):
    state (51 维, 统一布局, 和 eef 无关; 其中末端位姿由 29 个关节经正运动学 FK 算出, 见 fk.py):
        | 下标    | 内容                        | 来源                                                  |
        |---------|-----------------------------|-------------------------------------------------------|
        | [0:9]   | 左末端 xyz + rot6d(pelvis 系)| FK(robot_q_current[7:36]) 左腕                       |
        | [9:10]  | 左夹爪                      | d=1: hand_state[0]; d=7(dex3): 左手 joint0; d=6: 0    |
        | [10:16] | 左手 6                      | d=6: 左 6 值; d=7: 左 joints1..6; d=1: 0              |
        | [16:25] | 右末端 xyz + rot6d          | FK 右腕                                               |
        | [25:26] | 右夹爪                      | 同左(右侧)                                           |
        | [26:32] | 右手 6                      | 同左(右侧)                                           |
        | [32:35] | 腰 3 关节                   | 29 关节的下标 12,13,14(WaistYaw/Roll/Pitch)           |
        | [35:38] | 躯干 3                      | G1 没有, 恒 0(state_mask=0)                           |
        | [38:39] | Base 高度                   | robot_q_current[2](遥操作重定向后的 root z, 米)       |
        | [39:45] | 左腿 6 关节                 | 29 关节的下标 0..5                                    |
        | [45:51] | 右腿 6 关节                 | 29 关节的下标 6..11                                   |
      手 slot 的数值域直接用原始值(弧度或 0~1), 不做换算 —— 归一化交给 minmax_q(q01/q99 分位数仿射)。
      state_mask (51): 固定向量, 标记哪些槽位有效(按 eef 决定手 slot; 躯干恒 0; 其余 1), 训练与部署一致:
        d=1: 夹爪槽有效, 手 6 槽无效;  d=7: 夹爪槽 + 手 6 槽都有效;  d=6: 夹爪槽无效, 手 6 槽有效。
    action (82 + h 维) = frame (82) + hand_cmd (h)   # 和其它算法完全一样, 模型直接回归

相机: mcap 里有 4 路图, 本算法只抽模型用的 3 路(MODEL_CAMERAS):
    color_0 -> cam_left_high(头部左眼, prompt 里的 head_left), color_2 -> cam_left_wrist, color_3 -> cam_right_wrist

为什么要先抽帧?
    每个 mcap 文件有几百 MB, 图片以 base64 文本嵌在 JSON 里, 训练时随机读某一帧需要顺序扫过整个文件, 非常慢。
    所以先用 extract_mcap() 把每个 mcap 扫一遍(只需做一次): 图片原样存成 JPEG 文件, 数值存成一个 .npz,
    之后 Dataset 直接读小文件, 又快又简单。FK 也在抽帧时一并算好存进 npz(每帧一次 pinocchio FK, 约 20 微秒)。
    缓存放在独立的 frames_wla/ 目录: 它的 state 是 51 维(含 FK 结果), 和其它算法的 frames/ 缓存不通用。

一个训练样本(Dataset.__getitem__ 返回的字典)和其他两个加载器完全一样:
    images        : uint8 张量, 形状 (3, 3, H, W), RGB, 取值 0~255, 3 路相机按固定顺序
    state         : float32 张量, 形状 (51,)
    action        : float32 张量, 形状 (chunk_size, action_dim), 从当前帧开始的未来 chunk_size 步动作
    action_is_pad : bool 张量, 形状 (chunk_size,), True 表示该步超出轨迹末尾, 是补齐出来的
    task          : 字符串, 这条轨迹的任务描述(unifolm-vla 是视觉-语言-动作模型, 语言指令是输入的一部分)

多进程注意: pinocchio 的 FK 模型不能 pickle, 所以 fk.py 用"每个进程第一次调用时才构建"的惰性全局变量,
    抽帧子进程里第一次调用 compute_ee_pose 时各自构建一次, 不跨进程传递。
"""

import os
import json
import glob
import shutil
import base64
import argparse

import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

from unifolm_config import UnifolmConfig, EEF_DIM_PER_SIDE, MODEL_CAMERAS, WBC_STATE_DIM
import fk


# 数据集里的相机名 -> mcap 里的相机编号(和其它算法一致; 本算法只用 MODEL_CAMERAS 这 3 路)
CAMERA_TO_COLOR = {
    "cam_left_high": "color_0",    # 头部双目相机的左眼(prompt 里的 head_left)
    "cam_right_high": "color_1",   # 头部双目相机的右眼(本算法不用, 不抽帧)
    "cam_left_wrist": "color_2",   # 左手腕相机
    "cam_right_wrist": "color_3",  # 右手腕相机
}
ROBOT_Q_DIM = 36             # robot_q_current 的长度: 根部位置 3 + imu 相对四元数 4 + 29 个关节
HEIGHT_INDEX = 2             # robot_q_current[2] = 遥操作重定向后的根部高度(米), 进 state 的 [38]
JOINT_START = 7              # robot_q_current[7:36] = 全身 29 个关节电机的角度(rt/lowstate 顺序)
NUM_JOINTS = 29              # 全身 29 个关节电机
POSE_DIM = 82                # actions.frame 的维度(全身动捕指令)
STATE_LAYOUT = "wla_v1"      # npz 缓存里 state 布局的版本号: wla_v1 = 上面的 51 维统一布局(含 FK 结果)。
                             # 其它算法的缓存(frames/ 目录, 布局 v2)和本算法不通用, 所以用独立的 frames_wla/ 目录

# 数据格式完全相同、加载时可以互换的末端分组
EEF_EQUIVALENT = ({"dex1", "dex1_internal"}, {"inspire_ftp", "inspire_dfx"})


def eef_hand_dim(eef: str) -> int:
    """mcap 里 hand_state/hand_cmd 的总维度(左手在前) = 2 × 每侧维度。"""
    return 2 * EEF_DIM_PER_SIDE[eef]


def eef_compatible(a: str, b: str) -> bool:
    """a、b 两种末端的数据格式是否相同(dex1/dex1_internal、inspire_ftp/inspire_dfx 可互换)。"""
    return a == b or any(a in group and b in group for group in EEF_EQUIVALENT)


# =============================================================================
# 1. 51 维统一 state 的构造(布局见文件开头的表格)
# =============================================================================
def wbc_state_mask(eef: str) -> np.ndarray:
    """
    51 维 state 的固定有效位向量(1=有效, 0=无效; 训练与部署用同一个):
    躯干槽 [35:38] 恒 0(G1 没有躯干自由度); 手 slot 按 eef 决定; 其余恒 1。
    """
    d = EEF_DIM_PER_SIDE[eef]
    mask = np.ones(WBC_STATE_DIM, dtype=np.float32)
    mask[35:38] = 0.0                      # 躯干 3: G1 没有
    if d == 1:                             # dex1/dex1_internal: 只有夹爪, 手 6 槽无效
        mask[10:16] = 0.0
        mask[26:32] = 0.0
    elif d == 6:                           # inspire/brainco: 只有手 6, 夹爪槽无效
        mask[9] = 0.0
        mask[25] = 0.0
    # d == 7(dex3): joint0 当夹爪 + joints1..6 当手 6, 全部有效
    return mask


def build_wbc_states(robot_q: np.ndarray, hands: np.ndarray, eef: str) -> np.ndarray:
    """
    把一条轨迹的原始数据拼成 51 维统一 state(逐帧做 FK)。
        robot_q : (N, 36) 每帧的 robot_q_current
        hands   : (N, h)  每帧的 hand_state(左手在前)
        eef     : 末端类型(决定手 slot 怎么填)
    返回 (N, 51) float32。
    """
    d = EEF_DIM_PER_SIDE[eef]
    n = robot_q.shape[0]
    joints = robot_q[:, JOINT_START:JOINT_START + NUM_JOINTS]       # (N, 29) rt/lowstate 顺序
    ee_pose = fk.compute_ee_pose(joints)                            # (N, 18) [左 xyz+rot6d, 右 xyz+rot6d]

    state = np.zeros((n, WBC_STATE_DIM), dtype=np.float32)
    state[:, 0:9] = ee_pose[:, 0:9]            # 左末端 xyz + rot6d(pelvis 系)
    state[:, 16:25] = ee_pose[:, 9:18]         # 右末端 xyz + rot6d
    # ---- 手 slot(数值直接用原始值, 归一化交给 minmax_q) ----
    left, right = hands[:, :d], hands[:, d:2 * d]
    if d == 1:                                 # dex1: 夹爪一维 -> 槽 [9] / [25]
        state[:, 9] = left[:, 0]
        state[:, 25] = right[:, 0]
    elif d == 7:                               # dex3: joint0 -> 夹爪槽, joints1..6 -> 手 6 槽
        state[:, 9] = left[:, 0]
        state[:, 10:16] = left[:, 1:7]
        state[:, 25] = right[:, 0]
        state[:, 26:32] = right[:, 1:7]
    elif d == 6:                               # inspire/brainco: 6 值 -> 手 6 槽, 夹爪槽留 0
        state[:, 10:16] = left
        state[:, 26:32] = right
    else:
        raise ValueError(f"不认识的每侧末端维度 d={d}(eef={eef!r})")
    state[:, 32:35] = joints[:, 12:15]         # 腰 3 关节(WaistYaw/Roll/Pitch)
    # [35:38] 躯干 3: G1 没有, 保持 0(state_mask 也是 0)
    state[:, 38] = robot_q[:, HEIGHT_INDEX]    # Base 高度(遥操作重定向后的 root z, 米)
    state[:, 39:45] = joints[:, 0:6]           # 左腿 6 关节
    state[:, 45:51] = joints[:, 6:12]          # 右腿 6 关节
    return state


# =============================================================================
# 2. 读取一个 mcap 文件
# =============================================================================
def find_mcap_files(dataset_root: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(dataset_root, "*.mcap")))
    if len(files) == 0:
        files = sorted(glob.glob(os.path.join(dataset_root, "*", "*.mcap")))   # 也兼容多一层目录
    if len(files) == 0:
        raise FileNotFoundError(f"在 {dataset_root} 下没有找到任何 .mcap 文件")
    return files


def read_mcap_episode(path: str):
    """
    顺序读完一个 mcap 文件, 返回 (meta 字典, 帧列表)。帧按 idx 排好序。
    meta 里有 info / text(任务描述)。其他话题的消息直接忽略。
    用 NonSeekingReader 从头到尾按顺序读, 不依赖文件末尾的索引(summary), 和 check_dataset.py 的读法一样。
    """
    from mcap.reader import NonSeekingReader   # pip install mcap

    meta, frames = {}, []
    try:
        with open(path, "rb") as f:
            for _schema, channel, message in NonSeekingReader(f).iter_messages(log_time_order=False):
                if channel.topic == "/episode/meta":
                    meta.update(json.loads(message.data))
                elif channel.topic == "/whole_body/frame":
                    frames.append(json.loads(message.data))
    except Exception as e:
        raise ValueError(f"{path} 不是完整的 mcap 文件(录制可能被中断了), 请删除或修复这条轨迹: {e}")
    frames.sort(key=lambda fr: fr.get("idx", 0))
    return meta, frames


def read_fps_and_task(meta: dict) -> tuple[float, str]:
    """从 /episode/meta 读出采集频率(info.image.fps, 没有时默认 30)和任务描述(text.goal, 没有时为空)。"""
    try:
        fps = float(meta.get("info", {}).get("image", {}).get("fps", 30.0))
        task = meta.get("text", {}).get("goal", "")
    except (AttributeError, TypeError, ValueError) as e:
        raise ValueError(f"info.image.fps 或 text.goal 格式不对: {e}")
    if not fps > 0:
        raise ValueError(f"info.image.fps 必须大于 0, 现在是 {fps}")
    if not isinstance(task, str):
        raise ValueError(f"text.goal 必须是字符串, 现在是 {task!r}")
    return fps, task


def parse_eef(meta: dict, hand_dim: int) -> str:
    """
    从 /episode/meta 的 info.robot("<机器人编号> <末端类型>")解析末端类型(eef)。
    wbc_nx 把 inspire_ftp 记作 "inspire"; 解析不到时按 hand_state 的长度推断。
    """
    robot = str(meta.get("info", {}).get("robot", ""))
    tokens = robot.split()
    name = tokens[1] if len(tokens) >= 2 else ""
    if name == "inspire":          # wbc_nx 里的 "inspire" 就是 inspire_ftp
        name = "inspire_ftp"
    if name in EEF_DIM_PER_SIDE:
        return name
    guess = {2: "dex1_internal", 14: "dex3", 12: "inspire_ftp"}.get(hand_dim)
    if guess is None:
        raise ValueError(f"无法识别末端类型: info.robot={robot!r}, hand_state 是 {hand_dim} 维(只认识 2/14/12 维)")
    return guess


def frame_to_raw(frame: dict, hand_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一帧 -> (robot_q_current (36,), hand_state (h,), action (82+h,)), 并检查长度。"""
    q = np.asarray(frame["states"]["robot_q_current"], dtype=np.float32)
    hand = np.asarray(frame["states"]["hand_state"], dtype=np.float32)
    if q.shape[0] != ROBOT_Q_DIM or hand.shape[0] != hand_dim:
        raise ValueError(f"第 {frame.get('idx')} 帧 robot_q_current 长度 {q.shape[0]}(应为 {ROBOT_Q_DIM}), "
                         f"hand_state 长度 {hand.shape[0]}(应为 {hand_dim})")
    pose = np.asarray(frame["actions"]["frame"], dtype=np.float32)
    hand_cmd = np.asarray(frame["actions"]["hand_cmd"], dtype=np.float32)
    if pose.shape[0] != POSE_DIM or hand_cmd.shape[0] != hand_dim:
        raise ValueError(f"第 {frame.get('idx')} 帧 frame 长度 {pose.shape[0]}(应为 {POSE_DIM}), "
                         f"hand_cmd 长度 {hand_cmd.shape[0]}(应为 {hand_dim})")
    return q, hand, np.concatenate([pose, hand_cmd])


# =============================================================================
# 3. 抽帧: mcap -> JPEG 图片 + npz 数值文件(只需要运行一次; FK 也在这里做)
# =============================================================================
def get_frame_cache_dir(cfg: UnifolmConfig) -> str:
    """本算法用独立的 frames_wla/ 缓存目录(npz 里的 state 是 51 维含 FK 结果, 和其它算法不通用)。"""
    return cfg.frame_cache_dir if cfg.frame_cache_dir else os.path.join(cfg.dataset_root, "frames_wla")


def frame_image_path(cache_dir: str, camera: str, episode_index: int, frame_index: int) -> str:
    return os.path.join(cache_dir, camera, f"episode_{episode_index:06d}", f"frame_{frame_index:06d}.jpg")


def episode_npz_path(cache_dir: str, episode_index: int) -> str:
    return os.path.join(cache_dir, f"episode_{episode_index:06d}.npz")


def extract_one_episode(args: tuple) -> tuple:
    """
    抽一条轨迹(一个 mcap 文件), 在子进程里运行。args = (mcap 路径, 轨迹编号, 缓存目录, 相机名列表)。
    返回 (轨迹编号, 帧数, 任务描述)。
    注意: 这里会调用 fk.compute_ee_pose, pinocchio 模型在每个子进程里第一次调用时各自构建(不可 pickle)。
    """
    path, ep_idx, cache_dir, camera_names = args
    meta, frames = read_mcap_episode(path)
    if len(frames) == 0:
        # 没有任何帧的文件按失败处理(和 check_dataset.py 的判定一致): 重抽多少次也不会生成缓存,
        # 加载器又要求"每个 mcap 都有对应缓存", 必须把这个文件修复或删除
        raise ValueError(f"{path}: 没有任何帧(/whole_body/frame), 请删除这个文件或重新采集")
    # 先确定末端类型(从 meta 解析, 兜底按第一帧 hand_state 的长度), 再按它的手维度拼 state/action
    try:
        eef = parse_eef(meta, len(frames[0].get("states", {}).get("hand_state", [])))
    except ValueError as e:
        raise ValueError(f"{path}: {e}")
    hand_dim = eef_hand_dim(eef)
    raw = [frame_to_raw(fr, hand_dim) for fr in frames]
    robot_q = np.stack([r[0] for r in raw])                 # (N, 36)
    hands = np.stack([r[1] for r in raw])                   # (N, h)
    actions = np.stack([r[2] for r in raw])                 # (N, 82+h)
    if not (np.isfinite(robot_q).all() and np.isfinite(hands).all() and np.isfinite(actions).all()):
        raise ValueError(f"{path} 的 state/action 含有 NaN 或 inf")
    states = build_wbc_states(robot_q, hands, eef)          # (N, 51) 逐帧 FK
    state_mask = wbc_state_mask(eef)                        # (51,) 固定有效位
    try:
        fps, task = read_fps_and_task(meta)
    except ValueError as e:
        raise ValueError(f"{path} 的任务信息(/episode/meta)不对: {e}")

    for cam in camera_names:
        os.makedirs(os.path.join(cache_dir, cam, f"episode_{ep_idx:06d}"), exist_ok=True)
    for k, fr in enumerate(frames):
        for cam in camera_names:
            color = fr["colors"].get(CAMERA_TO_COLOR[cam])
            if color is None:
                raise FileNotFoundError(f"{path} 第 {k} 帧缺少相机 {cam}({CAMERA_TO_COLOR[cam]}) 的图片")
            if color.get("encoding", "jpeg") != "jpeg":
                raise ValueError(f"{path} 第 {k} 帧图片编码是 {color.get('encoding')}, 本工程只支持 jpeg")
            with open(frame_image_path(cache_dir, cam, ep_idx, k), "wb") as f:
                f.write(base64.b64decode(color["data"]))

    # npz 最后写: 它存在就代表这条轨迹的图片已经全部写完(中途被打断时不会留下"看起来完整"的结果)
    np.savez(episode_npz_path(cache_dir, ep_idx), state=states, state_mask=state_mask, action=actions,
             init_state=states[0], init_action=actions[0], fps=fps, task=task,
             source=os.path.basename(path), eef=eef, layout=STATE_LAYOUT)
    return ep_idx, len(frames), task


def extract_mcap(cfg: UnifolmConfig, overwrite: bool = False, workers: int | None = None):
    """
    把 dataset_root 下的每个 mcap 文件拆成:
        frames_wla/<相机名>/episode_xxxxxx/frame_xxxxxx.jpg   图片(只抽模型用的 3 路; mcap 里本来就是 JPEG, 原样写出)
        frames_wla/episode_xxxxxx.npz                         state (N,51 含 FK) / state_mask (51) / action (N,82+h) /
                                                              init_state / init_action / task / fps / eef / layout
    每个 mcap 文件是独立的, 所以用多个进程同时抽几个文件(workers 默认按 CPU 核数和可用内存自动决定, 最多 8 个)。
    用进程而不是线程: 解析 JSON 和 base64 是纯 Python 计算, 多线程在 Python 里不能同时运行, 多进程才能真正并行。
    """
    from tqdm import tqdm
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cache_dir = get_frame_cache_dir(cfg)
    files = find_mcap_files(cfg.dataset_root)
    if workers is None:
        # 每个进程要把一整个 mcap 文件读进内存(约为文件大小的 2 倍), 按最大的文件估算同时能跑几个
        biggest_mb = max(os.path.getsize(f) for f in files) / 2**20
        fit_in_memory = int(_available_memory_mb() / max(1.0, 2 * biggest_mb))
        workers = max(1, min(8, (os.cpu_count() or 2) // 2, fit_in_memory))
    print(f"[extract_mcap] 共 {len(files)} 个 mcap 文件, 输出到 {cache_dir}, 使用 {workers} 个进程")

    # ---- 1. 挑出需要抽帧的文件, 并清理旧结果 ----
    tasks = []
    for ep_idx, path in enumerate(files):
        npz_path = episode_npz_path(cache_dir, ep_idx)
        if os.path.exists(npz_path) and not overwrite:
            old = np.load(npz_path)
            n = int(old["state"].shape[0])
            # 必须是同一个 mcap 文件(用户中途删除/新增文件会让编号错位), 布局是当前版本(wla_v1),
            # 且每个相机的图片数量都对, 才算抽过
            same_file = str(old["source"]) == os.path.basename(path)
            same_layout = "layout" in old.files and str(old["layout"]) == STATE_LAYOUT
            done = same_file and same_layout and all(
                len(glob.glob(os.path.join(cache_dir, cam, f"episode_{ep_idx:06d}", "*.jpg"))) == n
                for cam in MODEL_CAMERAS)
            if done:
                print(f"[extract_mcap] {os.path.basename(path)} 已抽帧({n} 帧), 跳过")
                continue
        # 重新抽帧前先清掉这个编号下的旧图片, 避免残留
        for cam in MODEL_CAMERAS:
            shutil.rmtree(os.path.join(cache_dir, cam, f"episode_{ep_idx:06d}"), ignore_errors=True)
        if os.path.exists(npz_path):
            os.remove(npz_path)
        tasks.append((path, ep_idx, cache_dir, tuple(MODEL_CAMERAS)))

    # ---- 2. 多进程抽帧, 每完成一个文件进度条前进一格 ----
    failed = []
    with ProcessPoolExecutor(min(workers, max(1, len(tasks)))) as pool:
        futures = {pool.submit(extract_one_episode, task): task[0] for task in tasks}
        with tqdm(total=len(tasks), desc="抽帧进度", unit="个文件") as bar:
            for future in as_completed(futures):          # 哪个文件先抽完就先报告哪个
                path = futures[future]
                try:
                    _, n, task = future.result()
                except Exception as e:                    # 这个文件有问题: 记下来, 其他文件继续抽
                    failed.append((path, e))
                    bar.write(f"[extract_mcap] 失败: {e}")
                else:
                    bar.write(f"[extract_mcap] {os.path.basename(path)}: {n} 帧, 任务: {task!r}")
                bar.update(1)
    if failed:
        raise RuntimeError(f"有 {len(failed)} 个文件抽帧失败, 请修复或删除后重新运行(已完成的文件会自动跳过): "
                           + ", ".join(os.path.basename(path) for path, _ in failed))
    print(f"[extract_mcap] 全部完成, 结果保存在 {cache_dir}")


def _available_memory_mb() -> float:
    """当前可用内存(MB)。读不到时假设有 16GB。"""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 16 * 1024


# =============================================================================
# 4. 归一化统计量
# =============================================================================
def compute_norm_stats(states: np.ndarray, actions: np.ndarray) -> dict:
    """
    计算 state(51 维) 和 action 每一维的统计量。unifolm-vla 用 1%/99% 分位数(minmax_q)归一化;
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
# 5. PyTorch Dataset
# =============================================================================
class UnifolmDataset(Dataset):
    """
    把抽帧后的 mcap 数据集包装成 PyTorch Dataset。对外接口和 data_process_unitree.UnifolmDataset 完全一样。
    __len__      = 数据集总帧数, 每一帧都可以作为一个训练样本的"当前时刻"。
    __getitem__  = 取第 idx 帧作为当前观测, 再取它后面 chunk_size 步动作作为预测目标, 附带任务文本。
    """

    def __init__(self, cfg: UnifolmConfig):
        self.cfg = cfg
        self.cache_dir = get_frame_cache_dir(cfg)
        npz_files = sorted(glob.glob(os.path.join(self.cache_dir, "episode_*.npz")))
        if len(npz_files) == 0:
            raise FileNotFoundError(
                f"在 {self.cache_dir} 下没有找到抽帧结果\n请先运行:  python data_process_mcap.py --extract")
        # 抽帧结果要和 dataset_root 下的 mcap 文件一一对应, 否则说明抽帧没做完或文件变动过
        try:
            mcap_names = [os.path.basename(f) for f in find_mcap_files(cfg.dataset_root)]
        except FileNotFoundError:
            mcap_names = None      # 只有抽帧结果没有原始 mcap(例如把 frames_wla 目录拷到了别的机器), 不检查
        if mcap_names is not None:
            npz_sources = [str(np.load(f)["source"]) for f in npz_files]
            if npz_sources != mcap_names:
                raise RuntimeError(
                    f"抽帧结果({len(npz_sources)} 条)和 mcap 文件({len(mcap_names)} 条)不一致, "
                    f"请重新运行: python data_process_mcap.py --extract")

        # ---- 读入每条轨迹的 npz, 拼成大数组 ----
        episode_rows, states, actions, ep_index, fr_index, fps_list = [], [], [], [], [], []
        mask = None
        start = 0
        for ep_idx, path in enumerate(npz_files):
            d = np.load(path)
            # 别的布局的缓存(例如其它算法的 v2: state 是 33+h 维原始关节)和本算法不兼容, 必须重新抽帧
            if "layout" not in d.files or str(d["layout"]) != STATE_LAYOUT:
                raise RuntimeError(
                    f"{path} 不是本算法的抽帧缓存(需要布局 {STATE_LAYOUT}: state 为 51 维统一布局, 含 FK 结果), "
                    f"请重新运行: python data_process_mcap.py --extract --overwrite")
            # 校验数据集的末端和配置里的 eef 一致(数据格式相同的 dex1/dex1_internal、inspire_ftp/inspire_dfx 可互换)
            npz_eef = str(d["eef"])
            if not eef_compatible(npz_eef, cfg.eef):
                raise ValueError(f"{path} 的末端是 {npz_eef!r}, 和配置里的 eef={cfg.eef!r} 不一致, "
                                 f"请改用 --eef {npz_eef}")
            if mask is None:
                mask = d["state_mask"].astype(np.float32)
            n = int(d["state"].shape[0])
            fps_list.append(float(d["fps"]))
            states.append(d["state"]); actions.append(d["action"])
            ep_index.append(np.full(n, ep_idx)); fr_index.append(np.arange(n))
            episode_rows.append({"episode_index": ep_idx, "length": n, "dataset_from_index": start,
                                 "dataset_to_index": start + n, "task": str(d["task"]), "source": str(d["source"])})
            start += n
        # 所有轨迹的采样频率必须一致(api.md 约定): 混用不同 fps 时动作序列的时间步长不一致, 模型会学错时间尺度
        if len(set(fps_list)) > 1:
            raise ValueError(f"数据集里混有不同采样频率的轨迹: {sorted(set(fps_list))} fps, "
                             f"请把不同频率的 mcap 分到不同的数据集目录")
        self.fps = fps_list[0]
        self.episodes = pd.DataFrame(episode_rows)
        self.states = np.concatenate(states).astype(np.float32)      # (N, 51)
        self.actions = np.concatenate(actions).astype(np.float32)    # (N, 82+h)
        self.episode_index = np.concatenate(ep_index).astype(np.int64)
        self.frame_index = np.concatenate(fr_index).astype(np.int64)
        self.state_mask = mask                                       # (51,) 固定有效位, 训练与部署一致

        # 每条轨迹的 [起始帧, 结束帧) 全局下标, 和每一帧对应的任务文本
        ep_sorted = self.episodes.set_index("episode_index")
        self.ep_start = ep_sorted.loc[self.episode_index, "dataset_from_index"].to_numpy()
        self.ep_end = ep_sorted.loc[self.episode_index, "dataset_to_index"].to_numpy()
        self.frame_task = ep_sorted.loc[self.episode_index, "task"].to_numpy()        # (N,) 字符串

        # 核对维度和图片
        if self.states.shape[1] != cfg.state_dim or self.actions.shape[1] != cfg.action_dim:
            raise ValueError(
                f"配置里 state_dim={cfg.state_dim}, action_dim={cfg.action_dim}, "
                f"但 mcap 数据集是 state {self.states.shape[1]} 维, action {self.actions.shape[1]} 维; "
                f"一般是 --eef 和数据集不符(wbc 的 state 恒为 51 维, action = 82 + 手的维度)")
        if self.state_mask.shape != (cfg.state_dim,):
            raise ValueError(f"npz 里的 state_mask 形状是 {self.state_mask.shape}, 应为 ({cfg.state_dim},)")
        first_img = frame_image_path(self.cache_dir, MODEL_CAMERAS[0], 0, 0)
        if not os.path.exists(first_img):
            raise FileNotFoundError(f"找不到图片 {first_img}, 请重新运行 python data_process_mcap.py --extract")

        self.stats = compute_norm_stats(self.states, self.actions)
        self.stats["init_state"] = self.states[0].copy()     # 第 0 条轨迹第一帧的状态(51 维, 含高度槽)
        self.stats["init_action"] = self.actions[0].copy()   # 第 0 条轨迹第一帧的动作, 部署时先发它让机器人进入起始姿态
        self.stats["state_mask"] = self.state_mask.copy()    # 固定有效位也存进 checkpoint, 部署时直接用

        print(f"[UnifolmDataset] 轨迹数 {len(self.episodes)}, 总帧数 {len(self)}, fps {self.fps}, "
              f"state {self.states.shape[1]} 维, action {self.actions.shape[1]} 维, 相机 {list(MODEL_CAMERAS)}, "
              f"任务: {self.episodes['task'].iloc[0]!r}")

    def __len__(self):
        return len(self.states)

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

        # ---- 动作块: 取 idx, idx+1, ..., idx+chunk-1 这些帧的 action, 越过轨迹末尾的部分补齐并标记 ----
        future = np.arange(idx, idx + chunk)
        action_is_pad = future >= end
        future = np.clip(future, start, end - 1)
        action = self.actions[future]                      # (chunk, action_dim)

        # ---- 当前观测: 3 路相机按固定顺序(head_left, 左腕, 右腕) ----
        state = self.states[idx]
        images = np.stack([self.load_image(cam, idx) for cam in MODEL_CAMERAS])  # (3, H, W, 3)
        images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()       # (3, 3, H, W) uint8

        return {
            "images": images,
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
        pin_memory=True,
        drop_last=False,
        persistent_workers=cfg.num_workers > 0,
    )
    return dataset, dataloader


# =============================================================================
# 6. 命令行入口
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="mcap 数据集预处理工具")
    parser.add_argument("--dataset_root", type=str, default=None, help="数据集目录, 默认用 unifolm_config.py 里的")
    parser.add_argument("--extract", action="store_true", help="把 mcap 拆成图片和 npz(训练前必须做一次; FK 也在这一步做)")
    parser.add_argument("--overwrite", action="store_true", help="抽帧时覆盖已有结果")
    parser.add_argument("--workers", type=int, default=None, help="同时抽帧的进程数, 默认按 CPU 核数和可用内存自动决定(最多 8)")
    parser.add_argument("--check", action="store_true", help="读一个样本, 检查数据是否正常")
    parser.add_argument("--eef", type=str, default=None,
                        help="末端执行器类型(dex1/dex1_internal/dex3/inspire_ftp/inspire_dfx/brainco), 默认用 unifolm_config.py 里的")
    args = parser.parse_args()

    cfg_kwargs = {"dataset_type": "mcap"}    # 单独运行本文件时, state_dim/action_dim 由配置按 eef 自动推算
    if args.dataset_root:
        cfg_kwargs["dataset_root"] = args.dataset_root
    if args.eef:
        cfg_kwargs["eef"] = args.eef
    cfg = UnifolmConfig(**cfg_kwargs)

    if args.extract:
        extract_mcap(cfg, overwrite=args.overwrite, workers=args.workers)

    if args.check or not args.extract:
        ds = UnifolmDataset(cfg)
        sample = ds[len(ds) // 2]
        print("样本内容:")
        for k, v in sample.items():
            if isinstance(v, torch.Tensor):
                print(f"  {k:14s} 形状 {tuple(v.shape)}  类型 {v.dtype}")
            else:
                print(f"  {k:14s} {v!r}")
        print("state_mask       :", ds.state_mask.astype(int))
        print("state_q01 前 9 维(左末端):", np.round(ds.stats["state_q01"][:9], 3))
        print("state_q99 前 9 维(左末端):", np.round(ds.stats["state_q99"][:9], 3))
        tiles = [sample["images"][i].permute(1, 2, 0).numpy()[:, :, ::-1] for i in range(len(MODEL_CAMERAS))]
        cv2.imwrite("sample_images.jpg", np.concatenate(tiles, axis=1))
        print("已保存示例图片到 sample_images.jpg")
