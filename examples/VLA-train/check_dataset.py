# -*- coding: utf-8 -*-
"""
check_dataset.py —— 检查数据集是否合法: 文件是否完整、内容格式是否正确。支持 unitree / lerobot / mcap 三种格式。

用法:
    python check_dataset.py --dataset_type mcap    --dataset_root /home/tony/make_sandwich_dataset
    python check_dataset.py --dataset_type unitree --dataset_root /home/tony/pick_bottle
    python check_dataset.py --dataset_type lerobot --dataset_root /home/tony/lerobot_dataset/pick_bottle
    python check_dataset.py ... --quick        # 不解码图像/视频, 只看文件结构和 JPEG 头尾, 提高检测速度
"""

import os
import sys
import glob
import json
import base64
import signal
import argparse
from collections import Counter, namedtuple
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import cv2
import numpy as np
from tqdm import tqdm

from unifolm_config import UnifolmConfig
import data_process_unitree as unitree_format     # 复用加载器里的解析函数和常量, 保证"检查"和"训练"的规则一致
import data_process_lerobot as lerobot_format
import data_process_mcap as mcap_format


# ---- 判定用的阈值 ----
MIN_FRAMES = 30               # 数据集时长过短判断
MAX_JOINT_JUMP = 0.5          # 相邻两帧关节角变化过多(弧度)给警告, 30Hz 下相当于 15 rad/s
MAX_TIME_GAP_S = 5.0          # mcap 相邻两帧时间间隔过多警告
MAX_QUAT_NORM_ERROR = 0.01    # 82 维指令里的四元数模长和 1 的最大误差
HAND_RANGE = (-0.1, 1.1)      # mcap 里归一化夹爪值的合理范围
NUM_ARM_JOINTS = 14           # unitree / lerobot 格式 state 的前 14 维是双臂关节
MAX_MESSAGES = 5              # 每条轨迹最多显示几条错误/警告

MCAP_MAGIC = b"\x89MCAP0\r\n"
JPEG_START, JPEG_END = b"\xff\xd8", b"\xff\xd9"

# 所有检查函数共用的选项。image_size 不为 None 时加载器会把图片缩放到同一尺寸, 就不必检查尺寸是否一致
CheckOptions = namedtuple("CheckOptions", "root cameras state_dim action_dim quick image_size cache_dir")


class EpisodeReport:
    """一条轨迹的检查结果。"""

    def __init__(self, name: str):
        self.name = name
        self.errors, self.warnings = [], []     # 只保存前 MAX_MESSAGES 条文字
        self.num_errors, self.num_warnings = 0, 0
        self.frames = 0
        self.image_shapes = set()               # 这条轨迹里出现过的图像尺寸 (高, 宽)
        self.eef = None                         # mcap: 这条轨迹的末端类型(跨轨迹必须一致)
        self.fps = None                         # mcap: 这条轨迹的采样频率(跨轨迹必须一致)

    def error(self, message: str):
        self.num_errors += 1
        if len(self.errors) < MAX_MESSAGES:
            self.errors.append(message)

    def warn(self, message: str):
        self.num_warnings += 1
        if len(self.warnings) < MAX_MESSAGES:
            self.warnings.append(message)

    @property
    def is_valid(self) -> bool:
        return self.num_errors == 0


# =============================================================================
# 1. 三种格式共用的检查
# =============================================================================
def check_vectors(report, where: str, state, action, opt) -> bool:
    """检查一帧的 state / action: 维度对不对, 有没有 NaN / inf。"""
    ok = True
    for name, vector, dim in (("state", state, opt.state_dim), ("action", action, opt.action_dim)):
        if vector.shape != (dim,):
            report.error(f"{where}: {name} 形状是 {vector.shape}, 应该是 ({dim},)")
            ok = False
        elif not np.isfinite(vector).all():
            report.error(f"{where}: {name} 含有 NaN 或 inf")
            ok = False
    return ok


def check_series(report, states: list, num_joints: int):
    """检查一整条轨迹的关节角序列。只在每一帧的维度都正确时调用。"""
    report.frames = len(states)
    if len(states) < MIN_FRAMES:
        report.warn(f"只有 {len(states)} 帧, 轨迹特别短")
    joints = np.stack(states)[:, :num_joints]

    zero_frames = np.where(np.all(joints == 0, axis=1))[0]
    if len(zero_frames) > 0:
        report.error(f"有 {len(zero_frames)} 帧关节角全为 0(最早在第 {zero_frames[0]} 帧), 录制时可能还没收到机器人状态")
    if len(joints) > 1:
        if np.all(joints == joints[0]):
            report.warn("整条轨迹关节角完全不变, 录制时机器人状态可能没有更新")
        jump = np.abs(np.diff(joints, axis=0)).max(axis=1)
        if jump.max() > MAX_JOINT_JUMP:
            report.warn(f"第 {jump.argmax() + 1} 帧关节角突变 {jump.max():.2f} rad")


def check_jpeg(report, where: str, data: bytes, quick: bool):
    """检查一张 JPEG: 头尾标记完整(能发现文件被截断), 非 quick 模式下再真正解码一次。"""
    # 有的相机会在结束标记后面补一些 0, 这是合法的, 所以先去掉末尾的 0 再看结束标记
    if len(data) < 4 or data[:2] != JPEG_START or data.rstrip(b"\x00")[-2:] != JPEG_END:
        report.error(f"{where}: 不是完整的 JPEG 文件")
        return None
    if quick:
        return None
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        report.error(f"{where}: JPEG 解码失败")
        return None
    report.image_shapes.add(image.shape[:2])
    return image.shape[:2]


# =============================================================================
# 2. unitree 格式: episode_xxxx/data.json + colors/*.jpg
# =============================================================================
def check_unitree_episode(report, ep_dir: str, opt):
    path = os.path.join(ep_dir, "data.json")
    if not os.path.isfile(path):
        report.error("缺少 data.json")
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except ValueError as e:     # JSONDecodeError 和 UnicodeDecodeError 都是 ValueError
        report.error(f"data.json 不是完整的 JSON, 录制可能被中断了: {e}")
        return
    frames = data.get("data") if isinstance(data, dict) else None
    if not isinstance(frames, list) or len(frames) == 0:
        report.error('data.json 里 "data" 没有任何帧')
        return
    if not all(isinstance(frame, dict) for frame in frames):
        report.error('data.json 里 "data" 的元素必须都是字典')
        return
    try:
        unitree_format.read_fps_and_task(data)      # 加载器会读的采集频率和任务描述
    except ValueError as e:
        report.error(f"data.json: {e}")

    # 加载器按 idx 排序, 这里也一样。裁剪过的轨迹 idx 可能不从 0 开始, 所以只检查重复和缺口
    if not all(isinstance(frame.get("idx"), int) for frame in frames):
        report.warn("有的帧没有整数编号 idx, 训练时按文件里的顺序使用")
    else:
        frames = sorted(frames, key=lambda frame: frame["idx"])
        indices = [frame["idx"] for frame in frames]
        if len(set(indices)) != len(indices):
            report.error("有重复的帧编号 idx")
        elif indices[-1] - indices[0] + 1 != len(indices):
            report.warn(f"帧编号 idx 不连续: 从 {indices[0]} 到 {indices[-1]} 却只有 {len(indices)} 帧")

    states, vectors_ok = [], True
    for k, frame in enumerate(frames):
        where = f"第 {k} 帧"
        try:
            state = unitree_format.extract_vector(frame, "states", unitree_format.STATE_PARTS)
            action = unitree_format.extract_vector(frame, "actions", unitree_format.ACTION_PARTS)
        except (ValueError, TypeError, AttributeError) as e:
            report.error(f"{where}: state/action 读取失败: {e}")
            vectors_ok = False
        else:
            vectors_ok = check_vectors(report, where, state, action, opt) and vectors_ok
            states.append(state)

        colors = frame.get("colors")
        for camera in opt.cameras:
            color = unitree_format.CAMERA_TO_COLOR[camera]
            relative_path = colors.get(color) if isinstance(colors, dict) else None
            if not relative_path:
                report.error(f"{where}: 没有相机 {camera}({color}) 的图片")
                continue
            image_path = os.path.join(ep_dir, str(relative_path))
            if not os.path.isfile(image_path):      # 不存在, 或者是文件夹、管道这类读不完的东西
                report.error(f"{where}: 图片 {relative_path} 不存在或不是普通文件")
                continue
            try:
                with open(image_path, "rb") as f:
                    check_jpeg(report, f"{where} {relative_path}", f.read(), opt.quick)
            except OSError as e:
                report.error(f"{where}: 图片读取失败 {relative_path}: {e.strerror}")

    if vectors_ok:
        check_series(report, states, NUM_ARM_JOINTS)


# =============================================================================
# 3. mcap 格式: episode_xxxx.mcap
# =============================================================================
def check_mcap_episode(report, path: str, opt):
    from mcap.reader import NonSeekingReader     # 顺序读文件, 读到哪算哪, 文件尾巴坏了也能查出前面的帧

    if os.path.getsize(path) < 2 * len(MCAP_MAGIC):
        report.error("文件太小, 不是有效的 mcap 文件")
        return
    with open(path, "rb") as f:
        head = f.read(len(MCAP_MAGIC))
        f.seek(-len(MCAP_MAGIC), os.SEEK_END)
        tail = f.read(len(MCAP_MAGIC))
    if head != MCAP_MAGIC:
        report.error("文件开头不是 mcap 标记, 不是 mcap 文件")
        return
    finished = tail == MCAP_MAGIC
    if not finished:
        report.error("文件结尾缺少 mcap 标记, 录制可能被中断了")

    meta, states, actions, indices, times = {}, [], [], [], []
    hand_dim = None               # 手部分的维度, 读到第一帧时按末端类型(eef)确定
    vectors_ok = True
    num_frames = 0
    try:
        with open(path, "rb") as f:
            # log_time_order=False: 一边读一边处理, 不把整个文件(几百 MB)都放进内存
            for _schema, channel, message in NonSeekingReader(f).iter_messages(log_time_order=False):
                if channel.topic == "/episode/meta":
                    meta.update(json.loads(message.data))
                elif channel.topic == "/whole_body/frame":
                    where = f"第 {num_frames} 帧"
                    num_frames += 1
                    try:
                        frame = json.loads(message.data)
                        if hand_dim is None:
                            # 第一帧: 确定末端类型(meta 的 info.robot 优先, 解析不到按 hand_state 长度推断)和维度
                            eef = mcap_format.parse_eef(meta, len(frame.get("states", {}).get("hand_state", [])))
                            report.eef = eef
                            hand_dim = mcap_format.eef_hand_dim(eef)
                            # unifolm 的原始帧视图: state = robot_q_current(36) + hand_state(h),
                            # action = frame(82) + hand_cmd(h)。(51 维统一布局是抽帧时才算的, 这里查原始数据)
                            opt = opt._replace(state_dim=7 + mcap_format.NUM_JOINTS + hand_dim,
                                               action_dim=mcap_format.POSE_DIM + hand_dim)
                        indices.append(frame["idx"])
                        times.append(frame["sample_time_ns"])
                        state = np.asarray(list(frame["states"]["robot_q_current"])
                                           + list(frame["states"]["hand_state"]), dtype=np.float32)
                        action = np.asarray(list(frame["actions"]["frame"])
                                            + list(frame["actions"]["hand_cmd"]), dtype=np.float32)
                    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
                        report.error(f"{where}: 内容读取失败: {e!r}")
                        vectors_ok = False
                        continue
                    if check_vectors(report, where, state, action, opt):
                        states.append(state)
                        actions.append(action)
                    else:
                        vectors_ok = False
                    check_mcap_images(report, where, frame, opt)
    except Exception as e:        # mcap 库在文件损坏时会抛出多种异常, 这里统一报告读到了哪里
        report.error(f"读到第 {num_frames} 帧后文件损坏: {e!r}")
        finished = False

    if num_frames == 0:
        report.error("没有任何帧(/whole_body/frame)")
        return
    if "info" not in meta or "text" not in meta:
        report.error("缺少任务信息(/episode/meta 的 info 和 text)")
    else:
        try:
            report.fps, _ = mcap_format.read_fps_and_task(meta)   # 抽帧时会读的采集频率和任务描述
        except ValueError as e:
            report.error(f"任务信息(/episode/meta)不对: {e}")
    if finished:                  # 文件没写完时一定没有帧数统计, 不必重复报错
        if "total_frames" not in meta:
            report.error("缺少帧数统计(/episode/meta 的 total_frames)")
        elif meta["total_frames"] != num_frames:
            report.error(f"帧数不符: 统计记录 {meta['total_frames']} 帧, 实际读到 {num_frames} 帧")

    if len(indices) == num_frames and indices != list(range(num_frames)):
        report.error("帧编号 idx 不是从 0 开始连续递增的")
    if len(times) == num_frames and num_frames > 1:
        gaps = np.diff(np.asarray(times, dtype=np.int64)) / 1e9
        if gaps.min() <= 0:
            report.error(f"时间戳 sample_time_ns 没有严格递增(第 {gaps.argmin() + 1} 帧)")
        elif gaps.max() > MAX_TIME_GAP_S:
            report.warn(f"第 {gaps.argmax() + 1} 帧和上一帧相隔 {gaps.max():.1f} 秒, 录制时可能暂停过")

    if vectors_ok and len(states) == num_frames:
        # 原始 state = [根部 xyz 3, 四元数 4, 关节 29, 手]; 关节角序列的检查要跳过开头 7 维
        check_series(report, [state[mcap_format.JOINT_START:] for state in states], mcap_format.NUM_JOINTS)
        check_mcap_values(report, np.stack(states), np.stack(actions), hand_dim)


def check_mcap_images(report, where: str, frame: dict, opt):
    colors = frame.get("colors")
    for camera in opt.cameras:
        color_name = mcap_format.CAMERA_TO_COLOR[camera]
        color = colors.get(color_name) if isinstance(colors, dict) else None
        if not isinstance(color, dict) or "data" not in color:
            report.error(f"{where}: 没有相机 {camera}({color_name}) 的图片")
            continue
        if color.get("encoding", "jpeg") != "jpeg":
            report.error(f"{where} {color_name}: 图片编码是 {color.get('encoding')}, 只支持 jpeg")
            continue
        try:
            data = base64.b64decode(color["data"], validate=True)
        except (ValueError, TypeError):      # base64 损坏(binascii.Error 是 ValueError 的子类), 或者根本不是字符串
            report.error(f"{where} {color_name}: 图片的 base64 编码损坏")
            continue
        shape = check_jpeg(report, f"{where} {color_name}", data, opt.quick)
        if shape is not None and shape != (color.get("height"), color.get("width")):
            report.error(f"{where} {color_name}: 记录的尺寸是 {color.get('height')}x{color.get('width')}, "
                         f"实际图片是 {shape[0]}x{shape[1]}")


def check_mcap_values(report, states: np.ndarray, actions: np.ndarray, hand_dim: int):
    """mcap 特有的数值检查: 四元数模长为 1, 归一化的手/夹爪值在 0~1 附近。"""
    quat_start = 72           # 82 维指令的第 72~75 维是根部四元数, 见 record.cpp
    norm_error = np.abs(np.linalg.norm(actions[:, quat_start:quat_start + 4], axis=1) - 1)
    if norm_error.max() > MAX_QUAT_NORM_ERROR:
        report.error(f"第 {norm_error.argmax()} 帧 frame[72:76] 的四元数模长不为 1")
    # robot_q_current[3:7] 是姿态四元数: 模长应为 1; 全零也放行(deploy_record.py 推理补采的
    # 数据按约定把根部位置/四元数填 0 —— unifolm 的 51 维 state 不使用这两样)
    quat = states[:, 3:7]
    norm = np.linalg.norm(quat, axis=1)
    bad = (np.abs(norm - 1) > MAX_QUAT_NORM_ERROR) & (norm > MAX_QUAT_NORM_ERROR)
    if bad.any():
        report.error(f"第 {int(np.where(bad)[0][0])} 帧 robot_q_current[3:7] 的四元数模长不为 1(也不是全零)")

    if hand_dim != 2 * 7:     # dex3 的手是弧度不是 0~1 归一化值, 不做范围检查
        for name, hand in (("hand_state", states[:, -hand_dim:]), ("hand_cmd", actions[:, -hand_dim:])):
            if hand.min() < HAND_RANGE[0] or hand.max() > HAND_RANGE[1]:
                report.warn(f"{name} 超出归一化范围: [{hand.min():.3f}, {hand.max():.3f}]")


# =============================================================================
# 4. lerobot 格式: meta/ + data/ + videos/
# =============================================================================
def check_lerobot_tables(root: str, opt, errors: list, warnings: list):
    """检查整个数据集共用的表格, 返回 (info, 轨迹表, 帧表); 表格读不出来时返回 None, 问题写进 errors。"""
    info_path = os.path.join(root, "meta", "info.json")
    if not os.path.isfile(info_path):
        errors.append("缺少 meta/info.json, 这不是 lerobot 格式的数据集")
        return None
    try:
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
    except (ValueError, OSError) as e:
        errors.append(f"meta/info.json 读取失败或不是完整的 JSON: {e}")
        return None
    if not isinstance(info, dict) or not isinstance(info.get("features"), dict):
        errors.append("meta/info.json 的内容不对: 它和其中的 features 都应该是字典")
        return None

    missing_keys = [key for key in ("fps", "data_path", "video_path") if key not in info]
    if missing_keys:
        errors.append(f"meta/info.json 缺少字段: {missing_keys}")
        return None
    if not str(info.get("codebase_version", "")).startswith("v3"):
        errors.append(f"只支持 LeRobot v3 格式, 这个数据集是 {info.get('codebase_version')}")
        return None
    try:     # 后面每条轨迹都要用 fps 和这两个路径模板, 先确认它们能用
        if not float(info["fps"]) > 0:
            raise ValueError(f"fps 必须大于 0, 现在是 {info['fps']}")
        info["data_path"].format(chunk_index=0, file_index=0)
        info["video_path"].format(video_key="", chunk_index=0, file_index=0)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        errors.append(f"meta/info.json 里的 fps / data_path / video_path 不对: {e!r}")
        return None
    if "{video_key}" not in info["video_path"]:
        errors.append("meta/info.json 的 video_path 里没有 {video_key}, 所有相机会读到同一个视频")
        return None

    features = info["features"]
    for key, dim in (("observation.state", opt.state_dim), ("action", opt.action_dim)):
        feature = features.get(key)
        shape = feature.get("shape") if isinstance(feature, dict) else None
        if shape != [dim]:
            errors.append(f"meta/info.json 里 {key} 的形状是 {shape}, 应该是 [{dim}]")
    for camera in opt.cameras:
        feature = features.get(f"observation.images.{camera}")
        if not isinstance(feature, dict):
            errors.append(f"meta/info.json 里没有相机 {camera}")
        elif feature.get("dtype") != "video":
            errors.append(f"相机 {camera} 的类型是 {feature.get('dtype')}, 本工程只支持 video")
    for name in ("meta/stats.json", "meta/tasks.parquet"):
        if not os.path.isfile(os.path.join(root, name)):
            warnings.append(f"缺少 {name}(本工程训练时用不到, 但它是 LeRobot 标准文件)")

    try:
        _, episodes = lerobot_format.load_lerobot_metadata(root)
        frames = lerobot_format.load_lerobot_frames(root)
    except Exception as e:      # 文件缺失(FileNotFoundError)或 parquet 损坏(pyarrow 的多种异常)
        errors.append(f"读取 parquet 表失败: {e}")
        return None

    required = ["episode_index", "length", "dataset_from_index", "dataset_to_index", "data/chunk_index", "data/file_index"]
    for camera in opt.cameras:
        key = f"videos/observation.images.{camera}"
        required += [f"{key}/chunk_index", f"{key}/file_index", f"{key}/from_timestamp", f"{key}/to_timestamp"]
    missing = [name for name in required if name not in episodes.columns]
    if missing:
        errors.append(f"轨迹表 meta/episodes 缺少列: {missing}")
    missing = [name for name in ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index")
               if name not in frames.columns]
    if missing:
        errors.append(f"帧表 data/ 缺少列: {missing}")
    if errors:
        return None

    if len(episodes) == 0:
        errors.append("轨迹表是空的, 没有任何轨迹")
        return None
    if episodes["episode_index"].isna().any():
        errors.append("轨迹表的 episode_index 有空值")
        return None
    if info.get("total_episodes") != len(episodes):
        errors.append(f"info.json 记录 {info.get('total_episodes')} 条轨迹, 轨迹表实际有 {len(episodes)} 条")
    if info.get("total_frames") != len(frames):
        errors.append(f"info.json 记录 {info.get('total_frames')} 帧, 帧表实际有 {len(frames)} 帧")
    if not np.array_equal(frames["index"].to_numpy(), np.arange(len(frames))):
        errors.append("帧表的 index 列不是从 0 开始连续的, 可能缺了某个 parquet 文件")
    if episodes["episode_index"].duplicated().any():
        errors.append("轨迹表里有重复的 episode_index")
    # 每条轨迹的帧范围都会单独核对 episode_index, 范围之间不会重叠; 所以长度之和等于总帧数, 就说明每一帧都属于某条轨迹
    if episodes["length"].sum() != len(frames):
        errors.append(f"轨迹表各条轨迹的 length 加起来是 {episodes['length'].sum()} 帧, 帧表却有 {len(frames)} 帧, "
                      f"有的帧不属于任何轨迹")
    return info, episodes, frames


def check_lerobot_episode(report, row, frames, info: dict, opt):
    """检查一条轨迹: 帧表里属于它的部分, 以及它指向的 parquet / 视频文件。"""
    fps = float(info["fps"])
    ep_index = int(row["episode_index"])
    start, end, length = int(row["dataset_from_index"]), int(row["dataset_to_index"]), int(row["length"])
    if start < 0 or length <= 0 or end - start != length:
        report.error(f"轨迹表记录的范围 [{start}, {end}) 和长度 {length} 不符")
        return
    if end > len(frames):
        report.error(f"轨迹表记录的范围 [{start}, {end}) 超出了帧表的总帧数 {len(frames)}")
        return

    data_path = info["data_path"].format(chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"]))
    if not os.path.isfile(os.path.join(opt.root, data_path)):
        report.error(f"缺少数据文件 {data_path}")

    part = frames.iloc[start:end]
    if not (part["episode_index"].to_numpy() == ep_index).all():
        report.error("帧表里这段范围的 episode_index 和轨迹编号不一致")
    if not np.array_equal(part["frame_index"].to_numpy(), np.arange(length)):
        report.error("frame_index 不是从 0 开始连续的")
    time_error = np.abs(part["timestamp"].to_numpy() - part["frame_index"].to_numpy() / fps)
    if not (time_error <= 0.5 / fps).all():      # 写成这样 NaN 也会被判为错误
        report.error(f"timestamp 和 frame_index / fps 不一致, 最大相差 {np.nanmax(time_error):.3f} 秒")

    states, vectors_ok = [], True
    for k, (state, action) in enumerate(zip(part["observation.state"], part["action"])):
        state, action = np.asarray(state, dtype=np.float32), np.asarray(action, dtype=np.float32)
        vectors_ok = check_vectors(report, f"第 {k} 帧", state, action, opt) and vectors_ok
        states.append(state)
    if vectors_ok:
        check_series(report, states, NUM_ARM_JOINTS)

    for camera in opt.cameras:
        key = f"observation.images.{camera}"
        video_path = lerobot_video_path(row, info, key)
        if not os.path.isfile(os.path.join(opt.root, video_path)):
            report.error(f"缺少视频文件 {video_path}")
        duration = float(row[f"videos/{key}/to_timestamp"]) - float(row[f"videos/{key}/from_timestamp"])
        if not abs(duration - length / fps) <= 0.5 / fps:
            report.error(f"相机 {camera} 记录的视频时长 {duration:.3f} 秒和 {length} 帧不符")

    check_lerobot_frame_cache(report, ep_index, length, opt)


def check_lerobot_frame_cache(report, ep_index: int, length: int, opt):
    """
    训练读的不是视频, 而是 data_process_lerobot.py --extract 抽出来的图片。
    缓存存在但不完整时(例如抽帧被中断)只给警告: 数据集本身没坏, 重新抽帧就好。还没抽帧的轨迹不检查。
    """
    for camera in opt.cameras:
        folder = os.path.join(opt.cache_dir, camera, f"episode_{ep_index:06d}")
        if not os.path.isdir(folder):
            continue
        files = glob.glob(os.path.join(folder, "*.jpg"))
        empty = sum(os.path.getsize(path) == 0 for path in files)
        if len(files) != length or empty > 0:
            report.warn(f"相机 {camera} 的抽帧缓存不完整: {len(files)}/{length} 张图, 其中 {empty} 张是空文件, "
                        f"请运行 python data_process_lerobot.py --extract --overwrite")


def lerobot_video_path(row, info: dict, key: str) -> str:
    return info["video_path"].format(video_key=key, chunk_index=int(row[f"videos/{key}/chunk_index"]),
                                     file_index=int(row[f"videos/{key}/file_index"]))


def make_lerobot_video_tasks(episodes, info: dict, reports: dict, opt) -> list:
    """
    多条轨迹首尾相接存在同一个 mp4 里, 所以视频按文件检查, 每个视频文件是一个任务。
    只用第一步检查合格的轨迹: 记录有错的轨迹, 算出来的帧位置不可信, 会把错误算到相邻的轨迹头上。
    """
    fps = float(info["fps"])
    some_skipped = not all(report.is_valid for report in reports.values())   # 有没有轨迹因为记录有错被跳过
    tasks = []
    for camera in opt.cameras:
        key = f"observation.images.{camera}"
        groups = {}      # 视频文件 -> 用到它的轨迹
        for _, row in episodes.iterrows():
            if reports[int(row["episode_index"])].is_valid:
                groups.setdefault(lerobot_video_path(row, info, key), []).append(row)

        for relative_path, rows in groups.items():
            path = os.path.join(opt.root, relative_path)
            if not os.path.isfile(path):      # 缺文件在 check_lerobot_episode 里已经报告过
                continue
            rows.sort(key=lambda row: float(row[f"videos/{key}/from_timestamp"]))
            # 同一个视频里各条轨迹的时间范围不能重叠
            for previous, row in zip(rows, rows[1:]):
                if float(row[f"videos/{key}/from_timestamp"]) < float(previous[f"videos/{key}/to_timestamp"]) - 0.5 / fps:
                    a, b = reports[int(previous["episode_index"])], reports[int(row["episode_index"])]
                    a.error(f"相机 {camera} 的视频里, 这条轨迹和 {b.name} 的时间范围重叠")
                    b.error(f"相机 {camera} 的视频里, 这条轨迹和 {a.name} 的时间范围重叠")
            usable = [row for row in rows if reports[int(row["episode_index"])].is_valid]
            some_skipped = some_skipped or len(usable) < len(rows)
            tasks.append({
                "camera": camera,
                "path": path,
                # 每条轨迹在视频里的位置: (轨迹编号, 起始时间, 帧数)
                "segments": [(int(row["episode_index"]), float(row[f"videos/{key}/from_timestamp"]), int(row["length"]))
                             for row in usable],
                "skipped": some_skipped,
                "fps": fps,
                "quick": opt.quick,
            })
    return tasks


def check_lerobot_video(task: dict) -> dict:
    """
    逐个数据包解码一个视频文件, 把解码出的帧按时间戳对应到各条轨迹, 统计每条轨迹缺了多少帧。
    某个数据包损坏时记下来, 继续解码后面的, 这样只有真正受影响的轨迹会被报告。
    quick 模式不解码, 只数数据包的个数, 能发现文件被截断, 但发现不了数据包内容损坏。
    """
    import av

    fps, quick = task["fps"], task["quick"]
    tolerance = 0.5 / fps
    # 展开成每一帧: (轨迹编号, 这一帧在视频里的预期时间)
    targets = [(ep_index, start + k / fps) for ep_index, start, length in task["segments"] for k in range(length)]
    result = {"camera": task["camera"], "path": task["path"], "skipped": task["skipped"],
              "missing": Counter(),   # 轨迹编号 -> 缺少的帧数
              "broken": {},           # 轨迹编号 -> 解码时的报错
              "shapes": {},           # 轨迹编号 -> 这条轨迹的图像尺寸
              "extra": 0}             # 哪条轨迹都对不上的多余帧
    if len(targets) == 0:
        return result
    next_target = 0                   # 下一个还没对应上的目标帧

    def current_episode():            # 正在处理的位置属于哪条轨迹(已经超出轨迹表时算最后一条)
        return targets[min(next_target, len(targets) - 1)][0]

    try:
        with av.open(task["path"]) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            num_packets = 0
            for packet in container.demux(stream):
                if quick:
                    num_packets += packet.size > 0      # 文件结束时会收到一个空包
                    continue
                try:
                    frames = packet.decode()
                except av.error.FFmpegError as e:       # 这个数据包损坏: 记下来, 接着解码后面的
                    result["broken"].setdefault(current_episode(), str(e))
                    continue
                for frame in frames:
                    if frame.pts is None:
                        continue
                    time_s = float(frame.pts * stream.time_base)
                    # 比这一帧时间更早的目标都没等到, 算缺帧
                    while next_target < len(targets) and time_s > targets[next_target][1] + tolerance:
                        result["missing"][targets[next_target][0]] += 1
                        next_target += 1
                    if next_target == len(targets) or time_s < targets[next_target][1] - tolerance:
                        result["extra"] += 1
                    else:
                        ep_index = targets[next_target][0]
                        result["shapes"].setdefault(ep_index, set()).add((frame.height, frame.width))
                        next_target += 1
            if quick:   # quick 模式没有解码, 图像尺寸只能用文件头里记录的
                next_target = min(num_packets, len(targets))
                result["extra"] = max(0, num_packets - len(targets))
                for ep_index, _, _ in task["segments"]:
                    result["shapes"][ep_index] = {(stream.height, stream.width)}
    except Exception as e:   # 打不开文件等情况, PyAV 抛出的异常类型很多
        result["broken"].setdefault(current_episode(), str(e))
    for ep_index, _ in targets[next_target:]:
        result["missing"][ep_index] += 1
    return result


def merge_video_result(result: dict, reports: dict, warnings: list, opt):
    """把一个视频文件的检查结果记到各条轨迹上。"""
    camera = result["camera"]
    for ep_index, message in result["broken"].items():
        reports[ep_index].error(f"相机 {camera} 的视频在这条轨迹里有无法解码的数据: {message}")
    for ep_index, count in result["missing"].items():
        reports[ep_index].error(f"相机 {camera} 的视频缺少 {count} 帧")
    if result["extra"] > 0 and not result["skipped"]:   # 跳过了有错的轨迹时, 它们的帧自然会多出来, 不必再提醒
        warnings.append(f"{os.path.relpath(result['path'], opt.root)} 比轨迹表多出 {result['extra']} 帧")
    for ep_index, shapes in result["shapes"].items():
        reports[ep_index].image_shapes.update(shapes)


# =============================================================================
# 5. 进度条和汇总
# =============================================================================
def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl+C 只由主进程处理, 避免每个子进程都打印一遍报错
    cv2.setNumThreads(0)                            # 已经是多进程了, OpenCV 内部不用再开多线程


def run_in_processes(function, tasks: list, workers: int):
    """
    用多个子进程执行 function(task), 按 tasks 的顺序逐个返回结果。
    某个子进程意外退出(例如内存不足被系统结束)时会抛出 BrokenProcessPool, 由 main 统一提示, 不会一直卡住。
    """
    pool = ProcessPoolExecutor(max(1, min(workers, len(tasks))), initializer=init_worker)
    try:
        yield from pool.map(function, tasks)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)   # 中途出错或 Ctrl+C 时, 排队的任务不再执行


def run_check(task) -> EpisodeReport:
    """在子进程里检查一条轨迹。意料之外的异常也算这条轨迹不合法, 不能让整个检查停下来。"""
    check_function, name, item, opt = task
    report = EpisodeReport(name)
    try:
        check_function(report, item, opt)
    except Exception as e:
        report.error(f"检查时出现异常: {e!r}")
    return report


def print_invalid_now(report, bar):
    """进度条运行过程中立刻提示不合法的轨迹(具体原因在最后汇总)。"""
    if not report.is_valid:
        bar.write(f"[不合法] {report.name}: {report.errors[0]}")


def check_episode_files(check_function, paths: list, opt, workers: int) -> list:
    """unitree / mcap: 每条轨迹是独立的文件(夹), 多进程逐条检查。"""
    tasks = [(check_function, os.path.relpath(path, opt.root), path, opt) for path in paths]
    reports = []
    num_invalid = 0
    with tqdm(total=len(tasks), desc="检查进度", unit="条") as bar:
        for report in run_in_processes(run_check, tasks, workers):    # 结果按轨迹编号依次出现
            reports.append(report)
            num_invalid += not report.is_valid
            print_invalid_now(report, bar)
            bar.set_postfix({"不合法": num_invalid})
            bar.update(1)
    return reports


def check_lerobot_dataset(opt, workers: int, errors: list, warnings: list) -> list:
    tables = check_lerobot_tables(opt.root, opt, errors, warnings)
    if tables is None:
        return []
    info, episodes, frames = tables

    # 第一步: 逐条检查数值。帧表已经在内存里, 在主进程里顺序做就够快了
    reports = {}
    num_invalid = 0
    with tqdm(total=len(episodes), desc="检查轨迹", unit="条") as bar:
        for _, row in episodes.iterrows():
            ep_index = int(row["episode_index"])
            report = EpisodeReport(f"episode_{ep_index:06d}")
            try:
                check_lerobot_episode(report, row, frames, info, opt)
            except Exception as e:
                report.error(f"检查时出现异常: {e!r}")
            reports[ep_index] = report
            num_invalid += not report.is_valid
            print_invalid_now(report, bar)
            bar.set_postfix({"不合法": num_invalid})
            bar.update(1)

    # 第二步: 每个视频文件解码一遍, 比较慢, 用多进程
    video_tasks = make_lerobot_video_tasks(episodes, info, reports, opt)
    with tqdm(total=len(video_tasks), desc="检查视频", unit="个") as bar:
        for result in run_in_processes(check_lerobot_video, video_tasks, workers):
            bad_episodes = sorted(set(result["missing"]) | set(result["broken"]))
            if bad_episodes:
                names = ", ".join(reports[i].name for i in bad_episodes[:MAX_MESSAGES])
                more = f" 等 {len(bad_episodes)} 条" if len(bad_episodes) > MAX_MESSAGES else ""
                bar.write(f"[不合法] 相机 {result['camera']} 的视频有问题, 影响 {names}{more}")
            merge_video_result(result, reports, warnings, opt)
            bar.update(1)
    return list(reports.values())


def check_image_shapes(reports: list):
    """所有相机、所有轨迹的图像尺寸必须相同, 否则训练时图片没法堆叠成一个 batch。"""
    counter = Counter(shape for report in reports for shape in report.image_shapes)
    if len(counter) <= 1:
        return
    expected = counter.most_common(1)[0][0]
    for report in reports:
        others = sorted(shape for shape in report.image_shapes if shape != expected)
        if others:
            report.error(f"图像尺寸是 {others}, 和数据集里大多数图像的 {expected} 不同")


def check_mcap_consistency(reports: list):
    """mcap 数据集: 所有轨迹的末端类型和采样频率必须一致(api.md 约定), 否则没法放在一起训练。
    (末端不一致时训练加载器会直接报错; 采样频率不一致则动作时间步长混乱, 这里提前拦下。)"""
    for field, label in (("eef", "末端类型"), ("fps", "采样频率")):
        counter = Counter(getattr(r, field) for r in reports if getattr(r, field) is not None)
        if len(counter) <= 1:
            continue
        expected = counter.most_common(1)[0][0]
        for r in reports:
            value = getattr(r, field)
            if value is not None and value != expected:
                r.error(f"{label}是 {value}, 和数据集里大多数轨迹的 {expected} 不同(必须一致)")


def print_summary(reports: list, errors: list, warnings: list) -> bool:
    """打印汇总, 返回整个数据集是否合法。"""
    invalid = [report for report in reports if not report.is_valid]
    warned = [report for report in reports if report.num_warnings > 0]

    def print_messages(messages: list, total: int):
        for message in messages:
            print(f"    - {message}")
        if total > len(messages):
            print(f"    - ... 还有 {total - len(messages)} 处")

    print("\n========== 检查结果 ==========")
    if errors:
        print("数据集整体的错误:")
        print_messages(errors, len(errors))
    if warnings:
        print("数据集整体的警告:")
        print_messages(warnings, len(warnings))
    if invalid:
        print(f"不合法的轨迹({len(invalid)} 条):")
        for report in invalid:
            print(f"  {report.name}")
            print_messages(report.errors, report.num_errors)
    if warned:
        print(f"有警告的轨迹({len(warned)} 条, 仍算合法):")
        for report in warned:
            print(f"  {report.name}")
            print_messages(report.warnings, report.num_warnings)

    shapes = sorted({shape for report in reports for shape in report.image_shapes})
    print(f"轨迹总数 {len(reports)}, 合法 {len(reports) - len(invalid)}, 不合法 {len(invalid)}, "
          f"有警告 {len(warned)}, 总帧数 {sum(report.frames for report in reports)}"
          + (f", 图像尺寸 {shapes}" if shapes else ""))
    is_valid = len(errors) == 0 and len(invalid) == 0
    print("结论: 数据集合法。" if is_valid else "结论: 数据集不合法, 请修复或删除上面列出的内容。")
    return is_valid




def _infer_dims(args) -> int:
    """从数据集第一帧推断 state/action 维度(14 + 2*每侧末端维度), 用于 --eef auto。"""
    import glob as _glob
    if args.dataset_type == "unitree":
        eps = unitree_format.find_episode_dirs(args.dataset_root)
        with open(os.path.join(eps[0], "data.json"), "r", encoding="utf-8") as f:
            first = json.load(f)["data"][0]
        d = len(first["states"]["left_ee"]["qpos"])
    else:   # lerobot: 从 meta/info.json 的 observation.state 形状读
        with open(os.path.join(args.dataset_root, "meta", "info.json"), "r", encoding="utf-8") as f:
            info = json.load(f)
        dim = int(info["features"]["observation.state"]["shape"][0])
        d = (dim - 14) // 2
    if d not in (1, 6, 7):
        raise ValueError(f"数据集每侧末端维度为 {d}, 不是已知末端(1=dex1, 6=inspire/brainco, 7=dex3)")
    return 14 + 2 * d




def make_options(args) -> CheckOptions:
    """检查标准来自 unifolm_config.py: 相机、图像缩放尺寸、抽帧缓存目录, 以及 state/action 的维度(--eef 可覆盖末端类型)。"""
    cfg_kwargs = {"dataset_root": args.dataset_root, "dataset_type": args.dataset_type}
    if args.eef and args.eef != "auto":
        cfg_kwargs["eef"] = args.eef
    cfg = UnifolmConfig(**cfg_kwargs)
    if args.dataset_type == "mcap":     # mcap 的维度按每条轨迹 meta 里记录的末端类型自动判定, 这里先填 None
        state_dim = action_dim = None
    elif args.eef == "auto":
        # --eef auto: 从数据集第一帧推断末端维度(校验服务用, api 的校验请求里没有 eef 字段)
        state_dim = action_dim = _infer_dims(args)
        print(f"[check] --eef auto: 按数据集第一帧推断 state/action 维度为 {state_dim}")
    else:
        state_dim, action_dim = cfg.state_dim, cfg.action_dim
    return CheckOptions(args.dataset_root, tuple(cfg.camera_names), state_dim, action_dim, args.quick,
                        cfg.image_size, lerobot_format.get_frame_cache_dir(cfg))


def main() -> int:
    parser = argparse.ArgumentParser(description="检查数据集是否合法: 文件是否完整、内容格式是否正确")
    parser.add_argument("--dataset_type", type=str, required=True, choices=["unitree", "lerobot", "mcap"], help="数据集格式")
    parser.add_argument("--dataset_root", type=str, required=True, help="数据集目录")
    parser.add_argument("--eef", type=str, default=None,
                        help="末端执行器类型(dex1/dex1_internal/dex3/inspire_ftp/inspire_dfx/brainco/auto), "
                             "默认用配置文件里的; mcap 格式按 meta 自动判定, 不需要这个参数")
    parser.add_argument("--quick", action="store_true", help="不解码图像/视频, 只看文件结构和 JPEG 头尾")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="同时检查的进程数")
    args = parser.parse_args()

    if not os.path.isdir(args.dataset_root):
        print(f"目录不存在: {args.dataset_root}")
        return 2
    opt = make_options(args)
    workers = max(1, args.workers)
    print(f"数据集格式: {args.dataset_type}")
    print(f"数据集目录: {args.dataset_root}")
    if opt.state_dim is None:    # mcap: 维度按每条轨迹 meta 里的末端类型(eef)自动判定
        print(f"检查标准: state/action 维度按每条轨迹的末端类型(eef)自动判定, 相机 {list(opt.cameras)}"
              + (" (quick 模式, 不解码图像)" if opt.quick else ""))
    else:
        print(f"检查标准: state {opt.state_dim} 维, action {opt.action_dim} 维, 相机 {list(opt.cameras)}"
              + (" (quick 模式, 不解码图像)" if opt.quick else ""))
    if opt.image_size is not None:
        print(f"unifolm_config.py 设置了 image_size={opt.image_size}, 训练时图片会缩放到同一尺寸, 所以不检查各图像尺寸是否一致")

    errors, warnings = [], []
    if args.dataset_type == "unitree":
        # 和加载器用同一个函数找轨迹; 但不要求里面有 data.json: 加载器会悄悄跳过缺 data.json 的轨迹, 检查工具要把它们报告出来
        paths = unitree_format.find_episode_folders(args.dataset_root)
        if len(paths) == 0:
            errors.append("没有找到任何 episode_xxxx 目录, 请确认这是 unitree 格式的数据集")
        reports = check_episode_files(check_unitree_episode, paths, opt, workers) if paths else []
    elif args.dataset_type == "mcap":
        try:
            paths = mcap_format.find_mcap_files(args.dataset_root)
        except FileNotFoundError as e:
            errors.append(f"{e}, 请确认这是 mcap 格式的数据集")
            paths = []
        reports = check_episode_files(check_mcap_episode, paths, opt, workers) if paths else []
    else:
        reports = check_lerobot_dataset(opt, workers, errors, warnings)

    if opt.image_size is None:
        check_image_shapes(reports)
    if args.dataset_type == "mcap":
        check_mcap_consistency(reports)
    return 0 if print_summary(reports, errors, warnings) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n检查被中断, 等正在检查的文件结束后退出(解码视频时可能要十几秒)。")
        sys.exit(130)
    except BrokenProcessPool:
        print("\n有检查子进程意外退出(通常是内存不足被系统结束), 检查没有完成。可以用 --workers 减少进程数后重试。")
        sys.exit(3)
