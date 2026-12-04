# -*- coding: utf-8 -*-
"""
deploy_wbc.py —— 用 mcap 数据集训练出来的 UnifoLM-WLA, 在"全身遥操作运控"版本的 Unitree G1 真机上推理。

用法:
    # 先在机器人上启动全身遥操作版 image_server(ZMQ, 端口 5555), 并让机器人进入 FSM 505(全身遥操作运控)
    python deploy_wbc.py --ckpt outputs/unifolm_wbc/checkpoints/last.pt --image_host 192.168.123.164 --dry_run   # 只看相机+模型
    python deploy_wbc.py --ckpt outputs/unifolm_wbc/checkpoints/last.pt --image_host 192.168.123.164             # 正式运行
    python deploy_wbc.py ... --switch_fsm      # 允许本程序自动把机器人切到 FSM 505

真机推理步骤:
    读 3 路相机图像 + 读原始状态(33+h) -> build_wbc_state 转成 51 维 -> policy.select_action
      -> 82+h 维动作: 前 82 维交给 WbcPosePublisher(60Hz 持续发到 rt/fsm/teleop/cmd), 后 h 维交给末端控制器
    末端执行器由训练配置里的 eef 决定: dex1/dex1_internal h=2, dex3 h=14, inspire/brainco h=12。
"""

import time
import argparse

import numpy as np
import torch

from unifolm_config import add_config_args, EEF_DIM_PER_SIDE, WBC_STATE_DIM, MODEL_CAMERAS
from modeling import load_policy
from deploy import make_observation, warmup              # 和 deploy.py 共用: 图像/状态 -> 模型输入张量, 模型预热
from robot_control_wbc import (
    WbcImageClient, WbcRobotState, WbcPosePublisher, WbcFsm, make_wbc_eef_controller,
    FSM_TELEOP, FSM_WALKING, POSE_DIM, WBC_HAND_DIM,
)


def build_wbc_state(raw: np.ndarray, eef: str, base_height: float) -> np.ndarray:
    """原始状态 [四元数 4, 29 关节, 末端 h](33+h) -> 模型的 51 维统一布局(wla_v1)。

    用 fk.py 的正运动学: fk.compute_ee_pose(q29) -> (18,) = [左 xyz+rot6d, 右 xyz+rot6d](pelvis 系),
    和训练数据抽帧时(data_process_mcap.py)的 FK 完全一致。
    base_height: Base 高度槽的值, 真机测不到, 用 checkpoint init_state[38] 的恒定值(理由见文件开头)。"""
    import fk                                             # pinocchio 正运动学(本目录 fk.py)
    d = EEF_DIM_PER_SIDE[eef]
    q29 = np.asarray(raw[4:33], dtype=np.float64)         # 丢掉四元数, 只用 29 个关节角
    hand = np.asarray(raw[33:], dtype=np.float32)         # (2d,), 左手在前
    pose18 = fk.compute_ee_pose(q29)                      # (18,): 左 9 维 + 右 9 维

    state = np.zeros(WBC_STATE_DIM, dtype=np.float32)
    state[0:9] = pose18[:9]
    state[16:25] = pose18[9:18]
    if d == 1:                                            # dex1: 每侧 1 个夹爪值, 填夹爪槽
        state[9] = hand[0]
        state[25] = hand[1]
    elif d == 7:                                          # dex3: joint0 填夹爪槽, joints1..6 填手 6 槽
        state[9] = hand[0]
        state[10:16] = hand[1:7]
        state[25] = hand[7]
        state[26:32] = hand[8:14]
    else:                                                 # inspire/brainco(d=6): 只填手 6 槽
        state[10:16] = hand[0:6]
        state[26:32] = hand[6:12]
    state[32:35] = q29[12:15]                             # 腰 3 关节(WaistYaw/Roll/Pitch)
    # state[35:38] 躯干 3 维: G1 没有, 保持 0(state_mask 里也是 0)
    state[38] = base_height                               # Base 高度: 用 init_state 的恒定值
    state[39:45] = q29[0:6]                               # 左腿 6 关节
    state[45:51] = q29[6:12]                              # 右腿 6 关节
    return state


def run(policy, cfg, stats, device, dry_run: bool, use_gripper: bool, switch_fsm: bool,
        max_steps: int | None, init_pose: str, init_seconds: float):
    eef = getattr(cfg, "eef", "dex1_internal")             # 旧 checkpoint 没有 eef 字段时按内置夹爪处理
    hand_dim = WBC_HAND_DIM[eef]                           # 末端总维度 h(左手在前)
    if cfg.action_dim != POSE_DIM + hand_dim or cfg.state_dim != WBC_STATE_DIM:
        raise ValueError(f"这个模型是 state {cfg.state_dim} / action {cfg.action_dim} 维, 和末端 {eef} 的 "
                         f"{WBC_STATE_DIM}/{POSE_DIM + hand_dim} 维(51 / 82+{hand_dim}) 对不上, "
                         f"请确认用的是 mcap 数据训练的模型且 eef 配置正确")
    init_state = np.asarray(stats["init_state"], dtype=np.float32)        # 51 维
    base_height = float(init_state[38])                    # 高度槽: 训练数据首帧的恒定值

    # ---------- 1. 连接相机 ----------
    camera = WbcImageClient(cfg.image_host, cfg.wbc_image_port)
    print("[wbc] 等待相机图像 ...")
    deadline = time.time() + 10
    while True:
        images = camera.get_images()
        if all(cam in images for cam in MODEL_CAMERAS):
            break
        if time.time() > deadline:
            raise RuntimeError(f"10 秒内没有收齐相机图像, 已收到: {list(images)}, 错误: {camera.errors()}")
        time.sleep(0.1)
    print("[wbc] 相机图像正常:", {k: v.shape for k, v in images.items()})

    # ---------- 2. 连接机器人 (dry_run 时不连接, 不会向机器人发送任何指令) ----------
    fsm = robot_state = pose_pub = gripper = None
    if not dry_run:
        fsm = WbcFsm(cfg.network_interface)
        fsm_id = fsm.get_fsm_id()
        print(f"[wbc] 机器人当前 FSM = {fsm_id}")
        if fsm_id != FSM_TELEOP:
            if fsm_id is None:
                raise RuntimeError("没有收到 rt/sportmodestate, 无法确认机器人状态, 请检查网络/网卡设置")
            if not switch_fsm or fsm_id not in (FSM_WALKING, FSM_WALKING + 1):
                raise RuntimeError(f"机器人不在全身遥操作模式(FSM {FSM_TELEOP}), 请先用遥控器/上位机切换; "
                                   f"只有在走跑模式(801/802)时才可以加 --switch_fsm 让本程序切换")
            if not fsm.set_fsm_id(FSM_TELEOP) or not fsm.wait_for_fsm(FSM_TELEOP, timeout=5.0):
                raise RuntimeError(f"切换到 FSM {FSM_TELEOP} 失败, 当前 FSM = {fsm.get_fsm_id()}")
            print(f"[wbc] 已进入 FSM {FSM_TELEOP}")
        robot_state = WbcRobotState(cfg.network_interface, eef=eef)
        pose_pub = WbcPosePublisher(cfg.wbc_publish_frequency, cfg.network_interface)
        if use_gripper:
            gripper = make_wbc_eef_controller(eef, cfg.network_interface)

    def read_state() -> np.ndarray:
        """当前 51 维模型状态(dry_run 用数据集起始状态代替; 真机 = 原始 33+h -> FK -> 51)。"""
        if robot_state is None:
            return init_state
        return build_wbc_state(robot_state.get_state(), eef, base_height)

    def still_in_teleop() -> bool:
        """机器人是否还在 505 模式(dry_run 时恒为 True)。操作员用遥控器切走时要立刻停止发送。"""
        return fsm is None or fsm.get_fsm_id(timeout=0) == FSM_TELEOP

    print(f"[wbc] 语言指令: {cfg.task_prompt!r}")
    warmup(policy, cfg, device)
    state_now = read_state()
    print("\n[wbc] 当前左末端位置:", np.round(state_now[0:3], 3), " 右末端位置:", np.round(state_now[16:19], 3))
    print(f"[wbc] dry_run = {dry_run} | 按回车开始, Ctrl+C 停止。")
    input()

    period = 1.0 / cfg.control_frequency
    step = 0
    try:
        # ---------- 3. 进入起始姿态 ----------
        if pose_pub is not None:
            if init_pose == "dataset":
                # 先持续发送数据集第一帧的动作 init_seconds 秒, 让机器人先摆到和采集数据时一样的起始姿态
                init_action = np.asarray(stats["init_action"], dtype=np.float32)
                print(f"[wbc] 先发送数据集起始姿态 {init_seconds:.0f} 秒 ...")
                pose_pub.set_pose(init_action[:POSE_DIM])
                if gripper is not None:
                    gripper.set_target(init_action[POSE_DIM:])   # 先设目标再接管, 权重爬升期间就朝正确手形走
                    gripper.take_over()                          # dex1_internal: 平滑接管夹爪控制权(其它末端是空操作)
                t_end = time.time() + init_seconds
                while time.time() < t_end and still_in_teleop():
                    time.sleep(0.1)
            elif gripper is not None:
                raw = robot_state.get_state()
                gripper.set_target(raw[-hand_dim:])              # 先把目标设成当前手形, 接管时不会乱动
                gripper.take_over()

        if robot_state is not None:
            robot_state.reset_quat_anchor()

        # ---------- 4. 主循环 ----------
        print(f"[wbc] 开始推理, 控制频率 {cfg.control_frequency} Hz "
              f"(每 {cfg.n_action_steps} 步做一次完整的流匹配采样)")
        while max_steps is None or step < max_steps:
            t0 = time.perf_counter()
            if not still_in_teleop():
                print(f"[wbc] 机器人离开了 FSM {FSM_TELEOP}(当前 {fsm.get_fsm_id(timeout=0)}), 停止推理。")
                break
            images = camera.get_images()
            if not all(cam in images for cam in MODEL_CAMERAS):
                print(f"[wbc] 相机图像中断, 已收到: {list(images)}; 停止推理。")
                break
            state = read_state()
            images_t, state_t = make_observation(images, state, cfg, device)
            action = policy.select_action(images_t, state_t)[0].float().cpu().numpy()   # (82+h,)

            pose, hand = action[:POSE_DIM], action[POSE_DIM:]
            if pose_pub is not None:
                pose_pub.set_pose(pose)
                if gripper is not None:
                    gripper.set_target(hand)
            if step % 10 == 0:
                print(f"step {step:5d} | 推理 {(time.perf_counter() - t0) * 1000:5.1f} ms | "
                      f"根部四元数 {np.round(pose[72:76], 3)} | 末端 {np.round(hand, 2)}")
            step += 1
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\n[wbc] 收到 Ctrl+C, 停止推理。")
    finally:
        camera.close()
        if pose_pub is not None:
            if still_in_teleop():
                time.sleep(1.0)
            else:
                pose_pub.clear()
            if gripper is not None:
                gripper.release()
                gripper.stop()
            pose_pub.stop()
            print("[wbc] 已退出。程序停止发送后机器人若仍处于 FSM 505 会保持当前姿态; 需要时请用遥控器切回其他模式。")
        else:
            print("[wbc] dry_run 结束。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="全身遥操作运控机器人的 UnifoLM-WLA 真机推理")
    parser.add_argument("--ckpt", type=str, required=True, help="用 mcap 数据训练得到的 .pt 文件")
    parser.add_argument("--max_steps", type=int, default=None, help="最多跑多少步")
    parser.add_argument("--dry_run", action="store_true", help="不连接机器人, 只用相机 + 模型跑推理并打印动作(状态用数据集起始值代替)")
    parser.add_argument("--no_gripper", action="store_true", help="不控制夹爪")
    parser.add_argument("--switch_fsm", action="store_true", help="机器人在走跑模式(801/802)时, 允许本程序调用 SetFsmId 切到 505")
    parser.add_argument("--init_pose", type=str, default="dataset", choices=["dataset", "none"],
                        help="开始前先发送数据集第一帧动作让机器人进入起始姿态(dataset), 或直接开始(none)")
    parser.add_argument("--init_seconds", type=float, default=3.0, help="发送起始姿态的时长(秒)")
    add_config_args(parser)   # 允许命令行覆盖 image_host / wbc_image_port / num_inference_timesteps 等
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, cfg, stats = load_policy(args.ckpt, device, base_model_path=getattr(args, "base_model_path", None))
    for name in ("image_host", "wbc_image_port", "wbc_publish_frequency", "control_frequency",
                 "network_interface", "n_action_steps", "num_inference_timesteps", "task_prompt", "base_model_path"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    cfg.__post_init__()
    policy.cfg = cfg
    policy.action_head.cfg = cfg
    policy.reset()
    if "init_action" not in stats:
        raise ValueError("checkpoint 里没有 init_action, 它不是用 mcap 数据训练的模型")

    run(policy, cfg, stats, device, args.dry_run, not args.no_gripper, args.switch_fsm,
        args.max_steps, args.init_pose, args.init_seconds)
