# -*- coding: utf-8 -*-
import os
import time
import argparse

import numpy as np
import torch
import cv2

from unifolm_config import UnifolmConfig, add_config_args, MODEL_CAMERAS
from modeling import load_policy


# =============================================================================
# 公共工具: 把原始观测整理成模型输入
# =============================================================================
def make_observation(images: dict, state: np.ndarray, cfg: UnifolmConfig, device: str):
    """
    images: {相机名: RGB uint8 (H, W, 3)}, state: (state_dim,)
    返回 (images_tensor (1, 3, 3, H, W) uint8, state_tensor (1, state_dim) float32), 都在 device 上。
    只取模型要用的 3 路相机(MODEL_CAMERAS 顺序), 并缩放到 cfg.image_size(和训练时一致)。
    """
    h, w = cfg.image_size
    tiles = []
    for cam in MODEL_CAMERAS:
        img = images[cam]
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        tiles.append(img)
    images_t = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).unsqueeze(0).to(device)   # (1, 3, 3, H, W)
    state_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(device)    # (1, state_dim)
    return images_t, state_t


def warmup(policy, cfg: UnifolmConfig, device: str):
    """
    开始控制前先用一张全零的假图像跑一次完整推理(VLM 前向 + 4 步流匹配采样)。
    第一次 CUDA 推理要做各种初始化, 可能耗时几秒; 预热之后速度就稳定了。
    """
    h, w = cfg.image_size
    images = torch.zeros(1, len(MODEL_CAMERAS), 3, h, w, dtype=torch.uint8, device=device)
    state = torch.zeros(1, cfg.state_dim, device=device)
    t0 = time.perf_counter()
    policy.select_action(images, state)
    if device == "cuda":
        torch.cuda.synchronize()
    policy.reset()
    print(f"[warmup] 模型预热完成({(time.perf_counter() - t0) * 1000:.0f} ms, "
          f"含 {cfg.num_inference_timesteps} 步流匹配采样)")


# =============================================================================
# 模式 1: 在数据集上离线验证
# =============================================================================
def run_on_dataset(policy, cfg: UnifolmConfig, episode: int, device: str, max_steps: int | None):
    if cfg.dataset_type == "unitree":          # 按 dataset_type 选择对应格式的数据集类(接口相同)
        from data_process_unitree import UnifolmDataset
    elif cfg.dataset_type == "mcap":
        from data_process_mcap import UnifolmDataset
    else:
        from data_process_lerobot import UnifolmDataset

    dataset = UnifolmDataset(cfg)
    ep = dataset.episodes[dataset.episodes["episode_index"] == episode]
    if len(ep) == 0:
        raise ValueError(f"数据集里没有第 {episode} 条轨迹(共 {len(dataset.episodes)} 条)")
    start, end = int(ep["dataset_from_index"].iloc[0]), int(ep["dataset_to_index"].iloc[0])
    task = str(ep["task"].iloc[0])
    if max_steps is not None:
        end = min(end, start + max_steps)
    print(f"[dataset] 在第 {episode} 条轨迹上验证, 帧 {start} ~ {end}, 任务: {task!r}")

    policy.reset()
    preds, truths = [], []
    t0 = time.time()
    for idx in range(start, end):
        images = {cam: dataset.load_image(cam, idx) for cam in MODEL_CAMERAS}
        # 注意: 这里喂给模型的是数据集里记录的"真实状态", 而不是模型自己上一步的输出,
        # 所以这只能检验模型"有没有学到", 不能完全代表真机闭环效果。
        images_t, state_t = make_observation(images, dataset.states[idx], cfg, device)
        action = policy.select_action(images_t, state_t, task)[0].float().cpu().numpy()
        preds.append(action)
        truths.append(dataset.actions[idx])
    preds, truths = np.array(preds), np.array(truths)
    err = np.abs(preds - truths)
    print(f"[dataset] 推理 {len(preds)} 步, 平均每步 {(time.time() - t0) / len(preds) * 1000:.1f} ms "
          f"(每 {cfg.n_action_steps} 步做一次完整采样)")
    print(f"[dataset] 动作平均绝对误差(每一维):\n{np.round(err.mean(axis=0), 4)}")
    print(f"[dataset] 总平均绝对误差: {err.mean():.4f}  (作为参考, 真实动作的标准差约 {truths.std(axis=0).mean():.4f})")

    # 画出每一维的预测 vs 真实曲线, 方便肉眼检查
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        D = preds.shape[1]
        fig, axes = plt.subplots((D + 3) // 4, 4, figsize=(16, 2.5 * ((D + 3) // 4)))
        for d, ax in enumerate(axes.flat):
            if d >= D:
                ax.axis("off"); continue
            ax.plot(truths[:, d], label="ground truth" if d == 0 else None, color="k")
            ax.plot(preds[:, d], label="prediction" if d == 0 else None, color="r", alpha=0.7)
            ax.set_title(f"dim {d}", fontsize=9)
        fig.legend(loc="upper right")
        out = f"eval_episode_{episode}.png"
        fig.tight_layout(); fig.savefig(out, dpi=100)
        print(f"[dataset] 曲线图已保存到 {out}")
    except Exception as e:
        print("[dataset] 跳过画图:", e)


# =============================================================================
# 模式 2: 真机推理
# =============================================================================
def run_on_robot(policy, cfg: UnifolmConfig, stats: dict, device: str, dry_run: bool, use_gripper: bool,
                 max_steps: int | None, init_pose: str):
    from robot_control import G1ArmController, ArmGravityCompensation, ImageClient, make_eef_controller, EEF_DIM_PER_SIDE

    eef = getattr(cfg, "eef", "dex1")                      # 旧 checkpoint 没有 eef 字段时按 dex1 处理
    eef_dim = EEF_DIM_PER_SIDE[eef]                        # 每侧末端维度 d
    expected = 14 + 2 * eef_dim                            # 双臂 14 + 左右末端各 d
    if cfg.dataset_type == "mcap" or cfg.state_dim != expected or cfg.action_dim != expected:
        raise ValueError(f"这个模型是 state {cfg.state_dim} 维 / action {cfg.action_dim} 维({cfg.dataset_type} 数据), "
                         f"和末端 {eef}(d={eef_dim}) 的 {expected}/{expected} 维对不上; 全身遥操作机器人请用 deploy_wbc.py")
    print(f"[real] 语言指令: {cfg.task_prompt!r}")

    # ---------- 1. 连接相机 ----------
    camera = ImageClient(cfg.image_host, cfg.image_request_port)
    print("[real] 等待相机图像 ...")
    deadline = time.time() + 10
    while True:
        images = camera.get_images()
        if all(cam in images for cam in MODEL_CAMERAS):
            break
        if time.time() > deadline:
            raise RuntimeError(f"10 秒内没有收齐相机图像, 已收到: {list(images)}, 需要: {list(MODEL_CAMERAS)}")
        time.sleep(0.1)
    print("[real] 相机图像正常:", {k: v.shape for k, v in images.items()})

    # ---------- 2. 连接机械臂 / 夹爪 (dry_run 时不连接, 不会向机器人发送任何指令) ----------
    arm = gripper = None
    gravity = ArmGravityCompensation(cfg.urdf_path)
    if not dry_run:
        arm = G1ArmController(motion_mode=cfg.arm_motion_mode, network_interface=cfg.network_interface)
        if use_gripper:
            gripper = make_eef_controller(eef, network_interface=cfg.network_interface)
        else:
            print(f"[real] 未连接末端执行器({eef}), 状态里的末端维度用数据集起始值代替(模型仍会输出末端动作, 但不会下发)。")

    def read_state() -> np.ndarray:
        """当前状态 = 双臂 14 个关节角度 + 末端执行器位置(每侧 d 维, 左手在前)。"""
        if arm is None:                       # dry_run: 没有机器人, 用数据集起始状态代替
            return np.asarray(stats["init_state"], dtype=np.float32)
        arm_q = arm.get_arm_q()
        # 没连夹爪时不能填 0: 归一化后会变成离谱的数值, 这里用数据集起始值
        grip_q = gripper.get_state() if gripper is not None else np.asarray(stats["init_state"][14:])
        return np.concatenate([arm_q, grip_q]).astype(np.float32)

    # ---------- 3. 回到起始姿态 ----------
    goal = np.asarray(stats["init_state"]) if init_pose == "dataset" else read_state()
    if arm is not None:
        print("\n[real] 当前双臂角度:", np.round(arm.get_arm_q(), 3))
        print("[real] 目标起始姿态:", np.round(goal[:14], 3))
        print("[real] 按回车开始: 手臂将先用 3 秒移动到起始姿态, 然后开始推理; Ctrl+C 停止。")
        input()
        arm.move_to(goal[:14], duration=3.0, gravity=gravity)
        if gripper is not None:
            if hasattr(gripper, "take_over"):      # dex1_internal: 先平滑接管夹爪控制权(其它末端没有这个方法)
                gripper.take_over()
            gripper.set_target(goal[14:])
        time.sleep(0.5)
    else:
        print("[real] dry_run 模式: 不连接机器人, 只跑相机 + 模型推理。按回车开始, Ctrl+C 停止。")
        input()

    # ---------- 4. 主循环 ----------
    warmup(policy, cfg, device)
    period = 1.0 / cfg.control_frequency
    step = 0
    print(f"[real] 开始推理, 控制频率 {cfg.control_frequency} Hz")
    try:
        while max_steps is None or step < max_steps:
            t0 = time.perf_counter()
            images = camera.get_images()
            if not all(cam in images for cam in MODEL_CAMERAS):
                # 某路相机超过 0.5 秒没有新图像(断流), 为安全起见停止推理(之后走下面 finally 里的退出流程)
                print(f"[real] 相机图像中断, 已收到: {list(images)}; 停止推理。")
                break
            state = read_state()
            images_t, state_t = make_observation(images, state, cfg, device)
            action = policy.select_action(images_t, state_t)[0].float().cpu().numpy()   # (16,)

            arm_target, grip_target = action[:14], action[14:]      # 末端部分是 2d 维(左手在前)
            if arm is not None:
                arm.set_arm_target(arm_target, gravity.compute(arm_target))
                if gripper is not None:
                    gripper.set_target(grip_target)
            if step % 10 == 0:
                print(f"step {step:5d} | 推理 {(time.perf_counter() - t0) * 1000:5.1f} ms | "
                      f"动作[:4] {np.round(arm_target[:4], 3)} | 末端 {np.round(grip_target, 2)}")
            step += 1
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\n[real] 收到 Ctrl+C, 停止推理。")
    finally:
        camera.close()
        if arm is None:
            print("[real] dry_run 结束。")
        else:
            # 让目标停在当前位置, 避免程序退出瞬间手臂继续追一个远处的目标
            arm.set_arm_target(arm.get_arm_q(), gravity.compute(arm.get_arm_q()))
            if gripper is not None and hasattr(gripper, "release"):   # dex1_internal: 把夹爪控制权交还给机器人
                gripper.release()
            if cfg.arm_motion_mode:
                print("[real] 运动模式: 正在把手臂控制权交还给机器人自带控制器(手臂会回到它的默认姿态)...")
                arm.release_motion_mode()
                print("[real] 已退出。")
            else:
                print("[real] 已退出。调试模式下程序退出后不再发送指令, 请注意手臂可能会失去保持力, 建议先用遥控器/上位机接管。")


# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UnifoLM-WLA 推理 / 部署")
    parser.add_argument("--ckpt", type=str, required=True, help="训练得到的 .pt 文件")
    parser.add_argument("--mode", type=str, default="dataset", choices=["dataset", "real"], help="dataset: 离线验证; real: 真机")
    parser.add_argument("--episode", type=int, default=0, help="参考数据集起始轨迹")
    parser.add_argument("--max_steps", type=int, default=None, help="最大运行步数")
    parser.add_argument("--dry_run", action="store_true",
                        help="real 模式下不连接机械臂/夹爪, 只用相机 + 模型跑推理并打印动作(状态用数据集起始值代替)")
    parser.add_argument("--no_gripper", action="store_true", help="real 模式下不控制夹爪")
    parser.add_argument("--init_pose", type=str, default="dataset", choices=["dataset", "current"],
                        help="开始前手臂移动到: dataset=数据集第一帧姿态, current=保持当前姿态")
    add_config_args(parser)   # 允许命令行覆盖 image_host / task_prompt / num_inference_timesteps 等
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, cfg, stats = load_policy(args.ckpt, device, base_model_path=getattr(args, "base_model_path", None))

    # 用命令行里显式给的参数覆盖 checkpoint 里保存的配置(主要是部署相关的几项)
    for name in ("image_host", "image_request_port", "control_frequency", "arm_motion_mode",
                 "network_interface", "urdf_path", "dataset_root", "dataset_type", "frame_cache_dir",
                 "n_action_steps", "num_inference_timesteps", "task_prompt", "base_model_path"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    if args.dataset_root is not None and args.dataset_type is None:
        # 只改了数据集目录没说格式: 按目录结构自动判断
        from unifolm_config import infer_dataset_type
        cfg.dataset_type = infer_dataset_type(cfg.dataset_root)
        print(f"[deploy] 未指定 --dataset_type, 根据 {cfg.dataset_root} 的目录结构判断为 {cfg.dataset_type!r}")
    cfg.__post_init__()
    policy.cfg = cfg
    policy.action_head.cfg = cfg     # 动作头里存了一份 cfg 引用(chunk_size / 推理步数), 一起换掉
    policy.reset()

    if args.mode == "dataset":
        run_on_dataset(policy, cfg, args.episode, device, args.max_steps)
    else:
        run_on_robot(policy, cfg, stats, device, args.dry_run, not args.no_gripper, args.max_steps, args.init_pose)
