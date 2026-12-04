# -*- coding: utf-8 -*-
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import csv
import json
import math
import time
import random
import argparse

import numpy as np
import torch

from unifolm_config import UnifolmConfig, add_config_args, config_from_args, overrides_from_args
from modeling import UnifolmPolicy, save_checkpoint


def make_dataloader(cfg: UnifolmConfig):
    """按 dataset_type 选择对应格式的数据加载器(三个文件提供完全一样的接口)。"""
    if cfg.dataset_type == "unitree":
        from data_process_unitree import make_dataloader as make
    elif cfg.dataset_type == "mcap":
        from data_process_mcap import make_dataloader as make
    else:
        from data_process_lerobot import make_dataloader as make
    return make(cfg)


def set_seed(seed: int):
    """固定随机数种子。多卡时所有进程用同一个种子: 这是"各卡数据分片不重复、参数更新一致"的前提。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batch_to_device(batch: dict, device) -> dict:
    """把一个 batch 里的所有张量搬到 GPU(任务文本是字符串列表, 留在 CPU)。"""
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


# =============================================================================
# 多卡相关的小工具(和 pi0/train.py 完全相同)
# =============================================================================
def relaunch_with_accelerate_if_needed():
    """
    解析命令行里的 --gpus "0 1 2 3":
        - 没给或只给一张卡: 设置 CUDA_VISIBLE_DEVICES 后按单卡继续;
        - 给了多张卡且当前还不在 accelerate 环境(没有 LOCAL_RANK 环境变量):
          用 accelerate launch 重新启动自己, 每张卡一个进程(本函数不返回)。
    """
    gpus, cleaned, skip = None, [], False
    for a in sys.argv[1:]:
        if skip:
            gpus, skip = a, False
            continue
        if a == "--gpus":
            skip = True
            continue
        if a.startswith("--gpus="):
            gpus = a.split("=", 1)[1]
            continue
        cleaned.append(a)
    if gpus is None:
        return
    ids = gpus.replace(",", " ").split()
    sys.argv = [sys.argv[0]] + cleaned
    if len(ids) <= 1:
        if ids:
            os.environ["CUDA_VISIBLE_DEVICES"] = ids[0]
        return
    if "LOCAL_RANK" in os.environ:
        return
    cmd = [sys.executable, "-m", "accelerate.commands.launch",
           "--multi_gpu", f"--num_processes={len(ids)}", f"--gpu_ids={','.join(ids)}",
           "--mixed_precision=no", "--dynamo_backend=no",
           os.path.abspath(__file__)] + cleaned
    print("[train] 多卡模式, 通过 accelerate 重新启动:", " ".join(cmd[3:]))
    os.execv(sys.executable, cmd)


def sync_grads(accelerator, params):
    """多卡时把各进程的梯度求平均(allreduce), 之后所有进程的 p.grad 逐位相同。单卡时什么都不做。"""
    if accelerator.num_processes <= 1:
        return
    import torch.distributed as dist
    from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
    buckets = {}
    for p in params:
        if p.grad is not None:
            buckets.setdefault(p.grad.dtype, []).append(p.grad)
    for grads in buckets.values():                           # 按 dtype 打包成大张量, 减少通信次数
        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(accelerator.num_processes)
        for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
            g.copy_(synced)


# =============================================================================
# 优化器和学习率曲线
# =============================================================================
def build_optimizer(policy: UnifolmPolicy, cfg: UnifolmConfig):
    """普通 AdamW, 只优化可训练参数(DiT 头 + RobotStateProjector, fp32)。"""
    return torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],
                             lr=cfg.lr, betas=cfg.adam_betas, eps=cfg.adam_eps, weight_decay=cfg.weight_decay)


def lr_at_step(step: int, cfg: UnifolmConfig) -> float:
    """学习率曲线: 前 lr_warmup_steps 步从 0 线性升到 lr, 之后余弦衰减到 min_lr(在第 steps 步到达)。"""
    if step < cfg.lr_warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.lr_warmup_steps)
    total = max(1, cfg.steps - cfg.lr_warmup_steps)
    progress = min(1.0, (step - cfg.lr_warmup_steps) / total)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def set_lr(optimizer, lr: float):
    for g in optimizer.param_groups:
        g["lr"] = lr


def train(cfg: UnifolmConfig | None, resume_path: str | None = None, cli_overrides: dict | None = None):
    """
    cfg: 新训练时的配置; 断点续训(resume_path 不为空)时传 None, 配置从 checkpoint 里读, 再用 cli_overrides 覆盖。
    """
    from accelerate import Accelerator

    ckpt = None
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        cfg = UnifolmConfig.from_dict({**ckpt["config"], **(cli_overrides or {})})

    # 单进程时 Accelerator 等价于"什么都不做"; 多卡时负责进程组和数据切分
    accelerator = Accelerator(mixed_precision="no", step_scheduler_with_optimizer=False)
    is_main = accelerator.is_main_process
    world = accelerator.num_processes
    P = print if is_main else (lambda *a, **k: None)

    if resume_path is not None:
        P(f"[train] 从 {resume_path} 恢复 (已训练 {ckpt['step']} 步), 配置以该文件为准"
          + (f", 命令行覆盖: {cli_overrides}" if cli_overrides else ""))
    if not torch.cuda.is_available() and str(cfg.device).startswith("cuda"):
        raise RuntimeError("没有检测到可用的 GPU, 请检查 torch 是否为 GPU 版本以及显卡驱动。")
    cfg.device = str(accelerator.device)
    set_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # ---------- output dir ----------
    ckpt_dir = os.path.join(cfg.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ---------- dataset ----------
    dataset, dataloader = make_dataloader(cfg)
    stats = dataset.stats
    # 把数据集的任务文本记进配置(保存到 checkpoint)
    if not cfg.task_prompt:
        cfg.task_prompt = str(dataset.episodes["task"].iloc[0])
        P(f"[train] 任务文本(部署时的默认语言指令): {cfg.task_prompt!r}")
    if is_main:
        with open(os.path.join(cfg.output_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg.to_dict(), f, indent=2, ensure_ascii=False)
    # 多卡: 让 accelerate 把 DataLoader 按进程切分(各卡每步拿到互不重复的 batch_size 条样本)
    dataloader = accelerator.prepare(dataloader)
    if world > 1:
        P(f"[train] 多卡训练: {world} 张卡 | 每卡 batch {cfg.batch_size}, 等效总 batch {cfg.batch_size * world} "
          f"(学习率和总步数不会自动缩放, 需要时请自行调整)")

    # ---------- VLM基座模型加载 -> VLM 转 bf16 并冻结, 头部 fp32 ----------
    policy = UnifolmPolicy(cfg, stats)
    policy.setup_dtypes_and_freeze()
    if not cfg.load_base_weights:
        P("[train] 警告: load_base_weights=False, VLM 是随机初始化(只应该用于调试)!")
    policy.to(cfg.device)

    n_total = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    P(f"[train] 总参数量 {n_total / 1e9:.2f} B, 可训练 {n_train / 1e6:.1f} M "
      f"(VLM 冻结 bf16, DiT+projector fp32), batch_size {cfg.batch_size}, 总步数 {cfg.steps}")

    # ---------- 断点续训: 先恢复模型权重, 再创建优化器 ----------
    step = 0
    if ckpt is not None:
        policy.load_state_dict(ckpt["model"], strict=False)    # checkpoint 只存了可训练部分
        step = int(ckpt["step"])
    optimizer = build_optimizer(policy, cfg)
    if ckpt is not None:
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            P("[train] 警告: 该文件没有优化器状态(step_xxxxxxx.pt 只存模型权重), 优化器动量将重新初始化; "
              "断点续训建议使用 last.pt")

    # ---------- 日志文件(只有主进程写) ----------
    log_file = log_writer = None
    if is_main:
        log_path = os.path.join(cfg.output_dir, "train_log.csv")
        log_file = open(log_path, "a", newline="")
        log_writer = csv.writer(log_file)
        if os.path.getsize(log_path) == 0:
            log_writer.writerow(["step", "loss", "grad_norm", "lr", "time_per_step"])

    # ---------- 训练循环 ----------
    policy.apply_train_mode()                                # 可训练部分 train, 冻结的 VLM 保持 eval
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    running = {"loss": 0.0, "grad_norm": 0.0, "n": 0}
    t_start = time.time()
    data_iter = iter(dataloader)
    P("[train] 开始训练 ...")
    while step < cfg.steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)
        batch = batch_to_device(batch, cfg.device)

        lr_now = lr_at_step(step, cfg)
        set_lr(optimizer, lr_now)

        # 前向传播 + 计算 loss(VLM bf16 冻结, 头部 fp32)
        loss, info = policy(batch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        sync_grads(accelerator, trainable_params)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip_norm)
        optimizer.step()
        step += 1

        loss_val = accelerator.reduce(loss.detach(), reduction="mean").item() if world > 1 else loss.item()
        running["loss"] += loss_val
        running["grad_norm"] += grad_norm.item()
        running["n"] += 1

        if step % cfg.log_freq == 0 or step == cfg.steps:
            n = running["n"]
            dt = (time.time() - t_start) / n
            row = [step, running["loss"] / n, running["grad_norm"] / n, lr_now, dt]
            P(f"step {step:7d}/{cfg.steps} | loss {row[1]:.4f} | grad_norm {row[2]:.2f} | lr {lr_now:.2e} "
              f"| {dt * 1000:.0f} ms/步 | 显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB "
              f"| 预计剩余 {(cfg.steps - step) * dt / 60:.1f} 分钟")
            if is_main:
                log_writer.writerow(row)
                log_file.flush()
            running = {"loss": 0.0, "grad_norm": 0.0, "n": 0}
            t_start = time.time()

        if step % cfg.save_freq == 0 or step == cfg.steps:
            accelerator.wait_for_everyone()
            if is_main:
                save_checkpoint(os.path.join(ckpt_dir, f"step_{step:07d}.pt"), policy, cfg, stats, step)
                save_checkpoint(os.path.join(ckpt_dir, "last.pt"), policy, cfg, stats, step, optimizer)
                P(f"[train] 已保存模型到 {ckpt_dir}/step_{step:07d}.pt 和 last.pt "
                  f"(last.pt 带优化器状态, 文件较大)")
            accelerator.wait_for_everyone()

    if is_main:
        log_file.close()
    accelerator.wait_for_everyone()
    accelerator.end_training()
    P("[train] 训练结束。部署时使用:", os.path.join(ckpt_dir, "last.pt"))


if __name__ == "__main__":
    relaunch_with_accelerate_if_needed()
    parser = argparse.ArgumentParser(description="UnifoLM-WLA动作专家训练")
    parser.add_argument("--resume", type=str, default=None,
                        help="从 checkpoints/last.pt 恢复训练")
    parser.add_argument("--gpus", type=str, default=None,
                        help='使用的 GPU 索引, 例如 --gpus "0 1 2 3"; 多于一张卡时自动启用 accelerate 多卡训练')
    parser.add_argument("--config", type=str, default=None,
                        help="JSON 格式的参数文件")
    add_config_args(parser)
    args = parser.parse_args()
    file_overrides = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as _f:
            file_overrides = {k: v for k, v in json.load(_f).items() if not k.startswith("_")}
    if args.resume:
        train(None, resume_path=args.resume, cli_overrides={**file_overrides, **overrides_from_args(args)})
    else:
        train(UnifolmConfig.from_dict({**file_overrides, **overrides_from_args(args)}))
