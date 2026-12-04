# -*- coding: utf-8 -*-
"""
qwen3_vl.py —— Qwen3-VL-4B(UnifoLM-ER-1 的基座)的纯 PyTorch 实现, 不依赖 transformers。

对照原工程: transformers 的 models/qwen3_vl/modeling_qwen3_vl.py(5.10.4)
            models/qwen2_vl/image_processing_qwen2_vl.py(图像预处理)

模型由两部分组成, 都在这个文件里:
    1. Qwen3VisionTower : SigLIP 风格视觉塔, 24 层, hidden 1024, patch 16x16(时间方向 2 帧一组,
                          静态图把同一帧复制 2 份)。输出两样东西:
                          - 主特征: 2x2 相邻 patch 合并(spatial merge)后过 merger 投到 2560 维;
                          - deepstack 特征: 第 5/11/17 层的中间特征各自过一个小 merger, 也投到 2560 维,
                            之后会"注入"语言塔前 3 层的输出里(DeepStack, 让浅层也能看到图像细节)。
    2. Qwen3TextModel   : 36 层 GQA 语言塔(32 个查询头 / 8 个键值头, head_dim 128, hidden 2560),
                          q/k 各带一个按 head_dim 的 RMSNorm; 位置编码是 M-RoPE(多模态旋转位置编码):
                          每个 token 有 (t, h, w) 三个位置号, 文字 token 三个号相同,
                          图像 token 按它在图里的行列各自编号, 三组频率交错(interleaved)拼成 128 维。

unifolm-vla 只把它当"冻结的编码器"用: 不要 lm_head/logits, 只要 last_hidden_state(B, L, 2560),
交给 MMDiT 动作头做 cross-attention。<|robot_state|> 占位 token 的 embedding 在进语言塔之前
被外部 RobotStateProjector 的输出替换(见 embed_prompt 的 state_embeds/state_pos 参数)。

全程 bf16 推理(RMSNorm/旋转位置编码内部用 fp32 累加, 和官方实现逐位一致)。
"""

import os
import json
import math
import struct
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. 结构参数(数值来自基座目录的 config.json, load_qwen3_vl 会实际读取核对)
# =============================================================================
@dataclass
class Qwen3VLSpec:
    # ---- 视觉塔 ----
    vision_hidden: int = 1024            # 每个 patch token 的向量长度
    vision_depth: int = 24               # Transformer 层数
    vision_heads: int = 16               # 注意力头数(head_dim = 1024/16 = 64)
    vision_mlp: int = 4096               # 前馈层中间维度
    patch_size: int = 16                 # 每个小块 16x16 像素
    temporal_patch_size: int = 2         # 时间方向 2 帧一组(静态图复制同一帧)
    spatial_merge_size: int = 2          # 2x2 相邻 patch 合并成 1 个 LLM token
    num_position_embeddings: int = 2304  # 可学习位置编码表大小(48x48 网格, 按图像大小双线性插值)
    deepstack_indexes: tuple = (5, 11, 17)  # 这几层的中间特征注入语言塔
    out_hidden: int = 2560               # merger 输出维度(= 语言塔 hidden)
    # ---- 语言塔 ----
    hidden: int = 2560
    depth: int = 36
    q_heads: int = 32                    # 查询头数
    kv_heads: int = 8                    # 键值头数(GQA: 4 个查询头共享 1 组键值)
    head_dim: int = 128
    mlp: int = 9728                      # SwiGLU 前馈中间维度
    vocab: int = 153088                  # 词表大小(含 <|robot_state|> 等专用 token)
    rope_theta: float = 5e6
    mrope_section: tuple = (24, 20, 20)  # M-RoPE 三个方向(t/h/w)各占的频率个数(共 64 = head_dim/2)
    rms_eps: float = 1e-6
    # ---- 特殊 token id(来自 config.json)----
    image_token_id: int = 151655         # <|image_pad|>
    # ---- 图像预处理(来自 preprocessor_config.json: mean/std 都是 0.5)----
    image_mean: float = 0.5
    image_std: float = 0.5
    min_pixels: int = 65536              # 预处理 smart_resize 的像素数上下限
    max_pixels: int = 16777216


# =============================================================================
# 1. 图像预处理: (3, H, W) uint8 RGB -> pixel_values + grid_thw
# =============================================================================
def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple:
    """算出"长宽都能被 factor=32(patch 16 x merge 2)整除、总像素在上下限内"的目标尺寸(抄官方)。
    注意 round 是 python 的银行家舍入: 336/32=10.5 -> 10, 所以 336x448 会被缩到 320x448。"""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"图像长宽比不能超过 200, 实际 {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def preprocess_images(images, spec: Qwen3VLSpec = Qwen3VLSpec()) -> tuple:
    """
    一批 RGB 图像 (N, 3, H, W) uint8 -> (pixel_values (P, 1536) float32, grid_thw (N, 3) long)。
    步骤(和官方 Qwen2VLImageProcessor 逐位一致):
        1. smart_resize 到 32 的倍数, 双三次插值缩放(uint8 上算, 结果四舍五入回 uint8);
        2. 归一化: x/255 后减 0.5 除 0.5(即映射到 [-1, 1]);
        3. 切块: 同一帧复制 2 份当"2 帧", 按 2x2 merge 窗口的顺序排列 patch,
           每个 patch 展平成 3(通道)*2(帧)*16*16 = 1536 维。
    """
    if isinstance(images, np.ndarray):
        images = torch.from_numpy(images)
    if images.ndim == 3:
        images = images.unsqueeze(0)
    assert images.dtype == torch.uint8 and images.shape[1] == 3, "输入应为 (N, 3, H, W) uint8 RGB"

    p, m, t = spec.patch_size, spec.spatial_merge_size, spec.temporal_patch_size
    pixel_list, grid_list = [], []
    for img in images:
        H, W = int(img.shape[1]), int(img.shape[2])
        h_bar, w_bar = smart_resize(H, W, p * m, spec.min_pixels, spec.max_pixels)
        if (h_bar, w_bar) != (H, W):
            # 双三次 + 抗锯齿。官方(torchvision)对 uint8 输入有专门的整数化 kernel,
            # 和"先转 float 再插值"的结果有 ±1 的舍入差 —— 为了逐位一致优先走 torchvision。
            try:
                import torchvision.transforms.v2.functional as tvF
                img = tvF.resize(img, [h_bar, w_bar],
                                 interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
            except ImportError:
                x = F.interpolate(img.unsqueeze(0).float(), size=(h_bar, w_bar),
                                  mode="bicubic", antialias=True)
                img = x.round_().clamp_(0, 255).to(torch.uint8).squeeze(0)
        x = (img.float() / 255.0 - spec.image_mean) / spec.image_std      # (3, h, w), [-1, 1]

        gh, gw = h_bar // p, w_bar // p
        # 切块顺序(抄官方): 先按 2x2 merge 窗口走, 窗口内再按行列走
        x = x.reshape(3, gh // m, m, p, gw // m, m, p)                    # (C, gh/m, m, p, gw/m, m, p)
        x = x.permute(1, 4, 2, 5, 0, 3, 6)                                # (gh/m, gw/m, m, m, C, p, p)
        # 时间方向: 同一帧复制 temporal_patch_size=2 份, 排在通道后面
        x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, t, -1, -1)          # (gh/m, gw/m, m, m, C, t, p, p)
        pixel_list.append(x.reshape(gh * gw, 3 * t * p * p))
        grid_list.append([1, gh, gw])
    return torch.cat(pixel_list, dim=0), torch.tensor(grid_list, dtype=torch.long)


# =============================================================================
# 2. 视觉塔(SigLIP 风格 24 层 + deepstack 多层特征 + 2x2 merger)
# =============================================================================
class VisionPatchMerger(nn.Module):
    """把 2x2=4 个相邻 patch 的特征拼起来(4096 维)过两层 MLP 投到 2560 维。
    post_norm=False: 先对单 patch(1024 维)做 LayerNorm 再拼接(主输出用);
    post_norm=True : 拼接成 4096 维后再做 LayerNorm(deepstack 用)。"""

    def __init__(self, spec: Qwen3VLSpec, post_norm: bool):
        super().__init__()
        self.post_norm = post_norm
        cat_dim = spec.vision_hidden * spec.spatial_merge_size ** 2       # 4096
        self.norm = nn.LayerNorm(cat_dim if post_norm else spec.vision_hidden, eps=1e-6)
        self.linear_fc1 = nn.Linear(cat_dim, cat_dim)
        self.linear_fc2 = nn.Linear(cat_dim, spec.out_hidden)
        self.cat_dim = cat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.cat_dim) if self.post_norm else x).view(-1, self.cat_dim)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class VisionAttention(nn.Module):
    """视觉塔的多头自注意力: 每张图内部的 patch 互相全可见(不同图之间互不可见)。"""

    def __init__(self, spec: Qwen3VLSpec):
        super().__init__()
        self.heads = spec.vision_heads
        self.head_dim = spec.vision_hidden // spec.vision_heads           # 64
        self.qkv = nn.Linear(spec.vision_hidden, spec.vision_hidden * 3)
        self.proj = nn.Linear(spec.vision_hidden, spec.vision_hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seqlens: list) -> torch.Tensor:
        S = x.shape[0]
        q, k, v = self.qkv(x).reshape(S, 3, self.heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        # 旋转位置编码在 fp32 里施加(和官方一致), 再转回 bf16
        q, k = _apply_rope_vision(q, k, cos, sin)
        # (S, heads, d) -> (1, heads, S, d), 每张图单独做一次注意力
        q, k, v = (y.transpose(0, 1).unsqueeze(0) for y in (q, k, v))
        outs = []
        for qc, kc, vc in zip(q.split(seqlens, dim=2), k.split(seqlens, dim=2), v.split(seqlens, dim=2)):
            outs.append(F.scaled_dot_product_attention(qc, kc, vc))       # 全可见, 无 mask
        out = torch.cat(outs, dim=2).transpose(1, 2).reshape(S, -1)
        return self.proj(out)


def _apply_rope_vision(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple:
    """视觉塔的 RoPE: q/k (S, heads, 64), cos/sin (S, 64)。fp32 里算, 算完转回原精度。"""
    orig = q.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()       # (S, 1, 64)
    q = (q * cos) + (_rotate_half(q) * sin)
    k = (k * cos) + (_rotate_half(k) * sin)
    return q.to(orig), k.to(orig)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """把向量后一半取负挪到前面: RoPE 的标准操作。"""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class VisionBlock(nn.Module):
    """Pre-LN 结构: x = x + Attn(LN1(x)); x = x + MLP(LN2(x)), 激活是 gelu-tanh。"""

    def __init__(self, spec: Qwen3VLSpec):
        super().__init__()
        self.norm1 = nn.LayerNorm(spec.vision_hidden, eps=1e-6)
        self.norm2 = nn.LayerNorm(spec.vision_hidden, eps=1e-6)
        self.attn = VisionAttention(spec)
        self.mlp = nn.ModuleDict({
            "linear_fc1": nn.Linear(spec.vision_hidden, spec.vision_mlp),
            "linear_fc2": nn.Linear(spec.vision_mlp, spec.vision_hidden),
        })

    def forward(self, x, cos, sin, seqlens):
        x = x + self.attn(self.norm1(x), cos, sin, seqlens)
        h = self.mlp["linear_fc2"](F.gelu(self.mlp["linear_fc1"](self.norm2(x)), approximate="tanh"))
        return x + h


class Qwen3VisionTower(nn.Module):
    """pixel_values (P, 1536) -> 主特征 (P/4, 2560) + 3 份 deepstack 特征 (P/4, 2560)。"""

    def __init__(self, spec: Qwen3VLSpec):
        super().__init__()
        self.spec = spec
        # 切块线性映射: 等价于 2x16x16 不重叠 3D 卷积
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv3d(
            3, spec.vision_hidden,
            kernel_size=(spec.temporal_patch_size, spec.patch_size, spec.patch_size),
            stride=(spec.temporal_patch_size, spec.patch_size, spec.patch_size))})
        # 可学习位置编码表(48x48 网格), 按实际图像网格双线性插值
        self.pos_embed = nn.Embedding(spec.num_position_embeddings, spec.vision_hidden)
        self.num_grid_per_side = int(spec.num_position_embeddings ** 0.5)  # 48
        # 旋转位置编码的频率表(维度 = head_dim/2 = 32, 行/列各用一半)
        # 注意: 必须保持 fp32(放进 buffer 会被 .to(bfloat16) 一起转掉, 精度不够), 所以存成普通属性
        rope_dim = (spec.vision_hidden // spec.vision_heads) // 2          # 32
        self._rope_inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float) / rope_dim))

        self.blocks = nn.ModuleList([VisionBlock(spec) for _ in range(spec.vision_depth)])
        self.merger = VisionPatchMerger(spec, post_norm=False)
        self.deepstack_merger_list = nn.ModuleList(
            [VisionPatchMerger(spec, post_norm=True) for _ in spec.deepstack_indexes])

    def _pos_embed_interp(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """把 48x48 的位置编码表按每张图的网格 (h, w) 双线性插值, 并按 merge 窗口顺序重排(抄官方)。"""
        side, m = self.num_grid_per_side, self.spec.spatial_merge_size
        device = grid_thw.device
        idx_parts = [[] for _ in range(4)]
        w_parts = [[] for _ in range(4)]
        for t, h, w in grid_thw.tolist():
            h_grid = torch.linspace(0, side - 1, h, device=device)        # 每行对应表里的"虚拟行号"
            w_grid = torch.linspace(0, side - 1, w, device=device)
            h_floor, w_floor = h_grid.int(), w_grid.int()
            h_ceil = (h_floor + 1).clamp(max=side - 1)
            w_ceil = (w_floor + 1).clamp(max=side - 1)
            h_frac, w_frac = h_grid - h_floor, w_grid - w_floor
            h_floor_off, h_ceil_off = h_floor * side, h_ceil * side
            corner_idx = [
                (h_floor_off[:, None] + w_floor[None, :]).flatten(),
                (h_floor_off[:, None] + w_ceil[None, :]).flatten(),
                (h_ceil_off[:, None] + w_floor[None, :]).flatten(),
                (h_ceil_off[:, None] + w_ceil[None, :]).flatten(),
            ]
            corner_w = [
                ((1 - h_frac)[:, None] * (1 - w_frac)[None, :]).flatten(),
                ((1 - h_frac)[:, None] * w_frac[None, :]).flatten(),
                (h_frac[:, None] * (1 - w_frac)[None, :]).flatten(),
                (h_frac[:, None] * w_frac[None, :]).flatten(),
            ]
            # 重排成和 pixel_values 相同的 merge 窗口顺序
            h_idx = torch.arange(h, device=device).view(h // m, m)
            w_idx = torch.arange(w, device=device).view(w // m, m)
            reorder = (h_idx[:, :, None, None] * w + w_idx[None, None, :, :]).transpose(1, 2).flatten().repeat(t)
            for i in range(4):
                idx_parts[i].append(corner_idx[i][reorder])
                w_parts[i].append(corner_w[i][reorder])
        indices = torch.stack([torch.cat(ps) for ps in idx_parts])        # (4, P)
        weights = torch.stack([torch.cat(ps) for ps in w_parts])          # (4, P) fp32
        return (self.pos_embed(indices) * weights[:, :, None]).sum(0)     # (P, 1024) fp32

    def _rope_cos_sin(self, grid_thw: torch.Tensor) -> tuple:
        """每个 patch 的 (行号, 列号) -> cos/sin (P, 64)。行/列各占 32 维里的一半频率。"""
        m = self.spec.spatial_merge_size
        device = grid_thw.device
        pos_list = []
        for t, h, w in grid_thw.tolist():
            hpos = torch.arange(h, device=device).unsqueeze(1).expand(-1, w)
            hpos = hpos.reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
            wpos = torch.arange(w, device=device).unsqueeze(0).expand(h, -1)
            wpos = wpos.reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
            pos_list.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
        pos = torch.cat(pos_list, dim=0)                                  # (P, 2)
        inv_freq = self._rope_inv_freq.to(device)                         # fp32
        freqs = (pos.unsqueeze(-1) * inv_freq).flatten(1)                 # (P, 32): 行 16 维 + 列 16 维
        emb = torch.cat((freqs, freqs), dim=-1)                           # (P, 64)
        return emb.cos(), emb.sin()

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> tuple:
        spec = self.spec
        dtype = self.patch_embed["proj"].weight.dtype
        x = pixel_values.view(-1, 3, spec.temporal_patch_size, spec.patch_size, spec.patch_size)
        x = self.patch_embed["proj"](x.to(dtype)).view(-1, spec.vision_hidden)   # (P, 1024)
        x = x + self._pos_embed_interp(grid_thw).to(x.dtype)
        cos, sin = self._rope_cos_sin(grid_thw)
        seqlens = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()    # 每张图的 patch 数

        deepstack_feats = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, seqlens)
            if i in spec.deepstack_indexes:
                k = spec.deepstack_indexes.index(i)
                deepstack_feats.append(self.deepstack_merger_list[k](x))  # (P/4, 2560)
        return self.merger(x), deepstack_feats                            # (P/4, 2560), 3 x (P/4, 2560)


# =============================================================================
# 3. 语言塔(36 层 GQA + M-RoPE + deepstack 注入)
# =============================================================================
class RMSNorm(nn.Module):
    """均方根归一化(内部 fp32 累加, 和官方逐位一致)。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class TextAttention(nn.Module):
    """GQA 自注意力: 32 个查询头共享 8 组键值, q/k 各带一个按 head_dim 的 RMSNorm。"""

    def __init__(self, spec: Qwen3VLSpec):
        super().__init__()
        self.spec = spec
        self.q_proj = nn.Linear(spec.hidden, spec.q_heads * spec.head_dim, bias=False)
        self.k_proj = nn.Linear(spec.hidden, spec.kv_heads * spec.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.hidden, spec.kv_heads * spec.head_dim, bias=False)
        self.o_proj = nn.Linear(spec.q_heads * spec.head_dim, spec.hidden, bias=False)
        self.q_norm = RMSNorm(spec.head_dim, spec.rms_eps)
        self.k_norm = RMSNorm(spec.head_dim, spec.rms_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        s = self.spec
        q = self.q_norm(self.q_proj(x).view(B, L, s.q_heads, s.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, L, s.kv_heads, s.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, L, s.kv_heads, s.head_dim).transpose(1, 2)
        # 施加 M-RoPE(cos/sin 已是 (B, L, 128), 加一个 head 维广播)
        q = (q * cos.unsqueeze(1)) + (_rotate_half(q) * sin.unsqueeze(1))
        k = (k * cos.unsqueeze(1)) + (_rotate_half(k) * sin.unsqueeze(1))
        # GQA: 把 8 组键值复制 4 份对齐 32 个查询头
        rep = s.q_heads // s.kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(out)


class TextLayer(nn.Module):
    """标准 Pre-LN 解码层: x = x + Attn(RMS1(x)); x = x + SwiGLU(RMS2(x))。"""

    def __init__(self, spec: Qwen3VLSpec):
        super().__init__()
        self.input_layernorm = RMSNorm(spec.hidden, spec.rms_eps)
        self.post_attention_layernorm = RMSNorm(spec.hidden, spec.rms_eps)
        self.self_attn = TextAttention(spec)
        self.mlp = nn.ModuleDict({
            "gate_proj": nn.Linear(spec.hidden, spec.mlp, bias=False),
            "up_proj": nn.Linear(spec.hidden, spec.mlp, bias=False),
            "down_proj": nn.Linear(spec.mlp, spec.hidden, bias=False),
        })

    def forward(self, x, cos, sin, attn_mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)
        h = self.post_attention_layernorm(x)
        h = self.mlp["down_proj"](F.silu(self.mlp["gate_proj"](h)) * self.mlp["up_proj"](h))
        return x + h


class Qwen3TextModel(nn.Module):
    """embedding 序列 -> last_hidden_state(含 deepstack 注入和最后的 RMSNorm)。"""

    def __init__(self, spec: Qwen3VLSpec):
        super().__init__()
        self.spec = spec
        self.embed_tokens = nn.Embedding(spec.vocab, spec.hidden)
        self.layers = nn.ModuleList([TextLayer(spec) for _ in range(spec.depth)])
        self.norm = RMSNorm(spec.hidden, spec.rms_eps)
        self.gradient_checkpointing = False     # 训练时由 UnifolmPolicy 按配置打开(见 forward 注释)
        # M-RoPE 频率表, 同样必须保持 fp32(见视觉塔的注释)
        self._rope_inv_freq = 1.0 / (spec.rope_theta ** (torch.arange(0, spec.head_dim, 2, dtype=torch.float) / spec.head_dim))

    def _mrope_cos_sin(self, position_ids: torch.Tensor, dtype) -> tuple:
        """
        M-RoPE: position_ids (3, B, L) 是每个 token 的 (t, h, w) 三个位置号。
        三组频率按 mrope_section=[24, 20, 20] 交错排列(interleaved): 频率下标 0..59 按
        t,h,w,t,h,w,... 轮流取, 60..63 全取 t —— 低频段三个方向都有, 保持频率连续性(抄官方)。
        """
        sec = self.spec.mrope_section
        inv = self._rope_inv_freq.to(position_ids.device)[None, None, :, None].expand(3, position_ids.shape[1], -1, 1)
        pos = position_ids[:, :, None, :].float()                         # (3, B, 1, L)
        freqs = (inv @ pos).transpose(2, 3)                               # (3, B, L, 64) fp32
        freqs_t = freqs[0]                                                # t 方向打底
        for dim, offset in ((1, 1), (2, 2)):                              # h、w 方向按交错位置覆盖
            idx = slice(offset, sec[dim] * 3, 3)
            freqs_t[..., idx] = freqs[dim][..., idx]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)                       # (B, L, 128)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward(self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor,
                attention_mask: torch.Tensor, visual_pos_mask=None, deepstack_embeds=None) -> torch.Tensor:
        B, L, _ = inputs_embeds.shape
        cos, sin = self._mrope_cos_sin(position_ids.to(inputs_embeds.device), inputs_embeds.dtype)
        # 注意力 mask: 因果(只能看前面) + 屏蔽 pad(bool, True=可以看)
        causal = torch.ones(L, L, dtype=torch.bool, device=inputs_embeds.device).tril_()
        attn_mask = causal[None, None] & attention_mask.bool()[:, None, None, :]   # (B, 1, L, L)

        # 梯度检查点: 训练时不保存每层的中间激活, 反向传播时重算 —— 36 层 × 每层几十 MB/样本的
        # 激活是训练显存的大头(VLM 冻结, 保留激活只是为了把梯度传回 state 投影器), 用"反向时
        # 多算一遍前向"换 10 倍以上的激活显存, batch 能开大好几倍, 多卡吞吐反而更高。
        # (推理时外层有 no_grad, is_grad_enabled()=False 自动关闭; 不依赖 train/eval 标志,
        #  因为 VLM 冻结后可能一直处于 eval 模式)
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled() and inputs_embeds.requires_grad
        x = inputs_embeds
        for i, layer in enumerate(self.layers):
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(layer, x, cos, sin, attn_mask, use_reentrant=False)
            else:
                x = layer(x, cos, sin, attn_mask)
            # DeepStack: 前 3 层输出的图像 token 位置, 加上视觉塔第 5/11/17 层的特征
            if deepstack_embeds is not None and i < len(deepstack_embeds):
                x = x.clone()
                x[visual_pos_mask] = x[visual_pos_mask] + deepstack_embeds[i].to(x.dtype)
        return self.norm(x)


# =============================================================================
# 4. 整体模型 + embed_prompt 接口
# =============================================================================
class Qwen3VLModel(nn.Module):
    """视觉塔 + 语言塔。unifolm-vla 只用 embed_prompt(不生成文字, 没有 lm_head)。"""

    def __init__(self, spec: Qwen3VLSpec = None):
        super().__init__()
        self.spec = spec or Qwen3VLSpec()
        self.visual = Qwen3VisionTower(self.spec)
        self.language_model = Qwen3TextModel(self.spec)

    def _mrope_position_ids(self, input_ids: torch.Tensor, grid_thw: torch.Tensor,
                            attention_mask: torch.Tensor) -> torch.Tensor:
        """
        算每个 token 的 (t, h, w) 三维位置号(抄官方 get_rope_index, 只支持图像):
        - 文字 token: 三个号相同, 顺着数;
        - 图像 token: t 全取当前起点, h/w 按图里的行列数; 结束后位置只前进 max(行数, 列数)
          (图像占的"位置跨度"按长边算, 不是按 token 数算)。
        """
        m = self.spec.spatial_merge_size
        B, L = input_ids.shape
        device = input_ids.device
        position_ids = torch.zeros(3, B, L, dtype=torch.long, device=device)
        grid_iter = iter(grid_thw.tolist())
        for b in range(B):
            keep = attention_mask[b].bool()
            ids = input_ids[b][keep]
            is_img = (ids == self.spec.image_token_id).tolist()
            pos_chunks, cur, i, n = [], 0, 0, len(ids)
            while i < n:
                j = i
                while j < n and is_img[j] == is_img[i]:
                    j += 1
                if not is_img[i]:                                          # 一段文字
                    span = torch.arange(j - i, device=device) + cur
                    pos_chunks.append(span.view(1, -1).expand(3, -1))
                    cur += j - i
                else:                                                      # 一张图(147/140 个 pad)
                    t, h, w = next(grid_iter)
                    gh, gw = h // m, w // m
                    tpos = torch.full((gh * gw,), cur, dtype=torch.long, device=device)
                    hpos = torch.arange(gh, device=device).repeat_interleave(gw) + cur
                    wpos = torch.arange(gw, device=device).repeat(gh) + cur
                    pos_chunks.append(torch.stack([tpos, hpos, wpos]))
                    cur += max(gh, gw)
                i = j
            position_ids[:, b, keep] = torch.cat(pos_chunks, dim=1)
        return position_ids

    @torch.no_grad()
    def embed_prompt(self, input_ids: torch.Tensor, pixel_values: torch.Tensor,
                     grid_thw: torch.Tensor, state_embeds: torch.Tensor = None,
                     state_pos: torch.Tensor = None, attention_mask: torch.Tensor = None) -> tuple:
        """
        prompt(文字 + 图像占位 + 状态占位)-> last_hidden_state。VLM 永远冻结, 整体 no_grad。

        入参:
            input_ids      (B, L)    tokenizer_qwen3.py 给出的 token id(含 <|image_pad|> 占位)
            pixel_values   (P, 1536) preprocess_images 给出的全 batch 图像块(按样本顺序拼接)
            grid_thw       (N, 3)    每张图的 (t, h, w) 网格(N = B * 相机数)
            state_embeds   (B, 2560) RobotStateProjector 的输出(可为 None)
            state_pos      (B,)      <|robot_state|> 在每行里的下标(state_embeds 散射到这里)
            attention_mask (B, L)    右侧 pad 的 mask(None = 全有效)
        返回:
            last_hidden (B, L, 2560) bf16, attention_mask (B, L) bool
        """
        B, L = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones(B, L, dtype=torch.bool, device=input_ids.device)

        # 1) 文字 embedding + 图像特征散射到 <|image_pad|> 的位置
        embeds = self.language_model.embed_tokens(input_ids)               # (B, L, 2560)
        image_embeds, deepstack_embeds = self.visual(pixel_values.to(embeds.device), grid_thw)
        img_mask = (input_ids == self.spec.image_token_id)                 # (B, L)
        if int(img_mask.sum()) != image_embeds.shape[0]:
            raise ValueError(f"<|image_pad|> 个数 {int(img_mask.sum())} 和图像特征数 {image_embeds.shape[0]} 不一致")
        embeds = embeds.masked_scatter(img_mask.unsqueeze(-1), image_embeds.to(embeds.dtype))

        # 2) 机器人状态 embedding 散射到 <|robot_state|> 的位置
        if state_embeds is not None:
            embeds = embeds.clone()
            embeds[torch.arange(B, device=embeds.device), state_pos] = state_embeds.to(embeds.dtype)

        # 3) M-RoPE 位置号 + 语言塔前向(deepstack 注入前 3 层)
        position_ids = self._mrope_position_ids(input_ids, grid_thw, attention_mask)
        last_hidden = self.language_model(embeds, position_ids, attention_mask,
                                          visual_pos_mask=img_mask, deepstack_embeds=deepstack_embeds)
        return last_hidden, attention_mask.bool()

    def preprocess_images(self, images) -> tuple:
        """(N, 3, H, W) uint8 RGB -> (pixel_values, grid_thw), 见模块级 preprocess_images。"""
        return preprocess_images(images, self.spec)


# =============================================================================
# 5. safetensors 手工解析 + 权重加载
# =============================================================================
def read_safetensors(path: str) -> dict:
    """
    解析 safetensors 文件, 返回 {张量名: torch 张量}。
    文件格式很简单: [8 字节头长度 n][n 字节 JSON 头][二进制数据]。
    JSON 头里每个张量记录了 dtype、shape 和在数据区的起止偏移。
    """
    NP_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    data_start = 8 + header_len
    raw = np.memmap(path, dtype=np.uint8, mode="r")              # 内存映射: 不会把 9GB 都读进内存
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] not in NP_DTYPES:
            raise ValueError(f"暂不支持的 dtype: {info['dtype']} ({name})")
        begin, end = info["data_offsets"]
        arr = raw[data_start + begin: data_start + end].view(NP_DTYPES[info["dtype"]]).reshape(info["shape"])
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if info["dtype"] == "BF16":
            t = t.view(torch.bfloat16)      # bf16 在 numpy 里没有对应类型, 先按 uint16 读再按位重解释
        tensors[name] = t
    return tensors


def load_qwen3_vl(base_model_path: str, device: str = "cuda") -> Qwen3VLModel:
    """
    从 UnifoLM-ER-1 目录加载 Qwen3-VL(读 config.json 核对结构, 手工解析 2 个 safetensors 分片)。
    权重键名和本实现一一对应(基座里没有 lm_head —— 词嵌入 tie 了, 我们也不需要), 要求 0 未匹配。
    """
    with open(os.path.join(base_model_path, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tc, vc = cfg["text_config"], cfg["vision_config"]
    spec = Qwen3VLSpec(
        vision_hidden=vc["hidden_size"], vision_depth=vc["depth"], vision_heads=vc["num_heads"],
        vision_mlp=vc["intermediate_size"], patch_size=vc["patch_size"],
        temporal_patch_size=vc["temporal_patch_size"], spatial_merge_size=vc["spatial_merge_size"],
        num_position_embeddings=vc["num_position_embeddings"],
        deepstack_indexes=tuple(vc["deepstack_visual_indexes"]), out_hidden=vc["out_hidden_size"],
        hidden=tc["hidden_size"], depth=tc["num_hidden_layers"], q_heads=tc["num_attention_heads"],
        kv_heads=tc["num_key_value_heads"], head_dim=tc["head_dim"], mlp=tc["intermediate_size"],
        vocab=tc["vocab_size"], rope_theta=tc["rope_parameters"]["rope_theta"],
        mrope_section=tuple(tc["rope_parameters"]["mrope_section"]), rms_eps=tc["rms_norm_eps"],
        image_token_id=cfg["image_token_id"],
    )
    model = Qwen3VLModel(spec).to(torch.bfloat16)

    # 分片清单: model.safetensors.index.json 里记录了每个张量在哪个分片
    with open(os.path.join(base_model_path, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    state = {}
    for shard in sorted(set(weight_map.values())):
        tensors = read_safetensors(os.path.join(base_model_path, shard))
        for key, t in tensors.items():
            # 基座键名形如 model.visual.xxx / model.language_model.xxx, 去掉开头的 "model." 即可
            if key.startswith("lm_head."):
                continue                       # 词表输出层(tie), 只做编码器用不到
            if not key.startswith("model."):
                raise KeyError(f"意外的基座键名: {key}")
            state[key[len("model."):]] = t
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("rope_inv_freq")]      # 频率表是算出来的, 不在权重里
    if missing or unexpected:
        raise RuntimeError(f"权重加载不完整: 缺 {missing[:5]} ..., 多 {unexpected[:5]} ...")
    print(f"[load_qwen3_vl] 加载完成: {len(state)} 个张量, 0 个未匹配")
    model.eval().requires_grad_(False)
    return model.to(device)


if __name__ == "__main__":
    # 自测: 加载权重 + 随机图随机 prompt 跑一遍 embed_prompt(CPU, bf16)
    import time
    base = "/media/tony/新加卷/base_models/unifolm-wla/UnifoLM-ER-1"
    from tokenizer_qwen3 import UnifolmPromptBuilder, CONTROL_MODE_ARMS_ONLY
    model = load_qwen3_vl(base, device="cpu")
    imgs = torch.randint(0, 256, (3, 3, 336, 448), dtype=torch.uint8)
    pixel_values, grid_thw = model.preprocess_images(imgs)
    print("pixel_values:", tuple(pixel_values.shape), "grid_thw:", grid_thw.tolist())
    builder = UnifolmPromptBuilder(base)
    n_tok = [int(t * h * w) // 4 for t, h, w in grid_thw.tolist()]
    tokens, mask, state_pos = builder.encode_batch(["Pick the bottle."], CONTROL_MODE_ARMS_ONLY, n_tok, "cpu")
    t0 = time.time()
    hidden, mask = model.embed_prompt(tokens, pixel_values, grid_thw,
                                      state_embeds=torch.randn(1, 2560), state_pos=state_pos)
    print(f"last_hidden: {tuple(hidden.shape)} dtype={hidden.dtype} 耗时 {time.time() - t0:.1f}s")


# =============================================================================
# 5. Qwen3VLEncoder —— modeling.py 使用的统一封装(接口约定见 modeling.py 文件顶部注释)
# =============================================================================
class Qwen3VLEncoder(nn.Module):
    """
    把 Qwen3VLModel 包装成 modeling.py 约定的接口。要点:
      - VLM 参数永远冻结(requires_grad=False), 但 36 层语言塔的前向**保留计算图**:
        RobotStateProjector 的输出被散射进 inputs_embeds, 它的梯度要顺着语言塔流回去;
      - 视觉塔/图像预处理/M-RoPE 位置号和 state 无关, 包在 no_grad 里省显存;
      - 推理时外层(select_action/deploy)自带 no_grad, 这里不用重复操心。
    """

    hidden_size = 2560

    def __init__(self, base_model_path: str, load_weights: bool = True):
        super().__init__()
        if load_weights:
            self.model = load_qwen3_vl(base_model_path, device="cpu")   # 设备由外层 .to(device) 决定
        else:   # 只搭结构不读权重(调试用)
            with open(os.path.join(base_model_path, "config.json"), encoding="utf-8") as f:
                cfg = json.load(f)
            tc, vc = cfg["text_config"], cfg["vision_config"]
            spec = Qwen3VLSpec(
                vision_hidden=vc["hidden_size"], vision_depth=vc["depth"], vision_heads=vc["num_heads"],
                vision_mlp=vc["intermediate_size"], patch_size=vc["patch_size"],
                temporal_patch_size=vc["temporal_patch_size"], spatial_merge_size=vc["spatial_merge_size"],
                num_position_embeddings=vc["num_position_embeddings"],
                deepstack_indexes=tuple(vc["deepstack_visual_indexes"]), out_hidden=vc["out_hidden_size"],
                hidden=tc["hidden_size"], depth=tc["num_hidden_layers"], q_heads=tc["num_attention_heads"],
                kv_heads=tc["num_key_value_heads"], head_dim=tc["head_dim"], mlp=tc["intermediate_size"],
                vocab=tc["vocab_size"], rope_theta=tc["rope_parameters"]["rope_theta"],
                mrope_section=tuple(tc["rope_parameters"]["mrope_section"]), rms_eps=tc["rms_norm_eps"],
                image_token_id=cfg["image_token_id"],
            )
            self.model = Qwen3VLModel(spec).to(torch.bfloat16)
            self.model.eval().requires_grad_(False)

    def num_image_tokens(self, h: int, w: int) -> int:
        """一张 (h, w) 的图经 smart_resize 后在 prompt 里占几个 <|image_pad|>。"""
        spec = self.model.spec
        factor = spec.patch_size * spec.spatial_merge_size
        rh, rw = smart_resize(h, w, factor, spec.min_pixels, spec.max_pixels)
        return (rh // factor) * (rw // factor)

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """纯文本词嵌入查表(bf16), 不做视觉。"""
        return self.model.language_model.embed_tokens(input_ids)

    def forward(self, input_ids, inputs_embeds, images, attention_mask):
        """
        input_ids (B, L) long / inputs_embeds (B, L, 2560)(state 已被 modeling 散射进去) /
        images (B*3, 3, H, W) uint8 / attention_mask (B, L) bool -> last_hidden (B, L, 2560) bf16。
        """
        # 1) 图像预处理 + 视觉塔 + M-RoPE 位置号(都和 state 无关, no_grad 省显存)
        with torch.no_grad():
            pixel_values, grid_thw = self.model.preprocess_images(images.cpu())
            device = inputs_embeds.device
            pixel_values, grid_thw = pixel_values.to(device), grid_thw.to(device)   # 统一到模型所在设备
            image_embeds, deepstack_embeds = self.model.visual(pixel_values, grid_thw)
            position_ids = self.model._mrope_position_ids(input_ids, grid_thw, attention_mask)

        # 2) 把视觉特征散射到 <|image_pad|> 的位置(masked_scatter 可导, 不破坏 state 的梯度)
        img_mask = input_ids == self.model.spec.image_token_id
        if int(img_mask.sum()) != image_embeds.shape[0]:
            raise ValueError(f"<|image_pad|> 个数 {int(img_mask.sum())} 和图像特征数 "
                             f"{image_embeds.shape[0]} 不一致(检查 num_image_tokens 和图像尺寸)")
        embeds = inputs_embeds.masked_scatter(img_mask.unsqueeze(-1), image_embeds.to(inputs_embeds.dtype))

        # 3) 36 层语言塔: 参数冻结, 但**不加 no_grad**(保留计算图, 让 state 投影器拿到梯度)
        return self.model.language_model(embeds, position_ids, attention_mask,
                                         visual_pos_mask=img_mask, deepstack_embeds=deepstack_embeds)
