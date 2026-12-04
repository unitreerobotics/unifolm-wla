# -*- coding: utf-8 -*-
import os
import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta

from unifolm_config import UnifolmConfig, EEF_DIM_PER_SIDE, WBC_STATE_DIM, MODEL_CAMERAS, IMAGE_ROLES

if os.environ.get("UNIFOLM_FAKE_VLM", "") == "1":
    from fake_vlm import Qwen3VLEncoder, Qwen3Tokenizer
else:
    from qwen3_vl import Qwen3VLEncoder
    from tokenizer_qwen3 import Qwen3Tokenizer


# ---- ER-1 词表里的特殊 token(id 来自 base_model_path/tokenizer.json 的 added_tokens) ----
VLM_HIDDEN = 2560                        # ER-1 的 hidden_size
PAD_TOKEN_ID = 151643                    # <|endoftext|>, 右侧补齐用
IM_START_ID, IM_END_ID = 151644, 151645  # <|im_start|> / <|im_end|>
VISION_START_ID, VISION_END_ID = 151652, 151653
IMAGE_PAD_ID = 151655                    # <|image_pad|>, 每张图占 N 个, 由视觉特征填充
ROBOT_STATE_TOKEN = "<|robot_state|>"                     # id 151679, state 投影散射到这个位置
ROBOT_STATE_TOKEN_ID = 151679
ROBOT_STATE_IMPLICIT_STATS_TOKEN = "<|robot_state_implicit_stats|>"   # id 151680, 预训练时的占位标记

# prompt 里的 "Control Mode:" 行(照抄原工程 QWen3.py 的两种串, 和预训练 prompt 分布保持一致)。
# 注意: 我们 normal 机器人的动作其实是关节目标不是 EE 位姿, 但 prompt 串只是"模式标记",
# 保持和预训练一致比字面准确更重要。
CONTROL_MODE_ARMS_ONLY = "Control Mode: Arms: EE"                      # normal(unitree/lerobot)
CONTROL_MODE_WITH_LOW = "Control Mode: Arms: EE, LOW BODY: JOINT"      # wbc(mcap)


# =============================================================================
# 1. MMDiT 积木
# =============================================================================
class RMSNorm(nn.Module):
    """均方根归一化"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        variance = x.float().pow(2).mean(-1, keepdim=True)     # 方差在 float32 里算, 更稳
        x = (x.float() * torch.rsqrt(variance + self.eps)).to(dtype)
        return x * self.weight


class TimestepEncoder(nn.Module):
    """离散时间桶 -> 768 维向量"""

    NUM_CHANNELS = 256

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(self.NUM_CHANNELS, embedding_dim)
        self.linear_2 = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """timesteps: (B,) 整数时间桶 -> (B, embedding_dim)。"""
        half = self.NUM_CHANNELS // 2
        # exponent 的分母是 half - downscale_freq_shift(=1), 和 diffusers Timesteps 一致
        exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / (half - 1)
        emb = timesteps.float()[:, None] * exponent.exp()[None, :]           # (B, 128)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)            # (B, 256) [sin, cos]
        emb = torch.cat([emb[:, half:], emb[:, :half]], dim=-1)             # flip_sin_to_cos -> [cos, sin]
        emb = emb.to(self.linear_1.weight.dtype)
        return self.linear_2(F.silu(self.linear_1(emb)))                     # (B, 768)


class FeedForward(nn.Module):
    """照抄 diffusers 的 FeedForward(activation_fn="gelu-approximate", mult=4): 升维 4 倍 + tanh 近似 GELU。"""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.proj_in = nn.Linear(dim, dim * mult)
        self.proj_out = nn.Linear(dim * mult, dim)

    def forward(self, x):
        return self.proj_out(F.gelu(self.proj_in(x), approximate="tanh"))


def rope_1d(head_dim: int, total_len: int, device, theta: float = 10000.0):
    """一维 RoPE 频率表，返回 (cos, sin), 各 (total_len, head_dim), 相邻两个通道共用一个旋转角(repeat_interleave)。"""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    angles = torch.outer(torch.arange(total_len, dtype=torch.float32, device=device), freqs)  # (S, D/2)
    cos = angles.cos().repeat_interleave(2, dim=1)   # (S, D)
    sin = angles.sin().repeat_interleave(2, dim=1)
    return cos, sin


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 (B, S, H, D) 的 q/k 施加 RoPE:把相邻两个通道当成一个复数 (real, imag), 乘上 e^{i*angle}。"""
    cos = cos[None, :, None, :]                                        # 广播到 (1, S, 1, D)
    sin = sin[None, :, None, :]
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)         # (B, S, H, D/2)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).reshape(*x.shape[:-1], -1)
    return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)


class DoubleStreamAttention(nn.Module):
    """双流联合注意力:动作流用 to_q/k/v 投影, 文本流用 add_q/k/v_proj 投影, 
    q/k 各自过 RMSNorm 和 RoPE 后按 [动作, 文本] 的顺序拼成一条序列做 SDPA, 再拆回两条流分别过输出投影。
    """

    def __init__(self, dim: int, num_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, head_dim
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.to_out = nn.Linear(dim, dim, bias=True)
        self.add_q_proj = nn.Linear(dim, dim, bias=True)
        self.add_k_proj = nn.Linear(dim, dim, bias=True)
        self.add_v_proj = nn.Linear(dim, dim, bias=True)
        self.to_add_out = nn.Linear(dim, dim, bias=True)
        self.norm_q = RMSNorm(head_dim, eps)
        self.norm_k = RMSNorm(head_dim, eps)
        self.norm_added_q = RMSNorm(head_dim, eps)
        self.norm_added_k = RMSNorm(head_dim, eps)

    def forward(self, action: torch.Tensor, txt: torch.Tensor, rope_freqs, attention_mask=None):
        """action: (B, T, dim), txt: (B, S, dim), rope_freqs: ((cos,sin) 动作段, (cos,sin) 文本段),
        attention_mask: (B, 1, 1, T+S) bool, True = 可被注意(文本 padding 为 False)。
        返回 (action_out, txt_out)。"""
        B, T, _ = action.shape
        S = txt.shape[1]
        H, D = self.num_heads, self.head_dim

        def split_heads(x):      # (B, L, dim) -> (B, L, H, D)
            return x.unflatten(-1, (H, D))

        aq, ak, av = split_heads(self.to_q(action)), split_heads(self.to_k(action)), split_heads(self.to_v(action))
        tq, tk, tv = split_heads(self.add_q_proj(txt)), split_heads(self.add_k_proj(txt)), split_heads(self.add_v_proj(txt))

        aq, ak = self.norm_q(aq), self.norm_k(ak)
        tq, tk = self.norm_added_q(tq), self.norm_added_k(tk)

        (a_cos, a_sin), (t_cos, t_sin) = rope_freqs                     # 动作在位置 0..T-1, 文本接在后面
        aq, ak = apply_rotary_emb(aq, a_cos, a_sin), apply_rotary_emb(ak, a_cos, a_sin)
        tq, tk = apply_rotary_emb(tq, t_cos, t_sin), apply_rotary_emb(tk, t_cos, t_sin)

        # 拼接做联合注意力(动作在前, 和 RoPE 的位置分配一致), SDPA 要求 (B, H, L, D)
        q = torch.cat([aq, tq], dim=1).transpose(1, 2)
        k = torch.cat([ak, tk], dim=1).transpose(1, 2)
        v = torch.cat([av, tv], dim=1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(B, T + S, H * D)              # (B, T+S, dim)

        return self.to_out(out[:, :T].contiguous()), self.to_add_out(out[:, T:].contiguous())


class QwenImageTransformerBlock(nn.Module):
    """双流 transformer 块:
    两条流各自有 AdaLN 调制(由时间编码产生 6*dim 个调制量: norm1 的 shift/scale/gate + norm2 的 shift/scale/gate),
    注意力是共享的联合注意力, FFN 各自独立。"""

    def __init__(self, dim: int, num_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.action_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        self.action_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = DoubleStreamAttention(dim, num_heads, head_dim, eps)
        self.action_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.action_mlp = FeedForward(dim)

        self.txt_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        self.txt_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_mlp = FeedForward(dim)

    @staticmethod
    def _modulate(x, mod):
        """AdaLN 调制: mod (B, 3*dim) 拆成 shift/scale/gate, 返回 (x*(1+scale)+shift, gate)。"""
        shift, scale, gate = mod.chunk(3, dim=-1)
        return x * (1 + scale[:, None]) + shift[:, None], gate[:, None]

    def forward(self, action, txt, temb, rope_freqs, attention_mask=None):
        action_mod1, action_mod2 = self.action_mod(temb).chunk(2, dim=-1)   # 各 (B, 3*dim)
        txt_mod1, txt_mod2 = self.txt_mod(temb).chunk(2, dim=-1)

        a_norm, a_gate1 = self._modulate(self.action_norm1(action), action_mod1)
        t_norm, t_gate1 = self._modulate(self.txt_norm1(txt), txt_mod1)

        a_attn, t_attn = self.attn(a_norm, t_norm, rope_freqs, attention_mask)
        action = action + a_gate1 * a_attn
        txt = txt + t_gate1 * t_attn

        a_norm2, a_gate2 = self._modulate(self.action_norm2(action), action_mod2)
        action = action + a_gate2 * self.action_mlp(a_norm2)
        t_norm2, t_gate2 = self._modulate(self.txt_norm2(txt), txt_mod2)
        txt = txt + t_gate2 * self.txt_mlp(t_norm2)
        return action, txt


class DiT(nn.Module):
    """MMDiT 主干: 文本流 = RMSNorm + 线性投影进 768 维,
    动作流 = 外面编码好的动作 token; 16 层双流块后, 动作流过 LayerNorm + AdaLN + 输出投影。"""

    def __init__(self, cfg: UnifolmConfig):
        super().__init__()
        self.inner_dim = cfg.dit_num_heads * cfg.dit_head_dim            # 12 * 64 = 768
        self.head_dim = cfg.dit_head_dim
        self.txt_norm = RMSNorm(VLM_HIDDEN, eps=1e-6)
        self.txt_in = nn.Linear(VLM_HIDDEN, self.inner_dim)
        self.timestep_encoder = TimestepEncoder(self.inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [QwenImageTransformerBlock(self.inner_dim, cfg.dit_num_heads, cfg.dit_head_dim)
             for _ in range(cfg.dit_num_layers)]
        )
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)  # AdaLN: 产生 shift/scale
        self.proj_out_2 = nn.Linear(self.inner_dim, cfg.dit_output_dim)

    def forward(self, hidden_states, encoder_hidden_states, timestep, encoder_attention_mask=None):
        """hidden_states: (B, T, 768) 动作 token; encoder_hidden_states: (B, S, 2560) VLM 特征;
        timestep: (B,) 整数时间桶; encoder_attention_mask: (B, S) bool, True = 有效文本 token。
        返回 (B, T, output_dim)"""
        temb = self.timestep_encoder(timestep)                           # (B, 768)

        txt = self.txt_in(self.txt_norm(encoder_hidden_states))          # (B, S, 768)
        action = hidden_states

        T, S = action.shape[1], txt.shape[1]
        # 一维 RoPE, 动作在位置 0..T-1(先), 文本接在 T..T+S-1(后)——动作段长度固定,
        # 这样训练/推理时文本长短不同也不会改变动作 token 的位置编码
        cos, sin = rope_1d(self.head_dim, T + S, action.device)
        rope_freqs = ((cos[:T], sin[:T]), (cos[T:], sin[T:]))

        # 联合注意力的 key mask: 动作 key 永远可见, 文本 key 按 encoder_attention_mask(padding 不可见)
        attention_mask = None
        if encoder_attention_mask is not None:
            txt_mask = encoder_attention_mask.to(torch.bool)             # (B, S)
            act_mask = torch.ones(txt_mask.shape[0], T, dtype=torch.bool, device=txt_mask.device)
            attention_mask = torch.cat([act_mask, txt_mask], dim=1)[:, None, None, :]  # (B, 1, 1, T+S)

        for block in self.transformer_blocks:
            action, txt = block(action, txt, temb, rope_freqs, attention_mask)

        # 输出: LayerNorm + AdaLN(时间条件的 shift/scale) + 投影到 output_dim
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=-1)    # 各 (B, 768)
        action = self.norm_out(action) * (1 + scale[:, None]) + shift[:, None]
        return self.proj_out_2(action)                                   # (B, T, 1024)


# =============================================================================
# 2. 动作编码器 / 解码器 + 流匹配头
# =============================================================================
class SinusoidalPositionalEncoding(nn.Module):
    """把每一步的扩散时间(整数桶)编码成正弦向量, (B, T) -> (B, T, dim)。"""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        exponent = -torch.arange(half, dtype=torch.float32, device=timesteps.device) * (math.log(10000.0) / half)
        freqs = timesteps.float().unsqueeze(-1) * exponent.exp()         # (B, T, half)
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)   # (B, T, dim)


class ActionEncoder(nn.Module):
    """(带噪)动作轨迹 + 扩散时间 -> 动作 token"""

    def __init__(self, action_dim: int, hidden_size: int):
        super().__init__()
        self.layer1 = nn.Linear(action_dim, hidden_size, bias=False)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """actions: (B, T, action_dim); timesteps: (B,) 整数时间桶 -> (B, T, hidden_size)。"""
        T = actions.shape[1]
        timesteps = timesteps.unsqueeze(1).expand(-1, T)                 # (B,) -> (B, T)
        a_emb = self.layer1(actions)
        tau_emb = self.pos_encoding(timesteps).to(a_emb.dtype)
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = F.silu(self.layer2(x))                                       # swish(x) = x*sigmoid(x) = SiLU
        return self.layer3(x)


class MLP(nn.Module):
    """两层 MLP(ReLU), 用作动作解码器"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class MMDiTActionHead(nn.Module):
    """流匹配动作头 = ActionEncoder + 位置编码 + DiT + ActionDecoder"""

    def __init__(self, cfg: UnifolmConfig):
        super().__init__()
        self.cfg = cfg
        inner = cfg.dit_num_heads * cfg.dit_head_dim
        self.model = DiT(cfg)
        self.action_encoder = ActionEncoder(cfg.action_dim, inner)
        self.action_decoder = MLP(cfg.dit_output_dim, cfg.dit_hidden_size, cfg.action_dim)
        self.position_embedding = nn.Embedding(cfg.dit_max_seq_len, inner)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.beta_dist = Beta(cfg.noise_beta_alpha, cfg.noise_beta_beta)

    def sample_time(self, batch_size: int, device, dtype) -> torch.Tensor:
        """流匹配时间 t ~ 0.999*(1 - Beta(1.5, 1)), 偏向高噪声端(t 小 = 噪声多), 取值 (0, 0.999]。"""
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.cfg.noise_s)
        return self.cfg.noise_s * (1 - sample)

    def _encode_actions(self, actions, t_discretized):
        """动作 -> 动作 token(加位置编码)。"""
        feats = self.action_encoder(actions, t_discretized)              # (B, T, 768)
        pos_ids = torch.arange(feats.shape[1], dtype=torch.long, device=feats.device)
        return feats + self.position_embedding(pos_ids)[None]

    def compute_loss(self, vl_embs, actions, encoder_attention_mask=None) -> torch.Tensor:
        """vl_embs: (B, S, 2560) VLM 特征(fp32); actions: (B, chunk, action_dim) 归一化后的目标动作。
        流匹配: x_t = (1-t)*噪声 + t*动作, 让网络预测速度 v = 动作 - 噪声, loss = MSE(全维有效)。"""
        B = actions.shape[0]
        noise = torch.randn_like(actions)
        t = self.sample_time(B, actions.device, actions.dtype)           # (B,)
        t_discretized = (t * self.cfg.num_timestep_buckets).long()       # 离散时间桶, 喂给时间编码
        noisy = (1 - t[:, None, None]) * noise + t[:, None, None] * actions
        velocity = actions - noise

        feats = self._encode_actions(noisy, t_discretized)
        out = self.model(feats, vl_embs, t_discretized, encoder_attention_mask)
        pred_velocity = self.action_decoder(out)                         # (B, chunk, action_dim)
        return F.mse_loss(pred_velocity, velocity)

    @torch.no_grad()
    def predict_action(self, vl_embs, encoder_attention_mask=None) -> torch.Tensor:
        """从纯噪声出发做 num_inference_timesteps 步欧拉积分, 返回归一化动作 (B, chunk, action_dim)。"""
        B = vl_embs.shape[0]
        actions = torch.randn(B, self.cfg.chunk_size, self.cfg.action_dim,
                              dtype=vl_embs.dtype, device=vl_embs.device)
        num_steps = self.cfg.num_inference_timesteps
        dt = 1.0 / num_steps
        for step in range(num_steps):
            t_discretized = int(step / num_steps * self.cfg.num_timestep_buckets)
            t = torch.full((B,), t_discretized, dtype=torch.long, device=vl_embs.device)
            feats = self._encode_actions(actions, t)
            out = self.model(feats, vl_embs, t, encoder_attention_mask)
            actions = actions + dt * self.action_decoder(out)
        return actions


# =============================================================================
# 3. RobotStateProjector + state_mask + prompt 组装
# =============================================================================
class RobotStateProjector(nn.Module):
    """机器人状态 -> VLM 词嵌入空间。
    输入是 [state, state_mask] 拼接(2*state_dim 维), 输出 2560 维, 散射到 prompt 里
    <|robot_state|> token 的位置。随机初始化, 和 DiT 头一起训练
    (我们的 state 维度和原工程预训练的 60 维不同, ER-1 里即便有预训练投影权重也不复用)。"""

    def __init__(self, state_dim: int, hidden_size: int = VLM_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, states_with_mask: torch.Tensor) -> torch.Tensor:
        return self.net(states_with_mask)


def build_state_mask(cfg: UnifolmConfig) -> np.ndarray:
    """固定的 state 有效位向量(训练与部署一致), 1 = 有效, 0 = 该槽位恒 0(机器人没有这个自由度)。
    normal: 全 1; wbc 的 51 维布局按 eef 决定手部槽位(见 unifolm_config.py 开头的布局表)。"""
    if cfg.control_mode == "normal":
        return np.ones(cfg.state_dim, dtype=np.float32)
    d = EEF_DIM_PER_SIDE[cfg.eef]
    mask = np.ones(WBC_STATE_DIM, dtype=np.float32)
    mask[35:38] = 0.0                      # 躯干 3 维: G1 没有, 恒 0
    if d == 1:                             # 夹爪: 只有 [9]/[25] 两个夹爪槽有效
        mask[10:16] = 0.0
        mask[26:32] = 0.0
    elif d == 6:                           # inspire/brainco: 只有 [10:16]/[26:32] 两个手 6 槽有效
        mask[9:10] = 0.0
        mask[25:26] = 0.0
    # d == 7(dex3): 夹爪槽(joint0)和手 6 槽(joints1..6)都有效
    return mask


def build_prompt_text(task: str, control_mode: str, n_img_tokens: int) -> str:
    """组装一个样本的 prompt(完全照抄原工程 build_qwenvl_inputs 的 image_roles 分支 + Qwen3-VL
    chat 模板的渲染结果; 单轮 user, 无 assistant 轮, 不加 generation prompt —— 我们不训文本分支,
    这样推理和训练喂给 DiT 的文本 key 完全一致):

        <|im_start|>user
        head_left: <图>
        cam_wrist_left: <图>
        cam_wrist_right: <图>
        Task: {task}
        State: <|robot_state_implicit_stats|><|robot_state|>
        Control Mode: {...}<|im_end|>

    每个 <图> = <|vision_start|> + n_img_tokens 个 <|image_pad|> + <|vision_end|>。"""
    img_block = "<|vision_start|>" + "<|image_pad|>" * n_img_tokens + "<|vision_end|>"
    parts = []
    for j, role in enumerate(IMAGE_ROLES):
        parts.append(("" if j == 0 else "\n") + f"{role}: " + img_block)
    cm = CONTROL_MODE_WITH_LOW if control_mode == "wbc" else CONTROL_MODE_ARMS_ONLY
    trailing = (f"\nTask: {task}\n"
                f"State: {ROBOT_STATE_IMPLICIT_STATS_TOKEN}{ROBOT_STATE_TOKEN}\n"
                f"{cm}")
    return "<|im_start|>user\n" + "".join(parts) + trailing + "<|im_end|>\n"


# =============================================================================
# 4. 对外使用的策略
# =============================================================================
class UnifolmPolicy(nn.Module):
    """
    对外使用的完整策略:
        训练:  loss, info = policy(batch)
        推理:  action = policy.select_action(images, state, task)   # 一次返回一步动作, 内部维护动作队列
    归一化方式(和原工程 minmax_q 一致):
        状态/动作: 分位数 q01/q99 仿射到 [-1, 1]: y = 2*(x-q01)/(q99-q01) - 1
        (分母 clamp 最小 1e-8, 不截断; 反归一化在 select_action 里做)
        图像: 不在这里处理 —— uint8 原图直接交给 VLM, 由它内部做预处理(resize/归一化)。
    """

    def __init__(self, cfg: UnifolmConfig, stats: dict | None = None):
        super().__init__()
        self.cfg = cfg
        self.vlm = Qwen3VLEncoder(cfg.base_model_path, load_weights=cfg.load_base_weights)
        # 激活重计算(训练显存的决定性开关): 36 层冻结 LLM 的前向保留计算图只是为了把梯度传回
        # state 投影器, 逐层激活没必要全程驻留显存 —— 打开后反向时重算, 激活显存降 10 倍以上
        if getattr(cfg, "gradient_checkpointing", True) and hasattr(self.vlm, "model"):
            self.vlm.model.language_model.gradient_checkpointing = True
        self.tokenizer = Qwen3Tokenizer(cfg.base_model_path)
        self.state_projector = RobotStateProjector(cfg.state_dim)
        self.action_head = MMDiTActionHead(cfg)

        def as_buffer(name, dim, hi):
            default = np.full(dim, 1.0 if hi else -1.0, np.float32)
            value = np.asarray(stats[name], dtype=np.float32) if stats is not None else default
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))

        as_buffer("state_q01", cfg.state_dim, False)
        as_buffer("state_q99", cfg.state_dim, True)
        as_buffer("action_q01", cfg.action_dim, False)
        as_buffer("action_q99", cfg.action_dim, True)
        # 固定的 state 有效位(按 eef 决定, 训练与部署一致), 和 state 拼接后喂给投影器
        self.register_buffer("state_mask", torch.from_numpy(build_state_mask(cfg)))
        # 每个样本的图像 token 数(3 张图同尺寸, 所以一样), 构造 prompt 时用
        h, w = cfg.image_size
        self._n_img_tokens = self.vlm.num_image_tokens(h, w)
        self.reset()

    # ---------------- 归一化(minmax_q, 照抄原工程) ----------------
    @staticmethod
    def _minmax_q_norm(x, q01, q99):
        return 2 * (x - q01) / (q99 - q01).clamp(min=1e-8) - 1

    def normalize_state(self, state):
        return self._minmax_q_norm(state, self.state_q01, self.state_q99)

    def normalize_action(self, action):
        return self._minmax_q_norm(action, self.action_q01, self.action_q99)

    def unnormalize_action(self, action):
        return (action + 1) / 2 * (self.action_q99 - self.action_q01) + self.action_q01

    # ---------------- state 增强(训练时, 照抄原工程 _build_state_tensor) ----------------
    def _augment_state(self, state, mask):
        """每个样本独立随机: 10% 概率把 state 和 mask 整体置零, 30% 概率给有效维度加噪(其余保持原样)。"""
        cfg = self.cfg
        B = state.shape[0]
        rand = torch.rand(B, 1, device=state.device)
        is_zero = rand < cfg.state_aug_zero_prob
        is_noise = (rand >= cfg.state_aug_zero_prob) & (rand < cfg.state_aug_zero_prob + cfg.state_aug_noise_prob)
        noise = torch.randn_like(state) * cfg.state_aug_noise_std * (mask > 0)
        state = torch.where(is_noise, state + noise, state)
        state = torch.where(is_zero, torch.zeros_like(state), state)
        mask = torch.where(is_zero, torch.zeros_like(mask), mask)
        return state, mask

    # ---------------- prompt 组装 + VLM 前向 ----------------
    def _tasks_of(self, task, batch_size: int) -> list[str]:
        """推理时用的任务文本: 显式传入 > 配置里的 task_prompt(训练时会自动记下数据集的任务文本)。"""
        if task is None or task == "":
            task = self.cfg.task_prompt
        if isinstance(task, str):
            return [task] * batch_size
        return list(task)

    def _encode_prompts(self, tasks: list[str], device):
        """任务文本 -> (input_ids (B, L), attention_mask (B, L) bool), 右侧用 pad token 补齐。"""
        id_lists = [self.tokenizer.encode(build_prompt_text(t, self.cfg.control_mode, self._n_img_tokens))
                    for t in tasks]
        L = max(len(ids) for ids in id_lists)
        input_ids = torch.full((len(id_lists), L), PAD_TOKEN_ID, dtype=torch.long)
        attn = torch.zeros(len(id_lists), L, dtype=torch.bool)
        for i, ids in enumerate(id_lists):
            input_ids[i, : len(ids)] = torch.as_tensor(ids, dtype=torch.long)
            attn[i, : len(ids)] = True
        return input_ids.to(device), attn.to(device)

    def encode_scene(self, images, tasks: list[str], state, state_mask):
        """图像 + 指令 + 状态 -> (VLM 最后一层特征 (B, L, 2560) float32, 文本 key mask (B, L) bool)。
        state 经 RobotStateProjector 投影后散射到 <|robot_state|> token 的位置(散射位置由本函数决定)。
        VLM 的参数冻结, 但 36 层 LLM 的前向保留计算图 —— 这样 loss 的梯度才能顺着 last_hidden
        流回 state_projector(VLM 自身不累积梯度, 只是"透传"; 视觉塔/词嵌入查表与 state 无关, 用 no_grad)。"""
        B = images.shape[0]
        device = images.device
        if images.shape[1] != len(MODEL_CAMERAS):
            raise ValueError(f"images 应为 {len(MODEL_CAMERAS)} 路相机(顺序 {IMAGE_ROLES}), 现在是 {images.shape[1]} 路")
        h, w = self.cfg.image_size
        if images.shape[-2:] != (h, w):
            raise ValueError(f"images 应已被缩放到 image_size={self.cfg.image_size}, 现在是 {tuple(images.shape[-2:])}")

        input_ids, attn = self._encode_prompts(tasks, device)

        # 1) 词嵌入查表(bf16, 和 state 无关, no_grad 省显存)
        with torch.no_grad():
            inputs_embeds = self.vlm.embed_tokens(input_ids)             # (B, L, 2560)

        # 2) state 投影(fp32 计算)并散射到 <|robot_state|> token 的位置(每个样本恰好 1 个)
        proj_in = torch.cat([state, state_mask], dim=-1).to(self.state_projector.net[0].weight.dtype)
        state_embeds = self.state_projector(proj_in)                     # (B, 2560) fp32, 带梯度
        scatter_mask = input_ids == ROBOT_STATE_TOKEN_ID                 # (B, L)
        counts = scatter_mask.sum(dim=1)
        if not bool((counts == 1).all()):
            raise RuntimeError(f"每个 prompt 应恰好包含 1 个 {ROBOT_STATE_TOKEN}, 实际 {counts.tolist()}")
        inputs_embeds = inputs_embeds.masked_scatter(
            scatter_mask.unsqueeze(-1), state_embeds.to(inputs_embeds.dtype))

        # 3) VLM 前向(视觉塔 + 36 层 LLM), 返回最后一层 hidden state
        images_flat = images.flatten(0, 1)                               # (B*3, 3, H, W) uint8
        last_hidden = self.vlm(input_ids, inputs_embeds, images_flat, attn)
        return last_hidden.float(), attn

    # ---------------- 训练 ----------------
    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """
        batch 来自 data_process_*.py 的 UnifolmDataset:
            images (B, 3, 3, H, W) uint8(head_left / cam_wrist_left / cam_wrist_right 顺序)
            state (B, state_dim) / action (B, chunk, action_dim) / task: 长度为 B 的字符串列表
        """
        B = batch["images"].shape[0]
        state = self.normalize_state(batch["state"].float())
        action = self.normalize_action(batch["action"].float())
        mask = self.state_mask[None].expand(B, -1)
        if self.training:
            state, mask = self._augment_state(state, mask)

        vl_embs, attn = self.encode_scene(batch["images"], list(batch["task"]), state, mask)

        # 训练技巧: 同一个场景特征重复 repeated_diffusion_steps 次,
        # 每份采样不同的噪声和时间 t —— 等于"一次 VLM 前向喂饱 4 次 DiT 训练", 贵的 VLM 算一次就够
        rep = self.cfg.repeated_diffusion_steps
        loss = self.action_head.compute_loss(
            vl_embs.repeat(rep, 1, 1), action.repeat(rep, 1, 1), attn.repeat(rep, 1))
        return loss, {"mse_loss": loss.item()}

    # ---------------- 推理 ----------------
    def reset(self):
        """每次开始一段新的执行(例如机器人复位后)都要调用, 清空动作队列。"""
        self._action_queue = deque(maxlen=self.cfg.n_action_steps)

    @torch.no_grad()
    def predict_action_chunk(self, images, state, task: str | None = None) -> torch.Tensor:
        """输入一帧观测, 返回反归一化后的整个动作块 (B, chunk_size, action_dim)。"""
        self.eval()
        B = images.shape[0]
        state_n = self.normalize_state(state.float())
        mask = self.state_mask[None].expand(B, -1)
        vl_embs, attn = self.encode_scene(images, self._tasks_of(task, B), state_n, mask)
        actions = self.action_head.predict_action(vl_embs, attn)
        return self.unnormalize_action(actions)

    @torch.no_grad()
    def select_action(self, images, state, task: str | None = None) -> torch.Tensor:
        """输入一帧观测, 返回当前这一步要执行的动作 (B, action_dim)。
        队列空了才重新推理(生成 chunk_size=30 步, 执行前 n_action_steps 步), 其余时刻直接出队。"""
        if len(self._action_queue) == 0:
            chunk = self.predict_action_chunk(images, state, task)[:, : self.cfg.n_action_steps]
            self._action_queue.extend(chunk.transpose(0, 1))             # 队列里每个元素 (B, D)
        return self._action_queue.popleft()

    # ---------------- 精度与冻结 ----------------
    def setup_dtypes_and_freeze(self):
        """VLM 转 bf16 并冻结(参数永远不更新, eval 模式); DiT 头 + RobotStateProjector 保持 fp32 训练
        (可训练部分只有约 2 亿参数, 24GB 显存下直接 fp32 最简单也最稳)。"""
        self.vlm.to(torch.bfloat16)
        for p in self.vlm.parameters():
            p.requires_grad_(False)
        self.vlm.eval()
        self.state_projector.float()
        self.action_head.float()
        for p in self.state_projector.parameters():
            p.requires_grad_(True)
        for p in self.action_head.parameters():
            p.requires_grad_(True)
        return self

    def apply_train_mode(self):
        """训练时调用: 可训练部分进入 train 模式, 冻结的 VLM 保持 eval。"""
        self.train()
        self.vlm.eval()


# =============================================================================
# 5. checkpoint 的保存 / 加载(只存可训练部分, 冻结的 VLM 从基座重新加载)
# =============================================================================
def save_checkpoint(path: str, policy: UnifolmPolicy, cfg: UnifolmConfig, stats: dict, step: int, optimizer=None):
    """
    把"会变的部分"存进一个 .pt 文件: DiT 头 + RobotStateProjector + 归一化统计量 + 配置 + 步数
    (可选优化器状态)。冻结的 VLM(约 8GB bf16)不重复保存, 部署时从 base_model_path 重新加载。
    """
    model_state = {n: t for n, t in policy.state_dict().items() if not n.startswith("vlm.")}
    ckpt = {
        "model": model_state,
        "config": cfg.to_dict(),
        "algorithm": "unifolm-vla",
        "stats": {k: np.asarray(v).tolist() for k, v in stats.items()},
        "step": step,
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    torch.save(ckpt, path)


def _resolve_base_model_path(ckpt_path: str) -> str:
    """
    确定基座模型目录。checkpoint 里存的 base_model_path 是"训练那台机器"的路径(比如云服务器的
    /data/base_models/...), 拿到别的机器上推理时往往不存在, 所以按下面的顺序找, 用第一个有效的:
        1. checkpoint 里存的路径(训练和推理在同一台机器时直接命中);
        2. 环境变量 UNIFOLM_BASE_MODEL(手动指定用);
        3. 配置文件默认路径(本机下载位置);
        4. 常见位置扫一遍(/media/*/base_models、/data/base_models)。
    有效 = 目录下有 config.json。都找不到就报错并告诉用户怎么指定。
    """
    import glob as _glob
    candidates = [ckpt_path, os.environ.get("UNIFOLM_BASE_MODEL", "")]
    candidates.append(UnifolmConfig.__dataclass_fields__["base_model_path"].default)
    candidates += sorted(_glob.glob("/media/*/*/base_models/unifolm-wla/UnifoLM-ER-1"))
    candidates.append("/data/base_models/unifolm-wla/UnifoLM-ER-1")
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "config.json")):
            return c
    raise FileNotFoundError(
        f"找不到 UnifoLM-ER-1 基座模型(checkpoint 里记录的是 {ckpt_path!r}, 本机不存在)。\n"
        f"请把基座模型目录放到配置默认位置, 或用环境变量指定: UNIFOLM_BASE_MODEL=/路径/UnifoLM-ER-1, \n"
        f"或在命令行加 --base_model_path /路径/UnifoLM-ER-1(train.py / deploy*.py 都支持)。")


def load_policy(path: str, device: str = "cuda",
                base_model_path: str | None = None) -> tuple[UnifolmPolicy, UnifolmConfig, dict]:
    """从 .pt 文件恢复 policy(推理用)。冻结的 VLM 从基座文件加载(路径解析见 _resolve_base_model_path);
    base_model_path 显式传入时优先级最高(deploy*.py 把命令行的 --base_model_path 传进来)。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("algorithm") not in (None, "unifolm-vla"):
        raise ValueError(f"这个 checkpoint 是 {ckpt.get('algorithm')!r} 算法的, 不是 unifolm-vla")
    cfg = UnifolmConfig.from_dict(ckpt["config"])
    resolved = base_model_path or _resolve_base_model_path(cfg.base_model_path)
    if resolved != cfg.base_model_path:
        print(f"[load_policy] 基座模型使用本机路径: {resolved}\n"
              f"              (checkpoint 里记录的 {cfg.base_model_path} 在本机不存在)")
        cfg.base_model_path = resolved
    # 推理显存预检: VLM bf16 权重约 8.9GB + DiT, 推理至少要 ~11GB 显存; 不够时给出明确指引,
    # 避免加载 1 分钟后才 OOM(本机 8GB 笔记本跑不动, 应该在云服务器上跑, 见根目录 aliyun_deploy.md)
    if device.startswith("cuda") and torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if total_gb < 11:
            raise RuntimeError(
                f"当前 GPU 显存 {total_gb:.1f}GB 装不下 UnifoLM-ER-1(推理需要约 11GB)。\n"
                f"请在云服务器上启动推理服务(main_service/deploy_server), 用 SSH 隧道接机器人, \n"
                f"完整步骤见仓库根目录的 aliyun_deploy.md。")
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["stats"].items()}
    policy = UnifolmPolicy(cfg, stats)          # VLM 在这里从 base_model_path 加载
    policy.setup_dtypes_and_freeze()
    missing, unexpected = policy.load_state_dict(ckpt["model"], strict=False)   # 可训练部分用训练好的覆盖
    missing = [m for m in missing if not m.startswith("vlm.")]
    if missing or unexpected:
        print(f"[load_policy] 警告: checkpoint 缺少 {missing[:4]}..., 多余 {unexpected[:4]}...")
    policy.to(device).eval()
    print(f"[load_policy] 已加载 {path} (训练步数 {ckpt.get('step', '?')})")
    return policy, cfg, stats


if __name__ == "__main__":
    # 用随机数据跑一遍前向传播, 检查模型能否正常运行并打印参数量。
    # 没有真 VLM 时可以用 stub: UNIFOLM_FAKE_VLM=1 PYTHONPATH=/tmp/unifolm_tests python modeling.py
    cfg = UnifolmConfig()
    policy = UnifolmPolicy(cfg).setup_dtypes_and_freeze()
    n_total = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"总参数量: {n_total / 1e9:.2f} B, 可训练: {n_train / 1e6:.1f} M")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy.to(device)
    h, w = cfg.image_size
    batch = {
        "images": torch.randint(0, 255, (2, 3, 3, h, w), dtype=torch.uint8, device=device),
        "state": torch.randn(2, cfg.state_dim, device=device),
        "action": torch.randn(2, cfg.chunk_size, cfg.action_dim, device=device),
        "task": ["Pick the bottle on the table."] * 2,
    }
    policy.apply_train_mode()
    loss, info = policy(batch)
    print("训练 loss:", loss.item())
    loss.backward()
    g = policy.state_projector.net[0].weight.grad
    print("state_projector 梯度范数(应为非零):", 0.0 if g is None else g.norm().item())
    policy.reset()
    a = policy.select_action(batch["images"], batch["state"], batch["task"][0])
    print("推理动作形状:", tuple(a.shape))
