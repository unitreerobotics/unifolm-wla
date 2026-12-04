# -*- coding: utf-8 -*-
"""
Qwen3(-VL) 分词器, 以及 unifolm-wla 的 prompt 组装。


分词器文件:
    tokenizer.json["model"]["vocab"]   词表: "词" -> 编号, 共 151643 条
    tokenizer.json["model"]["merges"]  BPE 合并规则(成对列表), 按优先级排列
    tokenizer.json["added_tokens"]     额外 token(<|im_start|>、<|image_pad|>、<|robot_state|> 等,
                                       编号 151643~152960, 整体成一个 id, 不参与 BPE)

BPE(Byte Pair Encoding)工作原理:
    1. 把文本转成 UTF-8 字节, 再把每个字节映射成一个可见字符(避免控制字符捣乱);
    2. 用一个正则表达式把文本粗切成"词"(字母串、数字、标点、空格等);
    3. 对每个词, 从单个字符开始, 反复把"优先级最高的相邻字符对"合并成更长的片段,
       直到没有可合并的为止 —— 每个片段就是一个 token, 查词表得到编号。
    特殊 token(例如 <|robot_state|>)不参与上述过程, 直接整体查表。

unifolm-wla 的 prompt 格式:

    <|im_start|>user
    head_left: <图><换行>cam_wrist_left: <图><换行>cam_wrist_right: <图>
    Task: {任务文本}
    State: <|robot_state_implicit_stats|><|robot_state|>
    Control Mode: {控制模式串}<|im_end|>

其中每个 <图> 按 Qwen3-VL 官方 chat template 展开成:
    <|vision_start|> + N 个 <|image_pad|> + <|vision_end|>
N = 这张图的 patch 数 / 4(2x2 spatial merge 之后的 token 数, 由 qwen3_vl.py 的预处理给出)。
"""

import os
import json
import unicodedata

import regex


# Qwen2/Qwen3 的"粗切词"正则(和 tokenizer.json 里的 pre_tokenizer 一致):
# 缩写 | 字母串 | 单个数字 | 标点 | 换行 | 空格
PRETOKENIZE_RE = regex.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)
ROBOT_STATE_TOKEN = "<|robot_state|>"
ROBOT_STATE_IMPLICIT_STATS_TOKEN = "<|robot_state_implicit_stats|>"
CONTROL_MODE_ARMS_ONLY = "Control Mode: Arms: EE"                    # 半身操作机器人用
CONTROL_MODE_WITH_LOW = "Control Mode: Arms: EE, LOW BODY: JOINT"    # 全身遥操作机器人用

# 本工程 3 路相机在 prompt 里的角色名
IMAGE_ROLES = ("head_left", "cam_wrist_left", "cam_wrist_right")


def bytes_to_unicode() -> dict:
    """GPT-2 的字节->可见字符映射表: 把 0~255 每个字节都对应到一个不会引起歧义的 Unicode 字符。"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Qwen3Tokenizer:
    """最小可用的 Qwen3 分词器: 只实现 unifolm-vla 需要的 encode(文本 -> token id 列表)。"""

    def __init__(self, base_model_path: str):
        path = os.path.join(base_model_path, "tokenizer.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"找不到分词器文件 {path}(应在基座模型 UnifoLM-ER-1 目录下)")
        with open(path, encoding="utf-8") as f:
            tok = json.load(f)

        self.vocab: dict = tok["model"]["vocab"]                      # "词" -> id
        # 合并规则的优先级(越小越先合并); tokenizer.json 里是 [["a","b"], ...] 的成对列表
        self.bpe_ranks = {tuple(pair): i for i, pair in enumerate(tok["model"]["merges"])}
        # 额外 token(<|im_start|>、<|robot_state|> 等): 整体成一个 id, 不参与 BPE
        self.special_tokens = {t["content"]: t["id"] for t in tok["added_tokens"]}

        self.byte_encoder = bytes_to_unicode()
        self._bpe_cache: dict = {}
        # 用于把特殊 token 从文本里完整切出来的正则(按长度降序, 防止短的抢先匹配)
        specials = sorted(self.special_tokens, key=len, reverse=True)
        self._special_re = regex.compile("(" + "|".join(regex.escape(s) for s in specials) + ")")

        # 常用 id(方便外部使用; 数值和基座 config.json 一致)
        self.pad_id = self.special_tokens["<|endoftext|>"]            # 151643, 当 pad 用
        self.im_start_id = self.special_tokens["<|im_start|>"]        # 151644
        self.im_end_id = self.special_tokens["<|im_end|>"]            # 151645
        self.vision_start_id = self.special_tokens["<|vision_start|>"]  # 151652
        self.vision_end_id = self.special_tokens["<|vision_end|>"]      # 151653
        self.image_pad_id = self.special_tokens["<|image_pad|>"]        # 151655, 图像 token 占位符
        self.robot_state_id = self.special_tokens[ROBOT_STATE_TOKEN]    # 151679, 机器人状态占位符

    def _bpe(self, token: str) -> list:
        """对一个"词"(已映射成可见字符)执行 BPE 合并, 返回片段列表。"""
        if token in self._bpe_cache:
            return self._bpe_cache[token]
        parts = list(token)
        while len(parts) > 1:
            # 找出当前所有相邻对里优先级最高(rank 最小)的那一对
            pairs = {(parts[i], parts[i + 1]) for i in range(len(parts) - 1)}
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if best not in self.bpe_ranks:
                break
            # 把所有的 best 对合并成一个片段
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == best:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        self._bpe_cache[token] = parts
        return parts

    def encode(self, text: str) -> list:
        """文本 -> token id 列表(特殊 token 整体成一个 id, 其余走 BPE)。不自动加 BOS/EOS(Qwen 的约定)。"""
        ids = []
        for chunk in self._special_re.split(text):
            if not chunk:
                continue
            if chunk in self.special_tokens:
                ids.append(self.special_tokens[chunk])
                continue
            chunk = unicodedata.normalize("NFC", chunk)
            for word in PRETOKENIZE_RE.findall(chunk):
                # 词 -> UTF-8 字节 -> 可见字符 -> BPE 片段 -> id
                word_bytes = "".join(self.byte_encoder[b] for b in word.encode("utf-8"))
                ids.extend(self.vocab[piece] for piece in self._bpe(word_bytes))
        return ids


class UnifolmPromptBuilder:
    """组装 unifolm-vla 的完整 prompt 并分词"""

    def __init__(self, base_model_path: str):
        self.tokenizer = Qwen3Tokenizer(base_model_path)
        self._cache: dict = {}

    def build_text(self, task: str, control_mode: str, image_tokens: list) -> str:
        """
        拼出完整 prompt 字符串(手工渲染 Qwen3-VL 官方 chat template 的单轮 user 分支)。
        image_tokens: 每张图在 LLM 里占的 token 数(= 预处理后 t*h*w/4), 长度必须是 3(3 路相机)。
        """
        if len(image_tokens) != len(IMAGE_ROLES):
            raise ValueError(f"image_tokens 长度应为 {len(IMAGE_ROLES)}(3 路相机), 实际 {len(image_tokens)}")
        # 每张图: 角色名 + <|vision_start|> + N 个 <|image_pad|> + <|vision_end|>
        parts = []
        for j, (role, n) in enumerate(zip(IMAGE_ROLES, image_tokens)):
            prefix = ("" if j == 0 else "\n") + f"{role}: "
            parts.append(prefix + "<|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|>")
        body = "".join(parts)
        # 尾部的 Task / State / Control Mode 三行(和原工程 build_qwenvl_inputs 一字不差)
        body += (f"\nTask: {task}\n"
                 f"State: {ROBOT_STATE_IMPLICIT_STATS_TOKEN}{ROBOT_STATE_TOKEN}\n"
                 f"{control_mode}")
        # 单轮 user、无 assistant、不加 generation prompt
        return f"<|im_start|>user\n{body}<|im_end|>\n"

    def build(self, task: str, control_mode: str, image_tokens: list) -> tuple:
        """返回 (token id 列表, <|robot_state|> 的下标) —— 下标给 RobotStateProjector 散射用。"""
        key = (task, control_mode, tuple(image_tokens))
        if key not in self._cache:
            ids = self.tokenizer.encode(self.build_text(task, control_mode, image_tokens))
            state_pos = ids.index(self.tokenizer.robot_state_id)
            self._cache[key] = (ids, state_pos)
        return self._cache[key]

    def encode_batch(self, tasks: list, control_mode: str, image_tokens: list, device):
        """
        一批任务文本 -> (tokens (B, L) int64, mask (B, L) bool, state_pos (B,) int64)。
        batch 内长度不同时在右侧补 pad(和原工程训练时 right-padding 一致; pad 位置靠 mask 屏蔽)。
        """
        import torch
        pairs = [self.build(t, control_mode, image_tokens) for t in tasks]
        L = max(len(ids) for ids, _ in pairs)
        tokens = torch.full((len(pairs), L), self.tokenizer.pad_id, dtype=torch.long)
        mask = torch.zeros(len(pairs), L, dtype=torch.bool)
        state_pos = torch.zeros(len(pairs), dtype=torch.long)
        for i, (ids, pos) in enumerate(pairs):
            tokens[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, :len(ids)] = True
            state_pos[i] = pos
        return tokens.to(device), mask.to(device), state_pos.to(device)


if __name__ == "__main__":
    # 自测: 对一条 prompt 分词并打印开头/结尾的 token
    builder = UnifolmPromptBuilder("/media/tony/新加卷/base_models/unifolm-wla/UnifoLM-ER-1")
    ids, state_pos = builder.build("Pick the bottle on the table.", CONTROL_MODE_ARMS_ONLY, [140, 140, 140])
    tok = builder.tokenizer
    print(f"token 数: {len(ids)} (3 路相机应约为 3*142 + 文本 ~40)")
    print("前 8 个 id:", ids[:8])
    print("<|image_pad|> 的个数:", sum(1 for i in ids if i == tok.image_pad_id), "(应为 420)")
    print("<|robot_state|> 的下标:", state_pos, "id:", ids[state_pos])
