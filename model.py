"""mini-GPT：位置编码 / 归一化 / 注意力变体全部可切换的 decoder-only Transformer。

设计对应《两周AI实习冲刺计划》的消融矩阵：
  - pos_encoding: learned | rope | alibi | none (NoPE)
  - norm:         rms | ln        （配合 pre_ln 开关做 Pre-LN vs Post-LN）
  - n_kv_head < n_head 即 GQA，= 1 即 MQA
  - mlp:          gelu | swiglu
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    n_layer: int = 6
    n_head: int = 8
    n_kv_head: int = 8          # GQA 设 4，MQA 设 1
    d_model: int = 384
    block_size: int = 512       # 训练上下文长度
    max_pos: int = 2048         # RoPE/ALiBi 预计算的最大长度（外推评测用）
    dropout: float = 0.0
    pos_encoding: str = "rope"  # learned | rope | alibi | none
    norm: str = "rms"           # rms | ln
    pre_ln: bool = True
    mlp: str = "gelu"           # gelu | swiglu
    tie_weights: bool = True


def make_norm(cfg: GPTConfig) -> nn.Module:
    if cfg.norm == "rms":
        return RMSNorm(cfg.d_model)
    return nn.LayerNorm(cfg.d_model)


class RMSNorm(nn.Module):
    """RMSNorm：去掉均值中心化，只用均方根缩放。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight).to(dtype)


def precompute_rope(head_dim: int, max_len: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv_freq)           # (max_len, head_dim//2)
    emb = torch.cat((freqs, freqs), dim=-1)    # (max_len, head_dim)
    return emb.cos(), emb.sin()                # 各 (max_len, head_dim)


def apply_rope(x, cos, sin):
    """x: (B, H, T, D)，cos/sin: (T, D)。把旋转加到 q 或 k 上。"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)     # rotate_half
    return x * cos + rotated * sin


def get_alibi_slopes(n_head: int):
    """ALiBi 论文官方的斜率构造（8 头时为 0.5, 0.25, 0.125, ...）。"""

    def slopes_power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * ratio ** i for i in range(n)]

    if math.log2(n_head).is_integer():
        return slopes_power_of_2(n_head)
    closest = 2 ** math.floor(math.log2(n_head))
    return slopes_power_of_2(closest) + get_alibi_slopes(2 * closest)[0::2][: n_head - closest]


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0, "d_model 必须能被 n_head 整除"
        assert cfg.n_head % cfg.n_kv_head == 0, "n_head 必须能被 n_kv_head 整除"
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.attn_dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, rope=None, slopes=None, past_len=0, past_kv=None):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)      # (B,H,T,D)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)   # (B,KV,T,D)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope
            cos = cos[past_len: past_len + T].to(q.dtype)
            sin = sin[past_len: past_len + T].to(q.dtype)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if past_kv is not None:            # KV cache：拼接历史
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        present = (k, v)

        n_rep = self.n_head // self.n_kv_head
        if n_rep > 1:                      # GQA/MQA：KV 头复制给每个 query 头
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        T_k = k.size(2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B,H,T,Tk)

        # 因果掩码：query 位置只能看到 <= 自己的 key 位置（含 cache 偏移）
        q_pos = torch.arange(past_len, past_len + T, device=x.device)
        k_pos = torch.arange(T_k, device=x.device)
        mask = q_pos[:, None] >= k_pos[None, :]                      # (T, Tk)
        att = att.masked_fill(~mask, float("-inf"))

        if slopes is not None:             # ALiBi：按距离线性惩罚，加在 softmax 前
            bias = slopes.view(-1, 1, 1) * (k_pos.float()[None, None, :] - q_pos.float()[None, :, None])
            att = att + bias.unsqueeze(0).to(att.dtype)

        att = F.softmax(att.float(), dim=-1).to(att.dtype)
        att = F.dropout(att, p=self.attn_dropout, training=self.training)

        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.resid_dropout(self.o_proj(y)), present


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.mlp == "swiglu":
            hidden = ((8 * cfg.d_model // 3) + 63) // 64 * 64
            self.gate_proj = nn.Linear(cfg.d_model, hidden, bias=False)
            self.up_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        else:
            hidden = 4 * cfg.d_model
            self.c_fc = nn.Linear(cfg.d_model, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)
        self.swiglu = cfg.mlp == "swiglu"

    def forward(self, x):
        if self.swiglu:
            x = self.c_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        else:
            x = self.c_proj(F.gelu(self.c_fc(x)))
        return self.dropout(x)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.pre_ln = cfg.pre_ln
        self.ln1 = make_norm(cfg)
        self.ln2 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, rope=None, slopes=None, past_len=0, past_kv=None):
        if self.pre_ln:
            a, present = self.attn(self.ln1(x), rope, slopes, past_len, past_kv)
            x = x + a
            x = x + self.mlp(self.ln2(x))
        else:                              # Post-LN：先残差再归一化（更难训，这正是消融点）
            a, present = self.attn(x, rope, slopes, past_len, past_kv)
            x = self.ln1(x + a)
            x = self.ln2(x + self.mlp(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.pos_encoding = cfg.pos_encoding

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = None            # learned 时在主干初始化之后再创建（见下）
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_norm(cfg)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

        if cfg.pos_encoding == "rope":
            cos, sin = precompute_rope(cfg.d_model // cfg.n_head, cfg.max_pos)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        if cfg.pos_encoding == "alibi":
            slopes = torch.tensor(get_alibi_slopes(cfg.n_head), dtype=torch.float32)
            self.register_buffer("alibi_slopes", slopes, persistent=False)

        self.apply(self._init_weights)
        # 输出投影缩小初始化，稳定深层残差流（nanoGPT 惯例）
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        # learned 位置编码放在主干之后初始化：保证同 seed 下 learned/rope/alibi
        # 的主干初始权重完全一致（否则 learned 会多消耗一段随机数，破坏公平比较）
        if cfg.pos_encoding == "learned":
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
            nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, past_kv=None):
        B, T = idx.shape
        past_len = past_kv[0][0].size(2) if past_kv is not None else 0
        limit = self.cfg.block_size if self.pos_encoding == "learned" else self.cfg.max_pos
        assert past_len + T <= limit, (
            f"请求位置 {past_len + T} 超出上限 {limit}"
            + ("（learned 位置编码无法外推，这正是你要观察的现象）" if self.pos_encoding == "learned" else "")
        )

        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(past_len, past_len + T, device=idx.device)
            x = x + self.pos_emb(pos)[None, :, :]

        rope = (self.rope_cos, self.rope_sin) if self.pos_encoding == "rope" else None
        slopes = self.alibi_slopes if self.pos_encoding == "alibi" else None

        presents = []
        for i, block in enumerate(self.blocks):
            pkv = past_kv[i] if past_kv is not None else None
            x, present = block(x, rope, slopes, past_len, pkv)
            presents.append(present)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        else:                              # 生成时只需要最后一个位置
            logits = self.head(x[:, -1:, :])
            loss = None
        return logits, loss, presents

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, use_cache=True):
        """自回归生成。use_cache=True：首步喂全部 prompt，之后每步只喂 1 个 token（KV cache）；
        use_cache=False：每步重算全序列——用于测速对比与正确性验证。"""
        self.eval()
        past, cur = None, idx
        for _ in range(max_new_tokens):
            if use_cache:
                logits, _, past = self(cur, past_kv=past)
            else:
                logits, _, _ = self(idx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k and top_k < logits.size(-1):
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
            cur = nxt                      # 下一步只喂新 token（KV cache 的意义所在）
        return idx

    def num_params(self, non_embedding: bool = True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.pos_emb is not None:
            n -= self.pos_emb.weight.numel()
        if non_embedding:                  # 词嵌入 tied 到输出层，单独减去
            n -= self.tok_emb.weight.numel()
        return n

    def config_dict(self):
        return asdict(self.cfg)
