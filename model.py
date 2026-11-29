"""mini-GPT：位置编码 / 归一化 / 注意力变体全部可切换的 decoder-only Transformer。

设计对应《两周AI实习冲刺计划》的消融矩阵：
  - pos_encoding: learned | rope | alibi | none (NoPE)
      没有绝对位置嵌入时，因果注意力本身就能区分"第几个 token"，
      但 QK 点积只看内容，位置信息需靠 rope / alibi 显式注入，
      或者干脆什么都不加（NoPE）——这是本模块要对比的四种设定。
  - norm:         rms | ln        （配合 pre_ln 开关做 Pre-LN vs Post-LN）
      RMSNorm 只做均方根缩放、不减均值，少一次归约、无 bias，训练更快更稳；
      LayerNorm 标准化整个特征向量（减均值 + 除标准差）。
  - n_kv_head < n_head 即 GQA，= 1 即 MQA
      K/V 的头数比 Q 少，推理时 KV cache 更小、显存和带宽都更省。
  - mlp:          gelu | swiglu
      SwiGLU 用门控结构，同参数量下通常优于 GELU。

整体数据流（单个 Block 内部）：
    x ──┬─ LN ── Attention ──+── x' ──┬─ LN ── MLP ──+── x''   (Pre-LN)
        └──── 残差 ──────────┘        └──── 残差 ─────┘
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    """模型全部超参数。dataclass 便于序列化（见 GPT.config_dict）和做消融实验的批量配置。"""

    vocab_size: int = 50257     #一共允许有多少种不同的 token
    n_layer: int = 6            # Transformer Block 层数
    n_head: int = 8             # 注意力头数（Q 的头数）
    n_kv_head: int = 8          # GQA 设 4，MQA 设 1；必须整除 n_head
    d_model: int = 384          # 隐藏维度（残差流宽度）
    block_size: int = 512       # 训练上下文长度
    max_pos: int = 2048         # RoPE/ALiBi 预计算的最大长度（外推评测用）
    dropout: float = 0.0        # 注意力权重、残差与 MLP 输出共用的 dropout 概率
    pos_encoding: str = "rope"  # learned | rope | alibi | none
    norm: str = "rms"           # rms | ln
    pre_ln: bool = True         # True = Pre-LN（先归一化再进子层），False = Post-LN
    mlp: str = "gelu"           # gelu | swiglu
    tie_weights: bool = True    # 输出头与词嵌入共享权重（省参数、常能提升小模型效果）


def make_norm(cfg: GPTConfig) -> nn.Module:
    """按配置创建归一化层：'rms' -> RMSNorm，其余 -> nn.LayerNorm。

    注意 LayerNorm 默认带 bias 且会学习缩放/偏移；RMSNorm 只有缩放。
    两者参数量不同，做消融时需注意这一差异。
    """
    if cfg.norm == "rms":
        return RMSNorm(cfg.d_model)
    return nn.LayerNorm(cfg.d_model)


class RMSNorm(nn.Module):
    """RMSNorm：去掉均值中心化，只用均方根缩放。

    LayerNorm 公式: (x - mean) / sqrt(var + eps) * g + b
    RMSNorm  公式: x / sqrt(mean(x^2) + eps) * g
    减掉 mean 一步、去掉 bias 后，统计量更简单，kernel 也更友好。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps                      # 防止除以 0 的小常数
        self.weight = nn.Parameter(torch.ones(dim))  # 可学习的逐通道缩放 g

    def forward(self, x):
        # 1) 提升到 float32 计算统计量：混合精度训练下避免上溢/下溢
        dtype = x.dtype
        x = x.float()
        # 2) rsqrt(mean(x^2) + eps)：沿最后一维（特征维）求均方根并取倒数
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        # 3) 通道缩放后转回原精度，避免污染残差流的 dtype
        return (x * self.weight).to(dtype)


def precompute_rope(head_dim: int, max_len: int, base: float = 10000.0):
    """预计算 RoPE 所需的 cos/sin 表（只依赖位置和维度，与输入无关）。

    Args:
        head_dim: 单个注意力头的维度，必须为偶数。
        max_len:  预计算到的最长位置。
        base:     频率底数，论文取 10000；调大可以让长位置区分度更高。

    Returns:
        cos, sin 各为 (max_len, head_dim)，已按 [freqs, freqs] 拼接成一整维。
    """
    # inv_freq[i] = base^(-2i/d)，即第 i 对维度对应的旋转角速度
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    # 位置序列 0..max_len-1
    t = torch.arange(max_len).float()
    # 外积得到每个 (位置, 维度对) 的角度 theta = pos * inv_freq
    freqs = torch.outer(t, inv_freq)           # (max_len, head_dim//2)
    # 复制一份拼接：前一半和后一半用相同角度，配合 rotate_half 实现二维旋转
    emb = torch.cat((freqs, freqs), dim=-1)    # (max_len, head_dim)
    return emb.cos(), emb.sin()                # 各 (max_len, head_dim)


def apply_rope(x, cos, sin):
    """RoPE 的核心：把 q 或 k 的相邻两维当作二维向量做旋转。

    args:
        x: (B, H, T, D) 的 query 或 key
        cos/sin: (T, D)

    原理：对第 i 对维度 (x1, x2)，旋转角为 pos*theta_i：
        x1' = x1*cos - x2*sin
        x2' = x2*cos + x1*sin
    写成整体形式就是 x*cos + rotate_half(x)*sin。
    两个 token 的 q·k 内积只依赖它们的相对距离，因此 RoPE 天然具备相对位置性质。
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    # rotate_half: (x1, x2) -> (-x2, x1)
    rotated = torch.cat((-x2, x1), dim=-1)     # rotate_half
    return x * cos + rotated * sin


def get_alibi_slopes(n_head: int):
    """ALiBi 论文官方的斜率构造（8 头时为 0.5, 0.25, 0.125, ...）。

    ALiBi 不给位置加 embedding，而是直接在注意力分数上加
        bias[h, i, j] = -slope[h] * (i - j)      (i >= j 时)
    即"距离越远惩罚越大"，每个头用不同斜率控制衰减速度。
    """

    def slopes_power_of_2(n):
        # 几何级数：start, start*ratio, start*ratio^2, ... 共 n 项
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * ratio ** i for i in range(n)]

    # 头数是 2 的幂时直接构造
    if math.log2(n_head).is_integer():
        return slopes_power_of_2(n_head)
    # 否则：取不超过 n_head 的最近 2 的幂，补齐剩余头数
    closest = 2 ** math.floor(math.log2(n_head))
    return slopes_power_of_2(closest) + get_alibi_slopes(2 * closest)[0::2][: n_head - closest]


class CausalSelfAttention(nn.Module):
    """因果自注意力，支持 GQA/MQA、RoPE、ALiBi 与 KV cache。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        # 两个整除约束：头维度必须整除 d_model；Q 头数必须是 KV 头数的整数倍
        assert cfg.d_model % cfg.n_head == 0, "d_model 必须能被 n_head 整除"
        assert cfg.n_head % cfg.n_kv_head == 0, "n_head 必须能被 n_kv_head 整除"
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.attn_dropout = cfg.dropout

        # Q 投影输出整个 d_model；K/V 只输出 n_kv_head * head_dim（GQA/MQA 省参数与 KV cache）
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        # 输出投影把多头结果拼回 d_model（名字以 o_proj 结尾，可被残差缩放初始化捕获）
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, rope=None, slopes=None, past_len=0, past_kv=None):
        """
        Args:
            x:        (B, T, C) 输入隐藏状态
            rope:     (cos, sin) 元组，仅 pos_encoding == "rope" 时非 None
            slopes:   ALiBi 斜率 (n_head,)，仅 pos_encoding == "alibi" 时非 None
            past_len: 已缓存的 token 数；推理时用于给新 token 分配正确的位置
            past_kv:  (past_k, past_v) 缓存，形状 (B, n_kv_head, past_len, head_dim)

        Returns:
            (注意力输出 (B, T, C), 含当前步 K/V 的 present 缓存)
        """
        B, T, C = x.shape

        # 线性投影 + 拆头：[B,T,H,D] -> [B,H,T,D]，把"序列长度"和"头数"换到合适的位置做批量矩阵乘
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)      # (B,H,T,D)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)   # (B,KV,T,D)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # ---------- 位置编码：注入方式一（作用在 Q/K 上）---------- #
        if rope is not None:
            cos, sin = rope
            # 按当前位置切片，只取本段需要的位置（推理时 past_len 可能非 0）
            cos = cos[past_len: past_len + T].to(q.dtype)
            sin = sin[past_len: past_len + T].to(q.dtype)
            q = apply_rope(q, cos, sin)
            # 位置只应影响"匹配程度"，所以只旋转 Q 和 K，不动 V
            k = apply_rope(k, cos, sin)

        # ---------- KV cache：把历史 K/V 拼到当前这段前面 ---------- #
        if past_kv is not None:            # KV cache：拼接历史
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)  # 沿时间维拼接 -> (B,KV,past_len+T,D)
            v = torch.cat([pv, v], dim=2)
        present = (k, v)                   # 本步完整的 K/V，供下一步复用

        # ---------- GQA/MQA：把 KV 头复制到与 Q 头数一致 ---------- #
        n_rep = self.n_head // self.n_kv_head
        if n_rep > 1:                      # GQA/MQA：KV 头复制给每个 query 头
            # repeat_interleave 保证同一组 Q 头共享同一个 KV 头（注意不是 repeat）
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        # ---------- 注意力打分 ---------- #
        T_k = k.size(2)                    # key 的总长度（可能包含 cache）
        # scaled dot-product：(B,H,T,D) @ (B,H,D,Tk) -> (B,H,T,Tk)，除 sqrt(D) 防点积过大导致 softmax 饱和
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B,H,T,Tk)

        # ---------- 因果掩码：query 位置只能看到 <= 自己的 key 位置（含 cache 偏移）---------- #
        # q_pos 用绝对位置（含 past_len 偏移），k_pos 是 cache 内的下标 0..Tk-1
        q_pos = torch.arange(past_len, past_len + T, device=x.device)
        k_pos = torch.arange(T_k, device=x.device)
        mask = q_pos[:, None] >= k_pos[None, :]                      # (T, Tk)
        # 未来位置置 -inf，softmax 后权重恰好为 0
        att = att.masked_fill(~mask, float("-inf"))

        # ---------- 位置编码：注入方式二（ALiBi，加在 softmax 前的分数上）---------- #
        if slopes is not None:             # ALiBi：按距离线性惩罚，加在 softmax 前
            # distance = k_pos - q_pos >= 0；每个头用不同斜率，越远惩罚越重
            bias = slopes.view(-1, 1, 1) * (k_pos.float()[None, None, :] - q_pos.float()[None, :, None])
            att = att + bias.unsqueeze(0).to(att.dtype)

        # softmax 在 float32 下做，保证数值稳定；之后再转回原精度和 dropout
        att = F.softmax(att.float(), dim=-1).to(att.dtype)
        att = F.dropout(att, p=self.attn_dropout, training=self.training)

        # 加权求和： (B,H,T,Tk) @ (B,H,Tk,D) -> (B,H,T,D)，再拼回 (B,T,C)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.resid_dropout(self.o_proj(y)), present


class MLP(nn.Module):
    """前馈网络：gelu 版是两层线性 + GELU；swiglu 版是门控结构。

    参数量对齐：SwiGLU 有三块矩阵，所以隐藏维取约 8/3*d_model 并向上取整到 64 的倍数，
    使总参数量与 4*d_model 的 GELU 版接近，保证消融公平。
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.mlp == "swiglu":
            # ((8/3)*d + 63)//64*64：向上取整到 64 的倍数，对硬件友好
            hidden = ((8 * cfg.d_model // 3) + 63) // 64 * 64
            self.gate_proj = nn.Linear(cfg.d_model, hidden, bias=False)  # 门控支路
            self.up_proj = nn.Linear(cfg.d_model, hidden, bias=False)    # 值支路
        else:
            hidden = 4 * cfg.d_model                                   # 经典 FFN 扩张比 4
            self.c_fc = nn.Linear(cfg.d_model, hidden, bias=False)
        # 降回 d_model（名字以 c_proj 结尾，可被残差缩放初始化捕获）
        self.c_proj = nn.Linear(hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)
        self.swiglu = cfg.mlp == "swiglu"

    def forward(self, x):
        if self.swiglu:
            # 门控：silu(gate(x)) 逐元素乘 up(x)，silu 提供平滑门控
            x = self.c_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        else:
            x = self.c_proj(F.gelu(self.c_fc(x)))
        return self.dropout(x)


class Block(nn.Module):
    """一个 Transformer Block：Attention 子层 + MLP 子层，各自带残差连接。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.pre_ln = cfg.pre_ln
        # 两个子层各自一个独立的归一化层（参数不共享）
        self.ln1 = make_norm(cfg)
        self.ln2 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, rope=None, slopes=None, past_len=0, past_kv=None):
        if self.pre_ln:
            # Pre-LN：x + SubLayer(LN(x))，梯度沿残差"高速公路"直达输入，深层也好训
            a, present = self.attn(self.ln1(x), rope, slopes, past_len, past_kv)
            x = x + a
            x = x + self.mlp(self.ln2(x))
        else:                              # Post-LN：先残差再归一化（更难训，这正是消融点）
            # Post-LN：LN(x + SubLayer(x))，原论文结构；深层需 warmup 和小学习率否则易崩
            a, present = self.attn(x, rope, slopes, past_len, past_kv)
            x = self.ln1(x + a)
            x = self.ln2(x + self.mlp(x))
        return x, present


class GPT(nn.Module):
    """decoder-only Transformer 主体：token 嵌入 -> N 个 Block -> 末层归一化 -> 词表输出头。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.pos_encoding = cfg.pos_encoding

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = None            # learned 时在主干初始化之后再创建（见下）
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_norm(cfg)     # 输出前的最终归一化
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            # 权重共享：输出层直接用嵌入矩阵，省 vocab*d_model 个参数。
            # 注意这是同一个 Parameter 对象，优化器只需更新一份。
            self.head.weight = self.tok_emb.weight

        # ---------- 预计算位置编码所需的常量表（作为 buffer，不参与优化）---------- #
        if cfg.pos_encoding == "rope":
            # 每个头维度独立旋转；persistent=False 表示不写进 state_dict，
            # 因为它纯由配置决定，加载权重时可以随时重算。
            cos, sin = precompute_rope(cfg.d_model // cfg.n_head, cfg.max_pos)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        if cfg.pos_encoding == "alibi":
            slopes = torch.tensor(get_alibi_slopes(cfg.n_head), dtype=torch.float32)
            self.register_buffer("alibi_slopes", slopes, persistent=False)

        # ---------- 权重初始化 ---------- #
        self.apply(self._init_weights)
        # 输出投影缩小初始化，稳定深层残差流（nanoGPT 惯例）
        # 原理：每个 Block 的输出直接叠加到残差流上，N 层叠加后方差会累积；
        # 乘以 1/sqrt(2*n_layer) 让各层贡献大致均衡，避免深层激活爆炸。
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        # learned 位置编码放在主干之后初始化：保证同 seed 下 learned/rope/alibi
        # 的主干初始权重完全一致（否则 learned 会多消耗一段随机数，破坏公平比较）
        if cfg.pos_encoding == "learned":
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)  # learned 只能覆盖训练长度
            nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    @staticmethod
    def _init_weights(m):
        """nanoGPT 风格的初始化：线性层/嵌入 N(0, 0.02)，bias 置零。"""
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, past_kv=None):
        """
        Args:
            idx:     (B, T) 的 token id；推理且带 cache 时 T 通常为 1
            targets: (B, T) 的监督标签（预训练中等于 idx 右移一位）
            past_kv: 每层的历史 K/V 列表，用于增量解码

        Returns:
            logits: 有 targets 时为 (B, T, vocab)；否则只算最后一个位置 (B, 1, vocab)
            loss:   targets 为 None 时为 None
            presents: 每层更新后的 K/V，可用于下一步解码
        """
        B, T = idx.shape
        # cache 存在时，past_len 决定新 token 的绝对位置；列表首元素是第 0 层，其 K 的第 2 维即历史长度
        past_len = past_kv[0][0].size(2) if past_kv is not None else 0
        # learned 位置编码最多到 block_size；rope/alibi 可外推到 max_pos
        limit = self.cfg.block_size if self.pos_encoding == "learned" else self.cfg.max_pos
        assert past_len + T <= limit, (
            f"请求位置 {past_len + T} 超出上限 {limit}"
            + ("（learned 位置编码无法外推，这正是你要观察的现象）" if self.pos_encoding == "learned" else "")
        )

        # 词嵌入：(B,T) -> (B,T,C)
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            # 逐位置相加绝对位置嵌入（与 token 嵌入同 shape，直接广播加）
            pos = torch.arange(past_len, past_len + T, device=idx.device)
            x = x + self.pos_emb(pos)[None, :, :]

        # 只把相关的位置信息传下去：rope/alibi 二选一，其余为 None
        rope = (self.rope_cos, self.rope_sin) if self.pos_encoding == "rope" else None
        slopes = self.alibi_slopes if self.pos_encoding == "alibi" else None

        presents = []
        # 逐层前向；若带 cache，则为每层取出对应的历史 K/V
        for i, block in enumerate(self.blocks):
            pkv = past_kv[i] if past_kv is not None else None
            x, present = block(x, rope, slopes, past_len, pkv)
            presents.append(present)
        x = self.ln_f(x)

        if targets is not None:
            # 训练：全序列 logits，展平后逐 token 算交叉熵（内部已做 log_softmax，数值稳定）
            logits = self.head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        else:                              # 生成时只需要最后一个位置
            # 只对最后一个时间步投影，省掉无用的计算
            logits = self.head(x[:, -1:, :])
            loss = None
        return logits, loss, presents

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, use_cache=True):
        """自回归生成。use_cache=True：首步喂全部 prompt，之后每步只喂 1 个 token（KV cache）；
        use_cache=False：每步重算全序列——用于测速对比与正确性验证。

        Args:
            idx: (B, T) prompt token id
            max_new_tokens: 新生成 token 数
            temperature: 温度，>1 更随机，<1 更确定
            top_k: 只从概率最高的 k 个候选中采样；为 0/None 则不过滤
            use_cache: 是否启用 KV cache
        """
        self.eval()
        past, cur = None, idx
        for _ in range(max_new_tokens):
            if use_cache:
                # 首步 cur=完整 prompt；之后 cur=1 个新 token，历史由 past 提供
                logits, _, past = self(cur, past_kv=past)
            else:
                # 每步重算整段序列，复杂度 O(T^2) 每步，仅用于对照
                logits, _, _ = self(idx)
            # 温度缩放；温度趋近 0 时用 1e-5 兜底，避免除零
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k and top_k < logits.size(-1):
                # 取第 k 大的值作为阈值，低于阈值的 logit 置 -inf（softmax 后为 0）
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            # 从 softmax 分布采样下一个 token，保持随机多样性
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
            cur = nxt                      # 下一步只喂新 token（KV cache 的意义所在）
        return idx

    def num_params(self, non_embedding: bool = True):
        """统计参数量。non_embedding=True 时扣除词嵌入（以及 learned 位置嵌入），
        只报告"非嵌入参数"，便于和其他模型横向比较。"""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.pos_emb is not None:
            n -= self.pos_emb.weight.numel()
        if non_embedding:                  # 词嵌入 tied 到输出层，单独减去
            # tie_weights=True：head 与 tok_emb 是同一个 Parameter，上面只计了一次，扣一次即可。
            # tie_weights=False：这里只扣嵌入、输出头仍留在计数里，属常见的统计惯例。
            n -= self.tok_emb.weight.numel()
        return n

    def config_dict(self):
        """返回配置字典，方便写入实验日志 / 检查点元数据。"""
        return asdict(self.cfg)
