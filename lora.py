"""LoRA：低秩适配。Day 9 用。约 50 行——面试要求能徒手写出来的量级。

原理：微调时权重更新量 ΔW 近似低秩，用 ΔW = B·A 分解（A: rank×in，B: out×rank），
冻结 base 权重，只训 A/B。B 初始化为 0，保证训练起点 = 原模型。
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))  # 零初始化
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling


def apply_lora(model: nn.Module, rank: int = 16, alpha: int = 32,
               targets=("q_proj", "k_proj", "v_proj", "o_proj")) -> int:
    """把模型中名字命中 targets 的 nn.Linear 换成 LoRALinear，返回替换数量。"""
    count = 0

    def _replace(parent):
        nonlocal count
        for name, child in parent.named_children():
            if isinstance(child, nn.Linear) and name in targets:
                setattr(parent, name, LoRALinear(child, rank, alpha))
                count += 1
            else:
                _replace(child)

    _replace(model)
    print(f"[lora] 替换了 {count} 个 Linear（rank={rank}, alpha={alpha}）")
    return count


def freeze_non_lora(model: nn.Module):
    """冻结除 LoRA A/B 之外的全部参数。"""
    n = 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
            n += p.numel()
        else:
            p.requires_grad = False
    print(f"[lora] 可训练参数 {n / 1e6:.3f}M")


def load_model_from_ckpt(path: str):
    """统一加载入口：自动处理 LoRA ckpt（先替换 q/k/v/o 再 load，否则 strict=True 会报
    missing/unexpected keys）。返回 (model, ckpt_dict)。sample / eval / bench 共用。"""
    from model import GPT, GPTConfig
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["cfg"])
    model = GPT(cfg)
    rank = ckpt.get("lora_rank", 0)
    if rank:
        apply_lora(model, rank=rank, alpha=ckpt.get("lora_alpha", 32))
    model.load_state_dict(ckpt["model"], strict=True)
    return model, ckpt
