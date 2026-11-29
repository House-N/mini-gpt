"""训练入口。示例：

  python train.py --pos_encoding rope --seed 1 --out_dir runs/rope_s1
  python train.py --pos_encoding alibi --seed 1 --out_dir runs/alibi_s1
  python train.py --pos_encoding rope --n_kv_head 4 --out_dir runs/gqa_s1
  python train.py --init_from runs/rope_s1/ckpt.pt --lora_rank 16 --out_dir runs/lora_r16
  python train.py --out_dir runs/rope_s1 --resume runs/rope_s1/last.pt   # 断点续训
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch

from data import prepare_data, get_batch
from lora import apply_lora, freeze_non_lora
from model import GPT, GPTConfig


def parse_args():
    p = argparse.ArgumentParser()
    # 实验变量
    p.add_argument("--pos_encoding", default="rope", choices=["learned", "rope", "alibi", "none"])
    p.add_argument("--norm", default="rms", choices=["rms", "ln"])
    p.add_argument("--post_ln", action="store_true", help="使用 Post-LN（默认 Pre-LN）")
    p.add_argument("--n_kv_head", type=int, default=8, help="=8 为 MHA，=4 为 GQA，=1 为 MQA")
    p.add_argument("--mlp", default="gelu", choices=["gelu", "swiglu"])
    p.add_argument("--seed", type=int, default=1)
    # 模型规模
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--block_size", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.0)
    # 训练
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=32, help="有效 batch（优化器视角）")
    p.add_argument("--micro_batch", type=int, default=0,
                   help="梯度累积的 micro batch，0=不启用。显存不够时设 16："
                        "每次只前向 16、累积 batch_size/micro_batch 次再更新，数学上等价于有效 batch 32")
    p.add_argument("--lr", type=float, default=None, help="默认 6e-4；LoRA 微调默认 1e-3")
    p.add_argument("--warmup", type=int, default=None, help="默认 500；LoRA 微调默认 50")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=0.1)
    # 数据 / 输出
    p.add_argument("--data_dir", default="data")
    p.add_argument("--max_train_bytes", type=int, default=900_000_000)
    p.add_argument("--out_dir", default="runs/run01")
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_iters", type=int, default=200)
    p.add_argument("--log_every", type=int, default=20)
    # LoRA 微调 / 断点续训
    p.add_argument("--init_from", default="", help="从某 ckpt.pt 初始化（LoRA 微调用）")
    p.add_argument("--lora_rank", type=int, default=0, help=">0 时给 q/k/v/o 加 LoRA")
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--resume", default="",
                   help="从 last.pt 断点续训（恢复模型/优化器/调度进度/随机数状态）")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_lr(it: int, base_lr: float, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if it < warmup:
        return base_lr * (it + 1) / warmup
    if it >= total:
        return base_lr * min_ratio
    t = (it - warmup) / max(total - warmup, 1)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def estimate_loss(model, args, device, dtype_ctx, eval_batch):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(split, eval_batch, args.block_size, args.data_dir, device)
            with dtype_ctx():
                _, loss, _ = model(x, targets=y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    prepare_data(args.data_dir, args.max_train_bytes)

    # 模型：全新训练 / 从 ckpt 初始化（LoRA）/ 断点续训（--resume）
    start_step, ckpt = 0, None
    if args.init_from or args.resume:
        path = args.resume or args.init_from
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = GPTConfig(**ckpt["cfg"])
        cfg.dropout = args.dropout
        print(f"[init] 从 {path} 加载（step={ckpt.get('step')}）")
    else:
        cfg = GPTConfig(
            n_layer=args.n_layer, n_head=args.n_head, d_model=args.d_model,
            block_size=args.block_size, dropout=args.dropout,
            pos_encoding=args.pos_encoding, norm=args.norm, pre_ln=not args.post_ln,
            n_kv_head=args.n_kv_head, mlp=args.mlp,
        )
    # init_from/resume 时以 ckpt 里的 block_size 为准：
    # 否则 ckpt 训练时用的长度与 args 默认值不一致，get_batch 会切出越界的序列
    args.block_size = cfg.block_size
    model = GPT(cfg)
    # LoRA：命令行显式给 rank 优先；续训旧 LoRA ckpt 时自动沿用 ckpt 里的 rank
    lora_rank = args.lora_rank or (ckpt or {}).get("lora_rank", 0)
    lora_alpha = args.lora_alpha if args.lora_rank else (ckpt or {}).get("lora_alpha", args.lora_alpha)
    is_lora = lora_rank > 0
    # 注意顺序：ckpt 里没有 LoRA 权重时（init_from 普通 ckpt 做 LoRA 微调），
    # 必须先加载 base 权重再包 LoRA——否则键名对不上（q_proj.weight vs q_proj.base.weight），
    # strict=True 会直接报 missing/unexpected keys。
    sd_has_lora = ckpt is not None and any("lora_" in k for k in ckpt["model"])
    if is_lora and ckpt is not None and not sd_has_lora:
        model.load_state_dict(ckpt["model"], strict=True)
        apply_lora(model, rank=lora_rank, alpha=lora_alpha)
        freeze_non_lora(model)
    else:
        if is_lora:
            apply_lora(model, rank=lora_rank, alpha=lora_alpha)
            freeze_non_lora(model)
        if ckpt is not None:
            model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)

    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] pos={cfg.pos_encoding} norm={cfg.norm} pre_ln={cfg.pre_ln} "
          f"n_kv_head={cfg.n_kv_head} mlp={cfg.mlp}")
    print(f"[model] 总参数 {n_all / 1e6:.1f}M，本次可训练 {n_train / 1e6:.2f}M"
          + ("（LoRA 微调）" if is_lora else ""))

    # LoRA 微调默认更小 warmup / 更大 lr（命令行显式传参可覆盖）
    # 注意必须先算出来再建优化器：args.lr 默认是 None，直接传给 AdamW 会 TypeError
    base_lr = args.lr if args.lr is not None else (1e-3 if is_lora else 6e-4)
    warmup = args.warmup if args.warmup is not None else (50 if is_lora else 500)

    # 优化器：2 维以上主干参数加 weight decay；LoRA 的 A/B 和 1 维参数不加
    # （对 LoRA 参数做 weight decay 会持续把 B 往 0 压，非标准做法）
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name or p.dim() < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=base_lr, betas=(0.9, 0.95), eps=1e-8)

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    # 注意这里必须是工厂函数：autocast 实例本身可直接 with，但 dtype_ctx() 这种
    # “调用”写法会被当成装饰器而报 missing argument
    dtype_ctx = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if use_bf16 \
        else (lambda: torch.autocast(device_type="cpu", enabled=False))
    print(f"[train] device={device} dtype={'bf16' if use_bf16 else 'fp32'}")

    # 断点续训：恢复优化器与全部随机数状态，保证续跑的数据流与不间断跑一致
    best_val = float("inf")
    if args.resume:
        start_step = ckpt["step"]
        opt.load_state_dict(ckpt["optim"])
        torch.set_rng_state(ckpt["rng"])
        if "rng_np" in ckpt:
            np.random.set_state(ckpt["rng_np"])
        if "rng_py" in ckpt:
            random.setstate(ckpt["rng_py"])
        if device.startswith("cuda") and ckpt.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        best_val = ckpt.get("best_val", ckpt.get("val_loss", float("inf")))
        print(f"[resume] 从 step {start_step} 续训，best_val={best_val:.4f}")

    csv_path = os.path.join(args.out_dir, "metrics.csv")
    if start_step == 0:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "train_loss", "val_loss", "val_ppl", "lr", "tok_per_sec", "elapsed_min"])
        # 轻量配置随实验落盘：只下载 csv/png（不下几百 MB 权重）时，
        # collect_results.py 也能从这里读出 config 列
        with open(os.path.join(args.out_dir, "config.json"), "w") as jf:
            json.dump(model.config_dict(), jf, ensure_ascii=False, indent=2)

    tokens_per_step = args.batch_size * args.block_size
    # 梯度累积：micro_batch × accum 步 == 有效 batch_size（数学等价，显存减半）
    accum = max(1, args.batch_size // args.micro_batch) if args.micro_batch else 1
    micro_bs = args.batch_size // accum
    eval_batch = micro_bs if accum > 1 else args.batch_size
    if accum > 1:
        print(f"[train] 梯度累积：micro_batch={micro_bs} × {accum} 次 = 有效 batch {args.batch_size}")
    t0, running, n_since_log = time.time(), 0.0, 0

    for step in range(start_step, args.steps):
        lr = get_lr(step, base_lr, warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr

        ts = time.time()
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y = get_batch("train", micro_bs, args.block_size, args.data_dir, device)
            with dtype_ctx():
                _, loss, _ = model(x, targets=y)
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
        opt.step()
        running += loss.item()
        n_since_log += 1

        if step % args.log_every == 0 or step == args.steps - 1:
            dt = time.time() - ts
            print(f"step {step:5d}/{args.steps} | loss {running / n_since_log:.4f} "
                  f"| lr {lr:.2e} | {tokens_per_step / dt:,.0f} tok/s")
            running, n_since_log = 0.0, 0

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            losses = estimate_loss(model, args, device, dtype_ctx, eval_batch)
            val_ppl = math.exp(min(losses["val"], 20))
            elapsed = (time.time() - t0) / 60
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([step + 1, f"{losses['train']:.4f}", f"{losses['val']:.4f}",
                                        f"{val_ppl:.2f}", f"{lr:.2e}", "", f"{elapsed:.1f}"])
            print(f"[eval] step {step + 1}: train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| val ppl {val_ppl:.2f} | {elapsed:.1f} min")
            # ckpt 存两份：last.pt（断点续训，含优化器/RNG）与 ckpt.pt（历史最优，sample/eval 用）
            state = {"model": model.state_dict(), "cfg": model.config_dict(),
                     "step": step + 1, "val_loss": losses["val"], "seed": args.seed,
                     "lora_rank": lora_rank, "lora_alpha": lora_alpha, "best_val": best_val,
                     "optim": opt.state_dict(),
                     "rng": torch.get_rng_state(), "rng_np": np.random.get_state(),
                     "rng_py": random.getstate()}
            if device.startswith("cuda"):
                state["rng_cuda"] = torch.cuda.get_rng_state_all()
            torch.save(state, os.path.join(args.out_dir, "last.pt"))
            if losses["val"] < best_val:
                torch.save(state, os.path.join(args.out_dir, "ckpt.pt"))
                best_val = losses["val"]

    print(f"[done] 指标在 {csv_path}；最优权重 {os.path.join(args.out_dir, 'ckpt.pt')}；"
          f"断点 {os.path.join(args.out_dir, 'last.pt')}（续训：--resume 该路径）")


if __name__ == "__main__":
    main()
