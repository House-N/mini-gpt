"""外推实验（Day 11-12，全项目的记忆点）：

模型只在 512 长度上训练，然后测更长上下文上的 perplexity。
RoPE 应该在超出训练长度后断崖式退化，ALiBi 平缓退化，learned 直接报错（无法外推）。

  python eval_extrapolation.py --ckpt runs/rope_s1/ckpt.pt --lengths 512,768,1024,1536,2048
  python eval_extrapolation.py --ckpt runs/alibi_s1/ckpt.pt --lengths 512,768,1024,1536,2048
"""
import argparse
import csv
import math
import os

import numpy as np
import torch

from lora import load_model_from_ckpt


@torch.no_grad()
def eval_ppl_at_length(model, data, length, batch_size, iters, device, autocast_ctx):
    """在给定序列长度上测 val loss → ppl。"""
    losses = torch.zeros(iters)
    for k in range(iters):
        ix = torch.randint(len(data) - length - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + length].astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + length].astype(np.int64)) for i in ix]).to(device)
        with autocast_ctx():
            _, loss, _ = model(x, targets=y)
        losses[k] = loss.item()
    return math.exp(min(losses.mean().item(), 20))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--lengths", default="512,768,1024,1536,2048")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--data_dir", default="data")
    args = p.parse_args()
    lengths = [int(s) for s in args.lengths.split(",")]

    model, ckpt = load_model_from_ckpt(args.ckpt)   # 自动兼容 LoRA ckpt
    cfg = model.cfg
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    print(f"[load] {args.ckpt}（pos={cfg.pos_encoding}，训练长度 {cfg.block_size}）")

    val_bin = os.path.join(args.data_dir, "val.bin")
    if not os.path.exists(val_bin):
        raise SystemExit(f"[eval] 找不到 {val_bin}，先跑一次 train.py 让它自动下载数据")
    data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    # 同 train.py：必须是工厂函数，autocast 实例不能被“调用”
    autocast_ctx = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if use_bf16 \
        else (lambda: torch.autocast(device_type="cpu", enabled=False))

    rows = []
    for L in lengths:
        if cfg.pos_encoding == "learned" and L > cfg.block_size:
            print(f"length {L}: SKIP（learned 位置编码没有 {L} 位置的向量——这就是它不能外推）")
            rows.append((L, None))
            continue
        # 长序列按 token 总量守恒降 batch：attn 矩阵 ~ L²，2048 长度不降 batch 会 OOM
        bs = max(1, (args.batch_size * cfg.block_size) // L)
        ppl = eval_ppl_at_length(model, data, L, bs, args.eval_iters, device, autocast_ctx)
        flag = "  <-- 超出训练长度" if L > cfg.block_size else ""
        print(f"length {L:5d}: ppl = {ppl:.2f}{flag}")
        rows.append((L, ppl))

    out_csv = os.path.splitext(args.ckpt)[0] + "_extrapolation.csv"
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[done] 结果已存 {out_csv}")
    print("[hint] 多个位置编码的曲线合并对比：python plot_extrapolation.py")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [r[0] for r in rows if r[1] is not None]
        ys = [r[1] for r in rows if r[1] is not None]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, ys, marker="o")
        plt.axvline(cfg.block_size, color="gray", linestyle="--", linewidth=1,
                    label=f"train length = {cfg.block_size}")
        plt.yscale("log")
        plt.xlabel("context length")
        plt.ylabel("validation perplexity (log scale)")
        plt.title(f"Length extrapolation: {cfg.pos_encoding}")
        plt.legend()
        plt.tight_layout()
        out_png = os.path.splitext(args.ckpt)[0] + "_extrapolation.png"
        plt.savefig(out_png, dpi=150)
        print(f"[done] 曲线图已存 {out_png}")
    except ImportError:
        print("[plot] 未安装 matplotlib，跳过画图（pip install matplotlib）")


if __name__ == "__main__":
    main()
