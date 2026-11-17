"""对比有无 KV cache 的 decode 速度（计划 Day 9 交付物）。

  python bench_kv_cache.py --ckpt runs/rope_s1/ckpt.pt
  python bench_kv_cache.py --ckpt runs/rope_s1/ckpt.pt --prompt_len 256 --n_new 256

面试问"KV cache 到底省了什么"时，报这组自己测的数字。
"""
import argparse
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import time

import torch

from lora import load_model_from_ckpt


@torch.no_grad()
def bench(model, prompt_len, n_new, use_cache, device, vocab_size):
    torch.manual_seed(0)
    idx = torch.randint(0, vocab_size, (1, prompt_len), device=device)
    model.generate(idx, 8, use_cache=use_cache)          # warmup
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    model.generate(idx, n_new, use_cache=use_cache)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.time() - t0
    return n_new / dt, dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt_len", type=int, default=256)
    p.add_argument("--n_new", type=int, default=256)
    args = p.parse_args()

    model, ckpt = load_model_from_ckpt(args.ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    print(f"[bench] {args.ckpt}（pos={model.cfg.pos_encoding}, kv_heads={model.cfg.n_kv_head}）")
    print(f"[bench] device={device}, prompt_len={args.prompt_len}, n_new={args.n_new}")

    tps_nc, dt_nc = bench(model, args.prompt_len, args.n_new, False, device, model.cfg.vocab_size)
    tps_c, dt_c = bench(model, args.prompt_len, args.n_new, True, device, model.cfg.vocab_size)
    print(f"\n无 cache：{tps_nc:8.1f} tok/s（{dt_nc:.1f}s）")
    print(f"有 cache：{tps_c:8.1f} tok/s（{dt_c:.1f}s）")
    print(f"加速比  ：{tps_c / tps_nc:8.1f}x")
    print("[note] 序列越长加速越明显（无 cache 每步重算全前文，复杂度 O(T²)）")


if __name__ == "__main__":
    main()
