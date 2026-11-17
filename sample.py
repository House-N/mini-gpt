"""加载 checkpoint 生成文本（带 KV cache）。

  python sample.py --ckpt runs/rope_s1/ckpt.pt --prompt "Once upon a time"
"""
import argparse
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch

from lora import load_model_from_ckpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt", default="Once upon a time,")
    p.add_argument("--max_new_tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    args = p.parse_args()

    model, ckpt = load_model_from_ckpt(args.ckpt)   # 自动兼容 LoRA ckpt
    cfg = model.cfg
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    print(f"[load] {args.ckpt}（step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f}, "
          f"pos={cfg.pos_encoding}）")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    ids = torch.tensor([tok(args.prompt)["input_ids"]], device=device)
    if ids.numel() == 0:
        raise SystemExit("[sample] prompt 编码后为空，请换一个非空 prompt")
    limit = cfg.block_size if cfg.pos_encoding == "learned" else cfg.max_pos
    if ids.shape[1] + args.max_new_tokens > limit:
        raise SystemExit(f"[sample] prompt({ids.shape[1]}) + max_new_tokens({args.max_new_tokens}) "
                         f"超出 {cfg.pos_encoding} 位置编码上限 {limit}，请调小 --max_new_tokens")
    out = model.generate(ids, args.max_new_tokens, args.temperature, args.top_k)
    print("=" * 60)
    print(tok.decode(out[0].tolist()))
    print("=" * 60)


if __name__ == "__main__":
    main()
