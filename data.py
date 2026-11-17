"""数据：下载 TinyStories → GPT-2 tokenizer → 存成 uint16 二进制 → 随机采样 batch。

国内环境注意：本文件在 import transformers 之前自动设置 HF 镜像（hf-mirror.com），
AutoDL / 本地都不需要额外配置代理。
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import time

import numpy as np
import torch

DATA_DIR_DEFAULT = "data"
_BASE = "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main"
_URLS = {
    "train": f"{_BASE}/TinyStories-train.txt",
    "val": f"{_BASE}/TinyStories-valid.txt",
}

_cache = {}  # (split, data_dir) -> np.memmap


def _download(url: str, path: str, max_bytes: int | None = None, retries: int = 10):
    """带自动重试 + Range 断点续传的下载：弱网环境连接随时会断，
    每次中断后从 .tmp 已有字节处继续，重试 retries 次仍失败才报错。"""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        if max_bytes is None or os.path.getsize(path) >= max_bytes:
            return
    import requests
    print(f"[data] 下载 {url}")
    tmp = path + ".tmp"
    for attempt in range(1, retries + 1):
        done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if max_bytes is not None and done >= max_bytes:
            break
        try:
            r = requests.get(url, stream=True, timeout=60,
                             headers={"Range": f"bytes={done}-"} if done else None)
            with r:
                if done and r.status_code != 206:      # 服务器不支持续传，从头下载
                    done = 0
                r.raise_for_status()
                with open(tmp, "ab" if done else "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if done % (50 << 20) < (1 << 20):
                            print(f"[data]   已下载 {done / 1e6:.0f} MB")
                        if max_bytes is not None and done >= max_bytes:
                            break
            if max_bytes is None or done >= max_bytes:
                break
        except requests.RequestException as e:
            left = "" if max_bytes is None else f"/{max_bytes / 1e6:.0f}MB"
            print(f"[data] 连接中断（{e.__class__.__name__}，已缓存 {done / 1e6:.0f}MB{left}），"
                  f"5 秒后第 {attempt + 1}/{retries} 次续传…")
            time.sleep(5)
    else:
        raise RuntimeError(f"[data] 下载失败：重试 {retries} 次仍未完成 {url}")
    os.replace(tmp, path)
    print(f"[data] 完成：{path} ({os.path.getsize(path) / 1e6:.0f} MB)")


def _tokenize_file(txt_path: str, out_path: str, tokenizer, max_bytes: int | None):
    # 缓存校验：源 txt 的字节数与上次编码时一致才复用。
    # 否则（先用 100MB 跑 smoke、再跑 900MB 正式训练）会静默沿用小语料，
    # 导致"同 token 预算"的公平比较全部失效——这是最难查的一类坑。
    meta_path = out_path + ".meta"
    txt_size = os.path.getsize(txt_path)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0 and os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            if meta.get("txt_size") == txt_size and meta.get("max_bytes") == max_bytes:
                return
            print(f"[data] {out_path} 与当前语料不匹配"
                  f"（旧 txt {meta.get('txt_size') / 1e6:.0f}MB/max={meta.get('max_bytes')}，"
                  f"新 txt {txt_size / 1e6:.0f}MB/max={max_bytes}），重新编码")
        except Exception:
            pass
    arrays = []
    done = 0
    with open(txt_path, "rb") as f:
        while True:
            chunk = f.read(16 << 20)  # 16MB 一块
            if not chunk:
                break
            done += len(chunk)
            text = chunk.decode("utf-8", errors="ignore")
            ids = tokenizer(text)["input_ids"]
            arrays.append(np.asarray(ids, dtype=np.uint16))
            print(f"[data] 已编码 {done / 1e6:.0f} MB -> {sum(a.size for a in arrays) / 1e6:.0f} tokens")
            if max_bytes is not None and done >= max_bytes:
                break
    data = np.concatenate(arrays)
    data.tofile(out_path)
    with open(meta_path, "w") as f:
        json.dump({"txt_size": txt_size, "max_bytes": max_bytes,
                   "tokenizer": tokenizer.name_or_path}, f)
    print(f"[data] {out_path}: {data.size / 1e6:.1f}M tokens")


def prepare_data(data_dir: str = DATA_DIR_DEFAULT, max_train_bytes: int = 900_000_000):
    """下载并编码数据。max_train_bytes 控制训练集用量，先跑冒烟测试时可调小。"""
    os.makedirs(data_dir, exist_ok=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    _download(_URLS["val"], os.path.join(data_dir, "tinystories_valid.txt"), max_bytes=None)
    _download(_URLS["train"], os.path.join(data_dir, "tinystories_train.txt"), max_bytes=max_train_bytes)
    _tokenize_file(os.path.join(data_dir, "tinystories_valid.txt"),
                   os.path.join(data_dir, "val.bin"), tokenizer, max_bytes=None)
    _tokenize_file(os.path.join(data_dir, "tinystories_train.txt"),
                   os.path.join(data_dir, "train.bin"), tokenizer, max_bytes=max_train_bytes)


def _load(split: str, data_dir: str) -> np.memmap:
    key = (split, data_dir)
    if key not in _cache:
        path = os.path.join(data_dir, f"{split}.bin")
        _cache[key] = np.memmap(path, dtype=np.uint16, mode="r")
    return _cache[key]


def get_batch(split: str, batch_size: int, block_size: int, data_dir: str, device: str):
    """随机采样 batch。x/y 错开一位，即 next-token prediction。"""
    data = _load(split, data_dir)
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device.startswith("cuda"):
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y
