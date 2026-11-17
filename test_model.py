"""正确性自测（对应计划 Day 3 验收：手写模块与参考行为输出等价）。

  python test_model.py

覆盖四个最容易写错的地方：
  1. 因果掩码：改动未来 token 不得影响历史位置的 logits
  2. KV cache：逐 token 喂（带 cache）与整段喂，末位 logits 一致
  3. RoPE 相对性：旋转后 q·k 只依赖相对距离，与绝对位置无关
  4. 生成一致性：use_cache=True/False 两条路径采样结果一致
不依赖 pytest，纯 assert，全过打印 ALL PASS。
"""
import torch

from model import GPT, GPTConfig, apply_rope, precompute_rope


def small_cfg(pos="rope", kv=4):
    return GPTConfig(vocab_size=128, n_layer=2, n_head=4, n_kv_head=kv,
                     d_model=64, block_size=32, max_pos=64, pos_encoding=pos)


def test_causal_mask():
    """改动位置 >= t 的 token，不得影响位置 < t 的 logits。"""
    for pos in ("rope", "alibi", "none", "learned"):
        torch.manual_seed(0)
        m = GPT(small_cfg(pos)).eval()
        x = torch.randint(0, 128, (2, 16))
        x2 = x.clone()
        x2[:, 8:] = (x2[:, 8:] + 7) % 128          # 篡改未来
        with torch.no_grad():
            l1, _, _ = m(x, targets=x)
            l2, _, _ = m(x2, targets=x2)
        d = (l1[:, :8] - l2[:, :8]).abs().max().item()
        assert d < 1e-4, f"causal mask 泄漏（{pos}）：max diff {d}"
    print("PASS causal mask（4 种位置编码均无未来信息泄漏）")


def test_kv_cache_equivalence():
    """逐 token 前传（KV cache）与整段前传，最后一个位置的 logits 应一致。"""
    combos = [("rope", 4), ("rope", 2), ("alibi", 4), ("alibi", 1),
              ("none", 4), ("learned", 4)]
    for pos, kv in combos:
        torch.manual_seed(0)
        m = GPT(small_cfg(pos, kv)).eval()
        x = torch.randint(0, 128, (2, 12))
        with torch.no_grad():
            full, _, _ = m(x, targets=x)           # 整段
            past = None
            for t in range(x.shape[1]):            # 逐 token
                lg, _, past = m(x[:, t:t + 1], past_kv=past)
        d = (full[:, -1, :] - lg[:, -1, :]).abs().max().item()
        assert d < 1e-4, f"KV cache 不等价（{pos}, kv={kv}）：max diff {d}"
    print("PASS KV cache 等价（含 GQA/MQA 的 cache 拼接与 mask 偏移）")


def test_rope_relative():
    """RoPE 后 q·k 内积只依赖相对位置（编码绝对位置则此性质不成立）。"""
    D = 16
    cos, sin = precompute_rope(D, 64)
    torch.manual_seed(0)
    q = torch.randn(1, 1, 1, D)
    k = torch.randn(1, 1, 1, D)
    dots = []
    for m in (0, 7, 30):                          # 不同的绝对起点，同样的相对距离 5
        qr = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
        kr = apply_rope(k, cos[m + 5:m + 6], sin[m + 5:m + 6])
        dots.append((qr * kr).sum().item())
    spread = max(dots) - min(dots)
    assert spread < 1e-4, f"RoPE 不满足相对性：spread {spread}"
    print("PASS RoPE 相对位置性质（q·k 与绝对位置无关）")


def test_generate_cache_consistency():
    """同 seed 下，use_cache=True / False 的采样序列应完全一致。"""
    torch.manual_seed(0)
    m = GPT(small_cfg("rope")).eval()
    idx = torch.randint(0, 128, (1, 8))
    torch.manual_seed(42)
    a = m.generate(idx, 16, temperature=1.0, top_k=0, use_cache=True)
    torch.manual_seed(42)
    b = m.generate(idx, 16, temperature=1.0, top_k=0, use_cache=False)
    assert torch.equal(a, b), "两条生成路径结果不一致"
    print("PASS generate 有/无 cache 路径一致")


if __name__ == "__main__":
    test_causal_mask()
    test_kv_cache_equivalence()
    test_rope_relative()
    test_generate_cache_consistency()
    print("\nALL PASS")
