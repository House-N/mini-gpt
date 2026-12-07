# mini-GPT

从零实现的小型 decoder-only GPT 训练与消融实验项目。模型结构、训练循环、KV cache、位置编码（RoPE / ALiBi / 可学习）、GQA 与 LoRA 均为手写实现，仅使用 GPT-2 tokenizer 与 TinyStories 语料，不依赖现成的 GPT 训练框架。

项目提供相同 token 预算下的可复现消融矩阵、长上下文外推评测、KV cache 解码基准与 LoRA 微调，并配套模型正确性自测与断点续训。

## 工作流程

```mermaid
flowchart LR
    A["TinyStories 语料"] --> B["data.py<br/>分词与编码缓存"]
    B --> C["train.py<br/>训练循环"]
    C --> D["checkpoint<br/>ckpt.pt / last.pt"]
    D --> E["sample.py<br/>KV cache 生成"]
    D --> F["bench_kv_cache.py<br/>解码吞吐对比"]
    D --> G["eval_extrapolation.py<br/>长上下文 ppl"]
    C --> H["run_ablation.py<br/>消融矩阵 / 断点续跑"]
    H --> I["collect_results.py<br/>跨种子汇总"]
    G --> J["plot_extrapolation.py<br/>外推曲线"]
```

`test_model.py` 在训练前验证因果掩码、KV cache 与全量前向等价、RoPE 相对性与生成一致性。训练循环将日志写入 CSV 并同时保存 `ckpt.pt` 与 `last.pt`，支持从断点恢复；消融矩阵可由 `run_ablation.py --resume` 续跑。

## 实验配置

| 项 | 取值 |
|---|---|
| 模型 | d_model 384 / 6 层 / 8 头 / block_size 512，约 30M 参数（词嵌入 19.3M） |
| 数据与分词 | TinyStories 训练集 900MB 子集，GPT-2 tokenizer |
| 优化 | AdamW，lr 6e-4，warmup 500 + cosine，bf16 混合精度 |
| 预算 | 10000 步 ≈ 1.64 亿 token；所有配置消耗完全相同的 token 预算 |

| 开关 | 取值 | 含义 |
|---|---|---|
| `--pos_encoding` | learned / rope / alibi / none | 位置编码（none 即 NoPE） |
| `--n_kv_head` | 8 / 4 / 1 | MHA / GQA / MQA |
| `--norm` + `--post_ln` | rms / ln | 归一化方式与位置 |
| `--mlp` | gelu / swiglu | FFN 变体 |
| `--lora_rank` | 4 / 16 / 64 | LoRA 低秩维度 |

## 实验结果

单 seed、相同 1.64 亿 token 预算，数据见 `runs/summary.csv`：

| 位置编码 | val loss | val ppl |
|---|---|---|
| RoPE | 1.5667 | 4.79 |
| ALiBi | 1.5731 | 4.82 |
| learned | 1.6106 | 5.01 |

长上下文外推（仅在 512 长度上训练，在更长序列上测 ppl；曲线见 `extrapolation_summary.png`）：

| 长度 | RoPE | ALiBi | learned |
|---|---|---|---|
| 512 | 4.71 | 4.86 | 5.06 |
| 768 | 5.67 | 4.68 | 无法外推 |
| 1024 | 9.86 | 4.63 | 无法外推 |
| 1536 | 20.04 | 4.75 | 无法外推 |
| 2048 | 29.92 | 4.46 | 无法外推 |

训练长度内三种编码表现接近（RoPE 略优）；超出训练长度后 RoPE 显著退化、ALiBi 保持平稳、可学习位置编码无法外推。当前已完成三种位置编码的单 seed 实验，其余章节为已实现、可直接运行的实验入口。

## 快速开始

```bash
pip install -r requirements.txt

# 模型正确性自测
python test_model.py

# 小规模冒烟训练（自动下载并编码语料）
python train.py --max_train_bytes 100000000 --steps 200 --out_dir runs/smoke
python sample.py --ckpt runs/smoke/ckpt.pt --prompt "Once upon a time," --max_new_tokens 200

# 单组训练 / 全量消融 / 断点续跑 / 汇总
python train.py --pos_encoding rope --seed 1 --out_dir runs/rope_s1
python run_ablation.py --seeds 1
python run_ablation.py --seeds 1 --resume
python collect_results.py

# 长上下文外推与 KV cache 基准
python eval_extrapolation.py --ckpt runs/rope_s1/ckpt.pt --lengths 512,768,1024,1536,2048
python bench_kv_cache.py --ckpt runs/rope_s1/ckpt.pt --prompt_len 256 --n_new 256
python plot_extrapolation.py

# LoRA 微调（冻结 base，仅训练低秩矩阵）
python train.py --init_from runs/rope_s1/ckpt.pt --lora_rank 16 --steps 2000 --out_dir runs/lora_r16
```

## 目录结构

```
model.py               模型：Attention / RoPE / ALiBi / RMSNorm / SwiGLU / KV cache
data.py                语料下载、分词与采样
train.py               训练入口：日志、checkpoint、断点续训
lora.py                LoRA 实现与统一 ckpt 加载
sample.py              KV cache 生成
eval_extrapolation.py  长上下文 ppl 评测
plot_extrapolation.py  多配置外推曲线合并
bench_kv_cache.py      有 / 无 KV cache 的 decode tok/s 对比
run_ablation.py        消融矩阵与断点续跑
collect_results.py     跨种子汇总（mean ± std、token 预算）
test_model.py          模型正确性自测
```

## 环境

Python 3.10+，PyTorch 2.1+；建议使用 CUDA 12.x 单卡环境以支持 bf16。完整依赖见 `requirements.txt`。语料下载默认走 hf-mirror 镜像。模型权重、训练语料与运行产物不纳入版本控制。
