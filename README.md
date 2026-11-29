# mini-GPT 消融实验

从零实现并训练一个小型 decoder-only GPT，做位置编码 / 注意力变体 / LoRA 的系统消融，
以及长上下文外推实验。配套文档见上级目录《两周AI实习冲刺计划.md》《实验分析与结论.md》。

## 已完成的实验结果（2026-11-29，AutoDL RTX 4090D）

**消融表**（164M token/组，单 seed，同预算公平比较；数据见 `runs/summary.csv`）：

| 实验 | val loss | val ppl | config |
|---|---|---|---|
| RoPE | **1.5667** | **4.79** | pos=rope kv=8 norm=rms pre_ln=True mlp=gelu |
| ALiBi | 1.5731 | 4.82 | pos=alibi kv=8 norm=rms pre_ln=True mlp=gelu |
| learned | 1.6106 | 5.01 | pos=learned kv=8 norm=rms pre_ln=True mlp=gelu |

**长上下文外推**（只在 512 上训练，在更长长度上测 ppl；曲线见 `extrapolation_summary.png`）：

| 长度 | RoPE | ALiBi | learned |
|---|---|---|---|
| 512 | 4.71 | 4.86 | 5.06 |
| 768 | 5.67 | 4.68 | 无法外推 |
| 1024 | 9.86 | 4.63 | 无法外推 |
| 1536 | 20.04 | 4.75 | 无法外推 |
| 2048 | 29.92 | 4.46 | 无法外推 |

一句话结论：训练长度内三种编码接近（RoPE 略优）；超出训练长度后 RoPE 断崖退化、ALiBi 保持平稳、learned 无法外推。完整分析与结论边界见《实验分析与结论.md》。

> 说明：目前完成的是 P0 的三种位置编码（单 seed）。下方"正式训练""LoRA"等小节是**已实现、待运行**的实验命令，不代表已出结论。

## 环境

建议在 AutoDL 租 3090/4090（选 PyTorch 2.x + CUDA 12.x 镜像）：

```bash
pip install -r requirements.txt
```

国内访问 HuggingFace 已由代码自动走 hf-mirror.com 镜像，无需代理。

## 快速开始（Day 1 冒烟测试）

```bash
# 0. 正确性自测：因果掩码 / KV cache 等价 / RoPE 相对性 / 生成一致性
python test_model.py

# 1. 冒烟测试：小数据 + 少步数，几分钟内确认全链路通（自动下载/编码数据）
python train.py --max_train_bytes 100000000 --steps 200 --out_dir runs/smoke

# 2. 生成一段故事，肉眼检查模型确实学到了东西
python sample.py --ckpt runs/smoke/ckpt.pt --prompt "Once upon a time," --max_new_tokens 200
```

看到 loss 从 ~10 掉到 <6、生成出通顺英文短句，Day 1 验收通过。
（放心先跑 smoke 再跑正式训练：数据编码带 meta 校验，smoke 的小语料不会污染正式训练。）

## 正式训练（Day 5-9）

```bash
# 单个实验（约 1.6 亿 token，4090 约 15-25 分钟，3090 约 30-50 分钟）
python train.py --pos_encoding rope --seed 1 --out_dir runs/rope_s1

# 一键跑全部消融（单种子先过一遍）
python run_ablation.py --seeds 1

# 挂机被打断后，从断点续跑（存在 last.pt 的实验自动续）
python run_ablation.py --seeds 1 --resume

# 单个实验手动续训
python train.py --pos_encoding rope --seed 1 --out_dir runs/rope_s1 --resume runs/rope_s1/last.pt

# P0 配置补满 3 种子
python run_ablation.py --seeds 1,2,3 --only learned,rope,alibi

# 汇总成消融表（同实验跨种子自动聚合 mean±std，附种子数与 token 预算）
python collect_results.py          # 输出 runs/summary.csv
```

## 生成质量检查（Day 9）

```bash
python sample.py --ckpt runs/rope_s1/ckpt.pt --prompt "Once upon a time,"
```

## KV cache 速度对比（Day 9）

```bash
python bench_kv_cache.py --ckpt runs/rope_s1/ckpt.pt --prompt_len 256 --n_new 256
```

输出有无 cache 的 decode tok/s 与加速比——"KV cache 省了什么"这道面试题用自己的数字回答。

## 外推实验（Day 11-12，项目记忆点）

```bash
python eval_extrapolation.py --ckpt runs/rope_s1/ckpt.pt --lengths 512,768,1024,1536,2048
python eval_extrapolation.py --ckpt runs/alibi_s1/ckpt.pt --lengths 512,768,1024,1536,2048
# learned 的 ckpt 跑同样命令：超出训练长度会被跳过——这本身就是结论
```

每个 ckpt 会生成 `_extrapolation.csv` 和 `_extrapolation.png`（ppl-长度曲线）。
把所有位置编码合并到一张图（面试的黄金素材）：

```bash
python plot_extrapolation.py       # 自动扫描 runs/**/*_extrapolation.csv -> extrapolation_summary.png
```

## LoRA 微调（Day 9-10）

```bash
# 在训练好的 rope 模型上做 LoRA 微调（冻结 base，只训 A/B）
python train.py --init_from runs/rope_s1/ckpt.pt --lora_rank 16 --steps 2000 --out_dir runs/lora_r16
python train.py --init_from runs/rope_s1/ckpt.pt --lora_rank 4  --steps 2000 --out_dir runs/lora_r4
python train.py --init_from runs/rope_s1/ckpt.pt --lora_rank 64 --steps 2000 --out_dir runs/lora_r64
```

对比三个 rank 的可训参数量（打印在日志里）与 val loss，写进分析文档。
LoRA 微调默认 lr 1e-3、warmup 50、A/B 不加 weight decay（命令行可覆盖）。

> 注意：目前 LoRA 仍在原 TinyStories 分布上微调，rank 差异容易被噪声盖住。
> 要让 rank 消融有说服力，建议切一个分布外子集做目标任务（如只取对话体故事），
> 数据准备做好后把小任务数据放到 data/ 下改 get_batch 的 split 即可。

## 关键开关说明

| 开关 | 取值 | 对应消融 |
|---|---|---|
| `--pos_encoding` | learned / rope / alibi / none | 位置编码主线（none 即 NoPE） |
| `--n_kv_head` | 8 / 4 / 1 | MHA / GQA / MQA |
| `--norm` + `--post_ln` | rms / ln | 归一化方式与位置 |
| `--mlp` | gelu / swiglu | FFN 变体 |
| `--lora_rank` | 4 / 16 / 64 | LoRA 低秩消融 |

## 固定设置（公平比较的前提，写进 README 别改）

- d_model=384, 6 层, 8 头, block_size=512, batch 32, 10000 步 ≈ 1.64 亿 token
- GPT-2 tokenizer，TinyStories，train 集 900MB 子集
- AdamW, lr 6e-4, warmup 500 + cosine, bf16 混合精度
- 所有配置消耗**完全相同的 token 预算**，比较的是相同预算下的 val loss，不是相同步数

## 参数量参考

总参数约 30M（其中 GPT-2 词嵌入占 19.3M），Transformer 主体约 10.6M。
单张 4090（bf16）吞吐约 15-25 万 token/s。

## 目录结构

```
model.py               模型（attention/RoPE/ALiBi/RMSNorm/SwiGLU/KV cache 全部手写）
data.py                下载 + 分词 + 采样（自动走 hf-mirror，断点续传 + 编码缓存校验）
train.py               训练入口（csv 记录 + ckpt/last.pt 双存 + --resume 断点续训）
lora.py                LoRA 实现（面试要求能手写的 50 行）+ 统一 ckpt 加载入口
sample.py              KV cache 生成（自动兼容 LoRA ckpt）
eval_extrapolation.py  外推 ppl 评测 + 画曲线（长序列自适应降 batch）
plot_extrapolation.py  多位置编码外推曲线合并成一张图
bench_kv_cache.py      有/无 KV cache 的 decode tok/s 对比
run_ablation.py        消融矩阵一键跑（支持断点续跑）
collect_results.py     汇总消融表（跨种子 mean±std + token 预算）
test_model.py          正确性自测（因果掩码/cache 等价/RoPE 相对性/生成一致性）
```

## 每天收工

```bash
git add -A && git commit -m "dayN: <跑了什么实验、什么结论>"
```
