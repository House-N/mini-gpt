"""汇总 runs/ 下所有实验，按实验名跨种子聚合成消融表（均值±标准差）。

run 命名约定 runs/<exp>_s<seed>（run_ablation.py 生成的名字自动满足）。
同一种子数的实验才可横向比较；token 预算 = 最后一行 step × batch × block_size
（默认 32×512，见 README"固定设置"）。

  python collect_results.py [--runs_dir runs]
"""
import argparse
import csv
import glob
import math
import os
import re


def mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="runs")
    args = p.parse_args()

    # exp 名 -> {"losses": [...], "ppls": [...], "steps": [...], "cfg": str}
    groups = {}
    for csv_path in sorted(glob.glob(os.path.join(args.runs_dir, "*", "metrics.csv"))):
        run_name = os.path.basename(os.path.dirname(csv_path))
        exp = re.sub(r"_s\d+$", "", run_name)
        with open(csv_path) as f:
            reader = list(csv.reader(f))
        if len(reader) < 2:
            continue
        row = dict(zip(reader[0], reader[-1]))
        try:
            loss, ppl = float(row["val_loss"]), float(row["val_ppl"])
            steps = int(row["step"])
        except (KeyError, ValueError):
            continue
        # 冒烟测试步数很少（如 200 步），不属于正式消融，排除在汇总表外
        if steps < 1000:
            continue
        g = groups.setdefault(exp, {"losses": [], "ppls": [], "steps": [], "cfg": ""})
        g["losses"].append(loss)
        g["ppls"].append(ppl)
        g["steps"].append(steps)
        if not g["cfg"]:
            # 优先从 ckpt.pt 读配置；若只下载了 csv/png（权重太大没下），
            # 则回退到同目录轻量 config.json —— 让汇总表在未下权重的机器上也完整。
            run_dir = os.path.dirname(csv_path)
            cfg_line = ""
            ckpt = os.path.join(run_dir, "ckpt.pt")
            cfg_json = os.path.join(run_dir, "config.json")
            if os.path.exists(ckpt):
                try:
                    import torch
                    c = torch.load(ckpt, map_location="cpu", weights_only=False)
                    cc = c["cfg"]
                    cfg_line = (f"pos={cc['pos_encoding']} kv={cc['n_kv_head']} "
                                f"norm={cc['norm']} pre_ln={cc['pre_ln']} mlp={cc['mlp']}")
                    if c.get("lora_rank"):
                        cfg_line += f" lora_r={c['lora_rank']}"
                except Exception:
                    pass
            if not cfg_line and os.path.exists(cfg_json):
                try:
                    import json
                    with open(cfg_json) as jf:
                        cc = json.load(jf)
                    cfg_line = (f"pos={cc['pos_encoding']} kv={cc['n_kv_head']} "
                                f"norm={cc['norm']} pre_ln={cc['pre_ln']} mlp={cc['mlp']}")
                    if cc.get("lora_rank"):
                        cfg_line += f" lora_r={cc['lora_rank']}"
                except Exception:
                    pass
            g["cfg"] = cfg_line

    if not groups:
        raise SystemExit(f"[collect] {args.runs_dir} 下没有可汇总的 metrics.csv")

    print(f"{'experiment':<12} {'seeds':>5} {'val_loss (mean±std)':>20} {'val_ppl (mean±std)':>20}  config")
    print("-" * 100)
    rows = []
    for exp, g in sorted(groups.items()):
        n = len(g["losses"])
        lm, ls = mean_std(g["losses"])
        pm, ps = mean_std(g["ppls"])
        tok_b = f"{max(g['steps']) * 32 * 512 / 1e6:.0f}M"   # 默认 batch 32 × block 512
        print(f"{exp:<12} {n:>5} {lm:>11.4f} ±{ls:<7.4f} {pm:>11.2f} ±{ps:<7.2f}  {g['cfg']}")
        rows.append([exp, n, f"{lm:.4f}", f"{ls:.4f}", f"{pm:.2f}", f"{ps:.2f}",
                     tok_b, g["cfg"]])

    out = os.path.join(args.runs_dir, "summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "n_seeds", "val_loss_mean", "val_loss_std",
                    "val_ppl_mean", "val_ppl_std", "token_budget", "config"])
        w.writerows(rows)
    print(f"\n[done] 消融表已存 {out}（含种子数与 token 预算，直接抄进 README）")


if __name__ == "__main__":
    main()
