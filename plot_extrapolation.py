"""把多个外推 csv 合并画到一张图（计划 Day 11-12："一张能讲出故事的曲线"）。

  python plot_extrapolation.py                          # 自动找 runs/**/*_extrapolation.csv
  python plot_extrapolation.py --csvs runs/rope_s1/ckpt_extrapolation.csv runs/alibi_s1/ckpt_extrapolation.csv
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    xs, ys, dead = [], [], None
    with open(path) as f:
        for row in csv.reader(f):
            if not row or not row[0].strip():
                continue
            try:
                x = int(row[0])
                y = float(row[1]) if len(row) > 1 and row[1].strip() else None
            except ValueError:
                continue
            xs.append(x)
            if y is None:
                dead = x          # learned：从此长度起无法外推
            else:
                ys.append(y)
    return xs, ys, dead


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csvs", nargs="*", default=[], help="手动指定 csv；默认自动扫描 runs/")
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--train_len", type=int, default=512, help="训练长度参考线")
    p.add_argument("--out", default="extrapolation_summary.png")
    args = p.parse_args()

    paths = args.csvs or sorted(glob.glob(
        os.path.join(args.runs_dir, "**", "*_extrapolation.csv"), recursive=True))
    if not paths:
        raise SystemExit(f"[plot] 没找到任何 *_extrapolation.csv（先跑 eval_extrapolation.py）")

    plt.figure(figsize=(7, 4.5))
    for path in paths:
        label = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
        xs, ys, dead = read_csv(path)
        if xs:
            plt.plot(xs[:len(ys)], ys, marker="o", label=label)
        if dead is not None:
            plt.axvline(dead, linestyle=":", alpha=0.4)
            # 用纯英文标注，避免在无中文字体的环境（如 AutoDL 镜像）里显示成方块
            plt.annotate(f"{label}: cannot extrapolate (>{dead})", xy=(dead, plt.ylim()[1]),
                         rotation=90, fontsize=7, va="top", ha="right", alpha=0.7)

    plt.axvline(args.train_len, color="gray", linestyle="--", linewidth=1,
                label=f"train length = {args.train_len}")
    plt.yscale("log")
    plt.xlabel("context length")
    plt.ylabel("validation perplexity (log scale)")
    plt.title("Length extrapolation across position encodings")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"[done] 合并曲线已存 {args.out}（{len(paths)} 条）")


if __name__ == "__main__":
    main()
