"""一键跑消融矩阵（Day 6-8 用）。

  python run_ablation.py --seeds 1            # 先单种子过一遍全部配置
  python run_ablation.py --seeds 1,2,3 --only learned,rope,alibi   # P0 配置补种子
"""
import argparse
import subprocess
import sys
import os

# (实验名, 额外参数)。与计划文档的消融矩阵一一对应。
EXPERIMENTS = [
    ("learned",  ["--pos_encoding", "learned"]),
    ("rope",     ["--pos_encoding", "rope"]),
    ("alibi",    ["--pos_encoding", "alibi"]),
    ("nope",     ["--pos_encoding", "none"]),
    ("gqa",      ["--pos_encoding", "rope", "--n_kv_head", "4"]),
    ("mqa",      ["--pos_encoding", "rope", "--n_kv_head", "1"]),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="1")
    p.add_argument("--only", default="", help="逗号分隔，只跑指定实验，如 learned,rope")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--max_train_bytes", type=int, default=900_000_000)
    p.add_argument("--resume", action="store_true",
                   help="已跑过的实验若存在 last.pt 则从断点续跑（挂机被打断后用）")
    args = p.parse_args()

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    seeds = [int(s) for s in args.seeds.split(",")]

    for seed in seeds:
        for name, extra in EXPERIMENTS:
            if only and name not in only:
                continue
            out_dir = f"runs/{name}_s{seed}"
            cmd = [sys.executable, "train.py", "--seed", str(seed),
                   "--steps", str(args.steps), "--out_dir", out_dir,
                   "--max_train_bytes", str(args.max_train_bytes)] + extra
            last_pt = os.path.join(out_dir, "last.pt")
            if args.resume and os.path.exists(last_pt):
                cmd += ["--resume", last_pt]
            print(f"\n===== {name} seed={seed} =====\n$ {' '.join(cmd)}\n")
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print(f"[ablation] {name}_s{seed} 失败，终止。检查上面的报错。")
                sys.exit(r.returncode)
    print("\n[ablation] 全部完成。运行 python collect_results.py 汇总表格。")


if __name__ == "__main__":
    main()
