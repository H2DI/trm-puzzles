#!/usr/bin/env python3
"""Plot avg q_hat and true-move probability across steps, stopping per-example
when q_hat > threshold or when reaching max steps.

Usage:
  python plot_qhat_until.py --json intermediate_eval_plot.json --qhat_threshold 0.7 --max_steps 10
"""

import argparse
import json
import os
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json(fn: str):
    with open(fn) as f:
        return json.load(f)


def aggregate_until(
    data: dict, qhat_threshold: float = 0.7, max_steps: int | None = None
):
    examples = data.get("examples", [])
    # determine upper bound of steps to consider
    # if max_steps is None, use the max recorded step in file
    if max_steps is None:
        max_steps = max((len(ex.get("steps", [])) for ex in examples), default=0)

    per_step_qhat: List[List[float]] = [[] for _ in range(max_steps)]
    per_step_truep: List[List[float]] = [[] for _ in range(max_steps)]
    per_step_acc: List[List[float]] = [[] for _ in range(max_steps)]

    for ex in examples:
        steps = ex.get("steps", [])
        for i, s in enumerate(steps):
            if i >= max_steps:
                break
            q = float(s.get("q_hat_prob", 0.0))
            per_step_qhat[i].append(q)
            per_step_truep[i].append(float(s.get("true_move_prob", 0.0)))
            per_step_acc[i].append(1.0 if s.get("correct") else 0.0)
            # stop if threshold reached
            if q > qhat_threshold:
                break

    # compute averages and counts
    avg_qhat = [(sum(lst) / len(lst) if lst else 0.0) for lst in per_step_qhat]
    avg_truep = [(sum(lst) / len(lst) if lst else 0.0) for lst in per_step_truep]
    avg_acc = [(sum(lst) / len(lst) if lst else 0.0) for lst in per_step_acc]
    counts = [len(lst) for lst in per_step_qhat]

    return {
        "steps": list(range(1, max_steps + 1)),
        "avg_qhat": avg_qhat,
        "avg_truep": avg_truep,
        "avg_acc": avg_acc,
        "counts": counts,
    }


def plot_series(steps, values, ylabel, title, outpath):
    plt.figure(figsize=(6, 4))
    plt.plot(steps, values, marker="o")
    plt.xlabel("Step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=str, default="intermediate_eval_plot.json")
    p.add_argument("--qhat_threshold", type=float, default=0.7)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--out_dir", type=str, default="plots")
    args = p.parse_args()

    data = load_json(args.json)
    agg = aggregate_until(
        data, qhat_threshold=args.qhat_threshold, max_steps=args.max_steps
    )

    os.makedirs(args.out_dir, exist_ok=True)
    qhat_path = os.path.join(
        args.out_dir, f"qhat_vs_step_until_thresh{args.qhat_threshold:.2f}.png"
    )
    truep_path = os.path.join(
        args.out_dir, f"truep_vs_step_until_thresh{args.qhat_threshold:.2f}.png"
    )
    acc_path = os.path.join(
        args.out_dir, f"acc_vs_step_until_thresh{args.qhat_threshold:.2f}.png"
    )

    plot_series(
        agg["steps"],
        agg["avg_qhat"],
        "Avg q_hat (sigmoid)",
        f"Avg q_hat vs Step (stop when q̂>{args.qhat_threshold})",
        qhat_path,
    )
    plot_series(
        agg["steps"],
        agg["avg_truep"],
        "Avg true-move prob",
        f"Avg true-move prob vs Step (stop when q̂>{args.qhat_threshold})",
        truep_path,
    )
    plot_series(
        agg["steps"],
        agg["avg_acc"],
        "Accuracy",
        f"Accuracy vs Step (stop when q̂>{args.qhat_threshold})",
        acc_path,
    )

    print("Saved plots:")
    print("  ", qhat_path)
    print("  ", truep_path)
    print("  ", acc_path)


if __name__ == "__main__":
    main()
