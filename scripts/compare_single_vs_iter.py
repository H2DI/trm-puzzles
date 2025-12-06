#!/usr/bin/env python3
"""Compare single-call (one forward) vs iterative N-step predictions.

Saves a JSON with per-example preds and a short summary.

Usage:
  python scripts/compare_single_vs_iter.py --num_examples 100 --out compare_small.json
"""

import argparse
import json
import os
from typing import List, Optional

import torch

from config import Config
from dataset import ChessTRMDataset
from encoder import MoveEncoder
from core import TinyRecursiveChessModel
from training import load_latest_checkpoint


def compare(
    cfg: Config,
    indices: Optional[List[int]] = None,
    num_examples: int = 100,
    out: str = "compare_results.json",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = ChessTRMDataset(cfg.data.val_file)
    move_encoder = MoveEncoder()
    move_encoder.load("data/move_encoder.pkl")

    vocab_size = int(val_ds.X.max()) + 1
    model = TinyRecursiveChessModel(
        token_vocab_size=vocab_size,
        num_moves=len(move_encoder.id_to_token),
        dim=cfg.model.dim,
        H_cycles=cfg.model.H_cycles,
        L_cycles=cfg.model.L_cycles,
    ).to(device)

    steps, _ = load_latest_checkpoint(cfg.train.checkpoint_dir, model, None, device)
    model.eval()

    N_iter = getattr(cfg.train, "supervision_N", 3)

    total = len(val_ds)
    if indices is None:
        indices = list(range(min(num_examples, total)))
    else:
        indices = [i for i in indices if 0 <= i < total]

    results = []
    correct_single = 0
    correct_iter_final = 0

    with torch.no_grad():
        for idx in indices:
            x, y = val_ds[idx]
            x_b = torch.as_tensor(x, dtype=torch.long).unsqueeze(0).to(device)
            y_true = int(y)

            # single-call (one forward)
            _, _, logits_single, _ = model(x_b)
            pred_single = int(logits_single.argmax(dim=-1).item())
            if pred_single == y_true:
                correct_single += 1

            # iterative N steps
            y_emb = None
            z = None
            for _ in range(N_iter):
                y_emb, z, logits_iter, _ = model(x_b, y_emb, z)
            pred_iter = int(logits_iter.argmax(dim=-1).item())
            if pred_iter == y_true:
                correct_iter_final += 1

            results.append(
                {
                    "index": idx,
                    "true_move": int(y_true),
                    "pred_single": pred_single,
                    "pred_iter": pred_iter,
                }
            )

    summary = {
        "checkpoint_steps": steps,
        "num_examples": len(indices),
        "single_call_acc": correct_single / max(1, len(indices)),
        "iterative_final_acc": correct_iter_final / max(1, len(indices)),
        "N_iter": N_iter,
    }

    out_data = {"summary": summary, "examples": results}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(out_data, f, indent=2)

    print("Saved comparison to", out)
    print("Summary:", summary)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num_examples", type=int, default=100)
    p.add_argument(
        "--indices",
        type=str,
        default=None,
        help="comma-separated indices to evaluate (overrides num_examples)",
    )
    p.add_argument("--out", type=str, default="compare_results.json")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config()
    indices = None
    if args.indices:
        indices = [int(x) for x in args.indices.split(",") if x.strip()]
    compare(cfg, indices=indices, num_examples=args.num_examples, out=args.out)
