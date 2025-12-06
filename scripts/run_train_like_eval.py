#!/usr/bin/env python3
"""Run validation the same way as `training.evaluate` to match training logs.

This script loads the latest checkpoint, runs `cfg.train.val_batches` batches
from the validation DataLoader (single forward call per batch) and reports
accuracy, number of examples evaluated, and checkpoint step.

Usage:
  python scripts/run_train_like_eval.py --out train_like_val.json
  python scripts/run_train_like_eval.py --all --out full_val.json
"""

import argparse
import json
import os
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config
from dataset import ChessTRMDataset
from encoder import MoveEncoder
from core import TinyRecursiveChessModel
from training import load_latest_checkpoint


def run_eval(
    cfg: Config,
    out: str = "train_like_val.json",
    all_examples: bool = False,
    max_batches: Optional[int] = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = ChessTRMDataset(cfg.data.val_file)
    val_loader = DataLoader(
        val_ds, batch_size=cfg.data.batch_size, shuffle=False, num_workers=4
    )

    move_encoder = MoveEncoder()
    move_encoder.load("data/move_encoder.pkl")

    model = TinyRecursiveChessModel(
        token_vocab_size=int(val_ds.X.max()) + 1,
        num_moves=len(move_encoder.id_to_token),
        dim=cfg.model.dim,
        H_cycles=cfg.model.H_cycles,
        L_cycles=cfg.model.L_cycles,
    ).to(device)

    steps, _ = load_latest_checkpoint(cfg.train.checkpoint_dir, model, None, device)

    model.eval()
    total_correct = 0
    total_examples = 0
    total_loss = 0.0

    # Number of batches to run: training.evaluate uses cfg.train.val_batches
    batches_to_run = cfg.train.val_batches if not all_examples else None
    if max_batches is not None:
        batches_to_run = max_batches

    it = iter(val_loader)
    b = 0
    with torch.no_grad():
        while True:
            if batches_to_run is not None and b >= batches_to_run:
                break
            try:
                vx, vy = next(it)
            except StopIteration:
                break
            vx, vy = vx.to(device), vy.to(device)
            _, _, logits, qhat = model(vx)
            preds = logits.argmax(dim=-1)
            total_correct += (preds == vy).sum().item()
            total_examples += vx.size(0)
            total_loss += F.cross_entropy(logits, vy, reduction="sum").item()
            b += 1

    avg_loss = total_loss / max(1, total_examples)
    acc = total_correct / max(1, total_examples)

    summary = {
        "checkpoint_steps": steps,
        "batches_run": b,
        "examples_evaluated": total_examples,
        "avg_loss": avg_loss,
        "accuracy": acc,
    }

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"summary": summary}, f, indent=2)

    print("Saved training-like eval to", out)
    print("Summary:", summary)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="train_like_val.json")
    p.add_argument(
        "--all", action="store_true", help="Evaluate on entire validation set"
    )
    p.add_argument(
        "--max_batches",
        type=int,
        default=None,
        help="Override number of batches to run",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config()
    run_eval(cfg, out=args.out, all_examples=args.all, max_batches=args.max_batches)
