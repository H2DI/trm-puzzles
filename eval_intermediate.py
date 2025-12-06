import argparse
import json
import os
import matplotlib.pyplot as plt

from typing import Any, Dict, List

import torch

from config import Config
from dataset import ChessTRMDataset
from encoder import MoveEncoder
from core import TinyRecursiveChessModel
from training import load_latest_checkpoint


def id_to_move(move_encoder, idx: int):
    # handle list or dict
    mapping = getattr(move_encoder, "id_to_token", None)
    if mapping is None:
        return str(idx)
    try:
        return mapping[idx]
    except Exception:
        try:
            return mapping.get(idx, str(idx))
        except Exception:
            return str(idx)


def evaluate_intermediate(
    cfg: Config,
    num_examples: int = 5,
    out_file: str = "intermediate_eval.json",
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

    # Load latest checkpoint weights if available
    steps, start_epoch = load_latest_checkpoint(
        cfg.train.checkpoint_dir, model, None, device
    )

    N = getattr(cfg.train, "supervision_N", 3)

    results: List[Dict[str, Any]] = []

    # determine how many examples to run (None -> all)
    total_examples = len(val_ds)
    if num_examples is None:
        num_examples = total_examples
    else:
        num_examples = min(num_examples, total_examples)

    model.eval()
    with torch.no_grad():
        for i in range(num_examples):
            x, y = val_ds[i]
            # retrieve puzzle id (ensure JSON-serializable string) and build lichess URL
            raw_id = val_ds.ids[i] if hasattr(val_ds, "ids") else None
            try:
                pid = (
                    raw_id.decode("utf-8")
                    if isinstance(raw_id, (bytes, bytearray))
                    else str(raw_id)
                )
            except Exception:
                pid = str(raw_id)
            puzzle_url = f"https://lichess.org/training/{pid}"
            x_b = torch.as_tensor(x, dtype=torch.long).unsqueeze(0).to(device)
            y_true = int(y)

            example_res: Dict[str, Any] = {
                "index": i,
                "puzzle_url": puzzle_url,
                "true_move_id": y_true,
                "true_move": id_to_move(move_encoder, y_true),
                "steps": [],
            }

            y_emb = None
            z = None
            for step in range(N):
                y_emb, z, logits, q_hat = model(x_b, y_emb, z)
                probs = torch.softmax(logits, dim=-1)
                pred = int(logits.argmax(dim=-1).item())
                true_prob = float(probs[0, y_true].item())

                example_res["steps"].append(
                    {
                        "step": step + 1,
                        "q_hat_prob": float(torch.sigmoid(q_hat).item()),
                        "pred_id": pred,
                        "pred_move": id_to_move(move_encoder, pred),
                        "correct": pred == y_true,
                        "true_move_prob": true_prob,
                    }
                )

            results.append(example_res)

    # Save results
    with open(out_file, "w") as f:
        json.dump({"checkpoint_steps": steps, "examples": results}, f, indent=2)

    # Compute aggregated per-step metrics from recorded example results
    N_steps = N
    agg_qhat = []
    agg_true_prob = []
    agg_acc = []

    for s in range(N_steps):
        vals_q = [
            ex["steps"][s]["q_hat_prob"] for ex in results if len(ex["steps"]) > s
        ]
        vals_tp = [
            ex["steps"][s]["true_move_prob"] for ex in results if len(ex["steps"]) > s
        ]
        vals_acc = [
            1.0 if ex["steps"][s]["correct"] else 0.0
            for ex in results
            if len(ex["steps"]) > s
        ]
        agg_qhat.append(sum(vals_q) / len(vals_q) if vals_q else 0.0)
        agg_true_prob.append(sum(vals_tp) / len(vals_tp) if vals_tp else 0.0)
        agg_acc.append(sum(vals_acc) / len(vals_acc) if vals_acc else 0.0)

    out_data = {
        "checkpoint_steps": steps,
        "aggregated": {
            "steps": list(range(1, N_steps + 1)),
            "avg_qhat_prob": agg_qhat,
            "avg_true_move_prob": agg_true_prob,
            "accuracy": agg_acc,
        },
        "examples": results,
    }
    with open(out_file, "w") as f:
        json.dump(out_data, f, indent=2)
    with open(out_file, "w") as f:
        json.dump(out_data, f, indent=2)

    # Plot average true-move probability across steps and save PNG
    plot_dir = os.path.join(os.path.dirname(out_file) or ".", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    steps_x = list(range(1, N_steps + 1))
    plt.figure()
    plt.plot(steps_x, agg_true_prob, marker="o")
    plt.xlabel("Step")
    plt.ylabel("Avg prob assigned to true move")
    plt.title("True-move probability across steps")
    plt.grid(True)
    plot_path = os.path.join(plot_dir, "true_move_prob_vs_step.png")
    plt.savefig(plot_path)
    plt.close()

    # Also print a compact summary of any saved example-level records
    if results:
        for ex in results:
            purl = ex.get("puzzle_url", "")
            print(
                f"Example {ex['index']} url={purl} true={ex['true_move_id']} ({ex['true_move']})"
            )
            for s in ex["steps"]:
                print(
                    f"  Step {s['step']} pred={s.get('pred_id')} ({s.get('pred_move')}) correct={s.get('correct')} qhat={s.get('q_hat_prob', 0.0):.3f} true_prob={s.get('true_move_prob', 0.0):.3f}"
                )
            print()

    # Print average accuracy for first step and final prediction on the sample (after examples)
    if agg_acc:
        first_step_acc = agg_acc[0]
        final_step_acc = agg_acc[-1]
        print(
            f"Average accuracy — Step 1: {first_step_acc:.3f}, Final Step ({N_steps}): {final_step_acc:.3f}"
        )

    print(f"Saved detailed results to {out_file}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num_examples", type=int, default=5)
    p.add_argument(
        "--all", action="store_true", help="Evaluate on the entire validation set"
    )
    p.add_argument(
        "--progress_interval",
        type=int,
        default=500,
        help="(unused) kept for backward compatibility",
    )
    p.add_argument("--out", type=str, default="intermediate_eval.json")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config()
    num_examples = None if args.all else args.num_examples
    evaluate_intermediate(cfg, num_examples=num_examples, out_file=args.out)
