"""
Evaluate every 10th checkpoint on validation set with full iterative supervision.
Loads checkpoints, runs N-step iterative forward passes, and computes accuracy.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt

# Add parent directory to path to import project modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config
from dataset import ChessTRMDataset
from encoder import MoveEncoder
from core import TinyRecursiveChessModel


def _step_from_name(n: str) -> int:
    """Extract step number from checkpoint filename."""
    try:
        return int(n.split("ckpt_")[1].split(".pt")[0])
    except Exception:
        return 0


def load_checkpoint(
    ckpt_path: str,
    model: torch.nn.Module,
    device: str = "cpu",
) -> int:
    """Load checkpoint into model and return global_step."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    return ckpt.get("global_step", 0)


def evaluate_iterative(
    model: torch.nn.Module,
    dataset: ChessTRMDataset,
    num_examples: int,
    N: int,
    device: torch.device,
) -> dict:
    """
    Evaluate model with N-step iterative forward passes.
    Returns dict with per-step and final accuracies.
    """
    model.eval()

    # Track correctness at each step
    step_correct = [0] * N
    total = 0

    with torch.no_grad():
        for i in range(num_examples):
            x, y = dataset[i]
            x_b = torch.as_tensor(x, dtype=torch.long).unsqueeze(0).to(device)
            y_true = int(y)

            y_emb = None
            z = None

            for step in range(N):
                y_emb, z, logits, q_hat = model(x_b, y_emb, z)
                pred = int(logits.argmax(dim=-1).item())

                if pred == y_true:
                    step_correct[step] += 1

            total += 1

    # Compute accuracies
    step_accuracies = [correct / total for correct in step_correct]

    return {
        "total_examples": total,
        "step_accuracies": step_accuracies,
        "final_accuracy": step_accuracies[-1] if step_accuracies else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate every 10th checkpoint on validation set"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory containing checkpoints",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=2048,
        help="Number of validation examples to evaluate",
    )
    parser.add_argument(
        "--step_interval",
        type=int,
        default=10,
        help="Evaluate every Nth checkpoint",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="checkpoint_eval_results.json",
        help="Output JSON file",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()

    # Load validation dataset
    val_ds = ChessTRMDataset(cfg.data.val_file)

    # Load move encoder to get vocab size
    move_encoder = MoveEncoder()
    move_encoder.load("data/move_encoder.pkl")

    vocab_size = int(val_ds.X.max()) + 1
    num_moves = len(move_encoder.id_to_token)

    # Create model
    model = TinyRecursiveChessModel(
        token_vocab_size=vocab_size,
        num_moves=num_moves,
        dim=cfg.model.dim,
        H_cycles=cfg.model.H_cycles,
        L_cycles=cfg.model.L_cycles,
    ).to(device)

    # Get all checkpoint files
    if not os.path.isdir(args.checkpoint_dir):
        print(f"Error: checkpoint directory '{args.checkpoint_dir}' not found")
        return

    ckpt_files = [
        fn
        for fn in os.listdir(args.checkpoint_dir)
        if fn.startswith("ckpt_") and fn.endswith(".pt")
    ]

    if not ckpt_files:
        print(f"No checkpoints found in {args.checkpoint_dir}")
        return

    # Sort by step number
    ckpt_files.sort(key=_step_from_name)

    # Select every Nth checkpoint
    selected_ckpts = ckpt_files[:: args.step_interval]

    print(
        f"Found {len(ckpt_files)} checkpoints, evaluating {len(selected_ckpts)} checkpoints"
    )
    print(
        f"Evaluating on {args.num_examples} validation examples with N={cfg.train.supervision_N} steps"
    )
    print(f"Device: {device}")
    print()

    # Limit number of examples to dataset size
    num_examples = min(args.num_examples, len(val_ds))
    N = cfg.train.supervision_N

    results = []

    for idx, ckpt_file in enumerate(selected_ckpts):
        ckpt_path = os.path.join(args.checkpoint_dir, ckpt_file)

        # Load checkpoint
        global_step = load_checkpoint(ckpt_path, model, device)

        print(
            f"[{idx + 1}/{len(selected_ckpts)}] Evaluating {ckpt_file} (step {global_step})..."
        )

        # Evaluate
        eval_result = evaluate_iterative(model, val_ds, num_examples, N, device)

        result_entry = {
            "checkpoint": ckpt_file,
            "global_step": global_step,
            "num_examples": eval_result["total_examples"],
            "N_steps": N,
            "step_accuracies": eval_result["step_accuracies"],
            "final_accuracy": eval_result["final_accuracy"],
        }

        results.append(result_entry)

        print(f"  Final accuracy: {eval_result['final_accuracy']:.4f}")
        print(
            f"  Step accuracies: {[f'{acc:.4f}' for acc in eval_result['step_accuracies']]}"
        )
        print()

    # Save results
    output = {
        "config": {
            "checkpoint_dir": args.checkpoint_dir,
            "num_examples": num_examples,
            "step_interval": args.step_interval,
            "N_steps": N,
        },
        "results": results,
    }

    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {args.out}")

    # Create plots
    plot_dir = os.path.join(os.path.dirname(args.out) or ".", "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # Extract data for plotting
    steps = [r["global_step"] for r in results]
    final_accs = [r["final_accuracy"] for r in results]
    step1_accs = [
        r["step_accuracies"][0] if r["step_accuracies"] else 0.0 for r in results
    ]

    # Plot 1: Final accuracy vs global step
    plt.figure(figsize=(10, 6))
    plt.plot(
        steps,
        final_accs,
        marker="o",
        linewidth=2,
        markersize=6,
        label=f"Final (Step {N})",
    )
    plt.plot(
        steps,
        step1_accs,
        marker="s",
        linewidth=2,
        markersize=6,
        label="Step 1",
        alpha=0.7,
    )
    plt.xlabel("Global Step", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title(
        f"Validation Accuracy vs Training Steps ({num_examples} examples)", fontsize=14
    )
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plot_path1 = os.path.join(plot_dir, "accuracy_vs_steps.png")
    plt.savefig(plot_path1, dpi=150)
    plt.close()
    print(f"Plot saved to {plot_path1}")

    # Plot 2: All step accuracies for each checkpoint
    if len(results) > 0 and len(results[0]["step_accuracies"]) > 1:
        plt.figure(figsize=(12, 6))
        for r in results:
            step_nums = list(range(1, len(r["step_accuracies"]) + 1))
            plt.plot(
                step_nums,
                r["step_accuracies"],
                marker="o",
                alpha=0.6,
                label=f"Step {r['global_step']}",
            )
        plt.xlabel("Iteration Step", fontsize=12)
        plt.ylabel("Accuracy", fontsize=12)
        plt.title("Accuracy across iterations for different checkpoints", fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9, ncol=2)
        plt.tight_layout()
        plot_path2 = os.path.join(plot_dir, "accuracy_per_iteration.png")
        plt.savefig(plot_path2, dpi=150)
        plt.close()
        print(f"Plot saved to {plot_path2}")

    # Print summary
    print("\nSummary:")
    print(f"{'Checkpoint':<20} {'Step':<10} {'Final Acc':<12} {'Step 1 Acc':<12}")
    print("-" * 60)
    for r in results:
        step1_acc = r["step_accuracies"][0] if r["step_accuracies"] else 0.0
        print(
            f"{r['checkpoint']:<20} {r['global_step']:<10} {r['final_accuracy']:<12.4f} {step1_acc:<12.4f}"
        )


if __name__ == "__main__":
    main()
