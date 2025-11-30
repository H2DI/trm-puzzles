import torch
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
from dataclasses import asdict
from config import Config
import numpy as np


from encoder import MoveEncoder
from dataset import ChessTRMDataset
from core import TinyRecursiveChessModel, DeepSupervision

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import os
import logging

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _step_from_name(n: str) -> int:
    try:
        return int(n.split("ckpt_")[1].split(".pt")[0])
    except Exception:
        return 0


def load_latest_checkpoint(
    checkpoint_dir: str,
    model: torch.nn.Module,
    optim: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Tuple[int, int]:
    """
    If checkpoint_dir contains files named like `ckpt_<step>.pt`, load the one
    with the largest step into `model` (and into `optim` if provided).
    Returns (global_step, start_epoch). If nothing loaded returns (0, 0).
    """
    if not os.path.isdir(checkpoint_dir):
        return 0, 0

    ckpt_files = [
        fn
        for fn in os.listdir(checkpoint_dir)
        if fn.startswith("ckpt_") and fn.endswith(".pt")
    ]
    if not ckpt_files:
        return 0, 0
    ckpt_files.sort(key=_step_from_name)
    latest = ckpt_files[-1]
    ckpt_path = os.path.join(checkpoint_dir, latest)
    ckpt = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(ckpt["model_state"])
    if optim is not None and "optim_state" in ckpt:
        optim.load_state_dict(ckpt["optim_state"])

    steps = ckpt.get("global_step", 0)
    start_epoch = ckpt.get("epoch", 0)
    logger.info(
        f"Resumed from checkpoint {ckpt_path} (step={steps}, epoch={start_epoch})"
    )
    return steps, start_epoch


class QHatMetrics:
    """Accumulator for q_hat quality metrics."""

    def __init__(self):
        self.bce_sum = 0.0
        self.brier_sum = 0.0
        self.prob_correct_sum = 0.0
        self.prob_incorrect_sum = 0.0
        self.count_correct = 0
        self.count_incorrect = 0
        self.total_examples = 0

    def update(self, q_logits: torch.Tensor, correct_mask: torch.Tensor):
        """Update metrics with a batch."""
        probs = torch.sigmoid(q_logits)
        self.bce_sum += F.binary_cross_entropy_with_logits(
            q_logits, correct_mask.float(), reduction="sum"
        ).item()
        self.brier_sum += ((probs - correct_mask.float()) ** 2).sum().item()

        if correct_mask.any():
            self.prob_correct_sum += probs[correct_mask].sum().item()
            self.count_correct += correct_mask.sum().item()
        if (~correct_mask).any():
            self.prob_incorrect_sum += probs[~correct_mask].sum().item()
            self.count_incorrect += (~correct_mask).sum().item()

        self.total_examples += len(correct_mask)

    def compute(self) -> Dict[str, float]:
        """Compute final averaged metrics."""
        return {
            "qhat_bce": self.bce_sum / max(1, self.total_examples),
            "qhat_brier": self.brier_sum / max(1, self.total_examples),
            "qhat_avg_prob_correct": (
                self.prob_correct_sum / self.count_correct
                if self.count_correct > 0
                else 0.0
            ),
            "qhat_avg_prob_incorrect": (
                self.prob_incorrect_sum / self.count_incorrect
                if self.count_incorrect > 0
                else 0.0
            ),
        }


def train_one_epoch(
    superviser: DeepSupervision,
    cfg: Config,
    loader: DataLoader,
    device: torch.device,
    writer: Optional[SummaryWriter] = None,
    epoch: int = 0,
    global_step_start: int = 0,
    val_loader: Optional[DataLoader] = None,
):
    total_loss = 0.0
    total_examples = 0
    batches_seen = 0
    global_step = global_step_start

    for i, (x, y) in enumerate(loader):
        x = x.to(device)
        y = y.to(device)

        # DeepSupervision wrapper handles forward/backward/step
        losses = superviser(x, y)
        loss = np.mean(losses)

        total_examples += x.shape[0]
        total_loss += float(loss) * x.shape[0]

        # increment steps and compute global step
        batches_seen += 1
        global_step += superviser.N

        # batch-level logging
        if batches_seen % cfg.train.log_interval == 0:
            writer.add_scalar("loss/train_batch", loss, global_step)
            lr = (
                superviser.opt.param_groups[0]["lr"]
                if len(superviser.opt.param_groups) > 0
                else 0.0
            )
            writer.add_scalar("lr", lr, global_step)
            logger.info(
                f"[Epoch {epoch}] Step {global_step} train_loss={loss:.4f} lr={lr:.6g}"
            )

        # Optionally run a quick validation eval every `val_interval` batches
        if batches_seen % cfg.train.val_interval == 0:
            val_loss_sum = 0.0
            val_correct = 0
            val_examples = 0
            qhat_metrics = QHatMetrics()

            with torch.no_grad():
                it = iter(val_loader)
                for _ in range(cfg.train.val_batches):
                    try:
                        vx, vy = next(it)
                    except StopIteration:
                        break
                    vx, vy = vx.to(device), vy.to(device)
                    _, _, v_logits, v_qhat = superviser.base_model(vx)
                    preds = v_logits.argmax(dim=-1)

                    val_loss_sum += F.cross_entropy(
                        v_logits, vy, reduction="sum"
                    ).item()
                    val_correct += (preds == vy).sum().item()
                    val_examples += vx.size(0)
                    qhat_metrics.update(v_qhat.squeeze(), preds == vy)

            val_avg = val_loss_sum / val_examples
            val_acc = val_correct / val_examples
            qhat = qhat_metrics.compute()

            # Log to TensorBoard
            writer.add_scalars(
                "val_batch",
                {
                    "loss": val_avg,
                    "accuracy": val_acc,
                    "qhat_bce": qhat["qhat_bce"],
                    "qhat_brier": qhat["qhat_brier"],
                },
                global_step,
            )

            logger.info(
                f"[Epoch {epoch}] Step {global_step} val_loss={val_avg:.4f} val_acc={val_acc:.4f} "
                f"qhat_bce={qhat['qhat_bce']:.4f} qhat_brier={qhat['qhat_brier']:.4f}"
            )

        # checkpointing
        if global_step % cfg.train.checkpoint_steps == 0:
            os.makedirs(cfg.train.checkpoint_dir, exist_ok=True)
            ckpt_path = os.path.join(cfg.train.checkpoint_dir, f"ckpt_{global_step}.pt")
            torch.save(
                {
                    "model_state": superviser.base_model.state_dict(),
                    "optim_state": superviser.opt.state_dict(),
                    "config": asdict(cfg),
                    "global_step": global_step,
                    "epoch": epoch,
                },
                ckpt_path,
            )
            writer.add_text("checkpoint", f"Saved {ckpt_path}", global_step)
            logger.info(f"Saved checkpoint: {ckpt_path}")

    avg = total_loss / max(1, total_examples)
    return avg, global_step


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    qhat_metrics = QHatMetrics()

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, _, logits, q_hat = model(x)
        preds = logits.argmax(dim=-1)

        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        total_correct += (preds == y).sum().item()
        total_examples += x.size(0)
        qhat_metrics.update(q_hat.squeeze(), preds == y)

    avg_loss = total_loss / max(1, total_examples)
    acc = total_correct / max(1, total_examples)
    return avg_loss, acc, qhat_metrics.compute()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()

    train_ds = ChessTRMDataset(cfg.data.train_file)
    val_ds = ChessTRMDataset(cfg.data.val_file)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.data.batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.data.batch_size, shuffle=False, num_workers=4
    )

    move_encoder = MoveEncoder()
    move_encoder.load("data/move_encoder.pkl")
    num_moves = move_encoder.id_to_token.__len__()

    model = TinyRecursiveChessModel(
        token_vocab_size=int(train_ds.X.max()) + 1,
        num_moves=num_moves,
        dim=cfg.model.dim,
        H_cycles=cfg.model.H_cycles,
        L_cycles=cfg.model.L_cycles,
    ).to(device)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    superviser = DeepSupervision(
        base_model=model,
        opt=optim,
        N=cfg.train.supervision_N,
        aux_loss_weight=1.0,
    )

    # Resume from latest checkpoint if available
    steps, start_epoch = load_latest_checkpoint(
        cfg.train.checkpoint_dir, model, optim, device
    )

    # TensorBoard logging setup
    tb_logdir = cfg.train.log_dir
    os.makedirs(tb_logdir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_logdir)

    for epoch in range(start_epoch, cfg.train.epochs):
        # Train for one epoch (uses train_one_epoch above) and get steps done
        train_loss, steps = train_one_epoch(
            superviser,
            cfg,
            train_loader,
            device,
            writer=writer,
            global_step_start=steps,
            epoch=epoch,
            val_loader=val_loader,
        )

        # Evaluate on validation set (also get q_hat quality metrics)
        val_loss, val_acc, qhat_metrics = evaluate(model, val_loader, device)

        # Log epoch-level metrics
        lr = optim.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch + 1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} qhat_bce={qhat_metrics['qhat_bce']:.4f}"
        )

        writer.add_scalars(
            "epoch",
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": lr,
            },
            epoch,
        )

        writer.add_scalars("qhat", qhat_metrics, epoch)

    writer.close()


if __name__ == "__main__":
    main()
