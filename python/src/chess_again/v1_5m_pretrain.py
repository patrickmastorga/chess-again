import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .dataloader import V1PretrainingData
from .network.model import V1_5M_CONFIG, V1Config


@dataclass(frozen=True)
class TrainConfig:
    data: Path = Path("data/lichess-eval-2100")
    steps: int = 172_032
    batch_size: int = 256
    lr: float = 3e-4
    lr_floor: float = 3e-5
    warmup_start_factor: float = 1e-3
    warmup_steps: int = 1_000
    # how often to print a line, and how often to write a checkpoint
    log_every: int = 64
    checkpoint_every: int = 4_096
    checkpoint_dir: Path = Path("checkpoints/v1-5m")
    # where the plain state dict goes, for the engine to load
    model_path: Path = Path("models/v1_5m_pretrained.pth")
    # number of worker threads to decode and batch one shard with
    num_workers: int = 4
    seed: int = 0


CONFIG: V1Config = V1_5M_CONFIG
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.bfloat16
WDL_LOSS_WEIGHT = 0.1


# Define custom cross-entropy loss because the standard one does not handle masking with (-inf) correctly.
def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss for masked targets."""
    log_probs = F.log_softmax(logits, dim=1)
    log_probs = torch.where(targets > 0, log_probs, torch.zeros_like(log_probs))
    return -(targets * log_probs).sum(dim=1).mean()


def policy_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fraction of positions where the move with the most probability is ours."""
    return (logits.argmax(dim=1) == targets.argmax(dim=1)).float().mean().item()


def main() -> None:
    cfg = TrainConfig()
    torch.manual_seed(cfg.seed)

    data = V1PretrainingData(
        cfg.data, cfg.batch_size, cfg.num_workers, cfg.seed, device=DEVICE
    )
    print(f"device {DEVICE}  dtype {DTYPE}")
    print(f"data {cfg.data}  shards {len(data.shards)}  batch {cfg.batch_size}")
    print(
        f"steps {cfg.steps}  lr {cfg.lr} -> {cfg.lr_floor}  warmup {cfg.warmup_steps}"
    )

    model = CONFIG.init().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
    )
    # Linear warmup for `warmup_steps`, then cosine decay to `lr_floor` at `steps`.
    scheduler = SequentialLR(
        optimizer,
        [
            LinearLR(
                optimizer,
                start_factor=cfg.warmup_start_factor,
                end_factor=1.0,
                total_iters=cfg.warmup_steps,
            ),
            CosineAnnealingLR(
                optimizer, T_max=cfg.steps - cfg.warmup_steps, eta_min=cfg.lr_floor
            ),
        ],
        milestones=[cfg.warmup_steps],
    )

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cfg.model_path.parent.mkdir(parents=True, exist_ok=True)

    model.train()
    step = 0
    window: list[tuple[float, float, float, float]] = []
    window_start = time.perf_counter()

    for shard_index, shard in enumerate(data.epochs()):
        print(f"shard {shard_index + 1}/{len(data.shards)}")
        for batch in shard:
            if step >= cfg.steps:
                break

            with torch.autocast(DEVICE, dtype=DTYPE):
                output = model(batch.input)
                policy_logits = output.policy_logits.masked_fill(
                    batch.policy_illegal_mask, float("-inf")
                )
                policy_loss = cross_entropy(policy_logits, batch.policy_targets)
                wdl_loss = cross_entropy(output.wdl_logits, batch.wdl_targets)
                loss = policy_loss + WDL_LOSS_WEIGHT * wdl_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            scheduler.step()
            lr = scheduler.get_last_lr()[0]

            step += 1
            window.append(
                (
                    loss.item(),
                    policy_loss.item(),
                    wdl_loss.item(),
                    policy_accuracy(policy_logits, batch.policy_targets),
                )
            )

            if step % cfg.log_every == 0:
                elapsed = time.perf_counter() - window_start
                n = len(window)
                mean = [sum(values) / n for values in zip(*window)]
                print(
                    f"step {step:>6}/{cfg.steps}  "
                    f"loss {mean[0]:.4f}  "
                    f"policy {mean[1]:.4f}  "
                    f"wdl {mean[2]:.4f}  "
                    f"acc {mean[3]:.3f}  "
                    f"lr {lr:.2e}  "
                    f"gnorm {grad_norm.item():.2f}  "
                    f"{n * cfg.batch_size / elapsed:,.0f} pos/s"
                )
                window.clear()
                window_start = time.perf_counter()

            if step % cfg.checkpoint_every == 0:
                path = cfg.checkpoint_dir / f"step-{step:06}.pt"
                torch.save(
                    {
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    path,
                )
                print(f"checkpoint {path}")
        if step >= cfg.steps:
            break

    final = cfg.checkpoint_dir / "final.pt"
    torch.save({"step": step, "model": model.state_dict()}, final)

    torch.save(model.state_dict(), cfg.model_path)
    print(f"done at step {step}; wrote {final} and {cfg.model_path}")


if __name__ == "__main__":
    main()
