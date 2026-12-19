"""Throughput benchmark for a V1 model, training and inference.

Uses randomly generated data instead of the real dataloader, so the numbers are
the network's own cost, not the pipeline's. That makes them a theoretical
ceiling: real training also pays for shard decompression and batching.

Both loops run in bfloat16, but differently:
  - training uses autocast, keeping fp32 master weights and optimizer state
    while autocasted ops run their matmuls in bf16;
  - inference casts the whole model to bf16, which is safe because no weight
    updates are applied to it.

Run with:  uv run bench
"""

import time

import torch
import torch.nn.functional as F

from .network.components import N_POLICY_CLASSES
from .network.model import V1_5M_CONFIG, N_INPUT_FEATURES, V1Config

# --- config ----------------------------------------------------------------

CONFIG: V1Config = V1_5M_CONFIG

TRAIN_BATCH_SIZE = 256
TRAIN_STEPS = 50
INFER_BATCH_SIZES = (1, 8, 32, 64, 128, 256, 512)
INFER_ITERS = 100

LR = 5e-4
WDL_LOSS_WEIGHT = 0.1
GRAD_CLIP = 10.0

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.bfloat16


def sync() -> None:
    if DEVICE == "mps":
        torch.mps.synchronize()


def random_batch(
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds a random batch with the same shapes as `V1Batch`.

    Returns `input`, `policy_illegal_mask`, `policy_targets`, `wdl_targets`.
    """
    input = torch.randn(batch_size, 64, N_INPUT_FEATURES, device=DEVICE)

    # ~10% of moves legal. The policy target is one-hot on a legal move, so no
    # row is entirely masked out (an all -inf row softmaxes to nan).
    legal = torch.rand(batch_size, N_POLICY_CLASSES, device=DEVICE) > 0.9
    policy_illegal_mask = ~legal
    policy_targets = legal.to(torch.float32)
    # Normalise each row so the target is a distribution, not a set of flags.
    policy_targets /= policy_targets.sum(dim=1, keepdim=True)

    wdl_targets = F.softmax(
        torch.randn(batch_size, 3, device=DEVICE), dim=1
    )

    if DEVICE == "mps":
        sync()
    return input, policy_illegal_mask, policy_targets, wdl_targets


def soft_target_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Cross entropy against a distribution rather than a class index.

    `F.cross_entropy` requires integer targets; this is its soft-target form.

    Masked logits are `-inf`, so `targets * log_probs` would be `0 * -inf = nan`
    on every illegal move. Those terms contribute nothing to a cross entropy,
    so they are excluded by zeroing the log-probability where the target is zero.
    """
    log_probs = F.log_softmax(logits, dim=1)
    log_probs = torch.where(targets > 0, log_probs, torch.zeros_like(log_probs))
    return -(targets * log_probs).sum(dim=1).mean()


def stats(times: list[float]) -> tuple[float, float, float]:
    """Returns median, mean and min of `times`."""
    ordered = sorted(times)
    return ordered[len(ordered) // 2], sum(times) / len(times), ordered[0]


def bench_train() -> None:
    print(f"train  batch {TRAIN_BATCH_SIZE}  steps {TRAIN_STEPS}  autocast {DTYPE}")

    model = CONFIG.init().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        betas=(0.9, 0.98),
        eps=1e-7,
        weight_decay=1e-6,
    )

    model.train()
    times = []
    for step in range(TRAIN_STEPS):
        input, policy_illegal_mask, policy_targets, wdl_targets = random_batch(
            TRAIN_BATCH_SIZE
        )

        start = time.perf_counter()

        with torch.autocast(DEVICE, dtype=DTYPE):
            output = model(input)
            policy_logits = output.policy_logits.masked_fill(
                policy_illegal_mask, float("-inf")
            )
            policy_loss = soft_target_cross_entropy(policy_logits, policy_targets)
            wdl_loss = soft_target_cross_entropy(output.wdl_logits, wdl_targets)
            loss = policy_loss + WDL_LOSS_WEIGHT * wdl_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        sync()
        times.append(time.perf_counter() - start)

        print(
            f"  step {step:>3}  {times[-1]:7.3f}s  loss {loss.item():7.4f}  "
            f"policy {policy_loss.item():7.4f}  wdl {wdl_loss.item():6.4f}  "
            f"gnorm {grad_norm.item():6.2f}"
        )

    # Step 0 includes lazy MPS kernel compilation, so report both.
    steady = times[1:]
    median, mean, _ = stats(steady)
    print()
    print(f"  step 0 (incl. warmup) {times[0]:7.3f}s")
    print(f"  steady median        {median:7.3f}s")
    print(f"  steady mean          {mean:7.3f}s")
    print(f"  throughput           {TRAIN_BATCH_SIZE / mean:7.1f} pos/s")


def bench_inference() -> None:
    print(f"inference  iters {INFER_ITERS}  model {DTYPE}")

    # Full-model cast: safe for inference since no weight updates are applied.
    model = CONFIG.init().to(DEVICE, dtype=DTYPE).eval()

    # Warm up once at the largest batch so every kernel is compiled before timing.
    with torch.no_grad():
        model(
            torch.randn(
                max(INFER_BATCH_SIZES), 64, N_INPUT_FEATURES, device=DEVICE, dtype=DTYPE
            )
        )
        sync()

    print()
    print(f"  {'batch':>6}  {'median':>9}  {'mean':>9}  {'pos/s':>9}")

    with torch.no_grad():
        for batch_size in INFER_BATCH_SIZES:
            x = torch.randn(
                batch_size, 64, N_INPUT_FEATURES, device=DEVICE, dtype=DTYPE
            )
            sync()

            times = []
            for _ in range(INFER_ITERS):
                start = time.perf_counter()
                model(x)
                sync()
                times.append(time.perf_counter() - start)

            median, mean, _ = stats(times)
            print(
                f"  {batch_size:>6}  {median * 1000:8.3f}ms  {mean * 1000:8.3f}ms  "
                f"{batch_size / median:9.1f}"
            )


def main() -> None:
    torch.manual_seed(0)

    name = str(DTYPE).replace("torch.", "")
    print(f"device {DEVICE}  dtype {name}  config {CONFIG}")
    print()

    bench_train()
    print()
    bench_inference()


if __name__ == "__main__":
    main()
