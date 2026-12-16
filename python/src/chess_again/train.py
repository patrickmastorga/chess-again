"""Speed test: V1 forward + backward in a basic gradient descent loop.

Uses randomly generated batches instead of a real dataloader, so the only cost
measured is the network itself. Mirrors the hyperparameters in
`crates/train/src/train.rs`:

  - AdamW(beta_1=0.9, beta_2=0.98, eps=1e-7, weight_decay=1e-6)
  - grad clip Norm(10.0)
  - loss = policy CE + 0.1 * WDL CE, policy logits masked with -inf

Run with:  uv run train
"""

import time

import torch
import torch.nn.functional as F

from .network.components import N_POLICY_CLASSES
from .network.model import N_INPUT_FEATURES, V1_5M_CONFIG

# --- config ----------------------------------------------------------------

BATCH_SIZE = 256
STEPS = 50
LR = 5e-4
WDL_LOSS_WEIGHT = 0.1

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def random_batch(
    batch_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds a random batch shaped like `V1Batch` in `crates/train/src/batcher.rs`.

    Returns `input`, `policy_illegal_mask`, `policy_targets`, `wdl_targets`.
    """
    input = torch.randn(batch_size, 64, N_INPUT_FEATURES, device=device)

    # ~10% of moves legal, with the sampled target forced legal so no row is
    # entirely masked out (an all -inf row softmaxes to nan).
    policy_targets = torch.randint(0, N_POLICY_CLASSES, (batch_size,), device=device)
    policy_illegal_mask = torch.rand(batch_size, N_POLICY_CLASSES, device=device) > 0.9
    policy_illegal_mask.scatter_(1, policy_targets.unsqueeze(1), False)

    wdl_targets = torch.randint(0, 3, (batch_size,), device=device)
    return input, policy_illegal_mask, policy_targets, wdl_targets


def main() -> None:
    torch.manual_seed(0)
    print(f"device {DEVICE}  batch {BATCH_SIZE}  steps {STEPS}")

    model = V1_5M_CONFIG.init().to(DEVICE)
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
    for step in range(STEPS):
        batch = random_batch(BATCH_SIZE, DEVICE)
        input, policy_illegal_mask, policy_targets, wdl_targets = batch

        start = time.perf_counter()

        output = model(input)
        policy_logits = output.policy_logits.masked_fill(
            policy_illegal_mask, float("-inf")
        )
        wdl_logits = output.wdl_logits

        policy_loss = F.cross_entropy(policy_logits, policy_targets)
        wdl_loss = F.cross_entropy(wdl_logits, wdl_targets)
        loss = policy_loss + WDL_LOSS_WEIGHT * wdl_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if DEVICE == "mps":
            torch.mps.synchronize()

        elapsed = time.perf_counter() - start
        times.append(elapsed)

        print(
            f"step {step:>3}  {elapsed:7.3f}s  loss {loss.item():7.4f}  "
            f"policy {policy_loss.item():7.4f}  wdl {wdl_loss.item():6.4f}  "
            f"gnorm {grad_norm.item():6.2f}"
        )

    # Step 0 includes lazy MPS kernel compilation, so report both.
    steady = times[1:]
    print()
    print(f"step 0 (incl. warmup) {times[0]:7.3f}s")
    print(f"steady median        {sorted(steady)[len(steady) // 2]:7.3f}s")
    print(f"steady mean          {sum(steady) / len(steady):7.3f}s")
    print(f"throughput           {BATCH_SIZE / (sum(steady) / len(steady)):7.1f} pos/s")


if __name__ == "__main__":
    main()
