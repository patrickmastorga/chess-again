"""Forward-only inference benchmark for V1.

Measures raw forward throughput to give a theoretical ceiling on AlphaZero MCTS
self-play. No autograd, no optimizer, no backward pass.

Self-play cost is roughly:

    games * moves * mcts_sims  forward passes

each of which is a batch of one position. This benchmark uses a fixed batch to
measure peak achievable throughput; real MCTS batches are smaller and fill
unevenly, so treat the result as an upper bound, not a prediction.

Run with:  uv run inference
"""

import time

import torch

from .network.model import N_INPUT_FEATURES, V1_5M_CONFIG

# --- config ----------------------------------------------------------------

BATCH_SIZE = 64
ITERS = 200
WARMUP = 20
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# fp32 for now; switch to torch.float16 to test half precision.
# DTYPE = torch.float32
DTYPE = torch.float16


def main() -> None:
    torch.manual_seed(0)
    print(
        f"device {DEVICE}  dtype {str(DTYPE).replace('torch.', '')}  "
        f"batch {BATCH_SIZE}  iters {ITERS}"
    )

    model = V1_5M_CONFIG.init().to(DEVICE, dtype=DTYPE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params:,}")

    # eval() + no_grad(): inference mode, no dropout to disable but this is the
    # correct mode for MCTS and lets MPS skip autograd bookkeeping entirely.
    model.eval()
    x = torch.randn(BATCH_SIZE, 64, N_INPUT_FEATURES, device=DEVICE, dtype=DTYPE)

    def sync() -> None:
        if DEVICE == "mps":
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(WARMUP):
            model(x)
        sync()

        times = []
        for _ in range(ITERS):
            start = time.perf_counter()
            model(x)
            sync()
            times.append(time.perf_counter() - start)

    times.sort()
    median = times[len(times) // 2]
    mean = sum(times) / len(times)

    positions_per_sec = BATCH_SIZE / median
    print()
    print(f"warmup               {WARMUP} iters (excluded)")
    print(f"median               {median * 1000:9.3f} ms")
    print(f"mean                 {mean * 1000:9.3f} ms")
    print(f"min                  {times[0] * 1000:9.3f} ms")
    print(f"throughput           {positions_per_sec:9.1f} pos/s")
    print()

    # Translate to self-play cost: one forward pass per MCTS simulation.
    for sims in (64, 128, 256):
        per_move = sims / positions_per_sec
        game = per_move * 80  # ~80 moves per game
        print(
            f"  {sims:>3} sims/move -> {per_move * 1000:7.1f} ms/move  "
            f"{game:6.2f} s/game  {1 / game:5.2f} games/s"
        )


if __name__ == "__main__":
    main()
