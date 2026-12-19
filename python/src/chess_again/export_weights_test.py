"""Saves a randomly initialised 5M `V1Model` to `models/v1_5m.pth`.

Prints a sample of the model's output for one fixed input, so the Rust `load`
bin can be compared against it by eye.

    uv run export-weights
"""

from __future__ import annotations

from pathlib import Path

import torch

from chess_again.network.model import (
    N_INPUT_FEATURES,
    V1_5M_CONFIG,
    V1Model,
)

N_SQUARES = 64
BATCH_SIZE = 1
CHECKPOINT = Path("models/v1_5m.pth")


def main() -> None:
    torch.manual_seed(0)
    model = V1Model(V1_5M_CONFIG).eval()

    # Matches the fixed input in the Rust `load` bin: i * 0.01.
    n = BATCH_SIZE * N_SQUARES * N_INPUT_FEATURES
    input = (
        torch.arange(n, dtype=torch.float32)
        .mul(0.01)
        .reshape(BATCH_SIZE, N_SQUARES, N_INPUT_FEATURES)
    )

    with torch.no_grad():
        output = model(input)

    # Important to save only the state_dict
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"wrote {CHECKPOINT} ({CHECKPOINT.stat().st_size / 1e6:.1f} MB)")
    print(f"parameters:    {n_params:,}")
    print(f"policy_logits: {tuple(output.policy_logits.shape)}")
    print(f"wdl_logits:    {tuple(output.wdl_logits.shape)}")
    print(f"policy[0..4]:  {output.policy_logits.flatten()[:4].tolist()}")
    print(f"wdl:           {output.wdl_logits.flatten().tolist()}")


if __name__ == "__main__":
    main()
