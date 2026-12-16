import platform

import mlx.core as mx
import torch


def main() -> None:
    print(f"python {platform.python_version()} ({platform.machine()})")
    print()

    # --- PyTorch -----------------------------------------------------------
    print(f"torch          {torch.__version__}")
    print(f"  mps built    {torch.backends.mps.is_built()}")
    print(f"  mps avail    {torch.backends.mps.is_available()}")

    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    a = torch.ones(2, 3, device=device)
    b = torch.ones(3, 2, device=device)
    print(f"  matmul       {tuple((a @ b).shape)} on {device}")
    print()

    # --- MLX ---------------------------------------------------------------
    print("mlx")
    print(f"  device       {mx.default_device()}")
    print(f"  metal avail  {mx.metal.is_available()}")

    x = mx.ones((2, 3))
    y = mx.ones((3, 2))
    print(f"  matmul       {tuple((x @ y).shape)}")
    print()

    # --- Sanity: the two agree --------------------------------------------
    same = (a @ b).cpu().numpy() == (x @ y)
    print(f"torch and mlx agree: {same.all()}")


if __name__ == "__main__":
    main()
