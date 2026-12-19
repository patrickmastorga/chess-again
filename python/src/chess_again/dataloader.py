from collections.abc import Iterator
from pathlib import Path

import torch

from . import _rust


class V1TensorBatch:
    """A `V1Batch` with its arrays wrapped as tensors on a device."""

    def __init__(self, batch: _rust.V1Batch, device: str | torch.device) -> None:
        self.batch_size = batch.batch_size
        self.input = torch.from_numpy(batch.input).to(device)
        self.policy_illegal_mask = torch.from_numpy(batch.policy_illegal_mask).to(
            device
        )
        self.policy_targets = torch.from_numpy(batch.policy_targets).to(device)
        self.wdl_targets = torch.from_numpy(batch.wdl_targets).to(device)

    def __len__(self) -> int:
        return self.batch_size

    def __repr__(self) -> str:
        return (
            f"V1TensorBatch(batch_size={self.batch_size}, device={self.input.device})"
        )


class V1PretrainingData:
    """Batches drawn from every shard in `directory`, one shard at a time."""

    def __init__(
        self,
        directory: str | Path,
        batch_size: int,
        num_workers: int,
        seed: int,
        device: str | torch.device = "cpu",
    ) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"no such directory: {self.directory}")

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.device = device

        self.shards = sorted(self.directory.glob("shard-*.zst"))
        if not self.shards:
            raise FileNotFoundError(f"no shard-*.zst files in {self.directory}")

    def epochs(self) -> Iterator[Iterator[V1TensorBatch]]:
        """Iterates over one dataloader per shard, in shard order.

        ```
        for epoch in data.epochs():
            for batch in epoch:
                batch.input  # torch.Tensor on `device`
        ```
        """
        for i, shard in enumerate(self.shards):
            batches = _rust.v1_pretrain_dataloader(
                str(shard), self.batch_size, self.num_workers, self.seed ^ i
            )
            yield (V1TensorBatch(batch, self.device) for batch in batches)
