from typing import Final

import numpy as np

__version__: Final[str]

def hello(name: str) -> str:
    """Returns a fixed greeting, proving the extension module loaded."""

class V1Batch:
    """A batch of pretrain samples, as zero-copy numpy arrays."""

    @property
    def input(self) -> np.ndarray:
        """Input features, shape `[B, 64, 20]`, `float32`."""

    @property
    def policy_illegal_mask(self) -> np.ndarray:
        """Shape `[B, 4352]`, `bool`, `True` where the move is not legal."""

    @property
    def policy_targets(self) -> np.ndarray:
        """Shape `[B, 4352]`, `float32`, a distribution over the policy vector.

        Pretraining data is one-hot on the move played; self-play data is a
        full visit distribution.
        """

    @property
    def wdl_targets(self) -> np.ndarray:
        """Shape `[B, 3]`, `float32`: white win, draw, black win."""

    @property
    def batch_size(self) -> int:
        """Number of samples; short of the requested size on a shard's last batch."""

    def __len__(self) -> int: ...

class V1DataloaderIter:
    """Iterator over the batches of one shard.

    Returned by `V1Dataloader.__iter__`, which is also where the shard is read
    and decompressed.
    """

    def __iter__(self) -> V1DataloaderIter: ...
    def __next__(self) -> V1Batch:
        """Returns the next batch, or raises `StopIteration` at the end of the shard.

        Raises `OSError` if a record fails to decode.
        """

class V1Dataloader:
    """Source of batches from a single shard."""

    def __iter__(self) -> V1DataloaderIter:
        """Reads and decompresses the shard, then starts the worker threads.

        Raises `OSError` (e.g. `FileNotFoundError`) if the shard cannot be read.
        """

def v1_pretrain_dataloader(
    shard: str,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> V1Dataloader:
    """Creates a dataloader over one shard."""
