from typing import Final

__version__: Final[str]

def hello(name: str) -> str:
    """Returns a fixed greeting, proving the extension module loaded."""

def perft(fen: str, depth: int) -> int:
    """Counts leaf nodes reachable from `fen` at the given `depth` (perft).

    Raises `ValueError` if `fen` is not a valid FEN string.
    """
