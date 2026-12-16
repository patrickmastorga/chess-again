"""Sanity check that the compiled Rust extension is importable and correct.

Run with:  uv run hello-rust
"""

from chess_again import _rust

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def main() -> None:
    print(f"module     {_rust.__file__}")
    print(f"version    {_rust.__version__}")
    print()
    print(_rust.hello("python"))
    print()

    for depth in range(1, 5):
        got = _rust.perft(STARTING_FEN, depth)
        print(f"perft({depth})  {got:>9,}")

    print()


if __name__ == "__main__":
    main()
