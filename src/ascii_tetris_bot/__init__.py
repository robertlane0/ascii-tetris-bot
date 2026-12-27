"""ASCII Tetris bot package."""

from __future__ import annotations


def main() -> None:
    from .trainer import main as train_main

    train_main()
