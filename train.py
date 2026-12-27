#!/usr/bin/env python3
"""Entry point: train a neural network to play ASCII Tetris.

Usage:
    uv run python train.py
    uv run python train.py --generations 30 --workers 8
"""

from ascii_tetris_bot.trainer import main

if __name__ == "__main__":
    main()
