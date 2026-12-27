# ASCII Tetris Bot

A Python project that **trains a neural network to play ASCII Tetris**. It
uses the C game [`ascii-tetris`](https://github.com/robertlane0/ascii-tetris/) as the
environment, with a fast `ctypes` engine bridge for training and a
pseudo-terminal adapter that plays the real ANSI/ASCII terminal game for the
final demonstration.

## Quick start

```sh
uv sync                 # install Python dependencies (numpy)
uv run python train.py  # train, save model, evaluate in-engine and via PTY
```

Or use the installed project script (same command):

```sh
uv run ascii-tetris-bot
```

To add the Git submodule:

```sh
git submodule update --init --recursive
uv sync
```

The trainer automatically builds:

- `ascii-tetris/at` with `make` (for PTY evaluation)
- `build/libatbot_engine.so` with `$CC` (`cc` by default) from
  `src/ascii_tetris_bot/native_shim.c`, which includes `ascii-tetris/at.c`
  without modifying the submodule

Example quick run:

```sh
uv run python train.py --generations 55 --workers 16
```

Common options (`uv run python train.py --help` lists all of them):

| Option | Default | Meaning |
| --- | --- | --- |
| `--generations` | `55` | Evolution-strategy generations |
| `--pairs` | `16` | Antithetic noise pairs per generation |
| `--hidden` | `12` | Hidden units in the policy MLP (`0` = linear) |
| `--train-pieces` | `400` | Piece cap per training rollout |
| `--val-pieces` | `1000` | Piece cap for held-out validation |
| `--pty-games` | `1` | Real terminal games to play after training (`0` disables) |
| `--workers` | `min(16, cpu_count)` | Parallel rollout processes |
| `--out` | `models/policy.npz` | Saved model path |

## How it works

1. **Environment bridge** (`engine.py`, `native_shim.c`)
   - `native_shim.c` includes the submodule's `at.c` in one translation unit
     and exports a small C API (`atbot_new`, `atbot_get_state`,
     `atbot_move`, `atbot_rotate`, `atbot_hard_drop`, ...).
   - `engine.py` loads the shared library with `ctypes`; `FastGame` mirrors the
     real engine rules exactly (SRS kicks, 7-bag, lock delay, scoring).

2. **Placements and features** (`tetris.py`, `features.py`)
   - A 12-bits-per-row bitboard (walls + floor) mirrors the 22x10 board.
   - For each piece, a BFS over horizontal moves and SRS rotations enumerates
     all reachable placements and records the shortest key sequence to reach
     each drop position.
   - Each resulting board afterstate is described by 30 normalized features:
     lines cleared, eroded cells, landing height, aggregate height, bumpiness,
     holes, row/column transitions, wells, near-complete rows, column heights,
     etc. Feature extraction is implemented in C for speed.

3. **Policy network** (`model.py`)
   - A fully connected MLP (`30 -> 12 tanh -> 1`, 385 parameters, numpy only)
     scores every legal placement; the highest-scoring placement is played.
   - `MLP` includes backpropagation and `Adam` support, plus `.npz` save/load.

4. **Training** (`trainer.py`, `train.py`)
   - Antithetic OpenAI-style evolution strategies with rank-normalized rewards
     and Adam updates, evaluated in parallel across seeded games.
   - Fitness is `lines + 0.2 * pieces` during training (shaping survival while
     rewarding line clears); the best parameter vector on held-out seeds is
     saved.
   - Final evaluation runs on fresh seeds with the fast engine and then plays
     the **real terminal binary** (`ascii-tetris/at`) in a PTY, parsing its
     ANSI/ASCII frames and sending key presses (`a`/`d`/`x`/`z`/space).

5. **PTY adapter** (`pty_game.py`)
   - Launches `at --seed N --level 1` in a pseudo-terminal, parses its rendered
     24-line frame (colors identify piece types, the active spawn piece and
     ghost cells), extracts the board/score/lines/level/status, and sends key
     sequences for each chosen placement.

## Project layout

```text
train.py                              entry point script
src/ascii_tetris_bot/
  engine.py                           ctypes bridge to compiled C engine
  native_shim.c                       C wrapper around ascii-tetris/at.c
  tetris.py                           bitboards, placement enumeration, SRS kicks
  features.py                         30 board-afterstate features (+ C batch call)
  model.py                            numpy MLP, Adam, placement policy
  trainer.py                          evolution-strategy trainer and evaluation
  pty_game.py                         real terminal game adapter / frame parser
ascii-tetris/                         upstream C game (git submodule)
models/policy.npz                     trained policy weights
```

## Results

The checked-in `models/policy.npz` was produced by the default training run
(`uv run python train.py --out models/policy.npz`, 55 generations, 16 workers,
~187 s). Held-out validation cleared ~398 lines per 1000-piece game by
generation 40 and finished at **397.7 lines / 1000 pieces**.

Final evaluation on fresh seeds (fast engine, 2000-piece cap):

| Seed | Pieces | Lines | Score | Level |
| --- | ---: | ---: | ---: | ---: |
| 7001 | 2000 | 798 | 4,083,030 | 80 |
| 7002 | 2000 | 798 | 4,013,452 | 80 |
| 7003 | 2000 | 797 | 4,045,760 | 80 |
| 7004 | 2000 | 798 | 4,039,456 | 80 |

All four games were still alive at the 2000-piece cap (~798 lines each).

Real terminal game through the PTY adapter (`at --seed 9001 --level 1`):

```text
PTY seed 9001: pieces=1500 lines=598 score=2278770 level=60 status=PLAYING
```

```text
  ASCII TETRIS                STATUS  PLAYING
  +--------------------+      NEXT
  |      [][]          |        []
  |        [][]        |      [][][]
  |                    |        [][]
  |                    |      [][]
  |                    |      []
  |                    |      [][][]
  |                    |
  |                    |      HOLD
  |                    |      --
  |                    |
  |                    |
  |                    |      SCORE
  |                    |      2278770
  |                    |
  |                    |      LINES      LEVEL
  |      ::::          |      598        60
  |        ::::        |
  |        [][]    [][]|      BEST
  |[][]    [][][]  [][]|      2278770
  |[][]  [][][][][][][]|
  +--------------------+
  Arrows/WASD move  Up/X/Z rotate  Space drop  C hold  P pause  Q quit
```

Smoke tests (placement bitboards vs. C engine, C vs. Python features, PTY
parser vs. engine, model save/load):

```sh
uv run python -m unittest discover -s tests -v
```

