"""Train a neural network to play ASCII Tetris with evolutionary strategies.

The policy network scores every legal placement of the current piece from a
compact board-afterstate feature vector and picks the highest-scoring one.
Training uses antithetic OpenAI-style evolution strategies with ranked rewards,
Adam on the parameter vector, and multiprocessing over independent seeded
games.  The game engine comes from the ascii-tetris submodule; a ctypes build
is used for fast rollouts and the real terminal binary is driven through a
PTY for the final demonstration.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .engine import FastGame, ensure_game_binary, get_lib
from .features import FEATURE_DIM, placements_feature_matrix
from .model import MLP
from .pty_game import AsciiTetrisPTY, render_plain
from .tetris import enumerate_placements, execute_path

_WORKER_GAME: FastGame | None = None
_WORKER_NET: MLP | None = None
_WORKER_SIZES: tuple[int, ...] | None = None


def _run_episode(
    game: FastGame, net: MLP, seed: int, max_pieces: int
) -> tuple[int, int, int, int, bool]:
    game.reset(seed=seed, level=1)
    pieces = 0
    while pieces < max_pieces:
        s = game.state()
        if s["game_over"]:
            break
        placements = enumerate_placements(
            s["board"], s["cur_type"], s["cur_rot"], s["cur_x"], s["cur_y"]
        )
        if not placements:
            break
        feats = placements_feature_matrix(placements)
        scores = net.predict(feats)
        best = int(np.argmax(scores))
        execute_path(game, placements[best].path)
        pieces += 1
    s = game.state()
    return pieces, s["lines"], s["score"], s["level"], s["game_over"]


def _eval_seed_worker(task: tuple) -> tuple[float, int, int, int]:
    """Evaluate one parameter vector on one seed (runs inside a worker)."""
    global _WORKER_GAME, _WORKER_NET, _WORKER_SIZES
    theta, seed, sizes, max_pieces, shape_weight = task
    if _WORKER_GAME is None:
        _WORKER_GAME = FastGame()
    if _WORKER_NET is None or _WORKER_SIZES != sizes:
        _WORKER_NET = MLP(sizes)
        _WORKER_SIZES = sizes
    _WORKER_NET.set_flat_params(theta)
    pieces, lines, score, _level, _over = _run_episode(
        _WORKER_GAME, _WORKER_NET, seed, max_pieces
    )
    fitness = float(lines) + float(shape_weight) * float(pieces)
    return fitness, lines, pieces, score


def _aggregate(results: list[tuple[float, int, int, int]]) -> tuple[float, float, float, float]:
    n = max(1, len(results))
    return (
        sum(r[0] for r in results) / n,
        sum(r[1] for r in results) / n,
        sum(r[2] for r in results) / n,
        sum(r[3] for r in results) / n,
    )


def _evaluate_pty(net: MLP, seed: int, max_pieces: int) -> dict:
    """Play the real terminal game through a PTY using the trained network."""
    with AsciiTetrisPTY(seed=seed) as pty:
        pieces = 0
        while pieces < max_pieces:
            s = pty.state
            if s["game_over"] or s["cur_type"] < 0:
                break
            placements = enumerate_placements(
                s["board"], s["cur_type"], s["cur_rot"], s["cur_x"], s["cur_y"]
            )
            if not placements:
                break
            feats = placements_feature_matrix(placements)
            scores = net.predict(feats)
            best = int(np.argmax(scores))
            pty.send_actions(placements[best].path)
            pieces += 1
        s = pty.state
        return {
            "seed": seed,
            "pieces": pieces,
            "lines": int(s["lines"]),
            "score": int(s["score"]),
            "level": int(s["level"]),
            "status": s["status"],
            "screen": render_plain(pty.last_frame) if pty.last_frame else "",
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train a neural network to play ASCII Tetris.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--generations", type=int, default=55, help="ES generations")
    p.add_argument("--pairs", type=int, default=16, help="antithetic noise pairs per generation")
    p.add_argument("--train-seeds", type=int, default=4, help="common seeds per candidate")
    p.add_argument("--val-seeds", type=int, default=6, help="held-out validation seeds")
    p.add_argument("--train-pieces", type=int, default=400, help="piece cap during training rollouts")
    p.add_argument("--val-pieces", type=int, default=1000, help="piece cap during validation")
    p.add_argument("--eval-games", type=int, default=4, help="fresh fast-engine games after training")
    p.add_argument("--eval-pieces", type=int, default=2000, help="piece cap for final fast evaluation")
    p.add_argument("--pty-games", type=int, default=1, help="real ASCII terminal games to play (0 to skip)")
    p.add_argument("--pty-pieces", type=int, default=1500, help="piece cap for PTY games")
    p.add_argument("--hidden", type=int, default=12, help="hidden units in the policy MLP (0 = linear)")
    p.add_argument("--lr", type=float, default=0.03, help="Adam learning rate for ES updates")
    p.add_argument("--sigma", type=float, default=0.1, help="ES exploration noise")
    p.add_argument("--shape-reward", type=float, default=0.2, help="fitness bonus per surviving piece")
    p.add_argument("--val-every", type=int, default=5, help="run held-out validation every N generations")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1), help="worker processes")
    p.add_argument("--seed", type=int, default=0, help="random seed for ES noise / initial weights")
    p.add_argument("--out", type=str, default="models/policy.npz", help="where to save the best network")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    # Make sure native artifacts exist before forking workers.
    get_lib()
    ensure_game_binary()

    if args.hidden > 0:
        sizes = (FEATURE_DIM, args.hidden, 1)
    else:
        sizes = (FEATURE_DIM, 1)
    net = MLP(sizes, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    theta = net.flat_params().copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    adam_t = 0

    train_seeds = [1001 + i for i in range(args.train_seeds)]
    val_seeds = [17 + 31 * i for i in range(args.val_seeds)]
    print(
        f"Training policy MLP {sizes} ({net.param_count} parameters) with "
        f"{args.workers} workers, {args.generations} generations",
        flush=True,
    )
    print(
        f"Features: {FEATURE_DIM}  train seeds: {train_seeds}  "
        f"validation seeds: {val_seeds}",
        flush=True,
    )

    t0 = time.perf_counter()
    best_theta = theta.copy()
    best_key = (-1.0, -1.0)
    best_val_lines = 0.0
    best_val_pieces = 0.0
    history: list[dict] = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for gen in range(1, args.generations + 1):
            eps = rng.normal(0.0, 1.0, (args.pairs, theta.size)).astype(np.float32)
            thetas = np.empty((2 * args.pairs, theta.size), dtype=np.float32)
            thetas[0::2] = theta + args.sigma * eps
            thetas[1::2] = theta - args.sigma * eps

            tasks = [
                (th, seed, sizes, args.train_pieces, args.shape_reward)
                for th in thetas
                for seed in train_seeds
            ]
            flat_results = list(pool.map(_eval_seed_worker, tasks, chunksize=1))
            per_candidate = [
                flat_results[i * len(train_seeds) : (i + 1) * len(train_seeds)]
                for i in range(2 * args.pairs)
            ]
            agg = [_aggregate(r) for r in per_candidate]
            fits = np.array([a[0] for a in agg], dtype=np.float64)
            order = np.argsort(fits)
            ranks = np.empty(len(fits), dtype=np.float64)
            ranks[order] = np.linspace(-1.0, 1.0, len(fits))
            grad = np.zeros_like(theta)
            for i in range(args.pairs):
                grad += ranks[2 * i] * eps[i] - ranks[2 * i + 1] * eps[i]
            grad /= max(1, 2 * args.pairs) * args.sigma

            adam_t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            mh = m / (1.0 - 0.9**adam_t)
            vh = v / (1.0 - 0.999**adam_t)
            theta = (theta + args.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

            mean_fit = float(fits.mean())
            mean_lines = float(np.mean([a[1] for a in agg]))
            mean_pieces = float(np.mean([a[2] for a in agg]))
            elapsed = time.perf_counter() - t0
            line = (
                f"gen {gen:3d}/{args.generations}  "
                f"train_lines {mean_lines:6.1f}  train_pieces {mean_pieces:6.1f}  "
                f"fitness {mean_fit:6.1f}  elapsed {elapsed:5.1f}s"
            )
            rec: dict = {
                "gen": gen,
                "train_lines": mean_lines,
                "train_pieces": mean_pieces,
                "fitness": mean_fit,
            }

            if gen % args.val_every == 0 or gen == args.generations:
                val_tasks = [
                    (theta, seed, sizes, args.val_pieces, 0.0) for seed in val_seeds
                ]
                val_results = list(pool.map(_eval_seed_worker, val_tasks, chunksize=1))
                _vf, v_lines, v_pieces, v_score = _aggregate(val_results)
                key = (v_lines, v_pieces)
                if key > best_key:
                    best_key = key
                    best_theta = theta.copy()
                    best_val_lines = v_lines
                    best_val_pieces = v_pieces
                line += (
                    f"  |  val_lines {v_lines:6.1f}  val_pieces {v_pieces:6.1f}  "
                    f"best {best_val_lines:5.1f}"
                )
                rec.update(
                    {
                        "val_lines": v_lines,
                        "val_pieces": v_pieces,
                        "val_score": v_score,
                        "best_val_lines": best_val_lines,
                    }
                )
            print(line, flush=True)
            history.append(rec)

    net.set_flat_params(best_theta)
    out_path = Path(args.out)
    net.save(
        out_path,
        metadata={
            "feature_dim": FEATURE_DIM,
            "hidden": args.hidden,
            "generations": args.generations,
            "val_lines": best_val_lines,
            "val_pieces": best_val_pieces,
        },
    )
    print(
        f"\nSaved best model to {out_path} "
        f"(val_lines={best_val_lines:.1f}, val_pieces={best_val_pieces:.1f}, "
        f"training time {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # Final evaluation on fresh seeds with the fast engine.
    if args.eval_games > 0:
        print(f"\nFast-engine evaluation on {args.eval_games} fresh seeds (cap {args.eval_pieces} pieces):")
        eval_game = FastGame()
        all_lines, all_pieces = [], []
        for i in range(args.eval_games):
            seed = 7001 + i
            pieces, lines, score, level, over = _run_episode(
                eval_game, net, seed, args.eval_pieces
            )
            all_lines.append(lines)
            all_pieces.append(pieces)
            print(
                f"  seed {seed}: pieces={pieces} lines={lines} score={score} "
                f"level={level} game_over={over}",
                flush=True,
            )
        print(
            f"  mean: pieces={np.mean(all_pieces):.1f} lines={np.mean(all_lines):.1f}",
            flush=True,
        )

    # Demonstrate the trained network driving the real ASCII terminal game.
    if args.pty_games > 0:
        print(
            f"\nPlaying the real ascii-tetris terminal game via PTY "
            f"({args.pty_games} games, cap {args.pty_pieces} pieces):",
            flush=True,
        )
        for i in range(args.pty_games):
            seed = 9001 + i
            res = _evaluate_pty(net, seed, args.pty_pieces)
            print(
                f"  PTY seed {seed}: pieces={res['pieces']} lines={res['lines']} "
                f"score={res['score']} level={res['level']} status={res['status']}",
                flush=True,
            )
            if i == args.pty_games - 1 and res["screen"]:
                print("\nFinal rendered frame from the terminal game:")
                for row in res["screen"].rstrip().splitlines():
                    print("  " + row)


if __name__ == "__main__":
    main()
