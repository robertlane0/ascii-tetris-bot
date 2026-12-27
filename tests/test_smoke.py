"""Smoke tests for the engine bridge, placements, PTY parser, and neural net."""

from __future__ import annotations

import unittest

import numpy as np

from ascii_tetris_bot.engine import FastGame
from ascii_tetris_bot.features import FEATURE_DIM, placements_feature_matrix
from ascii_tetris_bot.model import MLP
from ascii_tetris_bot.pty_game import AsciiTetrisPTY
from ascii_tetris_bot.tetris import (
    bitboard_to_rows,
    enumerate_placements,
    execute_path,
)


class SmokeTests(unittest.TestCase):
    def test_placement_enumeration_matches_engine(self) -> None:
        game = FastGame(seed=123)
        rng = np.random.default_rng(1)
        checked = 0
        for ep in range(15):
            game.reset(seed=100 + ep)
            while checked < 400:
                s = game.state()
                if s["game_over"]:
                    break
                placements = enumerate_placements(
                    s["board"], s["cur_type"], s["cur_rot"], s["cur_x"], s["cur_y"]
                )
                self.assertTrue(placements)
                pl = placements[int(rng.integers(len(placements)))]
                execute_path(game, pl.path)
                ns = game.state()
                checked += 1
                if ns["game_over"]:
                    break
                expected = bitboard_to_rows(pl.board) & 0x3FF
                got = np.array(
                    [
                        sum(int(ns["board"][r, c] != 0) << c for c in range(10))
                        for r in range(22)
                    ],
                    dtype=np.uint16,
                )
                np.testing.assert_array_equal(expected, got)
                self.assertEqual(ns["lines"] - s["lines"], pl.lines)
        self.assertGreater(checked, 50)

    def test_feature_batch_matches_python_reference(self) -> None:
        from ascii_tetris_bot.features import placement_features

        game = FastGame(seed=5)
        s = game.state()
        placements = enumerate_placements(
            s["board"], s["cur_type"], s["cur_rot"], s["cur_x"], s["cur_y"]
        )
        fast = placements_feature_matrix(placements)
        ref = np.stack([placement_features(p) for p in placements])
        np.testing.assert_allclose(fast, ref, atol=1e-5)
        self.assertEqual(fast.shape[1], FEATURE_DIM)

    def test_pty_adapter_matches_engine_play(self) -> None:
        with AsciiTetrisPTY(seed=3) as pty:
            game = FastGame(seed=3)
            for _ in range(12):
                s = game.state()
                ps = pty.state
                self.assertEqual(s["cur_type"], ps["cur_type"])
                self.assertEqual(s["score"], ps["score"])
                self.assertEqual(s["lines"], ps["lines"])
                np.testing.assert_array_equal(
                    s["board"][2:] != 0, ps["board"][2:] != 0
                )
                placements = enumerate_placements(
                    s["board"], s["cur_type"], s["cur_rot"], s["cur_x"], s["cur_y"]
                )
                feats = placements_feature_matrix(placements)
                agg = feats[:, 3] * 220.0
                lines = feats[:, 0] * 4.0
                holes = feats[:, 7] * 50.0
                bump = feats[:, 4] * 70.0
                score = (
                    -0.510066 * agg
                    + 0.760666 * lines
                    - 0.35663 * holes
                    - 0.184483 * bump
                )
                pl = placements[int(np.argmax(score))]
                execute_path(game, pl.path)
                pty.send_actions(pl.path)

    def test_mlp_save_load(self) -> None:
        import tempfile
        from pathlib import Path

        net = MLP((FEATURE_DIM, 8, 1), seed=2)
        x = np.random.default_rng(0).normal(size=(5, FEATURE_DIM)).astype(np.float32)
        y = net.predict(x)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.npz"
            net.save(path, metadata={"step": 1})
            loaded = MLP.load(path)
            np.testing.assert_allclose(y, loaded.predict(x), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
