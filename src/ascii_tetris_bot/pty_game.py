"""Adapter that plays the real ASCII Tetris terminal game through a PTY.

This launches the compiled ``ascii-tetris/at`` binary in a pseudo-terminal,
parses its ANSI/ASCII frames, and sends key presses just like a human player.
It is used to evaluate trained policies against the unmodified game UI.
"""

from __future__ import annotations

import fcntl
import os
import pty
import re
import select
import struct
import subprocess
import termios
import time
from pathlib import Path

import numpy as np

from .engine import (
    AT_BINARY,
    BOARD_W,
    HIDDEN_ROWS,
    TOTAL_H,
    TYPE_COUNT,
    ensure_game_binary,
)
from .tetris import PIECE_CELLS

FRAME_START = b"\x1b[0m\x1b[H"
FRAME_END = b"\x1b[J"

PIECE_SGR = {
    0: "1;96",  # I
    1: "1;93",  # O
    2: "1;95",  # T
    3: "1;92",  # S
    4: "1;91",  # Z
    5: "1;94",  # J
    6: "1;97",  # L
}
SGR_TO_TYPE = {v: k for k, v in PIECE_SGR.items()}
GHOST_SGR = "90"

KEY_FOR_ACTION = {"L": b"a", "R": b"d", "X": b"x", "Z": b"z"}


def _line_chars(raw_line: bytes) -> tuple[str, list[str]]:
    """Strip ANSI codes from a rendered line while keeping per-char SGR state."""
    chars: list[str] = []
    colors: list[str] = []
    sgr = "0"
    i = 0
    n = len(raw_line)
    while i < n:
        b = raw_line[i]
        if b == 27:  # ESC
            if i + 1 < n and raw_line[i + 1] == ord("["):
                j = i + 2
                while j < n and not (0x40 <= raw_line[j] <= 0x7E):
                    j += 1
                if j < n:
                    final = chr(raw_line[j])
                    if final == "m":
                        sgr = raw_line[i + 2 : j].decode("ascii", "replace")
                    i = j + 1
                    continue
            i += 1
            continue
        ch = chr(b)
        if ch != "\r":
            chars.append(ch)
            colors.append(sgr)
        i += 1
    return "".join(chars), colors


class AsciiTetrisPTY:
    """Drive the real terminal binary and parse its rendered frames."""

    def __init__(
        self,
        seed: int = 1,
        level: int = 1,
        *,
        binary: Path | None = None,
        cols: int = 80,
        rows: int = 24,
        timeout: float = 3.0,
    ) -> None:
        self.timeout = timeout
        self.binary = Path(binary) if binary is not None else ensure_game_binary()
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        self.proc = subprocess.Popen(
            [str(self.binary), "--seed", str(seed), "--level", str(level)],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        self._buf = b""
        self._closed = False
        self.last_frame: bytes | None = None
        self._wait_for_title()
        # Start the game from the title screen.
        os.write(self.master, b"\r")
        self.state = self._read_playing_frame()

    # ------------------------------------------------------------------
    # PTY plumbing
    # ------------------------------------------------------------------
    def _read_some(self, timeout: float) -> bytes:
        r, _, _ = select.select([self.master], [], [], max(0.0, timeout))
        if not r:
            return b""
        try:
            data = os.read(self.master, 65536)
        except OSError:
            return b""
        if not data:
            raise RuntimeError("ascii-tetris process closed its PTY")
        self._buf += data
        return data

    def _wait_for_title(self) -> None:
        deadline = time.monotonic() + self.timeout
        while b"ENTER" not in self._buf:
            if time.monotonic() > deadline:
                raise TimeoutError("ascii-tetris title screen did not appear")
            self._read_some(0.1)
        # Drain any extra bytes still in flight (the title is drawn in one write).
        while True:
            data = self._read_some(0.01)
            if not data:
                break
        self._buf = b""

    def _pop_frame(self) -> bytes | None:
        data = self._buf
        pos = data.find(FRAME_START)
        if pos < 0:
            # Keep only a possible partial frame prefix.
            keep = len(FRAME_START) - 1
            self._buf = data[-keep:] if len(data) > keep else data
            if FRAME_START.startswith(self._buf):
                return None
            self._buf = b""
            return None
        latest: bytes | None = None
        while True:
            end = data.find(FRAME_END, pos)
            if end < 0:
                self._buf = data[pos:]
                return latest
            latest = data[pos : end + len(FRAME_END)]
            after = end + len(FRAME_END)
            nxt = data.find(FRAME_START, after)
            if nxt < 0:
                self._buf = data[after:]
                return latest
            pos = nxt

    def _read_playing_frame(self) -> dict:
        deadline = time.monotonic() + self.timeout
        while True:
            frame = self._pop_frame()
            if frame is not None:
                state, _lines = parse_game_frame(frame)
                if state is not None:
                    self.last_frame = frame
                    return state
            if time.monotonic() > deadline:
                raise TimeoutError("timed out waiting for game frame")
            self._read_some(0.05)

    def send_raw(self, data: bytes) -> None:
        os.write(self.master, data)

    def send_actions(self, path: str) -> dict:
        """Send a placement path (L/R/X/Z) followed by hard drop."""
        payload = b"".join(KEY_FOR_ACTION[ch] for ch in path) + b" "
        os.write(self.master, payload)
        self.state = self._read_playing_frame()
        return self.state

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.poll() is None:
                try:
                    os.write(self.master, b"q")
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=0.5)
        finally:
            try:
                os.close(self.master)
            except OSError:
                pass

    def __enter__(self) -> "AsciiTetrisPTY":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def parse_game_frame(frame: bytes) -> tuple[dict | None, list[str] | None]:
    """Parse one rendered frame into a game state dict."""
    raw_lines = frame.split(b"\r\n")
    if len(raw_lines) < 24:
        return None, None
    plain_lines: list[str] = []
    color_lines: list[list[str]] = []
    for raw in raw_lines[:24]:
        text, colors = _line_chars(raw)
        plain_lines.append(text)
        color_lines.append(colors)

    header = plain_lines[0]
    m = re.search(r"STATUS\s+(PLAYING|GAME OVER|PAUSED)", header)
    if not m:
        return None, None
    status = m.group(1)

    def panel_number(line_idx: int) -> int | None:
        text = plain_lines[line_idx]
        # Panel starts at column 28 (after board column).
        tail = text[28:] if len(text) > 28 else text
        dm = re.search(r"\d+", tail)
        return int(dm.group(0)) if dm else None

    score = panel_number(14) or 0
    lines_vals: tuple[int, int] | None = None
    tail = plain_lines[17][28:] if len(plain_lines[17]) > 28 else plain_lines[17]
    nums = re.findall(r"\d+", tail)
    if len(nums) >= 2:
        lines_vals = (int(nums[0]), int(nums[1]))
    lines_cleared, level = lines_vals if lines_vals else (0, 1)

    state: dict = {
        "status": status,
        "game_over": status == "GAME OVER",
        "score": score,
        "lines": lines_cleared,
        "level": level,
        "board": np.zeros((TOTAL_H, BOARD_W), dtype=np.uint8),
        "cur_type": -1,
        "cur_rot": 0,
        "cur_x": 3,
        "cur_y": HIDDEN_ROWS,
        "pieces": 0,
    }
    if status != "PLAYING":
        return state, plain_lines

    # Parse 20 visible board rows (frame lines 2..21).
    occ_vis = np.zeros((20, BOARD_W), dtype=np.bool_)
    cell_sgr: list[list[str | None]] = [[None] * BOARD_W for _ in range(20)]
    for vr in range(20):
        li = vr + 2
        text = plain_lines[li]
        colors = color_lines[li]
        # Expected layout: "  |" + 20 board chars + "|" ...
        if len(text) < 24 or text[2] != "|":
            return None, None
        for c in range(BOARD_W):
            p = 3 + 2 * c
            frag = text[p : p + 2]
            if frag == "[]":
                occ_vis[vr, c] = True
                cell_sgr[vr][c] = colors[p] if p < len(colors) else None

    # Identify active piece from its spawn cells and SGR color.
    active_type = -1
    active_x = 3
    active_cells: list[tuple[int, int]] = []
    for t in range(TYPE_COUNT):
        x = 4 if t == 1 else 3
        cells = [(r, x + c) for r, c in PIECE_CELLS[t][0]]
        if any(r >= 20 or col >= BOARD_W or not occ_vis[r, col] for r, col in cells):
            continue
        if all(cell_sgr[r][col] == PIECE_SGR[t] for r, col in cells):
            active_type = t
            active_x = x
            active_cells = cells
            break
    if active_type < 0:
        # Active piece may be resting/overlapping ghost; fall back to first
        # spawn-like colored group. If still unknown, treat as terminal-ish.
        return state, plain_lines

    board = state["board"]
    for vr in range(20):
        board[vr + HIDDEN_ROWS, :] = occ_vis[vr, :]
    for r, c in active_cells:
        board[r + HIDDEN_ROWS, c] = 0

    state["cur_type"] = active_type
    state["cur_x"] = active_x
    state["cur_y"] = HIDDEN_ROWS
    state["board"] = board
    return state, plain_lines


def render_plain(frame: bytes) -> str:
    lines = [_line_chars(raw)[0] for raw in frame.split(b"\r\n")]
    return "\n".join(lines)
