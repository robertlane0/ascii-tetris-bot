"""Board analysis, placement enumeration, and feature extraction for Tetris.

The bitboard layout uses 12 bits per row (one solid wall column on each side),
22 rows including the two hidden spawn rows, and a solid floor row.  This
makes collision checks and drops fast while matching the rules in
ascii-tetris/at.c (including SRS wall kicks).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .engine import BOARD_W, TOTAL_H, TYPE_COUNT, get_shapes

STRIDE = 12
ROWS = TOTAL_H + 1  # extra floor row
WALL_WORD = (1 << STRIDE) - 1
SIDE_WALLS = 1 | (1 << (STRIDE - 1))
FLOOR_ROW = TOTAL_H

# Action codes used in placement paths.
MOVE_LEFT = "L"
MOVE_RIGHT = "R"
ROTATE_CW = "X"
ROTATE_CCW = "Z"

# SRS kick tables copied from ascii-tetris/at.c.
_KICKS_JLSTZ = (
    (((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)),
     ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2))),
    (((0, 0), (1, 0), (1, 1), (0, -2), (1, -2)),
     ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2))),
    (((0, 0), (1, 0), (1, -1), (0, 2), (1, 2)),
     ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2))),
    (((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)),
     ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2))),
)
_KICKS_I = (
    (((0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)),
     ((0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1))),
    (((0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)),
     ((0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2))),
    (((0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)),
     ((0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1))),
    (((0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)),
     ((0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2))),
)


def _build_tables():
    shapes = get_shapes()
    cells: list[list[list[tuple[int, int]]]] = []
    masks: list[list[int]] = []
    for t in range(TYPE_COUNT):
        t_cells: list[list[tuple[int, int]]] = []
        t_masks: list[int] = []
        for rot in range(4):
            rc: list[tuple[int, int]] = []
            m = 0
            for r in range(4):
                for c in range(4):
                    if shapes[t, rot, r, c]:
                        rc.append((r, c))
                        m |= 1 << (r * STRIDE + c + 1)
            t_cells.append(rc)
            t_masks.append(m)
        cells.append(t_cells)
        masks.append(t_masks)
    return cells, masks


PIECE_CELLS, BASE_MASKS = _build_tables()
_ROW_BASE = [r * STRIDE for r in range(ROWS)]
_WALLS_ONLY = 0
for _r in range(ROWS):
    _WALLS_ONLY |= SIDE_WALLS << _ROW_BASE[_r]
_FLOOR_BITS = WALL_WORD << _ROW_BASE[FLOOR_ROW]
_ROW_WEIGHTS = np.uint64(1) << np.arange(1, BOARD_W + 1, dtype=np.uint64)


def board_to_bitboard(board: np.ndarray) -> int:
    """Convert the engine's (22, 10) occupancy array into a walled bitboard."""
    rows = (board != 0).astype(np.uint64)
    row_masks = rows @ _ROW_WEIGHTS
    b = _WALLS_ONLY | _FLOOR_BITS
    for r in range(TOTAL_H):
        b |= int(row_masks[r]) << _ROW_BASE[r]
    return b


def bitboard_to_rows(b: int) -> np.ndarray:
    """Return the 22 playable 10-bit row masks of a bitboard."""
    out = np.empty(TOTAL_H, dtype=np.uint16)
    mask10 = (1 << BOARD_W) - 1
    for r in range(TOTAL_H):
        out[r] = ((b >> _ROW_BASE[r]) & WALL_WORD) >> 1 & mask10
    return out


def rows_to_bitboard(row_masks: np.ndarray) -> int:
    b = _WALLS_ONLY | _FLOOR_BITS
    for r in range(TOTAL_H):
        b |= (int(row_masks[r]) & 0x3FF) << (_ROW_BASE[r] + 1)
    return b


def bitboard_to_board(b: int) -> np.ndarray:
    """Extract the (22, 10) occupancy grid from a bitboard."""
    rows = bitboard_to_rows(b)
    out = np.zeros((TOTAL_H, BOARD_W), dtype=np.uint8)
    for r in range(TOTAL_H):
        v = int(rows[r])
        for c in range(BOARD_W):
            out[r, c] = (v >> c) & 1
    return out


def piece_mask(t: int, rot: int, x: int, y: int) -> int:
    m = BASE_MASKS[t][rot]
    shift = y * STRIDE + x
    if shift >= 0:
        return m << shift
    return m >> (-shift)


def collides(b: int, t: int, rot: int, x: int, y: int) -> bool:
    if y < 0:
        return True
    return bool(b & piece_mask(t, rot, x, y))


def rotate_piece(
    b: int, t: int, rot: int, x: int, y: int, direction: int
) -> tuple[int, int] | None:
    """Apply SRS rotation with wall kicks. Returns new (x, y) or None."""
    to = (rot + (1 if direction > 0 else 3)) % 4
    if t == 1:  # O piece rotates in place
        return x, y
    kicks = _KICKS_I if t == 0 else _KICKS_JLSTZ
    idx = 0 if direction > 0 else 1
    for dx, dy in kicks[rot][idx]:
        nx = x + dx
        ny = y + dy
        if not collides(b, t, to, nx, ny):
            return nx, ny
    return None


def column_tops(board: np.ndarray) -> list[int]:
    """Topmost occupied row per column (TOTAL_H if empty)."""
    tops: list[int] = []
    for c in range(BOARD_W):
        nz = np.nonzero(board[:, c])[0]
        tops.append(int(nz[0]) if nz.size else TOTAL_H)
    return tops


def tops_from_rows(rows: np.ndarray) -> list[int]:
    tops: list[int] = []
    for c in range(BOARD_W):
        top = TOTAL_H
        bit = 1 << c
        for r in range(TOTAL_H):
            if rows[r] & bit:
                top = r
                break
        tops.append(top)
    return tops


def landing_y(t: int, rot: int, x: int, tops: list[int]) -> int:
    best = TOTAL_H + 4
    for r, c in PIECE_CELLS[t][rot]:
        col = x + c
        if col < 0 or col >= BOARD_W:
            return -99
        limit = tops[col] - 1 - r
        if limit < best:
            best = limit
    return best


class Placement:
    __slots__ = (
        "t", "rot", "x", "y", "path", "placed_mask", "cleared_mask",
        "lines", "board", "filled", "eroded",
    )

    def __init__(
        self,
        t: int,
        rot: int,
        x: int,
        y: int,
        path: str,
        placed_mask: int,
        filled: int,
        board: int,
        lines: int,
        cleared_mask: int,
        eroded: int,
    ) -> None:
        self.t = t
        self.rot = rot
        self.x = x
        self.y = y
        self.path = path
        self.placed_mask = placed_mask
        self.filled = filled
        self.board = board
        self.lines = lines
        self.cleared_mask = cleared_mask
        self.eroded = eroded

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Placement(t={self.t}, rot={self.rot}, x={self.x}, y={self.y}, "
            f"lines={self.lines}, path={self.path!r})"
        )


def drop_board(b: int, placed_mask: int) -> tuple[int, int, int, int]:
    """Add a piece to the board, clear full rows.

    Returns (new_board, lines, cleared_mask, eroded_cells).
    """
    filled = b | placed_mask
    full_rows: list[int] = []
    kept: list[int] = []
    for r in range(TOTAL_H):
        row = (filled >> _ROW_BASE[r]) & WALL_WORD
        if row == WALL_WORD:
            full_rows.append(r)
        else:
            kept.append(row)
    if not full_rows:
        return filled, 0, 0, 0
    cleared_mask = 0
    for r in full_rows:
        cleared_mask |= WALL_WORD << _ROW_BASE[r]
    keep_mask = 0
    for r in range(TOTAL_H):
        if r not in full_rows:
            keep_mask |= ((filled >> _ROW_BASE[r]) & WALL_WORD) << _ROW_BASE[r]
    eroded = (placed_mask & cleared_mask).bit_count()
    shifted = 0
    dest = TOTAL_H - 1
    for r in range(TOTAL_H - 1, -1, -1):
        if r in full_rows:
            continue
        row = (filled >> _ROW_BASE[r]) & WALL_WORD
        shifted |= row << _ROW_BASE[dest]
        dest -= 1
    new_board = shifted | _WALLS_ONLY | _FLOOR_BITS
    return new_board, len(full_rows), cleared_mask, eroded


def enumerate_placements(
    board: np.ndarray, t: int, rot: int, x: int, y: int
) -> list[Placement]:
    """Enumerate reachable placements for the active piece.

    BFS over horizontal moves and SRS rotations from the spawn position; every
    reachable (rotation, column) is dropped straight down.  Paths record the
    shortest key sequence that reaches that drop position.
    """
    b = board_to_bitboard(board)
    rows = bitboard_to_rows(b)
    tops = tops_from_rows(rows)
    start = (rot, x, y)
    parent: dict[tuple[int, int, int], tuple[tuple[int, int, int], str] | None] = {start: None}
    q = deque([start])
    seen_outcomes: dict[tuple[int, int, int], str] = {}

    def path_to(state: tuple[int, int, int]) -> str:
        parts: list[str] = []
        cur: tuple[int, int, int] | None = state
        while cur is not None:
            entry = parent[cur]
            if entry is None:
                break
            prev, action = entry
            parts.append(action)
            cur = prev
        parts.reverse()
        return "".join(parts)

    while q:
        st = q.popleft()
        r0, x0, y0 = st
        ly = landing_y(t, r0, x0, tops)
        if ly >= y0:
            pm = piece_mask(t, r0, x0, ly)
            if not (b & pm):
                key = (r0, x0, ly)
                if key not in seen_outcomes:
                    seen_outcomes[key] = path_to(st)
        for dx, act in ((-1, MOVE_LEFT), (1, MOVE_RIGHT)):
            nx = x0 + dx
            if not collides(b, t, r0, nx, y0):
                nxt = (r0, nx, y0)
                if nxt not in parent:
                    parent[nxt] = (st, act)
                    q.append(nxt)
        for direction, act in ((1, ROTATE_CW), (-1, ROTATE_CCW)):
            res = rotate_piece(b, t, r0, x0, y0, direction)
            if res is not None:
                nx, ny = res
                nrot = (r0 + (1 if direction > 0 else 3)) % 4
                nxt = (nrot, nx, ny)
                if nxt not in parent:
                    parent[nxt] = (st, act)
                    q.append(nxt)

    placements: list[Placement] = []
    for (r0, x0, ly), path in seen_outcomes.items():
        # Skip lock-out placements (entire piece comes to rest in the hidden
        # rows): the game ends immediately without merging the piece.
        if all(ly + r < 2 for r, _ in PIECE_CELLS[t][r0]):
            continue
        pm = piece_mask(t, r0, x0, ly)
        filled = b | pm
        new_b, lines, cleared_mask, eroded = drop_board(b, pm)
        placements.append(
            Placement(
                t, r0, x0, ly, path, pm, filled, new_b, lines, cleared_mask, eroded
            )
        )
    placements.sort(key=lambda p: (p.rot, p.x, p.y))
    return placements


def execute_path(game, path: str) -> None:
    """Apply a placement path to a FastGame, then hard drop."""
    for ch in path:
        if ch == MOVE_LEFT:
            game.move(-1)
        elif ch == MOVE_RIGHT:
            game.move(1)
        elif ch == ROTATE_CW:
            game.rotate(1)
        elif ch == ROTATE_CCW:
            game.rotate(-1)
    game.hard_drop()
