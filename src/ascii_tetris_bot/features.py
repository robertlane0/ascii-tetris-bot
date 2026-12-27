"""Feature extraction for board afterstates used by the learned policy."""

from __future__ import annotations

import numpy as np

from .engine import BOARD_W, TOTAL_H
from .tetris import STRIDE, Placement, bitboard_to_rows, PIECE_CELLS

# Masks for the 22 playable rows (excluding the synthetic floor row).
_PLAYABLE_ROWS_MASK = 0
for _r in range(TOTAL_H):
    _PLAYABLE_ROWS_MASK |= 0x7FE << (_r * STRIDE)

_TRANS_ROWS_MASK = 0
for _r in range(TOTAL_H - 1):
    _TRANS_ROWS_MASK |= 0x7FE << (_r * STRIDE)

_COLUMN_MASKS: list[int] = []
for _c in range(BOARD_W):
    m = 0
    for _r in range(TOTAL_H):
        m |= 1 << (_r * STRIDE + _c + 1)
    _COLUMN_MASKS.append(m)

FEATURE_NAMES = [
    "lines",
    "eroded_cells",
    "landing_height",
    "aggregate_height",
    "bumpiness",
    "max_height",
    "min_height",
    "holes",
    "row_transitions",
    "column_transitions",
    "wells",
    "rows_ge9",
    "rows_ge8",
    "top4_occupancy",
    "hole_depth_sq",
    "height_std",
    "lines_squared",
    "col_height_0",
    "col_height_1",
    "col_height_2",
    "col_height_3",
    "col_height_4",
    "col_height_5",
    "col_height_6",
    "col_height_7",
    "col_height_8",
    "col_height_9",
    "row_fill_mean",
    "row_fill_max",
    "bottom_occupancy",
]
FEATURE_DIM = len(FEATURE_NAMES)


def board_features(
    board: int,
    *,
    lines: int = 0,
    eroded: int = 0,
    landing_height: float = 0.0,
) -> np.ndarray:
    """Extract a normalized feature vector from a bitboard afterstate."""
    rows = [0] * TOTAL_H
    x = board
    for r in range(TOTAL_H):
        rows[r] = ((x >> (r * STRIDE)) & 0xFFF) >> 1
        rows[r] &= 0x3FF

    heights = [0] * BOARD_W
    holes = 0
    hole_sq = 0
    for c in range(BOARD_W):
        occ_bits = board & _COLUMN_MASKS[c]
        occ = occ_bits.bit_count()
        if occ == 0:
            continue
        lowest = occ_bits & -occ_bits
        top = (lowest.bit_length() - 1) // STRIDE
        h = TOTAL_H - top
        heights[c] = h
        holes_c = TOTAL_H - top - occ
        holes += holes_c
        hole_sq += holes_c * holes_c

    agg_height = sum(heights)
    max_height = max(heights)
    min_height = min(heights)
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(BOARD_W - 1))
    mean_h = agg_height / BOARD_W
    std_h = (sum((h - mean_h) ** 2 for h in heights) / BOARD_W) ** 0.5

    rows_ge9 = 0
    rows_ge8 = 0
    row_trans = 0
    row_fill_sum = 0
    row_fill_max = 0
    for row in rows:
        fill = row.bit_count()
        row_fill_sum += fill
        if fill > row_fill_max:
            row_fill_max = fill
        if fill >= 9:
            rows_ge9 += 1
        if fill >= 8:
            rows_ge8 += 1
        row_trans += ((row ^ (row >> 1)) & 0x1FF).bit_count()
        row_trans += (1 - (row & 1)) + (1 - ((row >> 9) & 1))

    play = board & _PLAYABLE_ROWS_MASK
    col_trans = (((play ^ (play >> STRIDE)) & _TRANS_ROWS_MASK).bit_count()
                 + rows[0].bit_count() + (BOARD_W - rows[TOTAL_H - 1].bit_count()))

    # Cumulative well depth: empty cell with both horizontal neighbours filled.
    runs = [0] * BOARD_W
    wells = 0
    for row in rows:
        occ_ext = (row << 1) | 1 | (1 << 11)
        well_mask = (~row & 0x3FF) & occ_ext & ((occ_ext >> 2) & 0x3FF)
        if well_mask:
            for c in range(BOARD_W):
                if (well_mask >> c) & 1:
                    runs[c] += 1
                    wells += runs[c]
                else:
                    runs[c] = 0
        else:
            runs = [0] * BOARD_W

    top4 = sum(rows[r].bit_count() for r in range(4))
    bottom = sum(rows[r].bit_count() for r in range(TOTAL_H - 4, TOTAL_H))

    feats = np.zeros(FEATURE_DIM, dtype=np.float32)
    feats[0] = lines / 4.0
    feats[1] = eroded / 4.0
    feats[2] = landing_height / 22.0
    feats[3] = agg_height / 220.0
    feats[4] = bumpiness / 70.0
    feats[5] = max_height / 22.0
    feats[6] = min_height / 22.0
    feats[7] = holes / 50.0
    feats[8] = row_trans / 100.0
    feats[9] = col_trans / 100.0
    feats[10] = wells / 50.0
    feats[11] = rows_ge9 / 22.0
    feats[12] = rows_ge8 / 22.0
    feats[13] = top4 / 40.0
    feats[14] = hole_sq / 150.0
    feats[15] = std_h / 10.0
    feats[16] = (lines * lines) / 16.0
    for c in range(BOARD_W):
        feats[17 + c] = heights[c] / 22.0
    feats[27] = row_fill_sum / 220.0
    feats[28] = row_fill_max / 10.0
    feats[29] = bottom / 40.0
    return feats


def placement_landing_height(p: Placement) -> float:
    cells = PIECE_CELLS[p.t][p.rot]
    total = 0
    for r, _c in cells:
        total += TOTAL_H - (p.y + r)
    return total / 4.0


def placement_features(p: Placement) -> np.ndarray:
    return board_features(
        p.board,
        lines=p.lines,
        eroded=p.eroded,
        landing_height=placement_landing_height(p),
    )


def placements_feature_matrix(placements: list[Placement]) -> np.ndarray:
    """Vectorized feature matrix using the C implementation."""
    import ctypes

    from .engine import get_lib

    n = len(placements)
    if n == 0:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    rows = np.empty((n, TOTAL_H), dtype=np.uint16)
    lines = np.empty(n, dtype=np.int32)
    eroded = np.empty(n, dtype=np.int32)
    landing = np.empty(n, dtype=np.float32)
    for i, p in enumerate(placements):
        b = p.board
        for r in range(TOTAL_H):
            rows[i, r] = (((b >> (r * STRIDE)) & 0xFFF) >> 1) & 0x3FF
        lines[i] = p.lines
        eroded[i] = p.eroded
        landing[i] = placement_landing_height(p)
    out = np.empty((n, FEATURE_DIM), dtype=np.float32)
    lib = get_lib()
    ushort_p = ctypes.POINTER(ctypes.c_ushort)
    int_p = ctypes.POINTER(ctypes.c_int)
    float_p = ctypes.POINTER(ctypes.c_float)
    lib.atbot_features_batch(
        rows.ctypes.data_as(ushort_p),
        n,
        lines.ctypes.data_as(int_p),
        eroded.ctypes.data_as(int_p),
        landing.ctypes.data_as(float_p),
        out.ctypes.data_as(float_p),
    )
    return out


def board_vector_from_state(board: np.ndarray) -> np.ndarray:  # pragma: no cover
    """Convenience helper used in debugging."""
    return bitboard_to_rows(board)
