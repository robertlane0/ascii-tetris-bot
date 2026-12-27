"""Fast ctypes binding to the C engine from the ascii-tetris submodule."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

BOARD_W = 10
VIEW_H = 20
HIDDEN_ROWS = 2
TOTAL_H = VIEW_H + HIDDEN_ROWS
QUEUE_LEN = 5
TYPE_COUNT = 7
PIECE_NAMES = ("I", "O", "T", "S", "Z", "J", "L")

ROOT = Path(__file__).resolve().parents[2]
SUBMODULE = ROOT / "ascii-tetris"
AT_SOURCE = SUBMODULE / "at.c"
SHIM_SOURCE = Path(__file__).resolve().parent / "native_shim.c"
BUILD_DIR = ROOT / "build"
LIB_PATH = BUILD_DIR / "libatbot_engine.so"
AT_BINARY = SUBMODULE / "at"


class AtState(ctypes.Structure):
    _fields_ = [
        ("board", (ctypes.c_ubyte * BOARD_W) * TOTAL_H),
        ("cur_type", ctypes.c_int),
        ("cur_rot", ctypes.c_int),
        ("cur_x", ctypes.c_int),
        ("cur_y", ctypes.c_int),
        ("ghost_y", ctypes.c_int),
        ("hold_type", ctypes.c_int),
        ("can_hold", ctypes.c_int),
        ("next", ctypes.c_int * QUEUE_LEN),
        ("score", ctypes.c_int),
        ("lines", ctypes.c_int),
        ("level", ctypes.c_int),
        ("start_level", ctypes.c_int),
        ("pieces", ctypes.c_int),
        ("combo", ctypes.c_int),
        ("state", ctypes.c_int),
    ]


def ensure_game_binary() -> Path:
    """Build the ascii-tetris terminal game if needed."""
    if not AT_SOURCE.exists():
        raise RuntimeError(
            f"ascii-tetris submodule not found at {SUBMODULE}. "
            "Run: git submodule update --init --recursive"
        )
    if not AT_BINARY.exists() or AT_BINARY.stat().st_mtime < AT_SOURCE.stat().st_mtime:
        subprocess.run(["make", "-C", str(SUBMODULE)], check=True)
    return AT_BINARY


def ensure_engine_library() -> Path:
    """Compile the ctypes bridge shared library if it is missing or stale."""
    if not AT_SOURCE.exists() or not SHIM_SOURCE.exists():
        raise RuntimeError(
            f"ascii-tetris sources not found ({AT_SOURCE}, {SHIM_SOURCE}). "
            "Run: git submodule update --init --recursive"
        )
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    newest_source = max(AT_SOURCE.stat().st_mtime, SHIM_SOURCE.stat().st_mtime)
    if LIB_PATH.exists() and LIB_PATH.stat().st_mtime >= newest_source:
        return LIB_PATH
    cc = os.environ.get("CC", "cc")
    cmd = [
        cc,
        "-O3",
        "-shared",
        "-fPIC",
        "-o",
        str(LIB_PATH),
        str(SHIM_SOURCE),
    ]
    subprocess.run(cmd, check=True)
    return LIB_PATH


_lib: ctypes.CDLL | None = None
_shapes: np.ndarray | None = None


def get_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(str(ensure_engine_library()))
    lib.atbot_new.argtypes = [ctypes.c_ulong, ctypes.c_int]
    lib.atbot_new.restype = ctypes.c_void_p
    lib.atbot_free.argtypes = [ctypes.c_void_p]
    lib.atbot_free.restype = None
    lib.atbot_reset.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int]
    lib.atbot_reset.restype = None
    lib.atbot_get_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(AtState)]
    lib.atbot_get_state.restype = None
    lib.atbot_move.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.atbot_move.restype = ctypes.c_int
    lib.atbot_rotate.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.atbot_rotate.restype = ctypes.c_int
    lib.atbot_soft_drop.argtypes = [ctypes.c_void_p]
    lib.atbot_soft_drop.restype = ctypes.c_int
    lib.atbot_hard_drop.argtypes = [ctypes.c_void_p]
    lib.atbot_hard_drop.restype = ctypes.c_int
    lib.atbot_hold.argtypes = [ctypes.c_void_p]
    lib.atbot_hold.restype = ctypes.c_int
    lib.atbot_update.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.atbot_update.restype = ctypes.c_int
    lib.atbot_shape_cell.argtypes = [ctypes.c_int] * 4
    lib.atbot_shape_cell.restype = ctypes.c_int
    ushort_p = ctypes.POINTER(ctypes.c_ushort)
    float_p = ctypes.POINTER(ctypes.c_float)
    lib.atbot_features.argtypes = [ushort_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, float_p]
    lib.atbot_features.restype = None
    int_p = ctypes.POINTER(ctypes.c_int)
    lib.atbot_features_batch.argtypes = [
        ushort_p, ctypes.c_int, int_p, int_p, float_p, float_p
    ]
    lib.atbot_features_batch.restype = None
    _lib = lib
    return lib


def get_shapes() -> np.ndarray:
    """Return shapes[type, rotation, row, col] as a bool array (7, 4, 4, 4)."""
    global _shapes
    if _shapes is not None:
        return _shapes
    lib = get_lib()
    arr = np.zeros((TYPE_COUNT, 4, 4, 4), dtype=np.bool_)
    for t in range(TYPE_COUNT):
        for r in range(4):
            for y in range(4):
                for x in range(4):
                    arr[t, r, y, x] = bool(lib.atbot_shape_cell(t, r, y, x))
    _shapes = arr
    return arr


class FastGame:
    """A single game driven by the submodule's fast C engine."""

    def __init__(self, seed: int = 1, level: int = 1) -> None:
        self.lib = get_lib()
        self._ptr = self.lib.atbot_new(int(seed) & 0xFFFFFFFF, int(level))
        if not self._ptr:
            raise MemoryError("atbot_new failed")
        self._state = AtState()

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            try:
                self.lib.atbot_free(ptr)
            except Exception:
                pass
            self._ptr = None

    def reset(self, seed: int, level: int = 1) -> None:
        self.lib.atbot_reset(self._ptr, int(seed) & 0xFFFFFFFF, int(level))

    def state(self) -> dict:
        self.lib.atbot_get_state(self._ptr, ctypes.byref(self._state))
        s = self._state
        return {
            "board": np.ctypeslib.as_array(s.board).astype(np.uint8).copy(),
            "cur_type": int(s.cur_type),
            "cur_rot": int(s.cur_rot),
            "cur_x": int(s.cur_x),
            "cur_y": int(s.cur_y),
            "ghost_y": int(s.ghost_y),
            "hold_type": int(s.hold_type),
            "can_hold": int(s.can_hold),
            "next": [int(s.next[i]) for i in range(QUEUE_LEN)],
            "score": int(s.score),
            "lines": int(s.lines),
            "level": int(s.level),
            "start_level": int(s.start_level),
            "pieces": int(s.pieces),
            "combo": int(s.combo),
            "game_over": int(s.state) != 0,
        }

    def move(self, dx: int) -> bool:
        return bool(self.lib.atbot_move(self._ptr, int(dx)))

    def rotate(self, direction: int = 1) -> bool:
        return bool(self.lib.atbot_rotate(self._ptr, int(direction)))

    def soft_drop(self) -> bool:
        return bool(self.lib.atbot_soft_drop(self._ptr))

    def hard_drop(self) -> int:
        return int(self.lib.atbot_hard_drop(self._ptr))

    def hold(self) -> bool:
        return bool(self.lib.atbot_hold(self._ptr))

    def update(self, delta_ms: int) -> bool:
        return bool(self.lib.atbot_update(self._ptr, int(delta_ms)))
