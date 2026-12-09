"""Frozen Native CLUnity R1 Representation & Bounds (NO task-specific logic, NO hidden solver ops)."""

from __future__ import annotations

from typing import Tuple

FROZEN_NATIVE_READOUT_OPS: Tuple[str, ...] = (
    "net",
    "stress",
    "relu_pos",
    "abs_net",
    "net_ge",
)

W_MIN: int = -4
W_MAX: int = 4
B_MIN: int = -8
B_MAX: int = 8
THETA_MIN: int = -8
THETA_MAX: int = 8
R1_MAX_COORD_ITERS: int = 24


def lcg_next(state: int) -> int:
    """Deterministic pure-integer 64-bit LCG (zero floats)."""
    return (6364136223846793005 * state + 1442695040888963407) & ((1 << 64) - 1)
