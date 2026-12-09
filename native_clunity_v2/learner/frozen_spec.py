"""Frozen R1 Specification & Scheduler Constants for Native CLUnity Phase 1.1 (CLUnity v2)."""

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

R1_MAX_COORD_ITERS: int = 3

SCHEDULER_NAMES: Tuple[str, ...] = (
    "Uniform",
    "Residual",
    "Uncertainty",
    "Conflict",
    "Stress",
)


def lcg_next(state: int) -> int:
    return (6364136223846793005 * state + 1442695040888963407) & ((1 << 64) - 1)
