"""R1: Bounded Pure-Integer Native Bipolar Coordinate Search (Handles Both Scalar & Bipolar Inputs)."""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from clunity_ref_v2.types_and_algebra import Bipolar

from .frozen_spec import B_MAX, B_MIN, FROZEN_NATIVE_READOUT_OPS, R1_MAX_COORD_ITERS, THETA_MAX, THETA_MIN, W_MAX, W_MIN


def signed_to_bipolar(val: int) -> Bipolar:
    return Bipolar(val, 0) if val >= 0 else Bipolar(0, -val)


def _to_bipolar_pair(rv: Any) -> Tuple[int, int]:
    if isinstance(rv, Bipolar):
        return rv.pos, rv.neg
    v = int(rv)
    return (v, 0) if v >= 0 else (0, -v)


def _eval_pn(
    b_val: int,
    w_vec: Sequence[int],
    xs_bp: Sequence[Sequence[Tuple[int, int]]],
) -> List[Tuple[int, int]]:
    bp = b_val if b_val > 0 else 0
    bn = -b_val if b_val < 0 else 0
    out: List[Tuple[int, int]] = []
    for row in xs_bp:
        p = bp
        n = bn
        for w, (xp, xn) in zip(w_vec, row):
            if w > 0:
                p += w * xp
                n += w * xn
            elif w < 0:
                aw = -w
                p += aw * xn
                n += aw * xp
        out.append((p, n))
    return out


def _eval_readout_vec(op: str, theta: int, pn_list: Sequence[Tuple[int, int]]) -> List[int]:
    if op == "net":
        return [p - n for p, n in pn_list]
    if op == "stress":
        return [p if p <= n else n for p, n in pn_list]
    if op == "relu_pos":
        return [p - (p if p <= n else n) for p, n in pn_list]
    if op == "abs_net":
        return [p + n - 2 * (p if p <= n else n) for p, n in pn_list]
    if op == "net_ge":
        return [1 if (p - n) >= theta else 0 for p, n in pn_list]
    raise ValueError(f"Forbidden readout op {op!r}")


def _loss(preds: Sequence[int], ys: Sequence[int]) -> Tuple[int, int]:
    wrong = 0
    l1 = 0
    for pv, tv in zip(preds, ys):
        if pv != tv:
            wrong += 1
            l1 += abs(pv - tv)
    return wrong, l1


def _best_b_or_theta(
    op: str,
    w_sum_abs: int,
    pn_base: Sequence[Tuple[int, int]],
    ys: Sequence[int],
) -> Tuple[Tuple[int, int, int], int, int, int]:
    ops = 0
    best_key = (len(ys) + 1, 10**9, 10**6)
    best_b, best_th = 0, 0
    if op == "net":
        nets = [p - n for p, n in pn_base]
        cands = sorted({0} | {y - nv for nv, y in zip(nets, ys) if B_MIN <= (y - nv) <= B_MAX})
        for bc in cands:
            ops += 1
            wrong, l1 = _loss([nv + bc for nv in nets], ys)
            key = (wrong, l1, w_sum_abs + abs(bc))
            if key < best_key:
                best_key = key
                best_b = bc
            if wrong == 0:
                return best_key, best_b, 0, ops
        return best_key, best_b, 0, ops

    if op == "net_ge":
        nets = [p - n for p, n in pn_base]
        cands_th = sorted(
            {0}
            | {max(THETA_MIN, min(THETA_MAX, nv)) for nv in nets}
            | {max(THETA_MIN, min(THETA_MAX, nv + 1)) for nv in nets}
        )
        for tc in cands_th:
            ops += 1
            wrong, l1 = _loss([1 if nv >= tc else 0 for nv in nets], ys)
            key = (wrong, l1, w_sum_abs + abs(tc))
            if key < best_key:
                best_key = key
                best_th = tc
            if wrong == 0:
                return best_key, 0, best_th, ops
        return best_key, 0, best_th, ops

    for bc in range(B_MIN, B_MAX + 1):
        bp = bc if bc > 0 else 0
        bn = -bc if bc < 0 else 0
        pn_b = [(p + bp, n + bn) for p, n in pn_base]
        ops += 1
        wrong, l1 = _loss(_eval_readout_vec(op, 0, pn_b), ys)
        key = (wrong, l1, w_sum_abs + abs(bc))
        if key < best_key:
            best_key = key
            best_b = bc
        if wrong == 0:
            return best_key, best_b, 0, ops
    return best_key, best_b, 0, ops


def fit_r1_bucket(
    samples: Sequence[Tuple[Mapping[str, Any], int]],
    port_names: Sequence[str],
    *,
    allowed_ops: Sequence[str] = FROZEN_NATIVE_READOUT_OPS,
    cur_bias: int = 0,
    cur_weights: Optional[Sequence[int]] = None,
    cur_op: str = "net",
    cur_theta: int = 0,
) -> Tuple[int, Tuple[int, ...], str, int, int, int]:
    """Bounded integer coordinate fit supporting scalar ints and Bipolar pairs equally."""
    d = len(port_names)
    if not samples:
        w0 = tuple(0 for _ in range(d))
        return cur_bias, (w0 if cur_weights is None else tuple(cur_weights)), cur_op, cur_theta, 0, 1

    xs_bp = [[_to_bipolar_pair(s_in.get(p, 0)) for p in port_names] for s_in, _ in samples]
    ys = [int(y) for _, y in samples]
    search_ops = 0

    if d == 0:
        uniq_ys = sorted(set(ys))
        best_b = cur_bias
        best_score = (len(ys) + 1, 10**9)
        cands = sorted(set(uniq_ys) | {0, 1, max(B_MIN, min(B_MAX, cur_bias))})
        for bc in cands:
            if not (B_MIN <= bc <= B_MAX):
                continue
            search_ops += 1
            sc = _loss([bc] * len(ys), ys)
            if sc < best_score:
                best_score = sc
                best_b = bc
        return best_b, (), "net", 0, best_score[0], search_ops

    seeds: List[Tuple[int, ...]] = [tuple(0 for _ in range(d))]
    if cur_weights is not None and len(cur_weights) == d:
        cw = tuple(max(W_MIN, min(W_MAX, int(w))) for w in cur_weights)
        if cw not in seeds:
            seeds.append(cw)
    if d <= 3:
        for base in (-1, 1):
            for j in range(d):
                vec = [0] * d
                vec[j] = base
                tvec = tuple(vec)
                if tvec not in seeds:
                    seeds.append(tvec)
        if d <= 2:
            for w_combo in itertools.product((-2, -1, 0, 1, 2), repeat=d):
                if w_combo not in seeds:
                    seeds.append(w_combo)

    best_overall = (len(ys) + 1, 10**9, 10**6)
    best_cfg = (cur_bias, seeds[0], cur_op, cur_theta)

    for op in allowed_ops:
        for w_seed in seeds:
            w = list(w_seed)
            for _it in range(R1_MAX_COORD_ITERS):
                improved = False
                pn_cur = _eval_pn(0, w, xs_bp)
                sc_b, cand_b, cand_th, ops_b = _best_b_or_theta(op, sum(abs(wi) for wi in w), pn_cur, ys)
                search_ops += ops_b
                if sc_b < best_overall:
                    best_overall = sc_b
                    best_cfg = (cand_b, tuple(w), op, cand_th)
                    improved = True
                if best_overall[0] == 0 and sum(abs(wi) for wi in w) + abs(cand_b) == 0:
                    return best_cfg[0], best_cfg[1], best_cfg[2], best_cfg[3], 0, search_ops

                for j in range(d):
                    orig_wj = w[j]
                    best_wj = orig_wj
                    for wv in range(W_MIN, W_MAX + 1):
                        if wv == orig_wj:
                            continue
                        w[j] = wv
                        pn_j = _eval_pn(0, w, xs_bp)
                        sc_j, b_j, th_j, ops_j = _best_b_or_theta(op, sum(abs(wi) for wi in w), pn_j, ys)
                        search_ops += ops_j
                        if sc_j < best_overall:
                            best_overall = sc_j
                            best_cfg = (b_j, tuple(w), op, th_j)
                            best_wj = wv
                            improved = True
                    w[j] = best_wj
                if not improved or best_overall[0] == 0:
                    break
            if best_overall[0] == 0:
                return best_cfg[0], best_cfg[1], best_cfg[2], best_cfg[3], 0, search_ops

    return best_cfg[0], best_cfg[1], best_cfg[2], best_cfg[3], best_overall[0], search_ops
