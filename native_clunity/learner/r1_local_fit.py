"""R1: Bounded Pure-Integer Native Bipolar Coordinate Search Over Frozen Readout Ops."""

from __future__ import annotations

import itertools
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from clunity_ref_v1.types_and_algebra import Bipolar, ProjectionRule

from .frozen_spec import B_MAX, B_MIN, FROZEN_NATIVE_READOUT_OPS, R1_MAX_COORD_ITERS, THETA_MAX, THETA_MIN, W_MAX, W_MIN


def signed_to_bipolar(val: int) -> Bipolar:
    return Bipolar(val, 0) if val >= 0 else Bipolar(0, -val)


def _eval_pn(
    b_val: int,
    w_vec: Sequence[int],
    xs: Sequence[Sequence[int]],
) -> List[Tuple[int, int]]:
    bp = b_val if b_val > 0 else 0
    bn = -b_val if b_val < 0 else 0
    out: List[Tuple[int, int]] = []
    for row in xs:
        p = bp
        n = bn
        for w, x in zip(w_vec, row):
            if w > 0:
                if x >= 0:
                    p += w * x
                else:
                    n += w * (-x)
            elif w < 0:
                aw = -w
                if x >= 0:
                    n += aw * x
                else:
                    p += aw * (-x)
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
    """Returns `(num_wrong, l1_sum)` as exact integer pair for crisp tie-breaking."""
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
    """Jointly solves optimal `(b, theta)` for candidate weights `w` in 1 pass -> `((wrong, l1, norm), b, th, ops)`."""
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
        cands_th = sorted({0} | {max(THETA_MIN, min(THETA_MAX, nv)) for nv in nets} | {max(THETA_MIN, min(THETA_MAX, nv + 1)) for nv in nets})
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
    samples: Sequence[Tuple[Dict[str, int], int]],
    port_names: Sequence[str],
    *,
    allowed_ops: Sequence[str] = FROZEN_NATIVE_READOUT_OPS,
    cur_bias: int = 0,
    cur_weights: Optional[Sequence[int]] = None,
    cur_op: str = "net",
    cur_theta: int = 0,
) -> Tuple[int, Tuple[int, ...], str, int, int, int]:
    """Finds best `(bias_int, weights_tuple, op, theta, num_wrong, search_ops)` via bounded coordinate search."""
    d = len(port_names)
    if not samples:
        w0 = tuple(0 for _ in range(d))
        return cur_bias, (w0 if cur_weights is None else tuple(cur_weights)), cur_op, cur_theta, 0, 1

    xs = [[int(s_in[p]) for p in port_names] for s_in, _ in samples]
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
    for i in range(d):
        for sgn in (1, -1):
            v = [0] * d
            v[i] = sgn
            t = tuple(v)
            if t not in seeds:
                seeds.append(t)
    if d >= 2:
        for i in range(d):
            for j in range(i + 1, d):
                for s1, s2 in ((1, -1), (1, 1)):
                    v = [0] * d
                    v[i] = s1
                    v[j] = s2
                    t = tuple(v)
                    if t not in seeds:
                        seeds.append(t)
    if d <= 3:
        for corner in itertools.product((-1, 1), repeat=d):
            if corner not in seeds:
                seeds.append(corner)

    best_score_global = (len(ys) + 1, 10**9, 10**6)
    best_sol = (0, tuple(0 for _ in range(d)), allowed_ops[0], 0)

    for bc in sorted(set(ys) | {0}):
        if B_MIN <= bc <= B_MAX:
            search_ops += 1
            wrong, l1 = _loss([bc] * len(ys), ys)
            key = (wrong, l1, abs(bc))
            if key < best_score_global:
                best_score_global = key
                best_sol = (bc, tuple(0 for _ in range(d)), "net", 0)
            if wrong == 0:
                return best_sol[0], best_sol[1], best_sol[2], best_sol[3], 0, search_ops

    for op in allowed_ops:
        if op not in FROZEN_NATIVE_READOUT_OPS:
            raise ValueError(f"Op {op!r} is outside frozen native projection language")
        for seed_w in seeds:
            w = list(seed_w)
            cur_key, b, th, s0 = _best_b_or_theta(op, sum(abs(v) for v in w), _eval_pn(0, w, xs), ys)
            search_ops += s0
            if cur_key < best_score_global:
                best_score_global = cur_key
                best_sol = (b, tuple(w), op, th)
            if cur_key[0] == 0:
                return b, tuple(w), op, th, 0, search_ops

            # Bounded coordinate descent jointly optimizing `(w[j], b/theta)`
            for _it in range(min(R1_MAX_COORD_ITERS, 4 * (d + 2))):
                improved = False
                for j in range(d):
                    orig_wj = w[j]
                    best_wj = orig_wj
                    for cand_wj in range(W_MIN, W_MAX + 1):
                        if cand_wj == orig_wj:
                            continue
                        w[j] = cand_wj
                        key_j, bj, thj, sj = _best_b_or_theta(op, sum(abs(v) for v in w), _eval_pn(0, w, xs), ys)
                        search_ops += sj
                        if key_j < cur_key:
                            cur_key = key_j
                            best_wj, b, th = cand_wj, bj, thj
                            improved = True
                            if key_j < best_score_global:
                                best_score_global = key_j
                                best_sol = (b, tuple(w), op, th)
                            if key_j[0] == 0:
                                return b, tuple(w), op, th, 0, search_ops
                    w[j] = best_wj
                if not improved:
                    break

    return best_sol[0], best_sol[1], best_sol[2], best_sol[3], best_score_global[0], search_ops
