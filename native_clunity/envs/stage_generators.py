"""Randomized Pure-Integer Generators for Native CLUnity Benchmark Stages 1-5 (Zero Floats).

Generates unknown deterministic instances strictly from `(stage_id, seed)` AFTER learner code is frozen:
  - `stage1_logic_basic`: random AND/OR/NOT/NAND/NOR, arity 1..3, polarity flips, 0..1 distractor bit.
  - `stage2a_xor2`: random XOR/XNOR over 2 active bits out of 2..3 ports (0..1 distractor).
  - `stage2b_xor3`: random 3-bit XOR_3/XNOR_3 over 3 ports.
  - `stage3_int_func`: random linear (`a*x+c`) or 2-piece piecewise-affine; train domain `[-3, 3]`,
    held-out referee tests BOTH interpolation `[-3, 3]` AND extrapolation `[-6, -4] U [4, 6]`.
  - `stage4_history_parity`: random alphabet (2..3 symbols), non-empty flip set, random initial parity.
  - `stage5_hidden_mod`: random modulus `m in {3,4,5}`, `gcd(d0, d1, m) == 1`, partial indicator output `1_{s == s*}`.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from clunity_ref_v1.runtime import step_graph
from clunity_ref_v1.types_and_algebra import ExternalFrame, GraphProgram, LiveSnapshot, require_exact_int


def _lcg_next(state: int) -> int:
    return (6364136223846793005 * state + 1442695040888963407) & ((1 << 64) - 1)


@dataclass
class NativeEnvTask:
    """Authoritative ground-truth hidden environment owned strictly by the parent host process."""

    stage_id: str
    seed: int
    actions: Tuple[str, ...]
    input_ports_spec: Tuple[Dict[str, Any], ...]
    query_bounds: Dict[str, Tuple[int, int]]
    eval_bounds: Dict[str, Tuple[int, int]]
    output_min: int
    output_max: int
    max_queries: int
    max_episode_len: int
    stateless_fn: Optional[Callable[[Mapping[str, int]], int]] = None
    seq_alphabet: Tuple[str, ...] = ()
    seq_init_state: int = 0
    seq_trans: Optional[Dict[Tuple[int, str], int]] = None
    seq_state_out: Optional[Dict[int, int]] = None
    metadata: Optional[Dict[str, Any]] = None

    @property
    def is_sequential(self) -> bool:
        return self.stateless_fn is None

    def public_spec(self) -> Dict[str, Any]:
        """ONLY non-secret interface contract exposed to isolated child worker (NO task/stage/truth info)."""
        return {
            "actions": list(self.actions),
            "input_ports": [dict(p) for p in self.input_ports_spec],
            "max_episode_len": self.max_episode_len,
            "max_queries": self.max_queries,
            "output_domain": {"max_val": self.output_max, "min_val": self.output_min},
            "query_bounds": {k: [v[0], v[1]] for k, v in sorted(self.query_bounds.items())},
        }

    def run_episode(self, steps: Sequence[Mapping[str, Any]]) -> Tuple[int, ...]:
        """Executes a ground-truth episode inside the parent process with strict query-domain enforcement."""
        if not steps:
            raise ValueError("Empty episode not allowed")
        if len(steps) > self.max_episode_len:
            raise ValueError(f"Episode len {len(steps)} exceeds max_episode_len {self.max_episode_len}")

        outs: List[int] = []
        if self.stateless_fn is not None:
            for st in steps:
                act = str(st.get("action", "STEP"))
                if act not in self.actions:
                    raise ValueError(f"Illegal action {act!r}")
                raw_in = st.get("inputs", {})
                clean_in: Dict[str, int] = {}
                for pid, (lo, hi) in self.query_bounds.items():
                    val = require_exact_int(raw_in[pid], pid)
                    if not (lo <= val <= hi):
                        raise ValueError(f"Query input {pid}={val} outside query_bounds [{lo}, {hi}]")
                    clean_in[pid] = val
                outs.append(int(self.stateless_fn(clean_in)))
            return tuple(outs)

        assert self.seq_trans is not None and self.seq_state_out is not None
        cur = self.seq_init_state
        for st in steps:
            act = str(st.get("action", "READ"))
            if act not in self.actions:
                raise ValueError(f"Illegal action {act!r}")
            outs.append(int(self.seq_state_out[cur]))
            if act != "READ":
                cur = self.seq_trans[(cur, act)]
        return tuple(outs)

    def _dp_balanced_words(self, length: int, count: int, seed: int) -> Tuple[Tuple[str, ...], ...]:
        assert self.seq_trans is not None and self.seq_state_out is not None
        alpha = self.seq_alphabet
        seen = {self.seq_init_state}
        q = [self.seq_init_state]
        idx = 0
        while idx < len(q):
            s = q[idx]
            idx += 1
            for a in alpha:
                ns = self.seq_trans[(s, a)]
                if ns not in seen:
                    seen.add(ns)
                    q.append(ns)
        states = tuple(sorted(seen))
        classes = sorted({self.seq_state_out[s] for s in states})
        can_reach: Dict[int, List[Dict[int, bool]]] = {}
        for y in classes:
            layers = [{s: (self.seq_state_out[s] == y) for s in states}]
            for _ in range(1, length + 1):
                prev = layers[-1]
                layers.append({s: any(prev[self.seq_trans[(s, a)]] for a in alpha) for s in states})
            can_reach[y] = layers
        reachable = [y for y in classes if can_reach[y][length][self.seq_init_state]] or classes[:1]
        rng = seed & ((1 << 64) - 1)
        words: List[Tuple[str, ...]] = []
        for i in range(count):
            y = reachable[i % len(reachable)]
            layers = can_reach[y]
            s = self.seq_init_state
            w: List[str] = []
            for rem in range(length, 0, -1):
                nxt_layer = layers[rem - 1]
                valid = [a for a in alpha if nxt_layer[self.seq_trans[(s, a)]]] or list(alpha)
                rng = _lcg_next(rng)
                sym = valid[(rng >> 16) % len(valid)]
                w.append(sym)
                s = self.seq_trans[(s, sym)]
            words.append(tuple(w))
        return tuple(words)

    def evaluate_compiled(
        self,
        gp: GraphProgram,
        init_snap: LiveSnapshot,
        *,
        eval_seed: int,
    ) -> Dict[str, Any]:
        """Independent post-freeze referee evaluating compiled `gp` from `init_snap` (zero provenance!)."""
        node_ids = gp.node_ids()
        if self.stateless_fn is not None:
            port_names = sorted(self.eval_bounds.keys())
            grid = list(itertools.product(*(range(self.eval_bounds[p][0], self.eval_bounds[p][1] + 1) for p in port_names)))
            all_correct = 0
            interp_correct = 0
            interp_total = 0
            extrap_correct = 0
            extrap_total = 0
            for vals in grid:
                x_dict = dict(zip(port_names, vals))
                target = int(self.stateless_fn(x_dict))
                ext_in = {nid: x_dict for nid in node_ids if gp.node_program(nid).input_ports}
                s0 = step_graph(gp, init_snap, ExternalFrame(actions={"*": "STEP"}, external_inputs=ext_in))
                s1 = step_graph(gp, s0.snapshot_next, ExternalFrame(actions={"*": "READ"}, external_inputs=ext_in))
                rmap = {r.receiver_id: r for r in s1.receiver_observations}
                ok = False
                if "OUT" in rmap and not rmap["OUT"].overload_slots:
                    pred = rmap["OUT"].slot_dict().get("out")
                    if pred == target:
                        ok = True
                in_query_box = all(self.query_bounds[p][0] <= x_dict[p] <= self.query_bounds[p][1] for p in port_names)
                if in_query_box:
                    interp_total += 1
                    if ok:
                        interp_correct += 1
                else:
                    extrap_total += 1
                    if ok:
                        extrap_correct += 1
                if ok:
                    all_correct += 1
            total = len(grid)
            return {
                "exact_match": 1 if all_correct == total else 0,
                "final_correct": all_correct,
                "final_total": total,
                "prefix_correct": all_correct,
                "prefix_total": total,
                "splits": {
                    "all": {"correct": all_correct, "total": total},
                    "extrap_out_of_range": {"correct": extrap_correct, "total": extrap_total},
                    "interp_in_range": {"correct": interp_correct, "total": interp_total},
                },
            }

        # Sequential DP-balanced full-prefix evaluation
        assert self.seq_trans is not None and self.seq_state_out is not None
        alpha = self.seq_alphabet
        rng = (eval_seed ^ 0xABCDEF123456) & ((1 << 64) - 1)
        short_words: List[Tuple[str, ...]] = [()] + [(a,) for a in alpha]
        while len(short_words) < 50:
            rng = _lcg_next(rng)
            wlen = 1 + ((rng >> 16) % 20)
            w = []
            for _ in range(wlen):
                rng = _lcg_next(rng)
                w.append(alpha[(rng >> 16) % len(alpha)])
            short_words.append(tuple(w))

        splits_words = {
            "L_le_20": tuple(short_words),
            "L_100_balanced": self._dp_balanced_words(100, 50, eval_seed ^ 0x100100),
            "L_500_balanced": self._dp_balanced_words(500, 20, eval_seed ^ 0x500500),
        }

        splits_summary: Dict[str, Dict[str, Any]] = {}
        all_final_ok = True
        all_pref_ok = True
        sum_fc = 0
        sum_ft = 0
        sum_pc = 0
        sum_pt = 0

        can_cache_seq_eval = not any(gp.node_program(nid).input_ports for nid in node_ids)
        eval_step_cache: Dict[Tuple[Any, Any, str], Tuple[LiveSnapshot, bool, Optional[int]]] = {}

        for sname, words in splits_words.items():
            fc = 0
            ft = len(words)
            pc = 0
            pt = 0
            ccounts: Dict[str, int] = {}
            for w in words:
                cur = self.seq_init_state
                true_seq = [self.seq_state_out[cur]]
                for sym in w:
                    cur = self.seq_trans[(cur, sym)]
                    true_seq.append(self.seq_state_out[cur])

                snap = init_snap
                pred_seq: List[Optional[int]] = []
                overload = False
                for sym in w:
                    if can_cache_seq_eval:
                        ck = (snap.node_buckets, snap.delayed_buffers, sym)
                        cached_step = eval_step_cache.get(ck)
                        if cached_step is None:
                            res = step_graph(gp, snap, ExternalFrame(actions={"*": sym}))
                            r0 = res.receiver_observations[0]
                            v = r0.slot_dict().get("out")
                            pv = None if not isinstance(v, int) or isinstance(v, bool) else v
                            cached_step = (res.snapshot_next, bool(r0.overload_slots), pv)
                            eval_step_cache[ck] = cached_step
                        snap, ov, pv = cached_step
                        if ov:
                            overload = True
                        pred_seq.append(pv)
                    else:
                        res = step_graph(gp, snap, ExternalFrame(actions={"*": sym}))
                        r0 = res.receiver_observations[0]
                        if r0.overload_slots:
                            overload = True
                        v = r0.slot_dict().get("out")
                        pred_seq.append(None if not isinstance(v, int) or isinstance(v, bool) else v)
                        snap = res.snapshot_next
                if can_cache_seq_eval:
                    ck_r = (snap.node_buckets, snap.delayed_buffers, "READ")
                    cached_r = eval_step_cache.get(ck_r)
                    if cached_r is None:
                        res_r = step_graph(gp, snap, ExternalFrame(actions={"*": "READ"}))
                        r_fin = res_r.receiver_observations[0]
                        vf = r_fin.slot_dict().get("out")
                        pvf = None if not isinstance(vf, int) or isinstance(vf, bool) else vf
                        cached_r = (res_r.snapshot_next, bool(r_fin.overload_slots), pvf)
                        eval_step_cache[ck_r] = cached_r
                    _, ov_r, pvf = cached_r
                    if ov_r:
                        overload = True
                    pred_seq.append(pvf)
                else:
                    res_r = step_graph(gp, snap, ExternalFrame(actions={"*": "READ"}))
                    r_fin = res_r.receiver_observations[0]
                    if r_fin.overload_slots:
                        overload = True
                    vf = r_fin.slot_dict().get("out")
                    pred_seq.append(None if not isinstance(vf, int) or isinstance(vf, bool) else vf)

                tv_last = true_seq[-1]
                ccounts[str(tv_last)] = ccounts.get(str(tv_last), 0) + 1
                if not overload and pred_seq[-1] == tv_last:
                    fc += 1
                for pv, tv in zip(pred_seq, true_seq):
                    pt += 1
                    if not overload and pv == tv:
                        pc += 1
            if fc != ft:
                all_final_ok = False
            if pc != pt:
                all_pref_ok = False
            sum_fc += fc
            sum_ft += ft
            sum_pc += pc
            sum_pt += pt
            splits_summary[sname] = {
                "class_counts": dict(sorted(ccounts.items())),
                "correct": fc,
                "exact_match": 1 if fc == ft else 0,
                "prefix_correct": pc,
                "prefix_exact_match": 1 if pc == pt else 0,
                "prefix_total": pt,
                "total": ft,
            }

        return {
            "exact_match": 1 if (all_final_ok and all_pref_ok) else 0,
            "final_correct": sum_fc,
            "final_total": sum_ft,
            "prefix_correct": sum_pc,
            "prefix_total": sum_pt,
            "splits": splits_summary,
        }


def _make_port_specs(names: Sequence[str], lo: int, hi: int, bw: int = 8) -> Tuple[Dict[str, Any], ...]:
    return tuple(
        {
            "absent_behavior": "zero",
            "bit_width": bw,
            "default_bipolar": {"p": 0, "n": 0},
            "kind": "scalar",
            "max_pole_cap": None,
            "max_val": hi,
            "min_val": lo,
            "neg_meaning": "neg",
            "optional": 0,
            "port_id": pid,
            "pos_meaning": "pos",
            "stress_cap": None,
            "unit": "unit",
        }
        for pid in names
    )


def generate_stage_task(stage_id: str, seed: int) -> NativeEnvTask:
    """Deterministically generates a fresh randomized instance for `stage_id` from integer `seed`."""
    stage_offsets = {
        "stage1_logic_basic": 100003,
        "stage2a_xor2": 200003,
        "stage2b_xor3": 300007,
        "stage3_int_func": 400009,
        "stage4_history_parity": 500009,
        "stage5_hidden_mod": 600011,
    }
    if stage_id not in stage_offsets:
        raise ValueError(f"Unknown stage_id: {stage_id!r}")
    rng = ((seed + 1) * stage_offsets[stage_id] + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    if stage_id == "stage1_logic_basic":
        gate = ("AND", "OR", "NOT", "NAND", "NOR")[rand_int(5)]
        n_active = 1 if gate == "NOT" else (2 + rand_int(2))
        has_distractor = 1 if (n_active < 3 and rand_int(2) == 1) else 0
        n_ports = n_active + has_distractor
        pnames = tuple(f"x{i}" for i in range(n_ports))
        perm = list(range(n_ports))
        for i in range(n_ports - 1, 0, -1):
            j = rand_int(i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        active_indices = tuple(perm[:n_active])
        invs = tuple(rand_int(2) for _ in range(n_active))

        def fn_logic(xin: Mapping[str, int]) -> int:
            vals = [(xin[pnames[idx]] ^ inv) for idx, inv in zip(active_indices, invs)]
            if gate == "NOT":
                return 1 - vals[0]
            if gate == "AND":
                return 1 if all(v == 1 for v in vals) else 0
            if gate == "NAND":
                return 0 if all(v == 1 for v in vals) else 1
            if gate == "OR":
                return 1 if any(v == 1 for v in vals) else 0
            return 0 if any(v == 1 for v in vals) else 1

        bounds = {p: (0, 1) for p in pnames}
        return NativeEnvTask(
            stage_id=stage_id,
            seed=seed,
            actions=("STEP", "READ"),
            input_ports_spec=_make_port_specs(pnames, 0, 1, bw=2),
            query_bounds=bounds,
            eval_bounds=bounds,
            output_min=0,
            output_max=1,
            max_queries=40,
            max_episode_len=2,
            stateless_fn=fn_logic,
            metadata={"gate": gate, "n_active": n_active, "n_ports": n_ports},
        )

    if stage_id == "stage2a_xor2":
        xnor = rand_int(2)
        n_ports = 2 + rand_int(2)
        pnames = tuple(f"x{i}" for i in range(n_ports))
        perm = list(range(n_ports))
        for i in range(n_ports - 1, 0, -1):
            j = rand_int(i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        i0, i1 = perm[0], perm[1]

        def fn_xor2(xin: Mapping[str, int]) -> int:
            return (xin[pnames[i0]] ^ xin[pnames[i1]] ^ xnor)

        bounds = {p: (0, 1) for p in pnames}
        return NativeEnvTask(
            stage_id=stage_id,
            seed=seed,
            actions=("STEP", "READ"),
            input_ports_spec=_make_port_specs(pnames, 0, 1, bw=2),
            query_bounds=bounds,
            eval_bounds=bounds,
            output_min=0,
            output_max=1,
            max_queries=40,
            max_episode_len=2,
            stateless_fn=fn_xor2,
            metadata={"xnor": xnor, "n_ports": n_ports},
        )

    if stage_id == "stage2b_xor3":
        xnor = rand_int(2)
        pnames = ("x0", "x1", "x2")

        def fn_xor3(xin: Mapping[str, int]) -> int:
            return (xin["x0"] ^ xin["x1"] ^ xin["x2"] ^ xnor)

        bounds = {p: (0, 1) for p in pnames}
        return NativeEnvTask(
            stage_id=stage_id,
            seed=seed,
            actions=("STEP", "READ"),
            input_ports_spec=_make_port_specs(pnames, 0, 1, bw=2),
            query_bounds=bounds,
            eval_bounds=bounds,
            output_min=0,
            output_max=1,
            max_queries=60,
            max_episode_len=2,
            stateless_fn=fn_xor3,
            metadata={"xnor": xnor},
        )

    if stage_id == "stage3_int_func":
        pnames = ("x0",)
        is_piecewise = (seed % 2) == 1
        slopes = (-3, -2, -1, 1, 2, 3)
        if not is_piecewise:
            a = slopes[rand_int(len(slopes))]
            c = rand_int(9) - 4

            def fn_aff(xin: Mapping[str, int]) -> int:
                return a * xin["x0"] + c

            fn_out = fn_aff
            meta: Dict[str, Any] = {"kind": "affine", "a": a, "c": c}
        else:
            a1 = slopes[rand_int(len(slopes))]
            a2_cands = [s for s in slopes if s != a1]
            a2 = a2_cands[rand_int(len(a2_cands))]
            c1 = rand_int(7) - 3
            c2 = rand_int(7) - 3
            k = (-1, 0, 1)[rand_int(3)]

            def fn_pw(xin: Mapping[str, int]) -> int:
                x = xin["x0"]
                return (a1 * x + c1) if x < k else (a2 * x + c2)

            fn_out = fn_pw
            meta = {"kind": "piecewise_affine", "a1": a1, "c1": c1, "a2": a2, "c2": c2, "k": k}

        return NativeEnvTask(
            stage_id=stage_id,
            seed=seed,
            actions=("STEP", "READ"),
            input_ports_spec=_make_port_specs(pnames, -6, 6, bw=8),
            query_bounds={"x0": (-3, 3)},
            eval_bounds={"x0": (-6, 6)},
            output_min=-64,
            output_max=64,
            max_queries=60,
            max_episode_len=2,
            stateless_fn=fn_out,
            metadata=meta,
        )

    if stage_id == "stage4_history_parity":
        alpha = ("a", "b") if rand_int(2) == 0 else ("a", "b", "c")
        k_alpha = len(alpha)
        # Strictly proper non-empty flip subset (`1 <= |S| <= |alpha| - 1`) so both 0 and 1 are reachable at L=100/500
        flip_mask = 1 + rand_int((1 << k_alpha) - 2)
        flip_set = tuple(alpha[i] for i in range(k_alpha) if (flip_mask >> i) & 1)
        p0 = rand_int(2)
        trans = {(s, sym): (s ^ 1 if sym in flip_set else s) for s in (0, 1) for sym in alpha}
        sout = {0: 0, 1: 1}
        return NativeEnvTask(
            stage_id=stage_id,
            seed=seed,
            actions=alpha + ("READ",),
            input_ports_spec=(),
            query_bounds={},
            eval_bounds={},
            output_min=0,
            output_max=1,
            max_queries=400,
            max_episode_len=16,
            seq_alphabet=alpha,
            seq_init_state=p0,
            seq_trans=trans,
            seq_state_out=sout,
            metadata={"alphabet": list(alpha), "flip_set": list(flip_set), "p0": p0},
        )

    # stage5_hidden_mod
    m = (3, 4, 5)[rand_int(3)]
    alpha = ("0", "1")
    valid_pairs = [
        (d0, d1)
        for d0 in range(m)
        for d1 in range(m)
        if not (d0 == 0 and d1 == 0) and d0 != d1 and math.gcd(math.gcd(d0, d1), m) == 1
    ]
    d0, d1 = valid_pairs[rand_int(len(valid_pairs))]
    target_s = rand_int(m)
    trans = {
        (s, sym): ((s + (d0 if sym == "0" else d1)) % m)
        for s in range(m)
        for sym in alpha
    }
    sout = {s: (1 if s == target_s else 0) for s in range(m)}
    return NativeEnvTask(
        stage_id=stage_id,
        seed=seed,
        actions=alpha + ("READ",),
        input_ports_spec=(),
        query_bounds={},
        eval_bounds={},
        output_min=0,
        output_max=1,
        max_queries=600,
        max_episode_len=20,
        seq_alphabet=alpha,
        seq_init_state=0,
        seq_trans=trans,
        seq_state_out=sout,
        metadata={"m": m, "d0": d0, "d1": d1, "target_s": target_s},
    )
