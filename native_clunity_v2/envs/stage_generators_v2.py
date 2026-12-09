"""Phase 1.1 Randomized Environment Generators Over CLUnity v2 (Strict Zero-Leak Split).

Stages (8 total):
  1. `stage1_full_table_logic`           : Full truth-table synthesis (2-3 binary ports + distractor).
  2. `stage2b_full_table_xor3`           : Full truth-table synthesis (XOR_3 / XNOR_3).
  3. `stage2c_partial_table_generalization`: 5-bit binary space (32 combos), max_queries=12; seen vs unseen eval!
  4. `stage3_int_func_2d_extrap`         : 2D affine & piecewise_affine, query [-2,2]^2 (budget=14<25), eval [-5,5]^2.
  5. `stage4_history_parity`             : 2-state sequential parity, DP-balanced L<=20, 100, 500.
  6. `stage5_hidden_mod_m3_5`            : Explicitly disclosed m in {3,4,5}, host-logged `m` for stratified eval.
  7. `stage5b_bipolar_confluence_seq`    : Sequential mod + opposing bipolar external slot (real τ_fwd > 0!).
  8. `stage6_v2_principal_switch_stress` : Native v2 6-candidate registered external principal switch + τ_fwd > 0!
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from clunity_ref_v2 import (
    BIPOLAR_ZERO,
    Bipolar,
    CandidateRelation,
    ExternalFrameV2,
    FieldRoute,
    GraphProgramV2,
    LiveSnapshotV2,
    PortSpec,
    ReceiverSpec,
    step_graph,
)

ALL_V2_STAGES: Tuple[str, ...] = (
    "stage1_full_table_logic",
    "stage2b_full_table_xor3",
    "stage2c_partial_table_generalization",
    "stage3_int_func_2d_extrap",
    "stage4_history_parity",
    "stage5_hidden_mod_m3_5",
    "stage5b_bipolar_confluence_seq",
    "stage6_v2_principal_switch_stress",
)


def _lcg_next(state: int) -> int:
    return (6364136223846793005 * state + 1442695040888963407) & ((1 << 64) - 1)


@dataclass(frozen=True)
class NativeEnvTaskV2:
    stage_id: str
    seed: int
    actions: Tuple[str, ...]
    input_ports_spec: Tuple[PortSpec, ...]
    query_bounds: Mapping[str, Tuple[int, int]]
    eval_bounds: Mapping[str, Tuple[int, int]]
    output_min: int
    output_max: int
    max_queries: int
    max_episode_len: int
    # Public structural options exposed ONLY when task is relational (e.g. stage6 candidates)
    candidate_relations: Tuple[CandidateRelation, ...] = ()
    registered_env_receivers: Tuple[ReceiverSpec, ...] = ()
    # Private ground-truth fields (NEVER passed to child subprocess!)
    stateless_fn: Optional[Callable[[Mapping[str, Any], Optional[str]], int]] = None
    seq_alphabet: Tuple[str, ...] = ()
    seq_init_state: int = 0
    seq_trans: Optional[Mapping[Tuple[int, str], int]] = None
    seq_state_out: Optional[Mapping[int, int]] = None
    seq_bipolar_out_fn: Optional[Callable[[int, Mapping[str, Any]], int]] = None
    env_secret_readings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    env_secret_readings_t1: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    task_summary: Mapping[str, Any] = field(default_factory=dict)
    max_symbols: Optional[int] = None

    def public_spec(self) -> Dict[str, Any]:
        """Purely public specification passed to isolated child worker (zero secrets/seed/stage_id!)."""
        spec: Dict[str, Any] = {
            "actions": list(self.actions),
            "candidate_relations": [c.to_json() for c in self.candidate_relations],
            "has_sequence_actions": 1 if self.seq_trans is not None else 0,
            "input_ports": [p.to_json() for p in self.input_ports_spec],
            "max_episode_len": self.max_episode_len,
            "max_queries": self.max_queries,
            "output_max": self.output_max,
            "output_min": self.output_min,
            "query_bounds": {k: [v[0], v[1]] for k, v in sorted(self.query_bounds.items())},
            "registered_env_receivers": [r.to_json() for r in self.registered_env_receivers],
        }
        if self.max_symbols is not None:
            spec["max_symbols"] = int(self.max_symbols)
        return spec

    def run_episode_with_env(
        self, steps: Sequence[Mapping[str, Any]]
    ) -> Tuple[Tuple[int, ...], Tuple[Dict[str, Dict[str, List[int]]], ...]]:
        """Executes one black-box practice episode returning `(outputs, per_step_requested_env_readings)`."""
        if not steps or len(steps) > self.max_episode_len:
            raise ValueError(f"Episode len {len(steps)} outside [1, {self.max_episode_len}]")

        pmap = {p.port_id: p for p in self.input_ports_spec}
        allowed_principals = {cr.target_id for cr in self.candidate_relations}
        outputs: List[int] = []
        env_obs: List[Dict[str, Dict[str, List[int]]]] = []
        state = self.seq_init_state

        for t_idx, st in enumerate(steps):
            act = str(st.get("action", self.actions[0]))
            if act not in self.actions:
                raise ValueError(f"Illegal action {act!r}")
            raw_in = st.get("inputs", {})
            if not isinstance(raw_in, Mapping):
                raise ValueError("inputs must be a mapping")
            principal = st.get("principal", None)
            if principal is not None and principal not in allowed_principals:
                raise ValueError(f"Illegal principal {principal!r}")

            cleaned: Dict[str, Any] = {}
            for pid, pspec in pmap.items():
                if not pspec.accepts_external:
                    continue
                if pid not in raw_in:
                    raise ValueError(f"Missing external input {pid!r}")
                lo, hi = self.query_bounds[pid]
                rv = raw_in[pid]
                if pspec.kind == "scalar":
                    if isinstance(rv, bool) or not isinstance(rv, int):
                        raise TypeError(f"Non-int query input {pid}={rv!r}")
                    if not (lo <= rv <= hi):
                        raise ValueError(f"Out-of-bounds scalar {pid}={rv} outside [{lo}, {hi}]")
                    cleaned[pid] = rv
                else:
                    if not isinstance(rv, (list, tuple)) or len(rv) != 2:
                        raise TypeError(f"Bipolar query input {pid} must be [pos, neg], got {rv!r}")
                    p_v, n_v = rv[0], rv[1]
                    if isinstance(p_v, bool) or isinstance(n_v, bool) or not isinstance(p_v, int) or not isinstance(n_v, int):
                        raise TypeError(f"Non-int Bipolar poles {rv!r}")
                    if not (lo <= p_v <= hi) or not (lo <= n_v <= hi):
                        raise ValueError(f"Out-of-bounds Bipolar {pid}=({p_v},{n_v}) outside [{lo}, {hi}]")
                    cleaned[pid] = Bipolar(p_v, n_v)

            if self.stateless_fn is not None:
                # Pass step phase via `_step_idx` if task reads dynamic env object schedule
                cleaned_with_t = dict(cleaned)
                cleaned_with_t["__tick__"] = t_idx
                outputs.append(int(self.stateless_fn(cleaned_with_t, principal)))
                step_env: Dict[str, Dict[str, List[int]]] = {}
                if principal is not None:
                    src_tbl = self.env_secret_readings_t1 if (t_idx % 2 == 1 and self.env_secret_readings_t1) else self.env_secret_readings
                    if principal in src_tbl:
                        pv = src_tbl[principal]["p_val"]
                        step_env[principal] = {"p_val": pv.to_json()}
                env_obs.append(step_env)
            else:
                assert self.seq_trans is not None
                if self.seq_bipolar_out_fn is not None:
                    outputs.append(int(self.seq_bipolar_out_fn(state, cleaned)))
                else:
                    assert self.seq_state_out is not None
                    outputs.append(int(self.seq_state_out[state]))
                env_obs.append({})
                if act != "READ":
                    state = self.seq_trans[(state, act)]
        return tuple(outputs), tuple(env_obs)

    def run_episode(self, steps: Sequence[Mapping[str, Any]]) -> Tuple[int, ...]:
        outs, _ = self.run_episode_with_env(steps)
        return outs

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
        gp: GraphProgramV2,
        init_snap: LiveSnapshotV2,
        *,
        seen_query_points: Set[Any],
        eval_seed: int,
    ) -> Dict[str, Any]:
        """Independent post-freeze referee over CLUnity v2 GraphProgramV2; returns accuracies & host stress stats."""
        node_ids = gp.node_ids()
        ext_in_ports = [p for p in self.input_ports_spec if p.accepts_external]
        nonzero_stress_steps = 0
        total_eval_steps = 0

        if self.stateless_fn is not None:
            port_names = sorted(p.port_id for p in ext_in_ports)
            port_grids: List[List[Any]] = []
            for pid in port_names:
                pmap_self = {p.port_id: p for p in ext_in_ports}[pid]
                lo, hi = self.eval_bounds[pid]
                if pmap_self.kind == "scalar":
                    port_grids.append(list(range(lo, hi + 1)))
                else:
                    # Unambiguous evaluation poles covering full orthogonal & opposing vectors
                    b_pts = [Bipolar(0, v) for v in range(1, hi + 1)] + [Bipolar(v, 0) for v in range(1, hi + 1)] + [Bipolar(1, 2), Bipolar(2, 1)]
                    port_grids.append(b_pts)

            all_correct = 0
            seen_c = 0
            seen_t = 0
            unseen_in_c = 0
            unseen_in_t = 0
            extrap_c = 0
            extrap_t = 0

            for vals in itertools.product(*port_grids):
                x_dict = dict(zip(port_names, vals))
                ext_in = {nid: x_dict for nid in node_ids if any(p.accepts_external for p in gp.node_program(nid).input_ports)}
                s0 = step_graph(
                    gp,
                    init_snap,
                    ExternalFrameV2(
                        actions={nid: "STEP" for nid in node_ids},
                        external_inputs=ext_in,
                        env_object_readings=self.env_secret_readings,
                    ),
                )
                env_t1 = self.env_secret_readings_t1 if self.env_secret_readings_t1 else self.env_secret_readings
                s1 = step_graph(
                    gp,
                    s0.snapshot_next,
                    ExternalFrameV2(
                        actions={nid: "READ" if "READ" in gp.node_program(nid).actions else "STEP" for nid in node_ids},
                        external_inputs=ext_in,
                        env_object_readings=env_t1,
                    ),
                )
                total_eval_steps += 2
                if any(o.stress > 0 for o in s0.node_observations):
                    nonzero_stress_steps += 1
                if any(o.stress > 0 for o in s1.node_observations):
                    nonzero_stress_steps += 1

                if self.env_secret_readings_t1:
                    t0 = int(self.stateless_fn(dict(x_dict, __tick__=0), None))
                    t1 = int(self.stateless_fn(dict(x_dict, __tick__=1), None))
                    ok0 = any(
                        r.receiver_id == "OUT" and not r.overload_slots and r.slot_dict().get("out") == t0
                        for r in s0.receiver_observations
                    )
                    ok1 = any(
                        r.receiver_id == "OUT" and not r.overload_slots and r.slot_dict().get("out") == t1
                        for r in s1.receiver_observations
                    )
                    ok = ok0 and ok1
                else:
                    target = int(self.stateless_fn(x_dict, None))
                    ok = any(
                        r.receiver_id == "OUT" and not r.overload_slots and r.slot_dict().get("out") == target
                        for r in s1.receiver_observations
                    )
                # Classify point as seen_query, interp_unseen, or extrap_out_of_range
                qkey = tuple(
                    (pid, (x_dict[pid].pos, x_dict[pid].neg) if isinstance(x_dict[pid], Bipolar) else x_dict[pid])
                    for pid in port_names
                )
                in_qbox = True
                for pid in port_names:
                    lo, hi = self.query_bounds[pid]
                    xv = x_dict[pid]
                    if isinstance(xv, Bipolar):
                        if not (lo <= xv.pos <= hi and lo <= xv.neg <= hi):
                            in_qbox = False
                            break
                    else:
                        if not (lo <= xv <= hi):
                            in_qbox = False
                            break
                if qkey in seen_query_points:
                    seen_t += 1
                    if ok:
                        seen_c += 1
                elif in_qbox:
                    unseen_in_t += 1
                    if ok:
                        unseen_in_c += 1
                else:
                    extrap_t += 1
                    if ok:
                        extrap_c += 1
                if ok:
                    all_correct += 1

            total = seen_t + unseen_in_t + extrap_t
            return {
                "exact_match": 1 if all_correct == total else 0,
                "final_correct": all_correct,
                "final_total": total,
                "host_nonzero_stress_steps": nonzero_stress_steps,
                "host_total_eval_steps": total_eval_steps,
                "prefix_correct": all_correct,
                "prefix_total": total,
                "splits": {
                    "all": {"correct": all_correct, "total": total},
                    "extrap_out_of_range": {"correct": extrap_c, "total": extrap_t},
                    "interp_unseen": {"correct": unseen_in_c, "total": unseen_in_t},
                    "train_seen": {"correct": seen_c, "total": seen_t},
                },
            }

        # Sequential evaluation (pure seq OR bipolar-confluence seq!)
        assert self.seq_trans is not None
        alpha = self.seq_alphabet
        has_bipolar_in = len(ext_in_ports) > 0
        if has_bipolar_in:
            # Evaluate 40 random action+bipolar sequences across length 1..12 (deterministic from eval_seed)
            rng = (eval_seed ^ 0xBEEF1234) & ((1 << 64) - 1)
            bp_pairs = [Bipolar(p, n) for p in range(3) for n in range(3)]
            seq_cases = []
            for i in range(40):
                rng = _lcg_next(rng)
                wlen = 1 + (i % 12)
                w = []
                xs = []
                for _ in range(wlen):
                    rng = _lcg_next(rng)
                    w.append(alpha[(rng >> 16) % len(alpha)])
                    rng = _lcg_next(rng)
                    xs.append(bp_pairs[(rng >> 16) % len(bp_pairs)])
                rng = _lcg_next(rng)
                xs.append(bp_pairs[(rng >> 16) % len(bp_pairs)])
                seq_cases.append((tuple(w), tuple(xs)))

            fc = 0
            pc = 0
            pt = 0
            for w, xs in seq_cases:
                cur_s = self.seq_init_state
                true_seq = []
                assert self.seq_bipolar_out_fn is not None
                for idx_t, sym in enumerate(w):
                    true_seq.append(int(self.seq_bipolar_out_fn(cur_s, {"x_in": xs[idx_t]})))
                    cur_s = self.seq_trans[(cur_s, sym)]
                true_seq.append(int(self.seq_bipolar_out_fn(cur_s, {"x_in": xs[len(w)]})))

                snap = init_snap
                pred_seq: List[Optional[int]] = []
                ov_flag = False
                for idx_t, sym in enumerate(list(w) + ["READ"]):
                    res = step_graph(
                        gp,
                        snap,
                        ExternalFrameV2(actions={"*": sym}, external_inputs={"N0": {"x_in": xs[idx_t]}}),
                    )
                    total_eval_steps += 1
                    if any(o.stress > 0 for o in res.node_observations):
                        nonzero_stress_steps += 1
                    val = None
                    for r0 in res.receiver_observations:
                        if r0.receiver_id == "OUT":
                            if r0.overload_slots:
                                ov_flag = True
                            val = r0.slot_dict().get("out")
                    pred_seq.append(None if isinstance(val, bool) or not isinstance(val, int) else val)
                    snap = res.snapshot_next
                if not ov_flag:
                    pt += len(true_seq)
                    for pv, tv in zip(pred_seq, true_seq):
                        if pv == tv:
                            pc += 1
                    if pred_seq[-1] == true_seq[-1]:
                        fc += 1
                else:
                    pt += len(true_seq)

            return {
                "exact_match": 1 if pc == pt else 0,
                "final_correct": fc,
                "final_total": len(seq_cases),
                "host_nonzero_stress_steps": nonzero_stress_steps,
                "host_total_eval_steps": total_eval_steps,
                "prefix_correct": pc,
                "prefix_total": pt,
                "splits": {"seq_bipolar_confluence": {"correct": fc, "prefix_correct": pc, "prefix_total": pt, "total": len(seq_cases)}},
            }

        # Pure sequential (Stage 4 & Stage 5) DP-balanced evaluation with fast exact cache
        assert self.seq_state_out is not None
        rng = (eval_seed ^ 0xABCDEF123456) & ((1 << 64) - 1)
        short_words: List[Tuple[str, ...]] = [()] + [(a,) for a in alpha]
        while len(short_words) < 40:
            rng = _lcg_next(rng)
            wlen = 1 + ((rng >> 16) % 20)
            w = []
            for _ in range(wlen):
                rng = _lcg_next(rng)
                w.append(alpha[(rng >> 16) % len(alpha)])
            short_words.append(tuple(w))

        splits_words = {
            "L_le_20": tuple(short_words),
            "L_100_balanced": self._dp_balanced_words(100, 40, eval_seed ^ 0x100100),
            "L_500_balanced": self._dp_balanced_words(500, 16, eval_seed ^ 0x500500),
        }

        splits_summary: Dict[str, Dict[str, Any]] = {}
        all_final_ok = True
        all_pref_ok = True
        sum_fc = sum_ft = sum_pc = sum_pt = 0
        eval_cache: Dict[Tuple[Any, Any, str], Tuple[LiveSnapshotV2, bool, Optional[int], int]] = {}
        can_cache = not any(gp.node_program(nid).input_ports for nid in node_ids)

        for sname, words in splits_words.items():
            fc = pc = pt = 0
            ft = len(words)
            for w in words:
                cur = self.seq_init_state
                true_seq = [self.seq_state_out[cur]]
                for sym in w:
                    cur = self.seq_trans[(cur, sym)]
                    true_seq.append(self.seq_state_out[cur])

                snap = init_snap
                pred_seq: List[Optional[int]] = []
                overload = False
                for sym in list(w) + ["READ"]:
                    total_eval_steps += 1
                    if can_cache:
                        ck = (snap.node_buckets, snap.principal_focus, sym)
                        ce = eval_cache.get(ck)
                        if ce is None:
                            res = step_graph(gp, snap, ExternalFrameV2(actions={"*": sym}))
                            r0 = res.receiver_observations[0]
                            ov_b = bool(r0.overload_slots)
                            v = r0.slot_dict().get("out")
                            pv = None if isinstance(v, bool) or not isinstance(v, int) else v
                            st_nz = 1 if any(o.stress > 0 for o in res.node_observations) else 0
                            ce = (res.snapshot_next, ov_b, pv, st_nz)
                            eval_cache[ck] = ce
                        snap_n, ov_b, pv, st_nz = ce
                        if st_nz:
                            nonzero_stress_steps += 1
                        if ov_b:
                            overload = True
                        pred_seq.append(pv)
                        snap = snap_n
                    else:
                        res = step_graph(gp, snap, ExternalFrameV2(actions={"*": sym}))
                        if any(o.stress > 0 for o in res.node_observations):
                            nonzero_stress_steps += 1
                        r0 = res.receiver_observations[0]
                        if r0.overload_slots:
                            overload = True
                        v = r0.slot_dict().get("out")
                        pred_seq.append(None if isinstance(v, bool) or not isinstance(v, int) else v)
                        snap = res.snapshot_next

                pt += len(true_seq)
                if not overload:
                    for pv, tv in zip(pred_seq, true_seq):
                        if pv == tv:
                            pc += 1
                    if pred_seq[-1] == true_seq[-1]:
                        fc += 1
            if fc != ft:
                all_final_ok = False
            if pc != pt:
                all_pref_ok = False
            sum_fc += fc
            sum_ft += ft
            sum_pc += pc
            sum_pt += pt
            splits_summary[sname] = {
                "correct": fc,
                "exact_match": 1 if fc == ft and pc == pt else 0,
                "prefix_correct": pc,
                "prefix_total": pt,
                "total": ft,
            }

        return {
            "exact_match": 1 if (all_final_ok and all_pref_ok) else 0,
            "final_correct": sum_fc,
            "final_total": sum_ft,
            "host_nonzero_stress_steps": nonzero_stress_steps,
            "host_total_eval_steps": total_eval_steps,
            "prefix_correct": sum_pc,
            "prefix_total": sum_pt,
            "splits": splits_summary,
        }


def _make_port_specs_v2(
    names: Sequence[str],
    lo: int,
    hi: int,
    *,
    kind: str = "scalar",
    bw: int = 8,
    accepts_external: bool = True,
) -> Tuple[PortSpec, ...]:
    return tuple(
        PortSpec(
            port_id=n,
            kind=kind,
            min_val=lo,
            max_val=hi,
            bit_width=bw,
            optional=not accepts_external,
            absent_behavior="zero",
            accepts_external=accepts_external,
        )
        for n in names
    )


def generate_stage_task_v2(stage_id: str, seed: int) -> NativeEnvTaskV2:
    """Deterministic generator producing clean randomized unknown Phase 1.1 instances across all 8 stages."""
    offsets = {
        "stage1_full_table_logic": 100003,
        "stage2b_full_table_xor3": 300007,
        "stage2c_partial_table_generalization": 350011,
        "stage3_int_func_2d_extrap": 400009,
        "stage4_history_parity": 500009,
        "stage5_hidden_mod_m3_5": 600011,
        "stage5b_bipolar_confluence_seq": 700013,
        "stage6_v2_principal_switch_stress": 800019,
    }
    if stage_id not in offsets:
        raise ValueError(f"Unknown v2 stage_id: {stage_id!r}")
    rng = ((seed + 1) * offsets[stage_id] + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    if stage_id == "stage1_full_table_logic":
        gate = ("AND", "OR", "NOT", "NAND", "NOR")[rand_int(5)]
        n_active = 1 if gate == "NOT" else (2 + rand_int(2))
        has_dist = 1 if (n_active < 3 and rand_int(2) == 1) else 0
        n_ports = n_active + has_dist
        pnames = tuple(f"x{i}" for i in range(n_ports))
        perm = list(range(n_ports))
        for i in range(n_ports - 1, 0, -1):
            j = rand_int(i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        act_idx = tuple(perm[:n_active])
        invs = tuple(rand_int(2) for _ in range(n_active))

        def fn_logic(xin: Mapping[str, Any], _pr: Optional[str]) -> int:
            vals = [(xin[pnames[i]] ^ inv) for i, inv in zip(act_idx, invs)]
            if gate == "NOT":
                return 1 - vals[0]
            if gate == "AND":
                return 1 if all(v == 1 for v in vals) else 0
            if gate == "NAND":
                return 0 if all(v == 1 for v in vals) else 1
            if gate == "OR":
                return 1 if any(v == 1 for v in vals) else 0
            return 0 if any(v == 1 for v in vals) else 1

        bnds = {p: (0, 1) for p in pnames}
        return NativeEnvTaskV2(
            stage_id=stage_id, seed=seed, actions=("STEP", "READ"),
            input_ports_spec=_make_port_specs_v2(pnames, 0, 1, bw=2),
            query_bounds=bnds, eval_bounds=bnds, output_min=0, output_max=1,
            max_queries=40, max_episode_len=2, stateless_fn=fn_logic,
            task_summary={"gate": gate, "n_ports": n_ports, "regime": "full_table_synthesis"},
        )

    if stage_id == "stage2b_full_table_xor3":
        xnor = rand_int(2)
        pnames = ("x0", "x1", "x2")

        def fn_xor3(xin: Mapping[str, Any], _pr: Optional[str]) -> int:
            return xin["x0"] ^ xin["x1"] ^ xin["x2"] ^ xnor

        bnds = {p: (0, 1) for p in pnames}
        return NativeEnvTaskV2(
            stage_id=stage_id, seed=seed, actions=("STEP", "READ"),
            input_ports_spec=_make_port_specs_v2(pnames, 0, 1, bw=2),
            query_bounds=bnds, eval_bounds=bnds, output_min=0, output_max=1,
            max_queries=60, max_episode_len=2, stateless_fn=fn_xor3,
            task_summary={"regime": "full_table_synthesis", "xnor": xnor},
        )

    if stage_id == "stage2c_partial_table_generalization":
        # 5 binary inputs (32 combos), 2 active + 3 distractors, tight budget=12 (<38%!) forcing generalization
        op = ("AND", "OR", "XOR2", "XNOR2")[rand_int(4)]
        pnames = tuple(f"x{i}" for i in range(5))
        perm = list(range(5))
        for i in range(4, 0, -1):
            j = rand_int(i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        i0, i1 = perm[0], perm[1]
        inv0, inv1 = rand_int(2), rand_int(2)

        def fn_p5(xin: Mapping[str, Any], _pr: Optional[str]) -> int:
            a = xin[pnames[i0]] ^ inv0
            b = xin[pnames[i1]] ^ inv1
            if op == "AND":
                return a & b
            if op == "OR":
                return a | b
            if op == "XOR2":
                return a ^ b
            return 1 ^ (a ^ b)

        bnds = {p: (0, 1) for p in pnames}
        return NativeEnvTaskV2(
            stage_id=stage_id, seed=seed, actions=("STEP", "READ"),
            input_ports_spec=_make_port_specs_v2(pnames, 0, 1, bw=2),
            query_bounds=bnds, eval_bounds=bnds, output_min=0, output_max=1,
            max_queries=12, max_episode_len=2, stateless_fn=fn_p5,
            task_summary={"n_ports": 5, "op": op, "regime": "partial_table_generalization"},
        )

    if stage_id == "stage3_int_func_2d_extrap":
        # True 2D affine & piecewise_affine, query [-2,2]^2 (budget=14 < 25), eval [-5,5]^2 (121 points!)
        pnames = ("x0", "x1")
        is_pw = (seed % 2) == 1
        slopes = (-3, -2, -1, 1, 2, 3)
        if not is_pw:
            a0 = slopes[rand_int(len(slopes))]
            a1 = slopes[rand_int(len(slopes))]
            c = rand_int(9) - 4

            def fn_aff2d(xin: Mapping[str, Any], _pr: Optional[str]) -> int:
                return a0 * xin["x0"] + a1 * xin["x1"] + c

            fn_out = fn_aff2d
            tsum: Dict[str, Any] = {"a0": a0, "a1": a1, "c": c, "kind": "affine_2d"}
        else:
            axis = "x0" if rand_int(2) == 0 else "x1"
            a0_l = slopes[rand_int(len(slopes))]
            a0_r = [s for s in slopes if s != a0_l][rand_int(len(slopes) - 1)]
            a1_s = slopes[rand_int(len(slopes))]
            c1 = rand_int(7) - 3
            c2 = rand_int(7) - 3
            k = (-1, 0, 1)[rand_int(3)]

            def fn_pw2d(xin: Mapping[str, Any], _pr: Optional[str]) -> int:
                v_ax = xin[axis]
                v_oth = xin["x1" if axis == "x0" else "x0"]
                return (a0_l * v_ax + a1_s * v_oth + c1) if v_ax < k else (a0_r * v_ax + a1_s * v_oth + c2)

            fn_out = fn_pw2d
            tsum = {"axis": axis, "k": k, "kind": "piecewise_affine_2d"}

        return NativeEnvTaskV2(
            stage_id=stage_id, seed=seed, actions=("STEP", "READ"),
            input_ports_spec=_make_port_specs_v2(pnames, -5, 5, bw=8),
            query_bounds={"x0": (-2, 2), "x1": (-2, 2)},
            eval_bounds={"x0": (-5, 5), "x1": (-5, 5)},
            output_min=-128, output_max=128, max_queries=14, max_episode_len=2,
            stateless_fn=fn_out, task_summary=tsum,
        )

    if stage_id == "stage4_history_parity":
        alpha = ("a", "b") if rand_int(2) == 0 else ("a", "b", "c")
        k_alpha = len(alpha)
        flip_mask = 1 + rand_int((1 << k_alpha) - 2)
        flip_set = tuple(alpha[i] for i in range(k_alpha) if (flip_mask >> i) & 1)
        p0 = rand_int(2)
        trans = {(s, sym): (s ^ 1 if sym in flip_set else s) for s in (0, 1) for sym in alpha}
        sout = {0: 0, 1: 1}
        return NativeEnvTaskV2(
            stage_id=stage_id, seed=seed, actions=alpha + ("READ",),
            input_ports_spec=(), query_bounds={}, eval_bounds={}, output_min=0, output_max=1,
            max_queries=300, max_episode_len=16, seq_alphabet=alpha, seq_init_state=p0,
            seq_trans=trans, seq_state_out=sout,
            task_summary={"alphabet": list(alpha), "flip_set": list(flip_set), "p0": p0},
        )

    if stage_id == "stage5_hidden_mod_m3_5":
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
        trans = {(s, sym): ((s + (d0 if sym == "0" else d1)) % m) for s in range(m) for sym in alpha}
        sout = {s: (1 if s == target_s else 0) for s in range(m)}
        return NativeEnvTaskV2(
            stage_id=stage_id, seed=seed, actions=alpha + ("READ",),
            input_ports_spec=(), query_bounds={}, eval_bounds={}, output_min=0, output_max=1,
            max_queries=400, max_episode_len=20, seq_alphabet=alpha, seq_init_state=0,
            seq_trans=trans, seq_state_out=sout,
            task_summary={"d0": d0, "d1": d1, "m": m, "target_s": target_s},
        )

    if stage_id == "stage5b_bipolar_confluence_seq":
        # Sequential + bipolar external input confluence: real τ_fwd > 0 inside node N0!
        m = (2, 3)[rand_int(2)]
        alpha = ("0", "1")
        valid_pairs = [
            (d0, d1)
            for d0 in range(m)
            for d1 in range(m)
            if d0 != d1 and math.gcd(math.gcd(d0, d1), m) == 1
        ]
        d0, d1 = valid_pairs[rand_int(len(valid_pairs))]
        trans = {(s, sym): ((s + (d0 if sym == "0" else d1)) % m) for s in range(m) for sym in alpha}
        state_biases = tuple((1 + rand_int(3)) * (-1 if (s % 2 == 1) else 1) for s in range(m))
        state_ws = tuple((-2, -1, 1, 2)[rand_int(4)] for _ in range(m))

        def seq_bip_fn(s: int, xin: Mapping[str, Any]) -> int:
            xv: Bipolar = xin["x_in"]
            return state_biases[s] + state_ws[s] * xv.net

        return NativeEnvTaskV2(
            stage_id=stage_id, seed=seed, actions=alpha + ("READ",),
            input_ports_spec=_make_port_specs_v2(("x_in",), 0, 2, kind="bipolar", bw=8),
            query_bounds={"x_in": (0, 2)}, eval_bounds={"x_in": (0, 2)},
            output_min=-32, output_max=32, max_queries=60, max_episode_len=12,
            seq_alphabet=alpha, seq_init_state=0, seq_trans=trans,
            seq_state_out=None, seq_bipolar_out_fn=seq_bip_fn,
            task_summary={"d0": d0, "d1": d1, "m": m, "state_biases": list(state_biases), "state_ws": list(state_ws)},
        )

    # stage6_v2_principal_switch_stress: 6 registered env principals E0..E5 (time-varying readings) + ordinary x_ord -> τ_fwd > 0!
    k_cands = 6
    true_idx = rand_int(k_cands)
    env_vecs_t0: List[Bipolar] = []
    env_vecs_t1: List[Bipolar] = []
    seen_pairs: Set[Tuple[int, int, int, int]] = set()
    while len(env_vecs_t0) < k_cands:
        p0, n0 = 1 + rand_int(3), 1 + rand_int(2)
        p1, n1 = 1 + rand_int(3), rand_int(3)
        if (p0 - n0) == (p1 - n1):
            continue
        sig = (p0, n0, p1, n1)
        if sig in seen_pairs:
            continue
        # Ensure distinct `(net0, net1)` so candidate principals cannot spoof each other!
        if any((e0.net, e1.net) == (p0 - n0, p1 - n1) for e0, e1 in zip(env_vecs_t0, env_vecs_t1)):
            continue
        seen_pairs.add(sig)
        env_vecs_t0.append(Bipolar(p0, n0))
        env_vecs_t1.append(Bipolar(p1, n1))

    # Sign of w_ord & bias guarantee genuine confluence stress against both x_ord & E_j!
    b_secret = (-2, -1, 0, 1, 2)[rand_int(5)]
    w_ord = (-2, -1, 1, 2)[rand_int(4)]
    w_pr = (-1, 1)[rand_int(2)]

    cand_rels = tuple(
        CandidateRelation(
            owner_node="N0",
            target_id=f"E{j}",
            task_scope="main",
            channel_id=f"ch_E{j}_to_N0",
            permitted_routes=(FieldRoute("p_val", "p_in"),),
            delay=0,
            target_is_external=True,
        )
        for j in range(k_cands)
    )
    reg_recs = tuple(
        ReceiverSpec(
            receiver_id=f"E{j}",
            ports=(PortSpec("p_val", "bipolar", min_val=0, max_val=6, bit_width=8),),
            is_registered_env_object=True,
            readable_fields=("p_val",),
        )
        for j in range(k_cands)
    )
    secret_t0 = {f"E{j}": {"p_val": env_vecs_t0[j]} for j in range(k_cands)}
    secret_t1 = {f"E{j}": {"p_val": env_vecs_t1[j]} for j in range(k_cands)}
    p_true = f"E{true_idx}"

    def fn_pr(xin: Mapping[str, Any], _probed_principal: Optional[str]) -> int:
        # Target law depends strictly on hidden true principal E*'s reading at tick phase t!
        xv: Bipolar = xin["x_ord"]
        t_idx = int(xin.get("__tick__", 0))
        src_tbl = secret_t1 if (t_idx % 2 == 1) else secret_t0
        pv: Bipolar = src_tbl[p_true]["p_val"]
        return b_secret + w_ord * xv.net + w_pr * pv.net

    in_ports = (
        PortSpec("x_ord", "bipolar", min_val=0, max_val=4, bit_width=8, optional=False, absent_behavior="zero", accepts_external=True),
        PortSpec("p_in", "bipolar", min_val=0, max_val=6, bit_width=8, optional=True, absent_behavior="zero", accepts_external=False),
    )
    return NativeEnvTaskV2(
        stage_id=stage_id, seed=seed, actions=("STEP", "READ"),
        input_ports_spec=in_ports,
        query_bounds={"x_ord": (0, 3)},
        eval_bounds={"x_ord": (0, 4)},
        output_min=-64, output_max=64, max_queries=12, max_episode_len=2,
        candidate_relations=cand_rels, registered_env_receivers=reg_recs,
        stateless_fn=fn_pr, env_secret_readings=secret_t0, env_secret_readings_t1=secret_t1,
        task_summary={
            "b_secret": b_secret,
            "k_cands": k_cands,
            "true_principal": p_true,
            "w_ord": w_ord,
            "w_pr": w_pr,
        },
    )


def generate_stage5b_decoupled_v2(
    seed: int,
    *,
    max_symbols: int = 140,
    max_queries: int = 120,
) -> NativeEnvTaskV2:
    """Phase 1.2 symbol-budget-matched Stage 5B task isolating pure scheduler ranking vs probe selection."""
    base = generate_stage_task_v2("stage5b_bipolar_confluence_seq", seed)
    return NativeEnvTaskV2(
        stage_id="stage5b_decoupled_stress",
        seed=base.seed,
        actions=base.actions,
        input_ports_spec=base.input_ports_spec,
        query_bounds=base.query_bounds,
        eval_bounds=base.eval_bounds,
        output_min=base.output_min,
        output_max=base.output_max,
        max_queries=max_queries,
        max_episode_len=base.max_episode_len,
        candidate_relations=base.candidate_relations,
        registered_env_receivers=base.registered_env_receivers,
        stateless_fn=base.stateless_fn,
        seq_alphabet=base.seq_alphabet,
        seq_init_state=base.seq_init_state,
        seq_trans=base.seq_trans,
        seq_state_out=base.seq_state_out,
        seq_bipolar_out_fn=base.seq_bipolar_out_fn,
        env_secret_readings=base.env_secret_readings,
        env_secret_readings_t1=base.env_secret_readings_t1,
        task_summary=dict(base.task_summary, max_symbols=max_symbols),
        max_symbols=max_symbols,
    )
