"""Native CLUnity v2 Online Product Factorization (x), Cross-Intervention & Mitosis Handoff (Zero L*/RPNI)."""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from clunity_ref_v2.runtime import step_graph
from clunity_ref_v2.types_and_algebra import (
    BIPOLAR_ZERO,
    Bipolar,
    CandidateRelation,
    DeliveryContract,
    ExternalFrameV2,
    FactorRule,
    FactorTransitionEntry,
    FactoredTransitionProgram,
    FieldRoute,
    GraphProgramV2,
    LiveSnapshotV2,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    TransitionEntry,
    make_initial_snapshot_v2,
)

from .r1_local_fit import signed_to_bipolar
from .r2_deep_suffix import DeepAutomatonDiscoveryResult, discover_automaton_common_suffix


@dataclass(frozen=True)
class ProductDiscoveryOutcome:
    status: str  # "CERTIFIED_IN_NODE_FACTORED" | "CERTIFIED_PHYSICAL_MITOSIS" | "CAPACITY_WALL_NO_MITOSIS" | "COUPLING_DETECTED" | "UNKNOWN_INCOMPLETE_CROSS_INTERVENTION" | "NO_BIPARTITION"
    certified_independent: bool
    mitosis_triggered: bool
    uses_factored_transition: bool
    n_L: int
    n_R: int
    alpha_L: Tuple[str, ...]
    alpha_R: Tuple[str, ...]
    candidate_gp: Optional[GraphProgramV2]
    proposed_focus: Dict[str, Optional[str]]
    factor_cert_meta: Dict[str, Any]
    capacity_wall_witness: Dict[str, Any]
    coupling_witness: Dict[str, Any]
    queries_at_factor_discovery: int
    symbols_at_factor_discovery: int
    joint_states_explored_at_factor_discovery: int
    cross_intervention_checks_passed: int
    cross_intervention_checks_total: int
    search_ops: int


def _step_graph_cached(
    gp: GraphProgramV2,
    focus: Mapping[str, Optional[str]],
    node_ids: Tuple[str, ...],
    bucket_tuple: Tuple[int, ...],
    act: str,
    cache: Dict[Tuple[Tuple[int, ...], str], Tuple[Tuple[int, ...], int]],
) -> Tuple[Tuple[int, ...], int]:
    key = (bucket_tuple, act)
    hit = cache.get(key)
    if hit is not None:
        return hit
    snap = LiveSnapshotV2(
        graph_version=gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=tuple((nid, bucket_tuple[i]) for i, nid in enumerate(node_ids)),
        principal_focus=tuple((nid, focus.get(nid)) for nid in node_ids),
        channel_buffers=(),
    )
    # Step once to obtain current output and next buckets
    res = step_graph(gp, snap, ExternalFrameV2(actions={nid: act for nid in node_ids}))
    out_val = 0
    for dm in res.deliveries:
        if dm.receiver_id == "OUT":
            fd = dm.field_dict()
            if "out" in fd:
                out_val = int(fd["out"])
                break
    bmap = res.snapshot_next.bucket_map()
    nxt_tup = tuple(bmap[nid] for nid in node_ids)
    val = (nxt_tup, out_val)
    cache[key] = val
    return val


def compute_moore_classes(
    gp: GraphProgramV2,
    focus: Mapping[str, Optional[str]],
    actions: Sequence[str],
) -> Dict[Tuple[int, ...], int]:
    """Exact unbounded finite-state Moore partition refinement over all joint bucket tuples."""
    node_ids = tuple(sorted(gp.node_ids()))
    domains = [range(gp.node_program(nid).num_buckets) for nid in node_ids]
    all_states = list(itertools.product(*domains))
    cache: Dict[Tuple[Tuple[int, ...], str], Tuple[Tuple[int, ...], int]] = {}
    acts = tuple(a for a in actions if a != "READ")

    out_of: Dict[Tuple[int, ...], int] = {}
    next_of: Dict[Tuple[Tuple[int, ...], str], Tuple[int, ...]] = {}
    probe_a = acts[0] if acts else gp.node_program(node_ids[0]).actions[0]
    for st in all_states:
        _, ov = _step_graph_cached(gp, focus, node_ids, st, probe_a, cache)
        out_of[st] = ov
        for a in acts:
            nxt, _ = _step_graph_cached(gp, focus, node_ids, st, a, cache)
            next_of[(st, a)] = nxt

    part: Dict[Tuple[int, ...], int] = {}
    out_groups: Dict[int, List[Tuple[int, ...]]] = {}
    for st in all_states:
        out_groups.setdefault(out_of[st], []).append(st)
    for cls_id, members in enumerate(sorted(out_groups.values(), key=lambda g: min(g))):
        for st in members:
            part[st] = cls_id

    while True:
        sig_groups: Dict[Tuple[Any, ...], List[Tuple[int, ...]]] = {}
        for st in all_states:
            sig = (part[st], tuple(part[next_of[(st, a)]] for a in acts))
            sig_groups.setdefault(sig, []).append(st)
        new_part: Dict[Tuple[int, ...], int] = {}
        new_cls_list = sorted(sig_groups.values(), key=lambda g: min(g))
        for cls_id, members in enumerate(new_cls_list):
            for st in members:
                new_part[st] = cls_id
        if len(new_cls_list) == len(set(part.values())):
            return new_part
        part = new_part


def recover_compatible_live_states(
    gp: GraphProgramV2,
    focus: Mapping[str, Optional[str]],
    live_history: Sequence[Tuple[str, int]],
) -> Tuple[List[Tuple[int, ...]], bool]:
    """Recovers exact current states compatible with `live_history = [(action_t, obs_y_t), ...]`.

    Returns `(sorted_unique_current_states, all_in_single_moore_class)`.
    """
    node_ids = tuple(sorted(gp.node_ids()))
    domains = [range(gp.node_program(nid).num_buckets) for nid in node_ids]
    all_init = list(itertools.product(*domains))
    acts = tuple(a for a in gp.node_program(node_ids[0]).actions if a != "READ")
    cache: Dict[Tuple[Tuple[int, ...], str], Tuple[Tuple[int, ...], int]] = {}

    if not live_history:
        moore = compute_moore_classes(gp, focus, acts)
        classes = {moore[st] for st in all_init}
        return all_init, (len(classes) == 1)

    compat_cur: Set[Tuple[int, ...]] = set()
    for st0 in all_init:
        cur = st0
        ok = True
        for act, obs_y in live_history:
            nxt, y_pred = _step_graph_cached(gp, focus, node_ids, cur, act, cache)
            if y_pred != int(obs_y):
                ok = False
                break
            cur = nxt
        if ok:
            compat_cur.add(cur)

    sorted_cur = sorted(compat_cur)
    if not sorted_cur:
        return [], False
    moore = compute_moore_classes(gp, focus, acts)
    classes = {moore[st] for st in sorted_cur}
    return sorted_cur, (len(classes) == 1)


def _find_separating_tour(
    n_states: int,
    sub_alpha: Tuple[str, ...],
    trans: Mapping[Tuple[int, str], int],
    readout: Sequence[int],
) -> Tuple[Tuple[Tuple[str, ...], ...], Tuple[Tuple[int, ...], ...]]:
    """For each local state `s`, finds shortest word `w` spanning multiple output values & uniquely pinning `s`."""
    need_distinct_vals = len(set(readout)) >= 2
    max_len = max(n_states + 2, 4)

    candidates: List[Tuple[str, ...]] = []
    q_bfs: deque[Tuple[str, ...]] = deque([()])
    while q_bfs:
        w = q_bfs.popleft()
        if w:
            candidates.append(w)
        if len(w) < max_len:
            for a in sub_alpha:
                q_bfs.append(w + (a,))

    def run_word(s0: int, w: Tuple[str, ...]) -> Tuple[int, ...]:
        s = s0
        seq = [readout[s]]
        for a in w:
            s = trans[(s, a)]
            seq.append(readout[s])
        return tuple(seq)

    tours: List[Tuple[str, ...]] = []
    sigs: List[Tuple[int, ...]] = []
    for s in range(n_states):
        picked_w: Optional[Tuple[str, ...]] = None
        picked_sig: Optional[Tuple[int, ...]] = None
        fallback_w: Optional[Tuple[str, ...]] = None
        fallback_sig: Optional[Tuple[int, ...]] = None
        for w in candidates:
            sig_s = run_word(s, w)
            other_sigs = {run_word(o, w) for o in range(n_states) if o != s}
            if sig_s not in other_sigs:
                if fallback_w is None:
                    fallback_w, fallback_sig = w, sig_s
                if (not need_distinct_vals) or len(set(sig_s)) >= 2:
                    picked_w, picked_sig = w, sig_s
                    break
        if picked_w is None:
            picked_w = fallback_w if fallback_w is not None else (sub_alpha[0],)
            picked_sig = fallback_sig if fallback_sig is not None else run_word(s, picked_w)
        tours.append(picked_w)
        sigs.append(picked_sig)
    return tuple(tours), tuple(sigs)


def discover_and_certify_product_factors(
    alpha: Tuple[str, ...],
    query_fn: Callable[[Tuple[str, ...]], Optional[Tuple[int, ...]]],
    *,
    base_gp: GraphProgramV2,
    node_capacity: int,
    max_ep_len: int,
    allow_mitosis: bool,
    query_counter_fn: Callable[[], Tuple[int, int]],
    rng_seed: int = 1,
) -> ProductDiscoveryOutcome:
    """Discovers candidate action bipartition, local factors, cross-intervention proof, & capacity mitosis."""
    out_cache: Dict[Tuple[str, ...], int] = {}
    episodes_raw: List[Tuple[Tuple[str, ...], Tuple[int, ...]]] = []
    search_ops = 0

    def query_cached(seq: Tuple[str, ...]) -> Optional[Tuple[int, ...]]:
        res = query_fn(seq)
        if res is None:
            return None
        episodes_raw.append((seq, res))
        for k in range(min(len(seq) + 1, len(res))):
            out_cache[seq[:k]] = int(res[k])
        return res

    def eval_prefix(seq: Tuple[str, ...]) -> Optional[int]:
        if seq in out_cache:
            return out_cache[seq]
        res = query_cached(seq)
        if res is None:
            return None
        return out_cache.get(seq)

    def empty_fail(status: str, **kw: Any) -> ProductDiscoveryOutcome:
        return ProductDiscoveryOutcome(
            status=status,
            certified_independent=False,
            mitosis_triggered=False,
            uses_factored_transition=False,
            n_L=kw.get("n_L", 0),
            n_R=kw.get("n_R", 0),
            alpha_L=kw.get("alpha_L", ()),
            alpha_R=kw.get("alpha_R", ()),
            candidate_gp=None,
            proposed_focus={"N0": None},
            factor_cert_meta=kw.get("factor_cert_meta", {}),
            capacity_wall_witness=kw.get("capacity_wall_witness", {}),
            coupling_witness=kw.get("coupling_witness", {}),
            queries_at_factor_discovery=kw.get("q_disc", 0),
            symbols_at_factor_discovery=kw.get("s_disc", 0),
            joint_states_explored_at_factor_discovery=kw.get("js_disc", 0),
            cross_intervention_checks_passed=kw.get("ci_pass", 0),
            cross_intervention_checks_total=kw.get("ci_tot", 0),
            search_ops=search_ops,
        )

    # ---- Step 1: Compact Action Bipartition Screening via Commuting Suffix Tours ----
    n_alpha = len(alpha)
    if n_alpha < 2:
        return empty_fail("NO_BIPARTITION")

    bipartitions: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
    for mask in range(1, (1 << n_alpha) - 1):
        if not (mask & 1):
            continue
        aL = tuple(alpha[i] for i in range(n_alpha) if (mask >> i) & 1)
        aR = tuple(alpha[i] for i in range(n_alpha) if not ((mask >> i) & 1))
        bipartitions.append((aL, aR))

    # Probe single-action axis loops (up to 5 steps) to rank generator periodicity without leaving axes
    max_p_cap = max(2, max_ep_len - 1)
    y_root = eval_prefix(())
    if y_root is None:
        return empty_fail("UNKNOWN_INCOMPLETE_CROSS_INTERVENTION")
    axis_len = min(5, max_p_cap)
    is_non_invol: Dict[str, bool] = {}
    for a in alpha:
        ao = query_cached((a,) * axis_len)
        if ao is None:
            return empty_fail("UNKNOWN_INCOMPLETE_CROSS_INTERVENTION")
        is_non_invol[a] = any(ao[t] != ao[t + 2] for t in range(len(ao) - 2))

    pair_indep_ok: Dict[Tuple[int, int], bool] = {}
    suf_len = min(4, max(2, max_ep_len - 3))
    for i in range(n_alpha):
        for j in range(i + 1, n_alpha):
            ai, aj = alpha[i], alpha[j]
            search_ops += 1
            ya = eval_prefix((ai,))
            yb = eval_prefix((aj,))
            if ya is None or yb is None:
                return empty_fail("UNKNOWN_INCOMPLETE_CROSS_INTERVENTION")
            gen_act = aj if (is_non_invol[aj] and not is_non_invol[ai]) else ai
            suf_ij = (gen_act,) * suf_len
            o_ab = query_cached((ai, aj) + suf_ij)
            o_ba = query_cached((aj, ai) + suf_ij)
            if o_ab is None or o_ba is None:
                return empty_fail("UNKNOWN_INCOMPLETE_CROSS_INTERVENTION")
            yab = o_ab[2]
            yba = o_ba[2]
            commutes = (o_ab[2:] == o_ba[2:])
            additive = (yab == ya + yb - y_root) and (yba == ya + yb - y_root)
            ok_ij = bool(commutes and additive)
            pair_indep_ok[(i, j)] = ok_ij
            pair_indep_ok[(j, i)] = ok_ij

    idx_of = {a: i for i, a in enumerate(alpha)}
    cand_bips = [
        (aL, aR)
        for aL, aR in bipartitions
        if all(pair_indep_ok[(idx_of[a], idx_of[b])] for a in aL for b in aR)
    ]
    if not cand_bips:
        return empty_fail("NO_BIPARTITION")

    # Prefer balanced bipartition
    cand_bips.sort(key=lambda pair: (abs(len(pair[0]) - len(pair[1])), pair[0], pair[1]))
    chosen_aL, chosen_aR = cand_bips[0]

    # ---- Step 2: Independent Local Factor Discovery on alpha_L and alpha_R ----
    sub_cap = min(12, max(node_capacity, 8))

    def _sub_query_L(seq: Tuple[str, ...]) -> Optional[Tuple[int, ...]]:
        return query_cached(seq)

    disc_L = discover_automaton_common_suffix(
        chosen_aL,
        _sub_query_L,
        max_states=sub_cap,
        max_ep_len=max_ep_len,
        max_suffix_len=None,
        rng_seed=rng_seed + 11,
        initial_cache={k: v for k, v in out_cache.items() if all(a in chosen_aL for a in k)},
        initial_episodes=[(s, o) for s, o in episodes_raw if all(a in chosen_aL for a in s)],
    )
    search_ops += disc_L.search_ops
    if disc_L.exhausted_budget or disc_L.capacity_wall_hit or disc_L.num_states < 2:
        return empty_fail("UNKNOWN_INCOMPLETE_CROSS_INTERVENTION", alpha_L=chosen_aL, alpha_R=chosen_aR)

    disc_R = discover_automaton_common_suffix(
        chosen_aR,
        query_cached,
        max_states=sub_cap,
        max_ep_len=max_ep_len,
        max_suffix_len=None,
        rng_seed=rng_seed + 29,
        initial_cache={k: v for k, v in out_cache.items() if all(a in chosen_aR for a in k)},
        initial_episodes=[(s, o) for s, o in episodes_raw if all(a in chosen_aR for a in s)],
    )
    search_ops += disc_R.search_ops
    if disc_R.exhausted_budget or disc_R.capacity_wall_hit or disc_R.num_states < 2:
        return empty_fail("UNKNOWN_INCOMPLETE_CROSS_INTERVENTION", alpha_L=chosen_aL, alpha_R=chosen_aR)

    n_L = disc_L.num_states
    n_R = disc_R.num_states

    # Snapshot discovery telemetry BEFORE full joint cross-intervention
    q_disc, s_disc = query_counter_fn()
    # Count distinct joint (l, r) states visited by prefixes queried so far
    visited_joint: Set[Tuple[int, int]] = set()
    for pk in out_cache:
        il, ir = 0, 0
        for act in pk:
            if act in chosen_aL:
                il = disc_L.transitions[(il, act)]
            elif act in chosen_aR:
                ir = disc_R.transitions[(ir, act)]
        visited_joint.add((il, ir))
    js_disc = len(visited_joint)

    # Additive local readouts: b_L[i] + b_R[j] = expected mixed output
    y_L = disc_L.state_outputs
    y_R = disc_R.state_outputs
    min_L = min(y_L)
    b_L = tuple(v - min_L for v in y_L)
    b_R = tuple(v - y_R[0] + (y_L[0] - b_L[0]) for v in y_R)

    sep_L, _ = _find_separating_tour(n_L, chosen_aL, disc_L.transitions, b_L)
    sep_R, _ = _find_separating_tour(n_R, chosen_aR, disc_R.transitions, b_R)

    # ---- Step 3: Exhaustive Cross-Intervention Verification across ALL (n_L x n_R x |alpha|) ----
    ci_total = n_L * n_R * n_alpha
    ci_passed = 0

    def simulate_product_trace(seq: Tuple[str, ...]) -> Tuple[int, ...]:
        il, ir = 0, 0
        out_l = [b_L[il] + b_R[ir]]
        for act in seq:
            if act in chosen_aL:
                il = disc_L.transitions[(il, act)]
            elif act in chosen_aR:
                ir = disc_R.transitions[(ir, act)]
            out_l.append(b_L[il] + b_R[ir])
        return tuple(out_l)

    for i in range(n_L):
        for j in range(n_R):
            for a in alpha:
                search_ops += 1
                if a in chosen_aL:
                    i_nxt = disc_L.transitions[(i, a)]
                    j_nxt = j
                else:
                    i_nxt = i
                    j_nxt = disc_R.transitions[(j, a)]

                base = disc_L.access_prefixes[i] + disc_R.access_prefixes[j] + (a,)
                comb = base + sep_L[i_nxt] + sep_R[j_nxt]
                seqs_to_run = (comb,) if len(comb) <= max_ep_len - 1 else (base + sep_L[i_nxt], base + sep_R[j_nxt])

                for seq in seqs_to_run:
                    obs = query_cached(seq)
                    if obs is None:
                        return empty_fail(
                            "UNKNOWN_INCOMPLETE_CROSS_INTERVENTION",
                            n_L=n_L,
                            n_R=n_R,
                            alpha_L=chosen_aL,
                            alpha_R=chosen_aR,
                            q_disc=q_disc,
                            s_disc=s_disc,
                            js_disc=js_disc,
                            ci_pass=ci_passed,
                            ci_tot=ci_total,
                        )
                    pred = simulate_product_trace(seq)
                    for t_k, (pv, ov) in enumerate(zip(pred, obs)):
                        if pv != ov:
                            return empty_fail(
                                "COUPLING_DETECTED",
                                n_L=n_L,
                                n_R=n_R,
                                alpha_L=chosen_aL,
                                alpha_R=chosen_aR,
                                q_disc=q_disc,
                                s_disc=s_disc,
                                js_disc=js_disc,
                                ci_pass=ci_passed,
                                ci_tot=ci_total,
                                coupling_witness={
                                    "action": a,
                                    "expected": list(pred),
                                    "ij": [i, j],
                                    "observed": list(obs),
                                    "seq": list(seq),
                                    "step_idx": t_k,
                                },
                            )
                ci_passed += 1

    # All n_L * n_R * |alpha| cells verified strictly!
    factor_meta = {
        "alpha_L": list(chosen_aL),
        "alpha_R": list(chosen_aR),
        "b_L": list(b_L),
        "b_R": list(b_R),
        "n_L": n_L,
        "n_R": n_R,
        "sep_L": [list(w) for w in sep_L],
        "sep_R": [list(w) for w in sep_R],
        "u_prefixes": [list(u) for u in disc_L.access_prefixes],
        "v_prefixes": [list(v) for v in disc_R.access_prefixes],
    }

    acts = alpha + (("READ",) if "READ" not in alpha else ())
    joint_n = n_L * n_R

    # ---- Step 4: Capacity Wall Witness & In-Node vs Physical Mitosis Compilation ----
    if joint_n <= node_capacity:
        L_entries = tuple(
            FactorTransitionEntry(
                i,
                a,
                (),
                (),
                disc_L.transitions[(i, a)] if a in chosen_aL else i,
            )
            for i in range(n_L)
            for a in acts
        )
        R_entries = tuple(
            FactorTransitionEntry(
                j,
                a,
                (),
                (),
                disc_R.transitions[(j, a)] if a in chosen_aR else j,
            )
            for j in range(n_R)
            for a in acts
        )
        ftp = FactoredTransitionProgram(
            factors=(
                FactorRule("L", n_L, (), (), (), L_entries),
                FactorRule("R", n_R, (), (), (), R_entries),
            )
        )
        joint_biases = tuple(
            signed_to_bipolar(b_L[i] + b_R[j])
            for i in range(n_L)
            for j in range(n_R)
        )
        prog_in = NodeProgram(
            program_id="prog_native_v2_N0",
            version=base_gp.graph_version + 1,
            num_buckets=joint_n,
            capacity_limit=node_capacity,
            init_bucket=0,
            actions=acts,
            input_ports=(),
            bias=joint_biases,
            weights=tuple(() for _ in range(joint_n)),
            input_conds=(),
            transitions=(),
            output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=4),),
            factored_transition=ftp,
        )
        cand_gp = GraphProgramV2(
            format_version=2,
            graph_version=base_gp.graph_version + 1,
            programs=(prog_in,),
            node_to_program=(("N0", "prog_native_v2_N0"),),
            candidate_relations=(),
            delivery_contracts=base_gp.delivery_contracts,
            receivers=base_gp.receivers,
        )
        return ProductDiscoveryOutcome(
            status="CERTIFIED_IN_NODE_FACTORED",
            certified_independent=True,
            mitosis_triggered=False,
            uses_factored_transition=True,
            n_L=n_L,
            n_R=n_R,
            alpha_L=chosen_aL,
            alpha_R=chosen_aR,
            candidate_gp=cand_gp,
            proposed_focus={"N0": None},
            factor_cert_meta=factor_meta,
            capacity_wall_witness={},
            coupling_witness={},
            queries_at_factor_discovery=q_disc,
            symbols_at_factor_discovery=s_disc,
            joint_states_explored_at_factor_discovery=js_disc,
            cross_intervention_checks_passed=ci_passed,
            cross_intervention_checks_total=ci_total,
            search_ops=search_ops,
        )

    # joint_n > node_capacity: build explicit Capacity Wall Certificate (K+1 prefixes & concrete pair witnesses)
    all_ij = [(i, j) for i in range(n_L) for j in range(n_R)]
    wall_ijs = all_ij[: node_capacity + 1]
    wall_prefixes = [disc_L.access_prefixes[i] + disc_R.access_prefixes[j] for i, j in wall_ijs]

    def find_joint_suffix(ia: int, ib: int) -> Tuple[Tuple[str, ...], int, int]:
        i1, j1 = wall_ijs[ia]
        i2, j2 = wall_ijs[ib]
        cands_w: List[Tuple[str, ...]] = [()]
        if i1 != i2:
            cands_w.extend([sep_L[i1], sep_L[i2]])
        if j1 != j2:
            cands_w.extend([sep_R[j1], sep_R[j2]])
        # Try shortest separating prefix among cands_w
        p1, p2 = wall_prefixes[ia], wall_prefixes[ib]
        for w in cands_w:
            for L_sub in range(len(w) + 1):
                w_sub = w[:L_sub]
                y1 = eval_prefix(p1 + w_sub)
                y2 = eval_prefix(p2 + w_sub)
                if y1 is not None and y2 is not None and y1 != y2:
                    return w_sub, y1, y2
        # Fallback: combined L+R tour
        for w in (sep_L[i1] + sep_R[j1], sep_L[i2] + sep_R[j2]):
            for L_sub in range(len(w) + 1):
                w_sub = w[:L_sub]
                y1 = eval_prefix(p1 + w_sub)
                y2 = eval_prefix(p2 + w_sub)
                if y1 is not None and y2 is not None and y1 != y2:
                    return w_sub, y1, y2
        return (), 0, 0

    wall_witness_list: List[List[Any]] = []
    for ia in range(len(wall_prefixes)):
        for ib in range(ia + 1, len(wall_prefixes)):
            w_sub, y1, y2 = find_joint_suffix(ia, ib)
            if y1 == y2:
                return empty_fail(
                    "UNKNOWN_INCOMPLETE_CROSS_INTERVENTION",
                    n_L=n_L,
                    n_R=n_R,
                    alpha_L=chosen_aL,
                    alpha_R=chosen_aR,
                    q_disc=q_disc,
                    s_disc=s_disc,
                    js_disc=js_disc,
                    ci_pass=ci_passed,
                    ci_tot=ci_total,
                )
            wall_witness_list.append([ia, ib, list(w_sub), y1, y2])

    wall_cert = {
        "node_capacity": node_capacity,
        "prefixes": [list(p) for p in wall_prefixes],
        "witnesses": wall_witness_list,
    }

    if (not allow_mitosis) or n_L > node_capacity or n_R > node_capacity:
        return ProductDiscoveryOutcome(
            status="CAPACITY_WALL_NO_MITOSIS",
            certified_independent=True,
            mitosis_triggered=False,
            uses_factored_transition=False,
            n_L=n_L,
            n_R=n_R,
            alpha_L=chosen_aL,
            alpha_R=chosen_aR,
            candidate_gp=None,
            proposed_focus={"N0": None},
            factor_cert_meta=factor_meta,
            capacity_wall_witness=wall_cert,
            coupling_witness={},
            queries_at_factor_discovery=q_disc,
            symbols_at_factor_discovery=s_disc,
            joint_states_explored_at_factor_discovery=js_disc,
            cross_intervention_checks_passed=ci_passed,
            cross_intervention_checks_total=ci_total,
            search_ops=search_ops,
        )

    # Physical 2-Node Mitosis: N0_L (n_L <= K) ~> N0 (n_R <= K) -> OUT / OUT_PIPE
    t_L = tuple(
        TransitionEntry(i, a, (), disc_L.transitions[(i, a)] if a in chosen_aL else i)
        for i in range(n_L)
        for a in acts
    )
    t_R = tuple(
        TransitionEntry(j, a, (), disc_R.transitions[(j, a)] if a in chosen_aR else j)
        for j in range(n_R)
        for a in acts
    )
    prog_L = NodeProgram(
        program_id="prog_native_v2_N0_L",
        version=base_gp.graph_version + 1,
        num_buckets=n_L,
        capacity_limit=node_capacity,
        init_bucket=0,
        actions=acts,
        input_ports=(),
        bias=tuple(signed_to_bipolar(v) for v in b_L),
        weights=tuple(() for _ in range(n_L)),
        input_conds=(),
        transitions=t_L,
        output_fields=(ProjectionRule("m_L", "net", param_a=0, result_kind="scalar", bit_width=2),),
    )
    prog_R = NodeProgram(
        program_id="prog_native_v2_N0",
        version=base_gp.graph_version + 1,
        num_buckets=n_R,
        capacity_limit=node_capacity,
        init_bucket=0,
        actions=acts,
        input_ports=(
            PortSpec(
                "in_L",
                "scalar",
                min_val=min(b_L),
                max_val=max(b_L),
                bit_width=4,
                optional=True,
                absent_behavior="zero",
                accepts_external=False,
            ),
        ),
        bias=tuple(signed_to_bipolar(v) for v in b_R),
        weights=tuple((Bipolar(1, 0),) for _ in range(n_R)),
        input_conds=(),
        transitions=t_R,
        output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=4),),
    )
    cand_gp_split = GraphProgramV2(
        format_version=2,
        graph_version=base_gp.graph_version + 1,
        programs=(prog_R, prog_L),
        node_to_program=(("N0", "prog_native_v2_N0"), ("N0_L", "prog_native_v2_N0_L")),
        candidate_relations=(
            CandidateRelation(
                owner_node="N0",
                target_id="N0_L",
                task_scope="mix_deliver",
                channel_id="ch_N0L_to_N0",
                permitted_routes=(FieldRoute("m_L", "in_L"),),
                delay=0,
                target_is_external=False,
            ),
        ),
        delivery_contracts=base_gp.delivery_contracts,
        receivers=base_gp.receivers,
    )
    return ProductDiscoveryOutcome(
        status="CERTIFIED_PHYSICAL_MITOSIS",
        certified_independent=True,
        mitosis_triggered=True,
        uses_factored_transition=False,
        n_L=n_L,
        n_R=n_R,
        alpha_L=chosen_aL,
        alpha_R=chosen_aR,
        candidate_gp=cand_gp_split,
        proposed_focus={"N0": "N0_L", "N0_L": None},
        factor_cert_meta=factor_meta,
        capacity_wall_witness=wall_cert,
        coupling_witness={},
        queries_at_factor_discovery=q_disc,
        symbols_at_factor_discovery=s_disc,
        joint_states_explored_at_factor_discovery=js_disc,
        cross_intervention_checks_passed=ci_passed,
        cross_intervention_checks_total=ci_total,
        search_ops=search_ops,
    )
