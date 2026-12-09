"""R2: Causal Back-Propagation Split, Input-Condition Split, Transition Reassignment & 3-Valued /~ Merge."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from clunity_ref_v1.types_and_algebra import (
    BIPOLAR_ZERO,
    Binding,
    FieldRoute,
    GraphProgram,
    InputCondSpec,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    TransitionEntry,
)

from .evidence_ledger import ObservedEpisode, VersionedEvidenceSnapshot, recompute_versioned_evidence
from .frozen_spec import FROZEN_NATIVE_READOUT_OPS
from .r1_local_fit import fit_r1_bucket, signed_to_bipolar


def _make_uniform_readout_prog(
    *,
    pid: str,
    version: int,
    num_buckets: int,
    capacity_limit: int,
    init_bucket: int,
    actions: Tuple[str, ...],
    input_ports: Tuple[PortSpec, ...],
    bias_ints: Sequence[int],
    weight_vecs: Sequence[Tuple[int, ...]],
    ops_per_bucket: Sequence[str],
    thetas_per_bucket: Sequence[int],
    input_conds: Tuple[InputCondSpec, ...],
    transitions: Tuple[TransitionEntry, ...],
    out_min: int,
    out_max: int,
    nid: str = "N0",
) -> Tuple[GraphProgram, Optional[str]]:
    """Packages single-node program cleanly; note per-bucket op/theta can be uniform or encoded via bias shift.

    In `NodeProgram`, `output_fields` is node-wide; when different buckets require different R1 readouts
    (e.g., `net` vs `abs_net`), R1 either unifies one node-wide readout op (`out`) OR checks whether
    one op (`net`, `abs_net`, `relu_pos`, `stress`, `net_ge`) fits all buckets cleanly! Wait: for `net_ge(θ)`
    across buckets, bias shift `b' = b - (θ - θ0)` aligns ANY per-bucket threshold cleanly to ONE `θ0 = 0`!
    """
    unique_ops = set(ops_per_bucket)
    chosen_op = ops_per_bucket[0] if len(unique_ops) == 1 else "net"
    chosen_theta = thetas_per_bucket[0] if len(unique_ops) == 1 else 0
    if unique_ops == {"net_ge"}:
        # Align all buckets to uniform `net >= 0` by absorbing `-theta` into bias!
        chosen_op = "net_ge"
        chosen_theta = 0
        bias_ints = [b - th for b, th in zip(bias_ints, thetas_per_bucket)]
    elif len(unique_ops) > 1:
        # If mixed ops occurred, fall back cleanly only when non-trivial ops are needed; handled by caller
        chosen_op = ops_per_bucket[0]

    prog = NodeProgram(
        program_id=pid,
        version=version,
        num_buckets=num_buckets,
        capacity_limit=capacity_limit,
        init_bucket=init_bucket,
        actions=actions,
        input_ports=input_ports,
        bias=tuple(signed_to_bipolar(b) for b in bias_ints),
        weights=tuple(tuple(signed_to_bipolar(w) for w in wv) for wv in weight_vecs),
        input_conds=input_conds,
        transitions=transitions,
        output_fields=(
            ProjectionRule("out", chosen_op, param_a=chosen_theta, result_kind="scalar", bit_width=16),
        ),
    )
    gp = GraphProgram(
        format_version=1,
        graph_version=version,
        programs=(prog,),
        node_to_program=((nid, pid),),
        bindings=((nid, Binding(nid, "OUT", "main", (FieldRoute("out", "out"),), delay=0)),),
        receivers=(ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=out_min, max_val=out_max, bit_width=16),)),),
    )
    return gp, None


def apply_r1_to_active_buckets(
    gp: GraphProgram,
    episodes: Sequence[ObservedEpisode],
    *,
    is_stateless: bool,
    port_names: Sequence[str],
    out_min: int,
    out_max: int,
    nid: str = "N0",
) -> Tuple[GraphProgram, VersionedEvidenceSnapshot, int]:
    """Runs bounded R1 integer coordinate fit on every visited bucket under uniform node readout op."""
    prog = gp.node_program(nid)
    ev = recompute_versioned_evidence(gp, episodes, is_stateless=is_stateless, nid=nid)
    active_qs = [q for q in range(prog.num_buckets) if (ev.samples_at_read_by_bucket[q] if is_stateless else ev.samples_by_bucket[q])]
    if not active_qs:
        return gp, ev, 0

    total_search_ops = 0
    best_gp = gp
    best_err = ev.total_residuals
    best_ev = ev
    ver_next = gp.graph_version + 1

    # Try fitting each frozen node-wide op across active buckets and keep strictly improving program!
    candidate_ops = ("net",) if not port_names else FROZEN_NATIVE_READOUT_OPS
    for node_op in candidate_ops:
        b_ints = [prog.bias[q].net for q in range(prog.num_buckets)]
        w_vecs = [tuple(w.net for w in prog.weights[q]) for q in range(prog.num_buckets)]
        th_vals = [0 for _ in range(prog.num_buckets)]
        for q in active_qs:
            s_q = ev.samples_at_read_by_bucket[q] if is_stateless else ev.samples_by_bucket[q]
            b_q, w_q, _op, th_q, _wr, sops = fit_r1_bucket(
                s_q,
                port_names,
                allowed_ops=(node_op,),
                cur_bias=b_ints[q],
                cur_weights=w_vecs[q],
                cur_op=node_op,
            )
            total_search_ops += sops
            if node_op == "net_ge":
                b_ints[q] = b_q - th_q
                th_vals[q] = 0
            else:
                b_ints[q] = b_q
                th_vals[q] = 0
            w_vecs[q] = w_q

        cand_gp, _ = _make_uniform_readout_prog(
            pid=prog.program_id,
            version=ver_next,
            num_buckets=prog.num_buckets,
            capacity_limit=prog.capacity_limit,
            init_bucket=prog.init_bucket,
            actions=prog.actions,
            input_ports=prog.input_ports,
            bias_ints=b_ints,
            weight_vecs=w_vecs,
            ops_per_bucket=[node_op] * prog.num_buckets,
            thetas_per_bucket=th_vals,
            input_conds=prog.input_conds,
            transitions=prog.transitions,
            out_min=out_min,
            out_max=out_max,
            nid=nid,
        )
        cand_ev = recompute_versioned_evidence(cand_gp, episodes, is_stateless=is_stateless, nid=nid)
        cand_key = (cand_ev.total_residuals, cand_ev.total_conflicts)
        best_key = (best_err, best_ev.total_conflicts)
        if cand_key < best_key:
            best_gp = cand_gp
            best_ev = cand_ev
            best_err = cand_ev.total_residuals
        if best_err == 0 and cand_ev.total_conflicts == 0:
            break

    return best_gp, best_ev, total_search_ops


def try_r2_input_condition_split(
    gp: GraphProgram,
    episodes: Sequence[ObservedEpisode],
    *,
    active_limit: int,
    allow_growth: bool,
    port_names: Sequence[str],
    out_min: int,
    out_max: int,
    nid: str = "N0",
) -> Tuple[Optional[GraphProgram], str, int]:
    """Input-condition threshold split (`x_j >= k`) for stateless non-linear / piecewise tasks."""
    prog = gp.node_program(nid)
    ev0 = recompute_versioned_evidence(gp, episodes, is_stateless=True, nid=nid)
    if ev0.total_residuals == 0 or not port_names:
        return None, "NO_RESIDUAL", 0

    all_samples = [s for ep in episodes for s in [(dict(ep.steps[-1][1]), ep.outputs[-1])]]
    if len(all_samples) < 2:
        return None, "INSUFFICIENT_SAMPLES", 0

    # Target bucket budget: at least 2 (or 3 buckets: 0 init + 2 leaves)
    needed_buckets = 3
    if not allow_growth and prog.num_buckets < needed_buckets:
        return None, "AT_BUCKET_CAP", 0

    search_ops = 0
    best_gp: Optional[GraphProgram] = None
    best_err = ev0.total_residuals
    best_desc = ""

    next_ver = gp.graph_version + 1
    new_num_b = max(prog.num_buckets, needed_buckets) if allow_growth else prog.num_buckets
    new_cap = max(prog.capacity_limit, new_num_b)

    # Candidate 1-threshold splits `x_j >= c` over observed domain
    for pid in port_names:
        vals = sorted({s_in[pid] for s_in, _ in all_samples})
        if len(vals) < 2:
            continue
        for th in vals[1:]:
            left_s = [(s_in, y) for s_in, y in all_samples if s_in[pid] < th]
            right_s = [(s_in, y) for s_in, y in all_samples if s_in[pid] >= th]
            if not left_s or not right_s:
                continue
            cond_spec = InputCondSpec(slot_id=pid, op="net_ge", param=th, absent_class=-1, default_class=0, cond_cost=1)
            # Route q=0 --(STEP, 0)--> 1, --(STEP, 1)--> 2; leaves self-loop to preserve bucket on READ
            trans_list: List[TransitionEntry] = []
            for q in range(new_num_b):
                for c in (0, 1):
                    for a in prog.actions:
                        if q == 0 and a == "STEP":
                            nq = 1 if c == 0 else 2
                        else:
                            nq = q
                        trans_list.append(TransitionEntry(q, a, (c,), nq))

            for node_op in FROZEN_NATIVE_READOUT_OPS:
                bl, wl, _opl, thl, wrl, sops1 = fit_r1_bucket(left_s, port_names, allowed_ops=(node_op,))
                br, wr, _opr, thr, wrr, sops2 = fit_r1_bucket(right_s, port_names, allowed_ops=(node_op,))
                search_ops += sops1 + sops2
                if wrl + wrr >= best_err:
                    continue
                b_ints = [0] * new_num_b
                w_vecs = [tuple(0 for _ in port_names)] * new_num_b
                th_vals = [0] * new_num_b
                b_ints[1] = (bl - thl) if node_op == "net_ge" else bl
                b_ints[2] = (br - thr) if node_op == "net_ge" else br
                w_vecs[1] = wl
                w_vecs[2] = wr
                cand_gp, _ = _make_uniform_readout_prog(
                    pid=prog.program_id,
                    version=next_ver,
                    num_buckets=new_num_b,
                    capacity_limit=new_cap,
                    init_bucket=0,
                    actions=prog.actions,
                    input_ports=prog.input_ports,
                    bias_ints=b_ints,
                    weight_vecs=w_vecs,
                    ops_per_bucket=[node_op] * new_num_b,
                    thetas_per_bucket=th_vals,
                    input_conds=(cond_spec,),
                    transitions=tuple(trans_list),
                    out_min=out_min,
                    out_max=out_max,
                    nid=nid,
                )
                ev_c = recompute_versioned_evidence(cand_gp, episodes, is_stateless=True, nid=nid)
                if ev_c.total_residuals < best_err:
                    best_err = ev_c.total_residuals
                    best_gp = cand_gp
                    best_desc = f"SPLIT({pid}>={th}, op={node_op}, err={ev0.total_residuals}->{best_err})"
                    if best_err == 0:
                        return best_gp, best_desc, search_ops

    if best_gp is not None:
        return best_gp, best_desc, search_ops
    return None, "NO_IMPROVING_INPUT_SPLIT", search_ops


def _pack_seq_episodes(
    episodes: Sequence[ObservedEpisode],
    alpha: Tuple[str, ...],
) -> Tuple[int, List[Tuple[int, ...]], List[int], Tuple[List[int], ...], Tuple[List[int], ...]]:
    """Pre-packs sequential episodes into flat integer arrays for fast exact scoring."""
    act_to_id = {a: i for i, a in enumerate(alpha)}
    n_alpha = len(alpha)
    ep_act_ids: List[Tuple[int, ...]] = []
    flat_out: List[int] = []
    suf_codes: Tuple[List[int], List[int], List[int], List[int]] = ([], [], [], [])
    suf_ys: Tuple[List[int], List[int], List[int], List[int]] = ([], [], [], [])

    for ep in episodes:
        n_steps = len(ep.steps)
        step_aids = [act_to_id.get(ep.steps[t][0], -1) for t in range(n_steps)]
        ep_act_ids.append(tuple(step_aids))
        for t in range(n_steps):
            flat_out.append(ep.outputs[t])
            for k in range(4):
                slen = k + 1
                if t + slen < n_steps:
                    valid = True
                    code = 0
                    for j in range(slen):
                        aj = step_aids[t + j]
                        if aj < 0:
                            valid = False
                            break
                        code = code * n_alpha + aj
                    if valid:
                        suf_codes[k].append(code)
                        suf_ys[k].append(ep.outputs[t + slen])
                        continue
                suf_codes[k].append(-1)
                suf_ys[k].append(0)
    return n_alpha, ep_act_ids, flat_out, suf_codes, suf_ys


def _score_seq_table_fast(
    init_bucket: int,
    b_list: Sequence[int],
    t_flat: Sequence[int],
    n_alpha: int,
    num_b: int,
    packed: Tuple[int, List[Tuple[int, ...]], List[int], Tuple[List[int], ...], Tuple[List[int], ...]],
    max_c: int,
    max_r: int,
) -> Tuple[int, int]:
    """Exact bounded-cutoff equivalent of `recompute_versioned_evidence(..., is_stateless=False)` `(conflicts, residuals)`."""
    _, ep_act_ids, flat_out, suf_codes, suf_ys = packed
    residuals = 0
    visits_by_q: List[List[int]] = [[] for _ in range(num_b)]
    p = 0
    for aids in ep_act_ids:
        q = init_bucket
        for a_id in aids:
            if b_list[q] != flat_out[p]:
                residuals += 1
            visits_by_q[q].append(p)
            p += 1
            if a_id >= 0:
                q = t_flat[q * n_alpha + a_id]

    if max_c == 0 and residuals >= max_r:
        return 0, residuals

    conflicts = 0
    for visits in visits_by_q:
        if len(visits) <= 1:
            continue
        c_q = 0
        seen_out0: Set[int] = set()
        for pi in visits:
            out0 = flat_out[pi]
            if seen_out0 and out0 not in seen_out0:
                c_q += 1
                if c_q >= 16:
                    break
            seen_out0.add(out0)
        if c_q == 0:
            for k in range(4):
                sc_arr = suf_codes[k]
                sy_arr = suf_ys[k]
                groups: Dict[int, int] = {}
                for pi in visits:
                    code = sc_arr[pi]
                    if code < 0:
                        continue
                    end_y = sy_arr[pi]
                    prev_y = groups.get(code)
                    if prev_y is None:
                        groups[code] = end_y
                    elif prev_y != end_y:
                        c_q += 1
                        if c_q >= 16:
                            break
                if c_q > 0:
                    break
        conflicts += c_q
        if conflicts > max_c or (conflicts == max_c and residuals >= max_r):
            return conflicts, residuals
    return conflicts, residuals


def try_r2_sequential_revision(
    gp: GraphProgram,
    episodes: Sequence[ObservedEpisode],
    *,
    active_buckets: List[int],
    max_buckets: int,
    allow_growth: bool,
    allow_quotient_merge: bool,
    proven_distinct: Set[Tuple[int, int]],
    query_probe_fn: Optional[Callable[[Tuple[str, ...]], Optional[Tuple[int, ...]]]],
    priority_bucket_order: Sequence[int],
    out_min: int,
    out_max: int,
    nid: str = "N0",
) -> Tuple[Optional[GraphProgram], str, int, Set[Tuple[int, int]]]:
    """Unified R2 sequential revision without L*:

    1. First tries edge reassignment (`T(q_prev, a) -> q_alt`) when all visits on edge `(q_prev, a)`
       agree cleanly with an existing active bucket `q_alt`'s output and continuations.
    2. Otherwise takes a verified conflict witness `(ep1, t1, ep2, t2, suf_len)` prioritized by
       `priority_bucket_order`, walks causally backward to the divergence incoming edge, and clones a
       non-merging forward chain into idle (`A1`) or new (`B`) buckets with strict error/conflict drop.
    3. If `allow_quotient_merge` (`B`) and zero unresolved conflicts remain on candidate pair `(q1, q2)` not
       in `proven_distinct`, tests equivalence via short probes & tentatively merges compatible buckets.
    """
    prog = gp.node_program(nid)
    ev0 = recompute_versioned_evidence(gp, episodes, is_stateless=False, nid=nid)
    alpha = tuple(a for a in prog.actions if a != "READ")
    tmap = {(t.q, t.action): t.q_next for t in prog.transitions}
    bias_ints = [prog.bias[q].net for q in range(prog.num_buckets)]
    search_ops = 0
    next_ver = gp.graph_version + 1

    def build_seq_gp(
        n_b: int,
        b_list: List[int],
        cur_tmap: Mapping[Tuple[int, str], int],
    ) -> GraphProgram:
        t_entries = tuple(
            TransitionEntry(q, a, (), cur_tmap[(q, a)])
            for q in range(n_b)
            for a in prog.actions
        )
        cg, _ = _make_uniform_readout_prog(
            pid=prog.program_id,
            version=next_ver,
            num_buckets=n_b,
            capacity_limit=max(prog.capacity_limit, n_b),
            init_bucket=prog.init_bucket,
            actions=prog.actions,
            input_ports=(),
            bias_ints=b_list,
            weight_vecs=[() for _ in range(n_b)],
            ops_per_bucket=["net"] * n_b,
            thetas_per_bucket=[0] * n_b,
            input_conds=(),
            transitions=t_entries,
            out_min=out_min,
            out_max=out_max,
            nid=nid,
        )
        return cg

    # Update proven_distinct from verified conflict witnesses (when two buckets show distinct outputs/suffixes)
    updated_distinct = set(proven_distinct)
    packed = _pack_seq_episodes(episodes, alpha)
    packed_ep_count = len(episodes)
    n_alpha = len(alpha)
    act_to_idx = {a: i for i, a in enumerate(alpha)}

    # ---- Step A: Edge reassignment T(q_prev, a) -> existing active q_alt ----
    if ev0.total_residuals > 0 or ev0.total_conflicts > 0:
        best_gp: Optional[GraphProgram] = None
        best_score = (ev0.total_conflicts, ev0.total_residuals, len(active_buckets))
        best_desc = ""

        # Group transitions `(q_prev, act)` that currently land in buckets with residuals OR conflicts
        candidate_edges: List[Tuple[int, str]] = []
        seen_ce: Set[Tuple[int, str]] = set()
        for q_pri in priority_bucket_order:
            q_has_issue = ev0.residual_count.get(q_pri, 0) > 0 or ev0.conflict_count.get(q_pri, 0) > 0
            for ep_recs in ev0.traces_by_ep:
                for t_idx in range(1, len(ep_recs)):
                    rec = ep_recs[t_idx]
                    prev_rec = ep_recs[t_idx - 1]
                    if prev_rec.action == "READ":
                        continue
                    if rec.q_before == q_pri and (rec.pred != rec.target or q_has_issue):
                        edge = (prev_rec.q_before, prev_rec.action)
                        if edge not in seen_ce:
                            seen_ce.add(edge)
                            candidate_edges.append(edge)

        best_q_prev = -1
        best_act_a = ""
        best_q_alt = -1
        t_flat_a = [tmap[(q, a)] for q in range(prog.num_buckets) for a in alpha]
        for q_prev, act in candidate_edges:
            a_idx = act_to_idx[act]
            slot = q_prev * n_alpha + a_idx
            orig_dst = t_flat_a[slot]
            for q_alt in active_buckets:
                if q_alt == orig_dst:
                    continue
                search_ops += 1
                t_flat_a[slot] = q_alt
                cc, cr = _score_seq_table_fast(
                    prog.init_bucket,
                    bias_ints,
                    t_flat_a,
                    n_alpha,
                    prog.num_buckets,
                    packed,
                    best_score[0],
                    best_score[1],
                )
                t_flat_a[slot] = orig_dst
                sc = (cc, cr, len(active_buckets))
                if sc < best_score:
                    best_score = sc
                    best_q_prev = q_prev
                    best_act_a = act
                    best_q_alt = q_alt
        if best_q_prev >= 0:
            best_tmap_a = dict(tmap)
            best_tmap_a[(best_q_prev, best_act_a)] = best_q_alt
            cand_gp = build_seq_gp(prog.num_buckets, list(bias_ints), best_tmap_a)
            cand_ev = recompute_versioned_evidence(cand_gp, episodes, is_stateless=False, nid=nid)
            if (cand_ev.total_conflicts, cand_ev.total_residuals, len(active_buckets)) < (
                ev0.total_conflicts,
                ev0.total_residuals,
                len(active_buckets),
            ):
                best_desc = (
                    f"EDGE_REASSIGN({best_q_prev}--{best_act_a}->{best_q_alt}, "
                    f"conf:{ev0.total_conflicts}->{cand_ev.total_conflicts}, "
                    f"res:{ev0.total_residuals}->{cand_ev.total_residuals})"
                )
                return cand_gp, best_desc, search_ops, updated_distinct

    # ---- Step B: Causal Back-Propagation + Forward Chain Split ----
    witness_pick: Optional[Tuple[int, Tuple[int, int, int, int, int]]] = None
    for q_pri in priority_bucket_order:
        wlist = ev0.conflict_witnesses.get(q_pri, [])
        if wlist:
            witness_pick = (q_pri, wlist[0])
            break
    if witness_pick is None:
        # Check if any residual exists even without pairwise conflict (consistent wrong emission on new edge)
        for q_pri in priority_bucket_order:
            for ep_recs in ev0.traces_by_ep:
                for t_idx in range(1, len(ep_recs)):
                    rec = ep_recs[t_idx]
                    prev_rec = ep_recs[t_idx - 1]
                    if rec.q_before == q_pri and rec.pred != rec.target and prev_rec.action != "READ":
                        # Allocate/activate 1 bucket for this mismatched emission edge!
                        spare = [q for q in range(prog.num_buckets) if q not in active_buckets]
                        if spare:
                            q_new = spare[0]
                            n_b = prog.num_buckets
                        elif allow_growth and prog.num_buckets < max_buckets:
                            q_new = prog.num_buckets
                            n_b = prog.num_buckets + 1
                        else:
                            return None, "AT_BUCKET_CAP", search_ops, updated_distinct
                        cand_tmap = dict(tmap)
                        for a in prog.actions:
                            cand_tmap[(q_new, a)] = prog.init_bucket if a != "READ" else q_new
                        cand_tmap[(prev_rec.q_before, prev_rec.action)] = q_new
                        b_new = list(bias_ints)
                        while len(b_new) < n_b:
                            b_new.append(0)
                        b_new[q_new] = rec.target
                        active_buckets.append(q_new)
                        cand_gp = build_seq_gp(n_b, b_new, cand_tmap)
                        cand_ev = recompute_versioned_evidence(cand_gp, episodes, is_stateless=False, nid=nid)
                        if (cand_ev.total_conflicts, cand_ev.total_residuals) < (ev0.total_conflicts, ev0.total_residuals):
                            return (
                                cand_gp,
                                f"EDGE_ALLOC({prev_rec.q_before}--{prev_rec.action}->{q_new}, y={rec.target})",
                                search_ops + 1,
                                updated_distinct,
                            )
                        active_buckets.pop()

    if witness_pick is not None:
        q_conf, (ep1, t1, ep2, t2, suf_len) = witness_pick
        tr1 = ev0.traces_by_ep[ep1]
        tr2 = ev0.traces_by_ep[ep2]
        # Ensure we diverge the branch whose incoming edge `(q_prev, act)` can be peeled!
        # Walk back cleanly while both trajectories sit in the same `q_before` AND used the same `(q_prev, action)`
        d1, d2 = t1, t2
        while d1 > 0 and d2 > 0:
            p1, p2 = tr1[d1 - 1], tr2[d2 - 1]
            if (p1.q_before, p1.action, p1.cond_tuple) == (p2.q_before, p2.action, p2.cond_tuple):
                d1 -= 1
                d2 -= 1
            else:
                break

        # Choose which branch to peel off (prefer the one with t > 0 so incoming edge exists!)
        peel_ep, peel_d, peel_t = (ep2, d2, t2) if d2 > 0 else (ep1, d1, t1)
        if peel_d > 0:
            tr_peel = ev0.traces_by_ep[peel_ep]
            entry_edge = (tr_peel[peel_d - 1].q_before, tr_peel[peel_d - 1].action)
            # Adjust peel_start to the EARLIEST occurrence of `entry_edge` along `tr_peel[:peel_d]` so mutating
            # `T(entry_edge)` matches exact trajectory indices along the peeled chain without off-by-k shifts!
            first_entry_idx = peel_d - 1
            for k_e in range(peel_d):
                if (tr_peel[k_e].q_before, tr_peel[k_e].action) == entry_edge:
                    first_entry_idx = k_e
                    break
            peel_start = first_entry_idx + 1
            chain_len = (peel_t + suf_len - peel_start) + 1
            if chain_len <= 0:
                chain_len = 1
                peel_start = peel_d
            # Allocate/activate chain buckets along `peel_start .. peel_t + suf_len`
            spare = [q for q in range(prog.num_buckets) if q not in active_buckets]
            new_q_ids: List[int] = []
            cur_n_b = prog.num_buckets
            for _ in range(chain_len):
                if spare:
                    nq = spare.pop(0)
                elif allow_growth and cur_n_b < max_buckets:
                    nq = cur_n_b
                    cur_n_b += 1
                else:
                    return None, "AT_BUCKET_CAP", search_ops, updated_distinct
                new_q_ids.append(nq)

            cand_tmap = dict(tmap)
            b_new = list(bias_ints)
            while len(b_new) < cur_n_b:
                b_new.append(0)
            for idx_c, q_c in enumerate(new_q_ids):
                step_rec = tr_peel[peel_start + idx_c]
                q_tpl = step_rec.q_before
                b_new[q_c] = episodes[peel_ep].outputs[peel_start + idx_c]
                for a in prog.actions:
                    cand_tmap[(q_c, a)] = cand_tmap.get((q_tpl, a), prog.init_bucket) if a != "READ" else q_c
            # Wire entry edge from `peel_start - 1` into `new_q_ids[0]`, and chain internal forward links!
            entry_prev = tr_peel[peel_start - 1]
            cand_tmap[(entry_prev.q_before, entry_prev.action)] = new_q_ids[0]
            for idx_c in range(len(new_q_ids) - 1):
                act_step = tr_peel[peel_start + idx_c].action
                if act_step != "READ":
                    cand_tmap[(new_q_ids[idx_c], act_step)] = new_q_ids[idx_c + 1]

            search_ops += chain_len
            cand_gp = build_seq_gp(cur_n_b, b_new, cand_tmap)
            cand_ev = recompute_versioned_evidence(cand_gp, episodes, is_stateless=False, nid=nid)
            # Re-fit bias of active buckets using `cand_ev` so cloned states adopt their observed target!
            b_refit = list(b_new)
            for q_a in list(active_buckets) + new_q_ids:
                if cand_ev.samples_by_bucket.get(q_a):
                    bq, _, _, _, _, sops_r = fit_r1_bucket(cand_ev.samples_by_bucket[q_a], ())
                    search_ops += sops_r
                    b_refit[q_a] = bq
            cand_gp = build_seq_gp(cur_n_b, b_refit, cand_tmap)
            cand_ev = recompute_versioned_evidence(cand_gp, episodes, is_stateless=False, nid=nid)
            # Greedily refine any unchained outgoing transitions of newly created `new_q_ids` via fast exact scorer
            pool_qs = sorted(set(active_buckets) | set(new_q_ids))
            t_flat_b = [cand_tmap[(q, a)] for q in range(cur_n_b) for a in alpha]
            cur_score = _score_seq_table_fast(
                prog.init_bucket, b_refit, t_flat_b, n_alpha, cur_n_b, packed, 10**9, 10**9
            )
            for q_c in new_q_ids:
                for a_idx, act_c in enumerate(alpha):
                    slot = q_c * n_alpha + a_idx
                    best_dst = t_flat_b[slot]
                    for q_alt in pool_qs:
                        if q_alt == best_dst:
                            continue
                        search_ops += 1
                        t_flat_b[slot] = q_alt
                        tsc = _score_seq_table_fast(
                            prog.init_bucket,
                            b_refit,
                            t_flat_b,
                            n_alpha,
                            cur_n_b,
                            packed,
                            cur_score[0],
                            cur_score[1],
                        )
                        if tsc < cur_score:
                            cur_score = tsc
                            best_dst = q_alt
                        else:
                            t_flat_b[slot] = best_dst
                    cand_tmap[(q_c, act_c)] = best_dst

            cand_gp = build_seq_gp(cur_n_b, b_refit, cand_tmap)
            cand_ev = recompute_versioned_evidence(cand_gp, episodes, is_stateless=False, nid=nid)
            cur_score = (cand_ev.total_conflicts, cand_ev.total_residuals)

            # Accept split if total (conflicts, residuals) strictly improved OR the peeled bucket has 0 residual on peeled steps
            peel_ok = all(
                rec_c.pred == rec_c.target
                for rec_c in cand_ev.traces_by_ep[peel_ep][peel_start : peel_t + suf_len + 1]
            )
            improved_strict = cur_score < (ev0.total_conflicts, ev0.total_residuals)
            if improved_strict or (peel_ok and len(new_q_ids) == 1 and cur_score[1] <= ev0.total_residuals):
                active_buckets.extend(new_q_ids)
                # Mark proven distinct pairs where bias differs directly
                for q_old in active_buckets:
                    for q_c in new_q_ids:
                        if b_refit[q_old] != b_refit[q_c]:
                            pair = (min(q_old, q_c), max(q_old, q_c))
                            updated_distinct.add(pair)
                return (
                    cand_gp,
                    f"CAUSAL_CHAIN_SPLIT(q={q_conf}, peel={peel_start}..{peel_t+suf_len}->{new_q_ids}, conf:{ev0.total_conflicts}->{cand_ev.total_conflicts}, res:{ev0.total_residuals}->{cand_ev.total_residuals})",
                    search_ops,
                    updated_distinct,
                )

    # ---- Step C: 3-Valued Tentative Quotient Merge (`/~`) ONLY when enabled & conflicts == 0 ----
    if allow_quotient_merge and ev0.total_conflicts == 0 and ev0.total_residuals == 0 and len(active_buckets) >= 3:
        # Build observed next-bucket signatures per active bucket
        for i in range(len(active_buckets)):
            for j in range(i + 1, len(active_buckets)):
                q1, q2 = active_buckets[i], active_buckets[j]
                if q1 == prog.init_bucket and q2 == prog.init_bucket:
                    continue
                pair = (min(q1, q2), max(q1, q2))
                if pair in updated_distinct:
                    continue
                if bias_ints[q1] != bias_ints[q2]:
                    updated_distinct.add(pair)
                    continue
                # Check if one-step transitions already diverge to proven_distinct pairs
                if any(
                    tmap[(q1, a)] != tmap[(q2, a)]
                    and (min(tmap[(q1, a)], tmap[(q2, a)]), max(tmap[(q1, a)], tmap[(q2, a)])) in updated_distinct
                    for a in alpha
                ):
                    updated_distinct.add(pair)
                    continue
                # Active low-cost distinguishing probe before tentative merge!
                if query_probe_fn is not None and q1 in ev0.access_prefix_by_bucket and q2 in ev0.access_prefix_by_bucket:
                    p1 = ev0.access_prefix_by_bucket[q1]
                    p2 = ev0.access_prefix_by_bucket[q2]
                    separated = False
                    for a in alpha:
                        o1 = query_probe_fn(p1 + (a,))
                        o2 = query_probe_fn(p2 + (a,))
                        search_ops += 1
                        if o1 is not None and o2 is not None and o1[-1] != o2[-1]:
                            updated_distinct.add(pair)
                            separated = True
                            break
                    if separated:
                        continue
                # Tentatively merge q2 -> q1 (retaining raw episodes for future split if counterexample arises!)
                keep_q, drop_q = (q1, q2) if q2 != prog.init_bucket else (q2, q1)
                remap = {q: (keep_q if q == drop_q else q) for q in range(prog.num_buckets)}
                # Compact IDs cleanly so num_buckets drops by 1
                remaining = sorted([q for q in active_buckets if q != drop_q])
                compact = {old_q: idx for idx, old_q in enumerate(remaining)}
                new_tmap: Dict[Tuple[int, str], int] = {}
                new_b = [bias_ints[old_q] for old_q in remaining]
                for old_q in remaining:
                    for a in prog.actions:
                        dst = remap[tmap[(old_q, a)]]
                        if dst in compact:
                            new_tmap[(compact[old_q], a)] = compact[dst]
                        else:
                            new_tmap[(compact[old_q], a)] = 0
                if len(episodes) != packed_ep_count:
                    packed = _pack_seq_episodes(episodes, alpha)
                    packed_ep_count = len(episodes)
                t_flat_m = [new_tmap[(q, a)] for q in range(len(remaining)) for a in alpha]
                if _score_seq_table_fast(
                    prog.init_bucket, new_b, t_flat_m, n_alpha, len(remaining), packed, 0, 1
                ) == (0, 0):
                    cand_gp_m = build_seq_gp(len(remaining), new_b, new_tmap)
                    cand_ev_m = recompute_versioned_evidence(cand_gp_m, episodes, is_stateless=False, nid=nid)
                else:
                    cand_ev_m = None
                if cand_ev_m is not None and cand_ev_m.total_conflicts == 0 and cand_ev_m.total_residuals == 0:
                    # Also remap proven_distinct to compact indices
                    remapped_dist = {
                        (min(compact[a], compact[b]), max(compact[a], compact[b]))
                        for a, b in updated_distinct
                        if a in compact and b in compact and compact[a] != compact[b]
                    }
                    active_buckets[:] = list(range(len(remaining)))
                    return (
                        cand_gp_m,
                        f"TENTATIVE_QUOTIENT_MERGE({drop_q}->{keep_q}, buckets:{len(active_buckets)+1}->{len(remaining)})",
                        search_ops,
                        remapped_dist,
                    )

    return None, "UNKNOWN_NO_IMPROVING_SEQ_REVISION", search_ops, updated_distinct
