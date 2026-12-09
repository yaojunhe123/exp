"""R2 (CLUnity v2): Input-Condition Split, Causal Back-Prop Split, Reassign & 3-Valued /~ Merge."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from clunity_ref_v2.types_and_algebra import (
    BIPOLAR_ZERO,
    DeliveryContract,
    FieldRoute,
    GraphProgramV2,
    InputCondSpec,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    TransitionEntry,
)

from .evidence_ledger import ObservedEpisodeV2, VersionedEvidenceSnapshotV2, recompute_versioned_evidence_v2
from .frozen_spec import FROZEN_NATIVE_READOUT_OPS
from .r1_local_fit import fit_r1_bucket, signed_to_bipolar


def _make_uniform_readout_gp_v2(
    *,
    base_gp: GraphProgramV2,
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
) -> GraphProgramV2:
    unique_ops = set(ops_per_bucket)
    chosen_op = ops_per_bucket[0] if len(unique_ops) == 1 else "net"
    chosen_theta = thetas_per_bucket[0] if len(unique_ops) == 1 else 0
    if unique_ops == {"net_ge"}:
        chosen_op = "net_ge"
        chosen_theta = 0
        bias_ints = [b - th for b, th in zip(bias_ints, thetas_per_bucket)]
    elif len(unique_ops) > 1:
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
    recs = list(base_gp.receivers)
    if not any(r.receiver_id == "OUT" for r in recs):
        recs.insert(0, ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=out_min, max_val=out_max, bit_width=16),)))
    dcs = base_gp.delivery_contracts
    if not dcs:
        dcs = (DeliveryContract("out_main", nid, "OUT", (FieldRoute("out", "out"),), delay=0, contract_kind="fixed_delivery"),)
    return GraphProgramV2(
        format_version=2,
        graph_version=version,
        programs=(prog,),
        node_to_program=((nid, pid),),
        candidate_relations=base_gp.candidate_relations,
        delivery_contracts=dcs,
        receivers=tuple(recs),
    )


def _program_respects_output_bounds(prog: NodeProgram, out_min: int, out_max: int) -> bool:
    """Checks exact worst-case integer output envelope against public receiver bounds."""
    for q in range(prog.num_buckets):
        b_q = prog.bias[q]
        w_q = prog.weights[q]
        for rule in prog.output_fields:
            min_net = b_q.net
            max_net = b_q.net
            p_max = b_q.pos
            n_max = b_q.neg
            for p, w in zip(prog.input_ports, w_q):
                if p.kind == "scalar":
                    lo_x = p.min_val
                    hi_x = p.max_val
                    xp_hi = max(0, p.max_val)
                    xn_hi = max(0, -p.min_val)
                else:
                    lo_x = p.min_val - p.max_val
                    hi_x = p.max_val - p.min_val
                    xp_hi = max(0, p.max_val)
                    xn_hi = max(0, p.max_val)
                wn = w.net
                min_net += min(wn * lo_x, wn * hi_x)
                max_net += max(wn * lo_x, wn * hi_x)
                p_max += w.pos * xp_hi + w.neg * xn_hi
                n_max += w.pos * xn_hi + w.neg * xp_hi

            if rule.op == "net":
                if not (out_min <= min_net and max_net <= out_max):
                    return False
            elif rule.op == "net_ge":
                if not (out_min <= 0 and 1 <= out_max):
                    return False
            elif rule.op == "relu_pos":
                if not (out_min <= max(0, min_net) and max(0, max_net) <= out_max):
                    return False
            elif rule.op == "abs_net":
                lo_a = 0 if (min_net <= 0 <= max_net) else min(abs(min_net), abs(max_net))
                hi_a = max(abs(min_net), abs(max_net))
                if not (out_min <= lo_a and hi_a <= out_max):
                    return False
            elif rule.op == "stress":
                if not (out_min <= 0 and min(p_max, n_max) <= out_max):
                    return False
    return True


def apply_r1_to_active_buckets_v2(
    gp: GraphProgramV2,
    episodes: Sequence[ObservedEpisodeV2],
    *,
    is_stateless: bool,
    port_names: Sequence[str],
    out_min: int,
    out_max: int,
    principal_focus: Optional[Mapping[str, Optional[str]]] = None,
    nid: str = "N0",
) -> Tuple[GraphProgramV2, VersionedEvidenceSnapshotV2, int]:
    """Runs bounded R1 fit on every visited bucket under uniform node readout op."""
    prog = gp.node_program(nid)
    ev = recompute_versioned_evidence_v2(gp, episodes, is_stateless=is_stateless, principal_focus=principal_focus, nid=nid)
    active_qs = [q for q in range(prog.num_buckets) if (ev.samples_at_read_by_bucket[q] if is_stateless else ev.samples_by_bucket[q])]
    if not active_qs:
        return gp, ev, 0

    total_search_ops = 0
    best_gp = gp
    best_err = ev.total_residuals
    best_ev = ev
    best_bounds_ok = _program_respects_output_bounds(prog, out_min, out_max)
    ver_next = gp.graph_version + 1

    # Inject observed env readings for active principal slot if applicable!
    chosen_pr = None if principal_focus is None else principal_focus.get(nid)
    pr_slot = None
    if chosen_pr is not None:
        cr = gp.candidates_for(nid).get(chosen_pr)
        if cr is not None and cr.permitted_routes:
            pr_slot = cr.permitted_routes[0].target_slot

    def enriched_samples(q: int) -> List[Tuple[Dict[str, Any], int]]:
        raw = ev.samples_at_read_by_bucket[q] if is_stateless else ev.samples_by_bucket[q]
        if chosen_pr is None or pr_slot is None:
            return raw
        out_l: List[Tuple[Dict[str, Any], int]] = []
        # Match back to raw episodes at final step
        ep_src = [ep for ep in episodes]
        for ep in ep_src:
            if not ep.steps:
                continue
            t_idx = len(ep.steps) - 1
            _, in_p, env_p = ep.steps[t_idx]
            d = dict(in_p)
            env_d = {k: dict(v) for k, v in env_p}
            if chosen_pr in env_d and "p_val" in env_d[chosen_pr]:
                d[pr_slot] = env_d[chosen_pr]["p_val"]
                out_l.append((d, ep.outputs[t_idx]))
        return out_l if out_l else raw

    candidate_ops = ("net",) if not port_names else FROZEN_NATIVE_READOUT_OPS
    for node_op in candidate_ops:
        b_ints = [prog.bias[q].net for q in range(prog.num_buckets)]
        w_vecs = [tuple(w.net for w in prog.weights[q]) for q in range(prog.num_buckets)]
        th_vals = [0 for _ in range(prog.num_buckets)]
        for q in active_qs:
            s_q = enriched_samples(q)
            b_q, w_q, _op, th_q, _wr, sops = fit_r1_bucket(
                s_q,
                port_names,
                allowed_ops=(node_op,),
                cur_bias=b_ints[q],
                cur_weights=w_vecs[q],
                cur_op=node_op,
            )
            total_search_ops += sops
            b_ints[q] = (b_q - th_q) if node_op == "net_ge" else b_q
            w_vecs[q] = w_q

        cand_gp = _make_uniform_readout_gp_v2(
            base_gp=gp,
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
        cand_ev = recompute_versioned_evidence_v2(
            cand_gp, episodes, is_stateless=is_stateless, principal_focus=principal_focus, nid=nid
        )
        bounds_ok = _program_respects_output_bounds(cand_gp.node_program(nid), out_min, out_max)
        cand_key = (0 if bounds_ok else 1, cand_ev.total_residuals, cand_ev.total_conflicts)
        best_key = (0 if best_bounds_ok else 1, best_err, best_ev.total_conflicts)
        if cand_key < best_key:
            best_gp = cand_gp
            best_ev = cand_ev
            best_err = cand_ev.total_residuals
            best_bounds_ok = bounds_ok
        if best_bounds_ok and best_err == 0 and cand_ev.total_conflicts == 0:
            break

    return best_gp, best_ev, total_search_ops


def try_r2_input_condition_split_v2(
    gp: GraphProgramV2,
    episodes: Sequence[ObservedEpisodeV2],
    *,
    allow_growth: bool,
    port_names: Sequence[str],
    out_min: int,
    out_max: int,
    nid: str = "N0",
) -> Tuple[Optional[GraphProgramV2], str, int]:
    """Input-condition threshold split (`x_j >= k`) supporting arbitrary D external ports (2D piecewise, XOR_3, etc)."""
    prog = gp.node_program(nid)
    ev0 = recompute_versioned_evidence_v2(gp, episodes, is_stateless=True, nid=nid)
    if ev0.total_residuals == 0 or not port_names:
        return None, "NO_RESIDUAL", 0

    all_samples = [(dict(ep.steps[-1][1]), ep.outputs[-1]) for ep in episodes]
    if len(all_samples) < 2:
        return None, "INSUFFICIENT_SAMPLES", 0

    needed_buckets = 3
    if not allow_growth and prog.num_buckets < needed_buckets:
        return None, "AT_BUCKET_CAP", 0

    search_ops = 0
    best_gp: Optional[GraphProgramV2] = None
    best_err = ev0.total_residuals
    best_desc = ""
    next_ver = gp.graph_version + 1
    new_num_b = max(prog.num_buckets, needed_buckets) if allow_growth else prog.num_buckets
    new_cap = max(prog.capacity_limit, new_num_b)

    for pid in port_names:
        vals = sorted({s_in[pid] for s_in, _ in all_samples if not isinstance(s_in.get(pid), list)})
        # Extract scalar or net values if Bipolar
        num_vals = sorted({s_in[pid].net if hasattr(s_in[pid], "net") else int(s_in[pid]) for s_in, _ in all_samples})
        if len(num_vals) < 2:
            continue
        for th in num_vals[1:]:
            left_s = [(s_in, y) for s_in, y in all_samples if (s_in[pid].net if hasattr(s_in[pid], "net") else int(s_in[pid])) < th]
            right_s = [(s_in, y) for s_in, y in all_samples if (s_in[pid].net if hasattr(s_in[pid], "net") else int(s_in[pid])) >= th]
            if not left_s or not right_s:
                continue
            cond_spec = InputCondSpec(slot_id=pid, op="net_ge", param=th, absent_class=-1, default_class=0, cond_cost=1)
            trans_list: List[TransitionEntry] = []
            for q in range(new_num_b):
                for c in (0, 1):
                    for a in prog.actions:
                        nq = (1 if c == 0 else 2) if (q == 0 and a == "STEP") else q
                        trans_list.append(TransitionEntry(q, a, (c,), nq))

            for node_op in FROZEN_NATIVE_READOUT_OPS:
                bl, wl, _opl, thl, wrl, sops1 = fit_r1_bucket(left_s, port_names, allowed_ops=(node_op,))
                br, wr, _opr, thr, wrr, sops2 = fit_r1_bucket(right_s, port_names, allowed_ops=(node_op,))
                search_ops += sops1 + sops2
                if wrl + wrr >= best_err:
                    continue
                b_ints = [0] * new_num_b
                w_vecs = [tuple(0 for _ in port_names)] * new_num_b
                b_ints[1] = (bl - thl) if node_op == "net_ge" else bl
                b_ints[2] = (br - thr) if node_op == "net_ge" else br
                w_vecs[1] = wl
                w_vecs[2] = wr
                cand_gp = _make_uniform_readout_gp_v2(
                    base_gp=gp,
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
                    thetas_per_bucket=[0] * new_num_b,
                    input_conds=(cond_spec,),
                    transitions=tuple(trans_list),
                    out_min=out_min,
                    out_max=out_max,
                    nid=nid,
                )
                if not _program_respects_output_bounds(cand_gp.node_program(nid), out_min, out_max):
                    continue
                ev_c = recompute_versioned_evidence_v2(cand_gp, episodes, is_stateless=True, nid=nid)
                if ev_c.total_residuals < best_err:
                    best_err = ev_c.total_residuals
                    best_gp = cand_gp
                    best_desc = f"SPLIT({pid}>={th}, op={node_op}, err={ev0.total_residuals}->{best_err})"
                    if best_err == 0:
                        return best_gp, best_desc, search_ops

    if best_gp is not None:
        return best_gp, best_desc, search_ops
    return None, "NO_IMPROVING_INPUT_SPLIT", search_ops


def _pack_seq_episodes_v2(
    episodes: Sequence[ObservedEpisodeV2],
    alpha: Tuple[str, ...],
) -> Tuple[int, List[Tuple[int, ...]], List[int], Tuple[List[int], ...], Tuple[List[int], ...]]:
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


def _score_seq_table_fast_v2(
    init_bucket: int,
    b_list: Sequence[int],
    t_flat: Sequence[int],
    n_alpha: int,
    num_b: int,
    packed: Tuple[int, List[Tuple[int, ...]], List[int], Tuple[List[int], ...], Tuple[List[int], ...]],
    max_c: int,
    max_r: int,
) -> Tuple[int, int]:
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


def try_r2_sequential_revision_v2(
    gp: GraphProgramV2,
    episodes: Sequence[ObservedEpisodeV2],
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
) -> Tuple[Optional[GraphProgramV2], str, int, Set[Tuple[int, int]], str]:
    """Unified R2 sequential revision returning `(cand_gp, desc, search_ops, updated_distinct, op_kind)`."""
    prog = gp.node_program(nid)
    ev0 = recompute_versioned_evidence_v2(gp, episodes, is_stateless=False, nid=nid)
    alpha = tuple(a for a in prog.actions if a != "READ")
    tmap = {(t.q, t.action): t.q_next for t in prog.transitions}
    bias_ints = [prog.bias[q].net for q in range(prog.num_buckets)]
    weight_vecs = [tuple(w.net for w in prog.weights[q]) for q in range(prog.num_buckets)]
    has_ports = len(prog.input_ports) > 0
    port_names = tuple(p.port_id for p in prog.input_ports)
    search_ops = 0
    next_ver = gp.graph_version + 1
    updated_distinct = set(proven_distinct)

    def build_seq_gp(
        n_b: int,
        b_list: List[int],
        w_list: List[Tuple[int, ...]],
        cur_tmap: Mapping[Tuple[int, str], int],
    ) -> GraphProgramV2:
        t_entries = tuple(TransitionEntry(q, a, (), cur_tmap[(q, a)]) for q in range(n_b) for a in prog.actions)
        return _make_uniform_readout_gp_v2(
            base_gp=gp,
            pid=prog.program_id,
            version=next_ver,
            num_buckets=n_b,
            capacity_limit=max(prog.capacity_limit, n_b),
            init_bucket=prog.init_bucket,
            actions=prog.actions,
            input_ports=prog.input_ports,
            bias_ints=b_list,
            weight_vecs=w_list,
            ops_per_bucket=["net"] * n_b,
            thetas_per_bucket=[0] * n_b,
            input_conds=(),
            transitions=t_entries,
            out_min=out_min,
            out_max=out_max,
            nid=nid,
        )

    packed = None if has_ports else _pack_seq_episodes_v2(episodes, alpha)
    packed_ep_count = len(episodes)
    n_alpha = len(alpha)
    act_to_idx = {a: i for i, a in enumerate(alpha)}

    def fast_score(n_b: int, b_list: List[int], w_list: List[Tuple[int, ...]], cur_tmap: Mapping[Tuple[int, str], int], max_c: int, max_r: int) -> Tuple[int, int]:
        if not has_ports and packed is not None:
            tf = [cur_tmap[(q, a)] for q in range(n_b) for a in alpha]
            return _score_seq_table_fast_v2(prog.init_bucket, b_list, tf, n_alpha, n_b, packed, max_c, max_r)
        ev_t = recompute_versioned_evidence_v2(build_seq_gp(n_b, b_list, w_list, cur_tmap), episodes, is_stateless=False, nid=nid)
        return ev_t.total_conflicts, ev_t.total_residuals

    # ---- Step A: Edge reassignment T(q_prev, a) -> q_alt ----
    if ev0.total_residuals > 0 or ev0.total_conflicts > 0:
        best_score = (ev0.total_conflicts, ev0.total_residuals, len(active_buckets))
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
        if not has_ports and packed is not None:
            t_flat_a = [tmap[(q, a)] for q in range(prog.num_buckets) for a in alpha]
            for q_prev, act in candidate_edges:
                slot = q_prev * n_alpha + act_to_idx[act]
                orig_dst = t_flat_a[slot]
                for q_alt in active_buckets:
                    if q_alt == orig_dst:
                        continue
                    search_ops += 1
                    t_flat_a[slot] = q_alt
                    cc, cr = _score_seq_table_fast_v2(
                        prog.init_bucket, bias_ints, t_flat_a, n_alpha, prog.num_buckets, packed, best_score[0], best_score[1]
                    )
                    t_flat_a[slot] = orig_dst
                    sc = (cc, cr, len(active_buckets))
                    if sc < best_score:
                        best_score = sc
                        best_q_prev, best_act_a, best_q_alt = q_prev, act, q_alt
        else:
            for q_prev, act in candidate_edges:
                orig_dst = tmap[(q_prev, act)]
                for q_alt in active_buckets:
                    if q_alt == orig_dst:
                        continue
                    search_ops += 1
                    ct = dict(tmap)
                    ct[(q_prev, act)] = q_alt
                    cc, cr = fast_score(prog.num_buckets, bias_ints, weight_vecs, ct, best_score[0], best_score[1])
                    sc = (cc, cr, len(active_buckets))
                    if sc < best_score:
                        best_score = sc
                        best_q_prev, best_act_a, best_q_alt = q_prev, act, q_alt

        if best_q_prev >= 0:
            bt = dict(tmap)
            bt[(best_q_prev, best_act_a)] = best_q_alt
            cand_gp = build_seq_gp(prog.num_buckets, list(bias_ints), list(weight_vecs), bt)
            cand_ev = recompute_versioned_evidence_v2(cand_gp, episodes, is_stateless=False, nid=nid)
            if (cand_ev.total_conflicts, cand_ev.total_residuals, len(active_buckets)) < (
                ev0.total_conflicts,
                ev0.total_residuals,
                len(active_buckets),
            ):
                return (
                    cand_gp,
                    f"EDGE_REASSIGN({best_q_prev}--{best_act_a}->{best_q_alt}, conf:{ev0.total_conflicts}->{cand_ev.total_conflicts}, res:{ev0.total_residuals}->{cand_ev.total_residuals})",
                    search_ops,
                    updated_distinct,
                    "EDGE_REASSIGN",
                )

    # ---- Step B: Causal Back-Propagation + Forward Chain Split ----
    witness_pick: Optional[Tuple[int, Tuple[int, int, int, int, int]]] = None
    for q_pri in priority_bucket_order:
        wlist = ev0.conflict_witnesses.get(q_pri, [])
        if wlist:
            witness_pick = (q_pri, wlist[0])
            break
    # Also support post-R1 residual-only split when input_ports exist (two conflicting linear laws in same bucket)
    if witness_pick is None and has_ports and ev0.total_residuals > 0:
        for q_pri in priority_bucket_order:
            if ev0.residual_count.get(q_pri, 0) > 0:
                bad_v = None
                good_v = None
                for ep_recs in ev0.traces_by_ep:
                    for rec in ep_recs:
                        if rec.q_before == q_pri:
                            if rec.pred != rec.target and bad_v is None and rec.step_idx > 0:
                                bad_v = (rec.ep_idx, rec.step_idx)
                            elif rec.pred == rec.target and good_v is None and rec.step_idx > 0:
                                good_v = (rec.ep_idx, rec.step_idx)
                if bad_v is not None and good_v is not None:
                    witness_pick = (q_pri, (good_v[0], good_v[1], bad_v[0], bad_v[1], 0))
                    break

    if witness_pick is not None:
        q_conf, (ep1, t1, ep2, t2, suf_len) = witness_pick
        tr1 = ev0.traces_by_ep[ep1]
        tr2 = ev0.traces_by_ep[ep2]
        peel_options: List[Tuple[int, int, int]] = []
        d_b1, d_b2 = t1, t2
        while d_b1 >= 1 and d_b2 >= 1 and tr1[d_b1].q_before == tr2[d_b2].q_before and tr1[d_b1 - 1].action == tr2[d_b2 - 1].action:
            d_b1 -= 1
            d_b2 -= 1
        peel_options.append((ep2, d_b2, t2))
        peel_options.append((ep1, d_b1, t1))

        for peel_ep, peel_d, peel_t in peel_options:
            if peel_d < 1:
                continue
            tr_peel = ev0.traces_by_ep[peel_ep]
            first_entry_idx = peel_d - 1
            for k_e in range(peel_t + suf_len - 1, -1, -1):
                if tr_peel[k_e].q_before != q_conf:
                    first_entry_idx = k_e
                    break
            peel_start = first_entry_idx + 1
            chain_len = (peel_t + suf_len - peel_start) + 1
            if chain_len <= 0:
                chain_len = 1
                peel_start = peel_d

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
                    return None, "AT_BUCKET_CAP", search_ops, updated_distinct, "NONE"
                new_q_ids.append(nq)

            cand_tmap = dict(tmap)
            b_new = list(bias_ints)
            w_new = list(weight_vecs)
            while len(b_new) < cur_n_b:
                b_new.append(0)
                w_new.append(tuple(0 for _ in port_names))
            for idx_c, q_c in enumerate(new_q_ids):
                step_rec = tr_peel[peel_start + idx_c]
                q_tpl = step_rec.q_before
                b_new[q_c] = episodes[peel_ep].outputs[peel_start + idx_c] if not has_ports else b_new[q_tpl]
                w_new[q_c] = w_new[q_tpl]
                for a in prog.actions:
                    cand_tmap[(q_c, a)] = cand_tmap.get((q_tpl, a), prog.init_bucket) if a != "READ" else q_c
            entry_prev = tr_peel[peel_start - 1]
            cand_tmap[(entry_prev.q_before, entry_prev.action)] = new_q_ids[0]
            for idx_c in range(len(new_q_ids) - 1):
                act_step = tr_peel[peel_start + idx_c].action
                if act_step != "READ":
                    cand_tmap[(new_q_ids[idx_c], act_step)] = new_q_ids[idx_c + 1]

            search_ops += chain_len
            cand_gp = build_seq_gp(cur_n_b, b_new, w_new, cand_tmap)
            cand_ev = recompute_versioned_evidence_v2(cand_gp, episodes, is_stateless=False, nid=nid)
            b_refit = list(b_new)
            w_refit = list(w_new)
            for q_a in list(active_buckets) + new_q_ids:
                if cand_ev.samples_by_bucket.get(q_a):
                    bq, wq, _, _, _, sops_r = fit_r1_bucket(cand_ev.samples_by_bucket[q_a], port_names, allowed_ops=("net",))
                    search_ops += sops_r
                    b_refit[q_a] = bq
                    w_refit[q_a] = wq

            pool_qs = sorted(set(active_buckets) | set(new_q_ids))
            if not has_ports and packed is not None:
                t_flat_b = [cand_tmap[(q, a)] for q in range(cur_n_b) for a in alpha]
                cur_score = _score_seq_table_fast_v2(prog.init_bucket, b_refit, t_flat_b, n_alpha, cur_n_b, packed, 10**9, 10**9)
                for q_c in new_q_ids:
                    for a_idx, act_c in enumerate(alpha):
                        slot = q_c * n_alpha + a_idx
                        best_dst = t_flat_b[slot]
                        for q_alt in pool_qs:
                            if q_alt == best_dst:
                                continue
                            search_ops += 1
                            t_flat_b[slot] = q_alt
                            tsc = _score_seq_table_fast_v2(prog.init_bucket, b_refit, t_flat_b, n_alpha, cur_n_b, packed, cur_score[0], cur_score[1])
                            if tsc < cur_score:
                                cur_score = tsc
                                best_dst = q_alt
                            else:
                                t_flat_b[slot] = best_dst
                        cand_tmap[(q_c, act_c)] = best_dst
            else:
                cur_score = fast_score(cur_n_b, b_refit, w_refit, cand_tmap, 10**9, 10**9)
                for q_c in new_q_ids:
                    for act_c in alpha:
                        best_dst = cand_tmap[(q_c, act_c)]
                        for q_alt in pool_qs:
                            if q_alt == best_dst:
                                continue
                            search_ops += 1
                            tt = dict(cand_tmap)
                            tt[(q_c, act_c)] = q_alt
                            tsc = fast_score(cur_n_b, b_refit, w_refit, tt, cur_score[0], cur_score[1])
                            if tsc < cur_score:
                                cur_score = tsc
                                best_dst = q_alt
                                cand_tmap = tt

            cand_gp = build_seq_gp(cur_n_b, b_refit, w_refit, cand_tmap)
            cand_ev = recompute_versioned_evidence_v2(cand_gp, episodes, is_stateless=False, nid=nid)
            cur_score = (cand_ev.total_conflicts, cand_ev.total_residuals)
            peel_ok = all(rec_c.pred == rec_c.target for rec_c in cand_ev.traces_by_ep[peel_ep][peel_start : peel_t + suf_len + 1])
            improved_strict = cur_score < (ev0.total_conflicts, ev0.total_residuals)
            if improved_strict or (peel_ok and len(new_q_ids) == 1 and cur_score[1] <= ev0.total_residuals):
                active_buckets.extend(new_q_ids)
                for q_old in active_buckets:
                    for q_c in new_q_ids:
                        if (b_refit[q_old], w_refit[q_old]) != (b_refit[q_c], w_refit[q_c]):
                            updated_distinct.add((min(q_old, q_c), max(q_old, q_c)))
                return (
                    cand_gp,
                    f"CAUSAL_CHAIN_SPLIT(q={q_conf}, new={new_q_ids})",
                    search_ops,
                    updated_distinct,
                    "SPLIT",
                )

    # ---- Step C: 3-Valued Tentative Quotient Merge (`/~`) ----
    if allow_quotient_merge and ev0.total_conflicts == 0 and ev0.total_residuals == 0 and len(active_buckets) >= 3:
        for i in range(len(active_buckets)):
            for j in range(i + 1, len(active_buckets)):
                q1, q2 = active_buckets[i], active_buckets[j]
                if q1 == prog.init_bucket and q2 == prog.init_bucket:
                    continue
                pair = (min(q1, q2), max(q1, q2))
                if pair in updated_distinct:
                    continue
                if (bias_ints[q1], weight_vecs[q1]) != (bias_ints[q2], weight_vecs[q2]):
                    updated_distinct.add(pair)
                    continue
                if any(
                    tmap[(q1, a)] != tmap[(q2, a)]
                    and (min(tmap[(q1, a)], tmap[(q2, a)]), max(tmap[(q1, a)], tmap[(q2, a)])) in updated_distinct
                    for a in alpha
                ):
                    updated_distinct.add(pair)
                    continue
                if query_probe_fn is not None and not has_ports and q1 in ev0.access_prefix_by_bucket and q2 in ev0.access_prefix_by_bucket:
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

                keep_q, drop_q = (q1, q2) if q2 != prog.init_bucket else (q2, q1)
                remap = {q: (keep_q if q == drop_q else q) for q in range(prog.num_buckets)}
                remaining = sorted([q for q in active_buckets if q != drop_q])
                compact = {old_q: idx for idx, old_q in enumerate(remaining)}
                new_tmap: Dict[Tuple[int, str], int] = {}
                new_b = [bias_ints[old_q] for old_q in remaining]
                new_w = [weight_vecs[old_q] for old_q in remaining]
                for old_q in remaining:
                    for a in prog.actions:
                        dst = remap[tmap[(old_q, a)]]
                        new_tmap[(compact[old_q], a)] = compact.get(dst, 0)

                if not has_ports and len(episodes) != packed_ep_count:
                    packed = _pack_seq_episodes_v2(episodes, alpha)
                    packed_ep_count = len(episodes)
                if fast_score(len(remaining), new_b, new_w, new_tmap, 0, 1) == (0, 0):
                    cand_gp_m = build_seq_gp(len(remaining), new_b, new_w, new_tmap)
                    cand_ev_m = recompute_versioned_evidence_v2(cand_gp_m, episodes, is_stateless=False, nid=nid)
                    if cand_ev_m.total_conflicts == 0 and cand_ev_m.total_residuals == 0:
                        remapped_dist = {
                            (min(compact[a], compact[b]), max(compact[a], compact[b]))
                            for a, b in updated_distinct
                            if a in compact and b in compact and compact[a] != compact[b]
                        }
                        active_buckets[:] = list(range(len(remaining)))
                        return (
                            cand_gp_m,
                            f"TENTATIVE_QUOTIENT_MERGE({drop_q}->{keep_q})",
                            search_ops,
                            remapped_dist,
                            "MERGE",
                        )

    return None, "UNKNOWN_NO_IMPROVING_SEQ_REVISION", search_ops, updated_distinct, "NONE"
