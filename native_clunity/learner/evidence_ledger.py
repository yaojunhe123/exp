"""Version-Bound Practice Evidence Ledger Separating Visits, Residuals E_v, Conflicts K_v, and Forward Stress τ_fwd."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from clunity_ref_v1.runtime import step_graph
from clunity_ref_v1.types_and_algebra import ExternalFrame, GraphProgram, LiveSnapshot, make_initial_snapshot


@dataclass(frozen=True)
class ObservedEpisode:
    steps: Tuple[Tuple[str, Tuple[Tuple[str, int], ...]], ...]
    outputs: Tuple[int, ...]


@dataclass(frozen=True)
class StepTraceRec:
    ep_idx: int
    step_idx: int
    q_before: int
    q_after: int
    action: str
    inputs_tuple: Tuple[Tuple[str, int], ...]
    cond_tuple: Tuple[int, ...]
    pred: Optional[int]
    target: int
    fwd_stress: int


@dataclass
class VersionedEvidenceSnapshot:
    graph_version: int
    visit_count: Dict[int, int] = field(default_factory=dict)
    edge_visit_count: Dict[Tuple[int, str], int] = field(default_factory=dict)
    residual_count: Dict[int, int] = field(default_factory=dict)
    conflict_count: Dict[int, int] = field(default_factory=dict)
    max_fwd_stress: Dict[int, int] = field(default_factory=dict)
    sum_fwd_stress: Dict[int, int] = field(default_factory=dict)
    samples_by_bucket: Dict[int, List[Tuple[Dict[str, int], int]]] = field(default_factory=dict)
    samples_at_read_by_bucket: Dict[int, List[Tuple[Dict[str, int], int]]] = field(default_factory=dict)
    conflict_witnesses: Dict[int, List[Tuple[int, int, int, int, int]]] = field(default_factory=dict)
    access_prefix_by_bucket: Dict[int, Tuple[str, ...]] = field(default_factory=dict)
    traces_by_ep: List[List[StepTraceRec]] = field(default_factory=list)
    total_residuals: int = 0
    total_conflicts: int = 0


def recompute_versioned_evidence(
    gp: GraphProgram,
    episodes: Sequence[ObservedEpisode],
    *,
    is_stateless: bool,
    nid: str = "N0",
) -> VersionedEvidenceSnapshot:
    """Re-evaluates ALL raw episodes from scratch through current `gp` (strictly binding stats to `gp.graph_version`)."""
    prog = gp.node_program(nid)
    num_b = prog.num_buckets
    snap0 = make_initial_snapshot(gp)
    ev = VersionedEvidenceSnapshot(graph_version=gp.graph_version)
    for q in range(num_b):
        ev.visit_count[q] = 0
        ev.residual_count[q] = 0
        ev.conflict_count[q] = 0
        ev.max_fwd_stress[q] = 0
        ev.sum_fwd_stress[q] = 0
        ev.samples_by_bucket[q] = []
        ev.samples_at_read_by_bucket[q] = []
        ev.conflict_witnesses[q] = []
        for a in prog.actions:
            ev.edge_visit_count[(q, a)] = 0
    ev.access_prefix_by_bucket[prog.init_bucket] = ()

    # Visit records indexed per bucket for sequential conflict detection
    seq_visits_by_q: Dict[int, List[Tuple[int, int]]] = {q: [] for q in range(num_b)}
    stateless_targets_by_qx: Dict[Tuple[int, Tuple[Tuple[str, int], ...]], set[int]] = {}

    # Fast exact transition/output memoization when graph is single-node with no external/delayed inputs
    can_memo_seq = (
        not prog.input_ports
        and not prog.input_conds
        and len(gp.programs) == 1
        and len(gp.bindings) == 1
        and gp.bindings[0][1].delay == 0
        and gp.bindings[0][1].receiver_id not in gp.node_ids()
        and not snap0.delayed_buffers
    )
    step_cache: Dict[Tuple[int, str], Tuple[int, int, Optional[int]]] = {}

    for ep_idx, ep in enumerate(episodes):
        snap = snap0
        snap_q = prog.init_bucket
        ep_recs: List[StepTraceRec] = []
        prefix_acts: List[str] = []
        for t_idx, ((act, in_pairs), target) in enumerate(zip(ep.steps, ep.outputs)):
            if can_memo_seq:
                q_before = snap_q
                in_dict = {}
                cond_tup = ()
                cached = step_cache.get((q_before, act))
                if cached is None:
                    step_snap = LiveSnapshot(
                        graph_version=snap0.graph_version,
                        tick_idx=0,
                        live_step_seq=0,
                        node_buckets=((nid, q_before),),
                        delayed_buffers=(),
                    )
                    res = step_graph(gp, step_snap, ExternalFrame(actions={nid: act}, external_inputs={}))
                    nobs = res.node_observations[0]
                    p_v: Optional[int] = None
                    if res.receiver_observations:
                        raw_o = res.receiver_observations[0].slot_dict().get("out")
                        if isinstance(raw_o, int) and not isinstance(raw_o, bool):
                            p_v = raw_o
                    cached = (nobs.q_next, nobs.stress, p_v)
                    step_cache[(q_before, act)] = cached
                q_after, nobs_stress, pred_v = cached
                snap_q = q_after
            else:
                q_before = snap.bucket_map()[nid]
                in_dict = dict(in_pairs)
                ext_in = {nid: in_dict} if prog.input_ports else {}
                res = step_graph(gp, snap, ExternalFrame(actions={nid: act}, external_inputs=ext_in))
                nobs = res.node_observations[0]
                q_after = nobs.q_next
                nobs_stress = nobs.stress
                cond_tup = tuple(cs.classify(in_dict.get(cs.slot_id)) for cs in prog.input_conds)
                pred_v = None
                if res.receiver_observations:
                    raw_o = res.receiver_observations[0].slot_dict().get("out")
                    if isinstance(raw_o, int) and not isinstance(raw_o, bool):
                        pred_v = raw_o
                snap = res.snapshot_next

            ev.visit_count[q_before] += 1
            ev.edge_visit_count[(q_before, act)] = ev.edge_visit_count.get((q_before, act), 0) + 1
            ev.sum_fwd_stress[q_before] += nobs_stress
            if nobs_stress > ev.max_fwd_stress[q_before]:
                ev.max_fwd_stress[q_before] = nobs_stress

            if is_stateless:
                # Only count prediction residuals on final step (READ after STEP), consistent with referee!
                if t_idx == len(ep.steps) - 1:
                    ev.samples_at_read_by_bucket[q_before].append((in_dict, target))
                    ev.samples_by_bucket[q_before].append((in_dict, target))
                    if pred_v != target:
                        ev.residual_count[q_before] += 1
                        ev.total_residuals += 1
                    key_qx = (q_before, in_pairs)
                    tset = stateless_targets_by_qx.setdefault(key_qx, set())
                    tset.add(target)
                    if len(tset) > 1:
                        ev.conflict_count[q_before] += 1
                        ev.total_conflicts += 1
            else:
                ev.samples_by_bucket[q_before].append((in_dict, target))
                seq_visits_by_q[q_before].append((ep_idx, t_idx))
                if pred_v != target:
                    ev.residual_count[q_before] += 1
                    ev.total_residuals += 1

            ep_recs.append(
                StepTraceRec(
                    ep_idx=ep_idx,
                    step_idx=t_idx,
                    q_before=q_before,
                    q_after=q_after,
                    action=act,
                    inputs_tuple=in_pairs,
                    cond_tuple=cond_tup,
                    pred=pred_v,
                    target=target,
                    fwd_stress=nobs_stress,
                )
            )
            if act != "READ":
                prefix_acts.append(act)
                if q_after not in ev.access_prefix_by_bucket:
                    ev.access_prefix_by_bucket[q_after] = tuple(prefix_acts)
        ev.traces_by_ep.append(ep_recs)

    # Detect exact behavioral contradiction pairs `(ep1, t1, ep2, t2, match_len)` on sequential tasks!
    if not is_stateless:
        for q, visits in seq_visits_by_q.items():
            if len(visits) <= 1:
                continue
            # Cap quadratic check per bucket cleanly via exact grouping over suffixes 0, 1, 2, 3
            found_for_q: List[Tuple[int, int, int, int, int]] = []
            # Check direct 0-step emission contradiction first
            by_out0: Dict[int, Tuple[int, int]] = {}
            for ep_i, t_i in visits:
                out0 = episodes[ep_i].outputs[t_i]
                if by_out0 and out0 not in by_out0:
                    other_ep, other_t = next(iter(by_out0.values()))
                    found_for_q.append((other_ep, other_t, ep_i, t_i, 0))
                    if len(found_for_q) >= 16:
                        break
                by_out0.setdefault(out0, (ep_i, t_i))
            # Check deeper 1..4-step suffix contradictions when 0-step outputs agree
            if not found_for_q:
                for slen in (1, 2, 3, 4):
                    groups: Dict[Tuple[str, ...], Tuple[int, int, int]] = {}
                    for ep_i, t_i in visits:
                        ep_obj = episodes[ep_i]
                        if t_i + slen >= len(ep_obj.steps):
                            continue
                        acts_suf = tuple(ep_obj.steps[t_i + k][0] for k in range(slen))
                        if "READ" in acts_suf:
                            continue
                        end_y = ep_obj.outputs[t_i + slen]
                        if acts_suf in groups:
                            g_ep, g_t, g_y = groups[acts_suf]
                            if g_y != end_y:
                                found_for_q.append((g_ep, g_t, ep_i, t_i, slen))
                                if len(found_for_q) >= 16:
                                    break
                        else:
                            groups[acts_suf] = (ep_i, t_i, end_y)
                    if found_for_q:
                        break
            if found_for_q:
                ev.conflict_witnesses[q] = found_for_q
                ev.conflict_count[q] += len(found_for_q)
                ev.total_conflicts += len(found_for_q)

    return ev
