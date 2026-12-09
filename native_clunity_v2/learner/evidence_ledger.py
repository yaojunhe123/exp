"""Version-Bound Practice Evidence Ledger (CLUnity v2) Tracking Visits, E_v, K_v, and Forward Stress τ_fwd."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from clunity_ref_v2.runtime import step_graph
from clunity_ref_v2.types_and_algebra import Bipolar, ExternalFrameV2, GraphProgramV2, LiveSnapshotV2, make_initial_snapshot_v2


@dataclass(frozen=True)
class ObservedEpisodeV2:
    # Each step: (action, sorted ((slot_id, int|Bipolar), ...), env_object_readings dict-tuple)
    steps: Tuple[Tuple[str, Tuple[Tuple[str, Any], ...], Tuple[Tuple[str, Tuple[Tuple[str, Any], ...]], ...]], ...]
    outputs: Tuple[int, ...]


@dataclass(frozen=True)
class StepTraceRecV2:
    ep_idx: int
    step_idx: int
    q_before: int
    q_after: int
    action: str
    inputs_tuple: Tuple[Tuple[str, Any], ...]
    cond_tuple: Tuple[int, ...]
    pred: Optional[int]
    target: int
    fwd_stress: int


@dataclass
class VersionedEvidenceSnapshotV2:
    graph_version: int
    visit_count: Dict[int, int] = field(default_factory=dict)
    edge_visit_count: Dict[Tuple[int, str], int] = field(default_factory=dict)
    residual_count: Dict[int, int] = field(default_factory=dict)
    conflict_count: Dict[int, int] = field(default_factory=dict)
    max_fwd_stress: Dict[int, int] = field(default_factory=dict)
    sum_fwd_stress: Dict[int, int] = field(default_factory=dict)
    nonzero_stress_steps: int = 0
    samples_by_bucket: Dict[int, List[Tuple[Dict[str, Any], int]]] = field(default_factory=dict)
    samples_at_read_by_bucket: Dict[int, List[Tuple[Dict[str, Any], int]]] = field(default_factory=dict)
    conflict_witnesses: Dict[int, List[Tuple[int, int, int, int, int]]] = field(default_factory=dict)
    access_prefix_by_bucket: Dict[int, Tuple[str, ...]] = field(default_factory=dict)
    traces_by_ep: List[List[StepTraceRecV2]] = field(default_factory=list)
    total_residuals: int = 0
    total_conflicts: int = 0
    max_witness_suffix_depth: int = 0


def recompute_versioned_evidence_v2(
    gp: GraphProgramV2,
    episodes: Sequence[ObservedEpisodeV2],
    *,
    is_stateless: bool,
    principal_focus: Optional[Mapping[str, Optional[str]]] = None,
    nid: str = "N0",
    max_suffix_len: int = 4,
) -> VersionedEvidenceSnapshotV2:
    """Re-evaluates ALL raw episodes from scratch through `gp` via CLUnity v2 `step_graph`."""
    prog = gp.node_program(nid)
    num_b = prog.num_buckets
    snap0 = make_initial_snapshot_v2(gp, principal_focus)
    ev = VersionedEvidenceSnapshotV2(graph_version=gp.graph_version)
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

    seq_visits_by_q: Dict[int, List[Tuple[int, int]]] = {q: [] for q in range(num_b)}
    stateless_targets_by_qx: Dict[Tuple[int, Tuple[Tuple[str, Any], ...]], set[int]] = {}
    has_ext_ports = any(p.accepts_external for p in prog.input_ports)

    can_memo_seq = (
        not prog.input_ports
        and not prog.input_conds
        and len(gp.programs) == 1
        and not any(cr.delay == 1 for cr in gp.candidate_relations)
        and not any(dc.delay == 1 for dc in gp.delivery_contracts)
        and not snap0.channel_buffers
    )
    step_cache: Dict[Tuple[int, str], Tuple[int, int, Optional[int]]] = {}

    for ep_idx, ep in enumerate(episodes):
        snap = snap0
        snap_q = prog.init_bucket
        ep_recs: List[StepTraceRecV2] = []
        prefix_acts: List[str] = []
        for t_idx, ((act, in_pairs, env_pairs), target) in enumerate(zip(ep.steps, ep.outputs)):
            if can_memo_seq:
                q_before = snap_q
                in_dict: Dict[str, Any] = {}
                cond_tup = ()
                cached = step_cache.get((q_before, act))
                if cached is None:
                    step_snap = LiveSnapshotV2(
                        graph_version=snap0.graph_version,
                        tick_idx=0,
                        live_step_seq=0,
                        node_buckets=((nid, q_before),),
                        principal_focus=snap0.principal_focus,
                        channel_buffers=(),
                    )
                    res = step_graph(gp, step_snap, ExternalFrameV2(actions={nid: act}))
                    nobs = res.node_observations[0]
                    p_v: Optional[int] = None
                    for robs in res.receiver_observations:
                        if robs.receiver_id == "OUT":
                            raw_o = robs.slot_dict().get("out")
                            if isinstance(raw_o, int) and not isinstance(raw_o, bool):
                                p_v = raw_o
                    cached = (nobs.q_next, nobs.stress, p_v)
                    step_cache[(q_before, act)] = cached
                q_after, nobs_stress, pred_v = cached
                snap_q = q_after
            else:
                q_before = snap.bucket_map()[nid]
                in_dict = dict(in_pairs)
                ext_in = {nid: in_dict} if has_ext_ports else {}
                env_dict = {eid: dict(slots) for eid, slots in env_pairs}
                res = step_graph(
                    gp,
                    snap,
                    ExternalFrameV2(actions={nid: act}, external_inputs=ext_in, env_object_readings=env_dict),
                )
                nobs = res.node_observations[0]
                q_after = nobs.q_next
                nobs_stress = nobs.stress
                cond_tup = tuple(cs.classify(in_dict.get(cs.slot_id)) for cs in prog.input_conds)
                pred_v = None
                for robs in res.receiver_observations:
                    if robs.receiver_id == "OUT":
                        raw_o = robs.slot_dict().get("out")
                        if isinstance(raw_o, int) and not isinstance(raw_o, bool):
                            pred_v = raw_o
                snap = res.snapshot_next

            ev.visit_count[q_before] += 1
            ev.edge_visit_count[(q_before, act)] = ev.edge_visit_count.get((q_before, act), 0) + 1
            ev.sum_fwd_stress[q_before] += nobs_stress
            if nobs_stress > 0:
                ev.nonzero_stress_steps += 1
            if nobs_stress > ev.max_fwd_stress[q_before]:
                ev.max_fwd_stress[q_before] = nobs_stress

            if is_stateless:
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
                StepTraceRecV2(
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

    # Sequential conflict detection: matches exact `(inputs_tuple)` when ports exist, or exact outputs when no ports
    if not is_stateless:
        for q, visits in seq_visits_by_q.items():
            if len(visits) <= 1:
                continue
            found_for_q: List[Tuple[int, int, int, int, int]] = []
            by_in_y: Dict[Tuple[Tuple[str, Any], ...], Tuple[int, int, int]] = {}
            for ep_i, t_i in visits:
                in_k = episodes[ep_i].steps[t_i][1]
                out0 = episodes[ep_i].outputs[t_i]
                if in_k in by_in_y:
                    other_ep, other_t, prev_y = by_in_y[in_k]
                    if prev_y != out0:
                        found_for_q.append((other_ep, other_t, ep_i, t_i, 0))
                        if len(found_for_q) >= 16:
                            break
                else:
                    by_in_y[in_k] = (ep_i, t_i, out0)
            # If 0-step input->output agrees, check 1..eff_max suffixes
            if not found_for_q:
                eff_max = (max((len(ep.steps) for ep in episodes), default=1) - 1) if max_suffix_len <= 0 else max_suffix_len
                for slen in range(1, max(1, eff_max) + 1):
                    groups: Dict[Any, Tuple[int, int, int]] = {}
                    for ep_i, t_i in visits:
                        ep_obj = episodes[ep_i]
                        if t_i + slen >= len(ep_obj.steps):
                            continue
                        acts_suf = tuple((ep_obj.steps[t_i + k][0], ep_obj.steps[t_i + k][1]) for k in range(slen))
                        if any(a == "READ" for a, _ in acts_suf):
                            continue
                        end_key = (acts_suf, ep_obj.steps[t_i + slen][1])
                        end_y = ep_obj.outputs[t_i + slen]
                        if end_key in groups:
                            g_ep, g_t, g_y = groups[end_key]
                            if g_y != end_y:
                                found_for_q.append((g_ep, g_t, ep_i, t_i, slen))
                                if slen > ev.max_witness_suffix_depth:
                                    ev.max_witness_suffix_depth = slen
                                if len(found_for_q) >= 16:
                                    break
                        else:
                            groups[end_key] = (ep_i, t_i, end_y)
                    if found_for_q:
                        break
            if found_for_q:
                ev.conflict_witnesses[q] = found_for_q
                ev.conflict_count[q] += len(found_for_q)
                ev.total_conflicts += len(found_for_q)

    return ev
