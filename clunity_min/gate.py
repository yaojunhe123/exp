"""Unified Minimal CLUnity Check/Commit Engine (4 Atomic Verification Gates + In-Flight Pipe Drain)."""
from __future__ import annotations
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from .kernel import resolve_schedule_and_channels, step_graph
from .model import ABSENT, BIPOLAR_ZERO, Bipolar, ContractCase, Frame, Graph, InFlightPacket, OracleAuthority, Proposal, Receipt, Snapshot, SwitchRecord, TaskContract, canonical_sha256
@dataclass(frozen=True)
class CommitOutcome:
    status: str  # "Committed" | "Rejected" | "Stale"
    reason: str
    version_next: int
    snapshot_next: Optional[Snapshot] = None
def _contract_digest(tc: TaskContract) -> str:
    return canonical_sha256(tc.to_json())
@dataclass
class LiveSystem:
    graph: Graph
    snapshot: Snapshot
    oracle: OracleAuthority
    old_contracts: Tuple[TaskContract, ...] = ()
    registered_receipts: Dict[str, Receipt] = field(default_factory=dict)
    consumed_tokens: Set[str] = field(default_factory=set)
    compatible_buckets: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    immutable_digests: Dict[str, str] = field(default_factory=dict)
    switch_history: List[SwitchRecord] = field(default_factory=list)
    def __post_init__(self) -> None:
        if not self.compatible_buckets:
            self.compatible_buckets = {nid: (b,) for nid, b in self.snapshot.bucket_map().items()}
        for tc in self.old_contracts:
            if tc.immutable_old and tc.contract_id not in self.immutable_digests:
                self.immutable_digests[tc.contract_id] = _contract_digest(tc)
    def record_receipt(self, rec: Receipt) -> None:
        if not self.oracle.verify(rec):
            raise ValueError(f"UNAUTHENTICATED_RECEIPT:{rec.uid}")
        if rec.version != self.graph.version or rec.tick_idx != self.snapshot.tick_idx or rec.live_step_seq != self.snapshot.live_step_seq:
            raise ValueError(f"STALE_RECEIPT:{rec.uid}")
        self.registered_receipts[rec.uid] = rec
    def step_live(self, frame: Frame) -> Any:
        sr = step_graph(self.graph, self.snapshot, frame)
        self.snapshot = sr.snapshot_next
        self.compatible_buckets = {nid: (b,) for nid, b in self.snapshot.bucket_map().items()}
        return sr
    def switching_stress(self, entity_id: str) -> Bipolar:
        counts: Dict[str, int] = {}
        for rec in self.switch_history:
            if rec.entity_id == entity_id and rec.to_principal is not None:
                counts[rec.to_principal] = counts.get(rec.to_principal, 0) + 1
        if not counts: return BIPOLAR_ZERO
        vals = sorted(counts.values(), reverse=True)
        return Bipolar(vals[0], sum(vals[1:]))
def _replay_case(
    graph: Graph,
    case: ContractCase,
    default_focus: Mapping[str, Optional[str]],
) -> Tuple[List[Any], Optional[str]]:
    nids = sorted(graph.node_ids())
    bmap = dict(case.init_buckets)
    for nid in nids:
        bmap.setdefault(nid, graph.node(nid).init_bucket)
    focus = dict(default_focus) if case.focus is None else dict(case.focus)
    f_eids = sorted(graph.focus_entity_ids())
    for eid in f_eids:
        focus.setdefault(eid, None)
    try:
        _, exp_chs = resolve_schedule_and_channels(graph, focus)
    except Exception as exc:
        return [], f"RUNTIME_ERROR:{case.case_id}:init:{exc}"
    init_bufs = case.channel_init or tuple(
        InFlightPacket(ch.channel_id, ch.source_id, ch.dest_id, 0, ch.init_value, graph.version, ch.dest_slot, ch.dest_is_external, ch.immutable_old)
        for ch in exp_chs
        if ch.delay == 1 and ch.init_value is not None
    )
    snap = Snapshot(version=graph.version, tick_idx=0, live_step_seq=0, buckets=tuple((nid, bmap[nid]) for nid in nids), focus=tuple((eid, focus[eid]) for eid in f_eids), buffers=init_bufs)
    outs: List[Any] = []
    for t, fr in enumerate(case.frames):
        try:
            sr = step_graph(graph, snap, fr)
        except Exception as exc:
            return outs, f"RUNTIME_ERROR:{case.case_id}:t={t}:{exc}"
        for rid, sname in sr.receiver_overloads:
            if rid == case.receiver_id and sname.startswith(case.slot_name):
                return outs, f"RECEIVER_OVERLOAD:{case.case_id}:{rid}.{sname}"
        outs.append(sr.slot_deliveries.get((case.receiver_id, case.slot_name), ABSENT))
        snap = sr.snapshot_next
    return outs, None
def _enumerate_boundary_frames(graph: Graph, focus: Mapping[str, Optional[str]], max_frames: int = 128) -> List[Frame]:
    sched, channels = resolve_schedule_and_channels(graph, focus)
    ext_choices: List[Tuple[str, str, List[Any]]] = []
    for nid in sched:
        nd = graph.node(nid)
        for p in nd.input_ports:
            if not p.accepts_external:
                continue
            vals: List[Any] = []
            if p.optional:
                vals.append(ABSENT)
            lo, hi = p.min_val, min(p.max_val, p.max_pole_cap if p.max_pole_cap is not None else p.max_val)
            if lo < 0:
                p_hi = max(0, hi)
                vals.extend([Bipolar.signed(lo), BIPOLAR_ZERO, Bipolar.signed(hi), Bipolar(p_hi, p_hi)])
            elif hi - lo <= 2:
                vals.extend(Bipolar(pp, nn) for pp in range(lo, hi + 1) for nn in range(lo, hi + 1))
            else:
                vals.extend([Bipolar(lo, lo), Bipolar(hi, lo), Bipolar(lo, hi), Bipolar(hi, hi)])
            ext_choices.append((nid, p.port_id, vals))
    env_choices: List[Tuple[str, str, List[Any]]] = []
    all_chs = list(channels)
    pkg_map = graph.package_map()
    for ch in graph.channels:
        if ch.dest_slot == "__FOCUS__":
            cands = pkg_map[ch.dest_id].candidate_principals if ch.dest_id in pkg_map else graph.node(ch.dest_id).candidate_principals
            for rp in cands:
                all_chs.extend(resolve_schedule_and_channels(graph, {**focus, ch.dest_id: rp})[1])
    dest_bounds: Dict[Tuple[str, str], Tuple[int, int]] = {}
    for ch in all_chs:
        if ch.source_is_external and not ch.dest_is_external:
            dp = next((p for p in graph.node(ch.dest_id).input_ports if p.port_id == ch.dest_slot), None)
            if dp is not None:
                cur_lo, cur_hi = dest_bounds.get((ch.source_id, ch.source_field), (-8, 8))
                dest_bounds[(ch.source_id, ch.source_field)] = (max(cur_lo, dp.min_val), min(cur_hi, dp.max_val))
    seen_env: Set[Tuple[str, str]] = set()
    for ch in all_chs:
        if ch.source_is_external and (ch.source_id, ch.source_field) not in seen_env:
            seen_env.add((ch.source_id, ch.source_field))
            lo_e, hi_e = dest_bounds.get((ch.source_id, ch.source_field), (0, 8))
            p_hi = max(0, min(8, hi_e))
            ev = [BIPOLAR_ZERO, Bipolar(p_hi, 0)] if lo_e >= 0 else [Bipolar.signed(max(-8, lo_e)), BIPOLAR_ZERO, Bipolar.signed(p_hi)]
            if lo_e >= 0 and hi_e >= 2:
                ev.append(Bipolar(0, p_hi))
            env_choices.append((ch.source_id, ch.source_field, ev))
    act_sets = [list(graph.node(nid).actions) for nid in sched]
    act_tuples = list(itertools.islice(itertools.product(*act_sets), max_frames))
    in_list = list(itertools.islice(itertools.product(*[x[2] for x in ext_choices]), max_frames)) if ext_choices else [()]
    env_list = list(itertools.islice(itertools.product(*[x[2] for x in env_choices]), max_frames)) if env_choices else [()]
    frames: List[Frame] = []
    def _mk(ac: Tuple[str, ...], ic: Tuple[Any, ...], ec: Tuple[Any, ...]) -> Frame:
        ext_in: Dict[str, Dict[str, Any]] = {}
        for (nid, pid, _), v in zip(ext_choices, ic):
            if v is not ABSENT:
                ext_in.setdefault(nid, {})[pid] = v
        env_r: Dict[str, Dict[str, Any]] = {}
        for (eid, fn, _), v in zip(env_choices, ec):
            env_r.setdefault(eid, {})[fn] = v
        return Frame(actions=dict(zip(sched, ac)), external_inputs=ext_in, env_readings=env_r)
    for ac in act_tuples:
        frames.append(_mk(ac, in_list[0], env_list[0]))
        if len(frames) >= max_frames:
            return frames
    for ic in in_list:
        for ec in env_list:
            for ac in act_tuples:
                frames.append(_mk(ac, ic, ec))
                if len(frames) >= max_frames:
                    return frames
    return frames
def _verify_switch_evidence(witness: Any, expected_src: Optional[str]) -> Tuple[bool, str]:
    if witness is None: return False, "MISSING_WITNESS"
    if isinstance(witness, dict):
        delta, nf, wsrc = int(witness.get("delta", 0)), int(witness.get("noise_floor", 0)), witness.get("source")
        if delta <= nf: return False, f"NOISE_WOBBLE:{delta}<={nf}"
        if wsrc is not None and expected_src is not None and wsrc != expected_src: return False, "WITNESS_SOURCE_MISMATCH"
        return True, "OK"
    if isinstance(witness, tuple) and len(witness) == 2 and isinstance(witness[0], int) and isinstance(witness[1], int):
        return (witness[0] != witness[1], "ZERO_DELTA" if witness[0] == witness[1] else "OK")
    return bool(witness), "OK" if witness else "EMPTY_WITNESS"
def check_and_commit(live: LiveSystem, proposal: Proposal) -> CommitOutcome:
    """Authoritative single-entry 4-gate check & atomic commit."""
    v0 = live.graph.version
    if proposal.base_version != v0:
        return CommitOutcome("Stale", f"STALE_VERSION:got={proposal.base_version}:live={v0}", v0)
    if proposal.commit_token in live.consumed_tokens:
        return CommitOutcome("Stale", f"DUPLICATE_COMMIT_TOKEN:{proposal.commit_token}", v0)
    if not proposal.receipt_uids:
        return CommitOutcome("Rejected", "EMPTY_EVIDENCE_RECEIPTS", v0)
    for uid in proposal.receipt_uids:
        rec = live.registered_receipts.get(uid)
        if rec is None or not live.oracle.verify(rec):
            return CommitOutcome("Rejected", f"INVALID_OR_UNREGISTERED_RECEIPT:{uid}", v0)
        if rec.version != v0 or rec.tick_idx != live.snapshot.tick_idx or rec.live_step_seq != live.snapshot.live_step_seq:
            return CommitOutcome("Stale", f"STALE_RECEIPT:{uid}", v0)
    cand_g = proposal.candidate_graph
    cand_focus = dict(proposal.proposed_focus)
    live_focus = live.snapshot.focus_map()
    # Gate 1: Immutable Old Contracts + In-Flight Drain
    old_map: Dict[str, TaskContract] = {tc.contract_id: tc for tc in live.old_contracts}
    for tc in proposal.old_contracts:
        if tc.contract_id in live.immutable_digests:
            if _contract_digest(tc) != live.immutable_digests[tc.contract_id]:
                return CommitOutcome("Rejected", f"GATE1_IMMUTABLE_CONTRACT_TAMPERED:{tc.contract_id}", v0)
        old_map[tc.contract_id] = tc
    for tc_id, imm_dig in live.immutable_digests.items():
        if tc_id not in old_map or _contract_digest(old_map[tc_id]) != imm_dig:
            return CommitOutcome("Rejected", f"GATE1_IMMUTABLE_CONTRACT_MISSING:{tc_id}", v0)
    def _exact_mismatch(got: Any, exp: Any) -> bool:
        return (got is not ABSENT) if exp is None else (got is ABSENT or got != exp)
    for tc in old_map.values():
        for case in tc.cases:
            outs, err = _replay_case(cand_g, case, cand_focus)
            if err is not None:
                return CommitOutcome("Rejected", f"GATE1_{err}", v0)
            for t, (got, exp) in enumerate(zip(outs, case.expected_seq)):
                if _exact_mismatch(got, exp):
                    return CommitOutcome("Rejected", f"GATE1_OLD_TASK_MISMATCH:{tc.contract_id}:{case.case_id}:t={t}:got={got!r}:exp={exp!r}", v0)
    # Gate 2: New Contracts (exact equality OR declared precision contract)
    for tc in proposal.new_contracts:
        if tc.rmse_cap is None and tc.max_err_cap is None:
            for case in tc.cases:
                outs, err = _replay_case(cand_g, case, cand_focus)
                if err is not None:
                    return CommitOutcome("Rejected", f"GATE2_{err}", v0)
                for t, (got, exp) in enumerate(zip(outs, case.expected_seq)):
                    if _exact_mismatch(got, exp):
                        return CommitOutcome("Rejected", f"GATE2_NEW_TASK_MISMATCH:{tc.contract_id}:{case.case_id}:t={t}:got={got!r}:exp={exp!r}", v0)
        else:
            base_sq, cand_sq, max_e, n_pts = 0, 0, 0, 0
            for case in tc.cases:
                b_outs, b_err = _replay_case(live.graph, case, live_focus)
                c_outs, c_err = _replay_case(cand_g, case, cand_focus)
                if c_err is not None:
                    return CommitOutcome("Rejected", f"GATE2_PRECISION_{c_err}", v0)
                for t, (yb, yc, yt) in enumerate(zip(b_outs, c_outs, case.expected_seq)):
                    if yt is None:
                        if yc is not ABSENT:
                            return CommitOutcome("Rejected", f"GATE2_PRECISION_UNEXPECTED_DELIVERY:{tc.contract_id}:{case.case_id}:t={t}", v0)
                        continue
                    if yc is ABSENT:
                        return CommitOutcome("Rejected", f"GATE2_PRECISION_MISSING_DELIVERY:{tc.contract_id}:{case.case_id}:t={t}", v0)
                    n_pts += 1
                    eb = (abs(int(yt)) + 1) if yb is ABSENT else (int(yb) - int(yt))
                    ec = abs(int(yc) - int(yt))
                    base_sq += eb * eb
                    cand_sq += ec * ec
                    if ec > max_e:
                        max_e = ec
            rmse = math.isqrt(cand_sq // max(1, n_pts))
            if cand_sq >= base_sq:
                return CommitOutcome("Rejected", f"GATE2_PRECISION_NO_IMPROVEMENT:cand={cand_sq}:base={base_sq}", v0)
            if tc.rmse_cap is not None and rmse > tc.rmse_cap:
                return CommitOutcome("Rejected", f"GATE2_PRECISION_RMSE_EXCEEDED:{rmse}>{tc.rmse_cap}", v0)
            if tc.max_err_cap is not None and max_e > tc.max_err_cap:
                return CommitOutcome("Rejected", f"GATE2_PRECISION_MAXERR_EXCEEDED:{max_e}>{tc.max_err_cap}", v0)
    # Gate 4: Acyclic Schedule, Capacity, Transition Completeness & Envelope Safety
    try:
        cand_sched, cand_channels = resolve_schedule_and_channels(cand_g, cand_focus)
    except Exception as exc:
        return CommitOutcome("Rejected", f"GATE4_TRANSPORT_INVALID:{exc}", v0)
    for nid in cand_sched:
        nd = cand_g.node(nid)
        if nd.num_buckets > nd.capacity_limit:
            return CommitOutcome("Rejected", f"GATE4_CAPACITY_EXCEEDED:{nid}:{nd.num_buckets}>{nd.capacity_limit}", v0)
    frames = _enumerate_boundary_frames(cand_g, cand_focus, max_frames=64)
    init_s = Snapshot(
        version=cand_g.version,
        tick_idx=0,
        live_step_seq=0,
        buckets=tuple((nid, cand_g.node(nid).init_bucket) for nid in sorted(cand_sched)),
        focus=tuple((eid, cand_focus.get(eid)) for eid in sorted(cand_g.focus_entity_ids())),
        buffers=tuple(
            InFlightPacket(ch.channel_id, ch.source_id, ch.dest_id, 0, ch.init_value, cand_g.version, ch.dest_slot, ch.dest_is_external, ch.immutable_old)
            for ch in cand_channels
            if ch.delay == 1 and ch.init_value is not None
        ),
    )
    for fr in frames:
        try:
            sr = step_graph(cand_g, init_s, fr)
        except Exception as exc:
            return CommitOutcome("Rejected", f"GATE4_FRAME_ERROR:{exc}", v0)
        if sr.receiver_overloads:
            return CommitOutcome("Rejected", f"GATE4_RECEIVER_OVERLOAD:{sr.receiver_overloads}", v0)
    live_sched, live_channels = resolve_schedule_and_channels(live.graph, live_focus)
    live_bufs = live.snapshot.buffer_map()
    live_ch_map = {ch.channel_id: ch for ch in live_channels}
    cand_ch_map = {ch.channel_id: ch for ch in cand_channels}
    cand_rec_map = cand_g.receiver_map()
    cand_sched_set = set(cand_sched)
    cand_focus_t = tuple((eid, cand_focus.get(eid)) for eid in sorted(cand_g.focus_entity_ids()))
    mig_map = {nid: dict(pairs) for nid, pairs in proposal.state_migration}
    if proposal.edit_kind == "package_subgraph":
        if tuple(sorted(cand_g.nodes, key=lambda n: n.node_id)) != tuple(sorted(live.graph.nodes, key=lambda n: n.node_id)):
            return CommitOutcome("Rejected", "GATE_PKG_NODE_MISMATCH", v0)
        if cand_g.receivers != live.graph.receivers:
            return CommitOutcome("Rejected", "GATE_PKG_RECEIVER_MISMATCH", v0)
        cand_pmap = cand_g.package_map()
        if len(cand_g.packages) <= len(live.graph.packages) or not all(cand_pmap.get(p.package_id) == p for p in live.graph.packages):
            return CommitOutcome("Rejected", "GATE_PKG_NO_NEW_PACKAGE", v0)
        for eid in live.graph.focus_entity_ids():
            if cand_focus.get(eid) != live_focus.get(eid):
                return CommitOutcome("Rejected", f"GATE_PKG_FOCUS_DRIFT:{eid}", v0)
        for pid in set(cand_g.package_ids()) - set(live.graph.package_ids()):
            if cand_focus.get(pid) is not None:
                return CommitOutcome("Rejected", f"GATE_PKG_FOCUS_DRIFT:{pid}", v0)
        if cand_sched != live_sched or cand_channels != live_channels:
            return CommitOutcome("Rejected", "GATE_PKG_PLAN_MISMATCH", v0)
        for nid, old_bks in live.compatible_buckets.items():
            mmap = mig_map.get(nid, {b: b for b in old_bks})
            if any(mmap.get(b, b) != b for b in old_bks):
                return CommitOutcome("Rejected", f"GATE_PKG_STATE_DRIFT:{nid}", v0)
        for cid, pkt in sorted(live_bufs.items()):
            cch = cand_ch_map.get(cid)
            if cch is None or cch.delay != 1 or cch.source_id != pkt.source_id or cch.dest_id != pkt.dest_id:
                return CommitOutcome("Rejected", f"GATE_PKG_INFLIGHT_MISMATCH:{cid}", v0)
        def _pkt_sigs(pkts: Sequence[InFlightPacket]) -> Tuple[Any, ...]:
            return tuple((p.channel_id, p.source_id, p.dest_id, p.arrival_tick, p.value, p.dest_slot, p.dest_is_external, p.immutable_old) for p in pkts)
        cand_live_snap = Snapshot(cand_g.version, live.snapshot.tick_idx, live.snapshot.live_step_seq, live.snapshot.buckets, cand_focus_t, live.snapshot.buffers, live.snapshot.draining)
        if frames:
            for fr0 in frames[:16]:
                rl1, rc1 = step_graph(live.graph, live.snapshot, fr0), step_graph(cand_g, cand_live_snap, fr0)
                if (rl1.slot_deliveries != rc1.slot_deliveries or rl1.deliveries != rc1.deliveries or rl1.receiver_overloads != rc1.receiver_overloads
                        or rl1.node_poles != rc1.node_poles or rl1.snapshot_next.buckets != rc1.snapshot_next.buckets
                        or _pkt_sigs(rl1.snapshot_next.buffers) != _pkt_sigs(rc1.snapshot_next.buffers)
                        or _pkt_sigs(rl1.snapshot_next.draining) != _pkt_sigs(rc1.snapshot_next.draining)):
                    return CommitOutcome("Rejected", "GATE_PKG_STEP_MISMATCH:t0", v0)
                rl2, rc2 = step_graph(live.graph, rl1.snapshot_next, frames[0]), step_graph(cand_g, rc1.snapshot_next, frames[0])
                if (rl2.slot_deliveries != rc2.slot_deliveries or rl2.deliveries != rc2.deliveries
                        or rl2.snapshot_next.buckets != rc2.snapshot_next.buckets or _pkt_sigs(rl2.snapshot_next.buffers) != _pkt_sigs(rc2.snapshot_next.buffers)):
                    return CommitOutcome("Rejected", "GATE_PKG_STEP_MISMATCH:t1", v0)
    switched_ents = [(eid, live_focus.get(eid), cand_focus.get(eid)) for eid in sorted(cand_g.focus_entity_ids()) if live_focus.get(eid) != cand_focus.get(eid)]
    sw_dig = canonical_sha256({"w": repr(proposal.switch_witness), "r": list(proposal.regime_sig)})
    if proposal.edit_kind == "rewire_principal":
        for eid, old_p, new_p in switched_ents:
            if isinstance(proposal.switch_witness, dict) and not _verify_switch_evidence(proposal.switch_witness, new_p)[0]:
                return CommitOutcome("Rejected", f"GATE_ANTIPINGPONG_NOISE_WOBBLE:{eid}:{old_p}->{new_p}", v0)
            same_rev = any(rec.entity_id == eid and rec.regime_sig == proposal.regime_sig and rec.from_principal == new_p and rec.to_principal == old_p for rec in live.switch_history)
            if same_rev and ((not _verify_switch_evidence(proposal.switch_witness, new_p)[0]) or any(rec.entity_id == eid and rec.regime_sig == proposal.regime_sig and rec.witness_digest == sw_dig for rec in live.switch_history)):
                return CommitOutcome("Rejected", f"GATE_ANTIPINGPONG_SAME_REGIME_NO_EVIDENCE:{eid}:{old_p}->{new_p}", v0)
    elif proposal.edit_kind == "mitosis_switch_judge":
        new_nids = set(cand_g.node_ids()) - set(live.graph.node_ids())
        if not new_nids or not any(ch.dest_slot == "__FOCUS__" and ch.source_id in new_nids for ch in cand_g.channels):
            return CommitOutcome("Rejected", "GATE_SWMITOSIS_NO_JUDGE_NODE", v0)
        if not proposal.switch_witness:
            return CommitOutcome("Rejected", "GATE_SWMITOSIS_NO_WITNESS", v0)
    # Gate 3: Hot Handoff + In-Flight Packet Preservation + Distinguishable State Check
    compat_per_node: List[Tuple[str, Tuple[int, ...]]] = []
    for nid in sorted(cand_sched):
        if nid in live.compatible_buckets:
            old_bks = live.compatible_buckets[nid]
            mmap = mig_map.get(nid, {b: b for b in old_bks})
            new_bks = tuple(sorted({mmap.get(b, b) for b in old_bks}))
        else:
            # Newly born node from mitosis or expressivity growth uses explicit migration from seed or init_bucket
            mmap = mig_map.get(nid, {})
            new_bks = tuple(sorted(set(mmap.values()))) if mmap else (cand_g.node(nid).init_bucket,)
        for b in new_bks:
            if not (0 <= b < cand_g.node(nid).num_buckets):
                return CommitOutcome("Rejected", f"GATE3_INVALID_BUCKET:{nid}:{b}", v0)
        compat_per_node.append((nid, new_bks))
    handoff_bufs: List[InFlightPacket] = []
    handoff_drain: List[InFlightPacket] = list(live.snapshot.draining)
    for cid, pkt in sorted(live_bufs.items()):
        lch = live_ch_map.get(cid)
        dslot = pkt.dest_slot or (lch.dest_slot if lch is not None else "")
        dext = pkt.dest_is_external or (lch.dest_is_external if lch is not None else False) or (pkt.dest_id in cand_rec_map)
        dimm = pkt.immutable_old or (lch.immutable_old if lch is not None else False)
        pkt_full = InFlightPacket(pkt.channel_id, pkt.source_id, pkt.dest_id, pkt.arrival_tick, pkt.value, pkt.emitted_version, dslot, dext, dimm)
        cch = cand_ch_map.get(cid)
        if cch is not None and cch.delay == 1 and cch.source_id == pkt.source_id and cch.dest_id == pkt.dest_id:
            handoff_bufs.append(pkt_full)
        elif pkt.arrival_tick >= live.snapshot.tick_idx:
            if (dext and pkt.dest_id not in cand_rec_map) or ((not dext) and pkt.dest_id not in cand_sched_set):
                return CommitOutcome("Rejected", f"GATE3_DROPPED_INFLIGHT_DEST:{cid}:{pkt.dest_id}", v0)
            handoff_drain.append(pkt_full)
    combos = list(itertools.product(*(x[1] for x in compat_per_node)))
    if len(combos) > 1:
        def _snap_key(s: Snapshot) -> Any:
            return (
                s.buckets,
                s.focus,
                tuple((p.channel_id, p.dest_id, p.dest_slot, p.arrival_tick - s.tick_idx, repr(p.value)) for p in s.buffers),
                tuple((p.channel_id, p.dest_id, p.dest_slot, p.arrival_tick - s.tick_idx, repr(p.value)) for p in s.draining),
            )
        snaps = [
            Snapshot(
                version=cand_g.version,
                tick_idx=live.snapshot.tick_idx,
                live_step_seq=live.snapshot.live_step_seq,
                buckets=tuple((compat_per_node[i][0], cb[i]) for i in range(len(compat_per_node))),
                focus=cand_focus_t,
                buffers=tuple(sorted(handoff_bufs, key=lambda x: x.channel_id)),
                draining=tuple(handoff_drain),
            )
            for cb in combos
        ]
        queue: List[Tuple[Snapshot, ...]] = [tuple(snaps)]
        visited: Set[Any] = {tuple(_snap_key(si) for si in snaps)}
        probe_frames = frames[:24]
        while queue:
            if len(visited) > 512:
                return CommitOutcome("Rejected", "GATE3_HANDOFF_UNPROVEN_BUDGET", v0)
            tup = queue.pop(0)
            for fr in probe_frames:
                outs, nxts = [], []
                for si in tup:
                    r = step_graph(cand_g, si, fr)
                    outs.append((tuple(sorted(r.slot_deliveries.items())), r.receiver_overloads))
                    nxts.append(r.snapshot_next)
                if len(set(outs)) > 1:
                    return CommitOutcome("Rejected", "GATE3_AMBIGUOUS_HANDOFF", v0)
                nkey = tuple(_snap_key(si) for si in nxts)
                if nkey not in visited:
                    visited.add(nkey)
                    queue.append(tuple(nxts))
    chosen = tuple((compat_per_node[i][0], combos[0][i]) for i in range(len(compat_per_node)))
    fin_snap = Snapshot(
        version=cand_g.version,
        tick_idx=live.snapshot.tick_idx,
        live_step_seq=live.snapshot.live_step_seq,
        buckets=chosen,
        focus=cand_focus_t,
        buffers=tuple(sorted(handoff_bufs, key=lambda x: x.channel_id)),
        draining=tuple(handoff_drain),
    )
    live.graph = cand_g
    live.snapshot = fin_snap
    live.consumed_tokens.add(proposal.commit_token)
    live.compatible_buckets = {nid: bks for nid, bks in compat_per_node}
    for tc in proposal.old_contracts:
        if tc.immutable_old and tc.contract_id not in live.immutable_digests:
            live.immutable_digests[tc.contract_id] = _contract_digest(tc)
    if proposal.old_contracts:
        live.old_contracts = tuple(tc for tc in old_map.values() if not tc.contract_id.startswith("drain_"))
    if proposal.edit_kind == "rewire_principal":
        for eid, old_p, new_p in switched_ents:
            live.switch_history.append(SwitchRecord(eid, live.snapshot.tick_idx, old_p, new_p, proposal.regime_sig, sw_dig))
    return CommitOutcome("Committed", "OK", cand_g.version, fin_snap)
