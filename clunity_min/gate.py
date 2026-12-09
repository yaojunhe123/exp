"""Unified Minimal CLUnity Check/Commit Engine (4 Atomic Verification Gates + In-Flight Pipe Drain)."""
from __future__ import annotations
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from .kernel import resolve_schedule_and_channels, step_graph
from .model import ABSENT, BIPOLAR_ZERO, Bipolar, ContractCase, Frame, Graph, InFlightPacket, OracleAuthority, Proposal, Receipt, Snapshot, TaskContract, canonical_sha256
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
    for nid in nids:
        focus.setdefault(nid, None)
    init_bufs = case.channel_init or tuple(
        InFlightPacket(ch.channel_id, ch.source_id, ch.dest_id, 0, ch.init_value, graph.version, ch.dest_slot, ch.dest_is_external, ch.immutable_old)
        for ch in graph.channels
        if ch.delay == 1 and ch.init_value is not None
    )
    snap = Snapshot(version=graph.version, tick_idx=0, live_step_seq=0, buckets=tuple((nid, bmap[nid]) for nid in nids), focus=tuple((nid, focus[nid]) for nid in nids), buffers=init_bufs)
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
    dest_bounds: Dict[Tuple[str, str], Tuple[int, int]] = {}
    for ch in channels:
        if ch.source_is_external and not ch.dest_is_external:
            dp = next((p for p in graph.node(ch.dest_id).input_ports if p.port_id == ch.dest_slot), None)
            if dp is not None:
                cur_lo, cur_hi = dest_bounds.get((ch.source_id, ch.source_field), (-8, 8))
                dest_bounds[(ch.source_id, ch.source_field)] = (max(cur_lo, dp.min_val), min(cur_hi, dp.max_val))
    seen_env: Set[Tuple[str, str]] = set()
    for ch in channels:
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
        focus=tuple((nid, cand_focus.get(nid)) for nid in sorted(cand_sched)),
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
    # Gate 3: Hot Handoff + In-Flight Packet Preservation + Distinguishable State Check
    mig_map = {nid: dict(pairs) for nid, pairs in proposal.state_migration}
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
    live_bufs = live.snapshot.buffer_map()
    live_ch_map = {ch.channel_id: ch for ch in live.graph.channels}
    cand_ch_map = {ch.channel_id: ch for ch in cand_channels}
    cand_rec_map = cand_g.receiver_map()
    cand_sched_set = set(cand_sched)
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
    cand_focus_t = tuple((nid, cand_focus.get(nid)) for nid in sorted(cand_sched))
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
    return CommitOutcome("Committed", "OK", cand_g.version, fin_snap)
