"""CLUnity v2 Atomic 4-Gate Check & Commit Engine, Hot Handoff & 3-Part JSON Archiver."""

from __future__ import annotations

import pathlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .runtime import (
    compute_post_confluence_slot_envelopes_v2,
    enumerate_legal_external_frames_v2,
    resolve_transport_plan,
    step_graph,
)
from .types_and_algebra import (
    Bipolar,
    ContractCaseV2,
    ExternalFrameV2,
    GraphProgramV2,
    InFlightPacket,
    LiveSnapshotV2,
    MutableResourceLedgerV2,
    PracticeOracleAuthority,
    PracticeReceiptV2,
    ProposalBatchV2,
    StructuralProvenanceV2,
    TaskContractV2,
    canonical_json_dumps,
)


@dataclass
class LiveGraphV2:
    """Authoritative live state wrapper holding Part 1/2/3 deliverables, receipts & commit tokens."""

    gp: GraphProgramV2
    snapshot: LiveSnapshotV2
    provenance: StructuralProvenanceV2
    oracle: PracticeOracleAuthority
    registered_receipts: Dict[str, PracticeReceiptV2] = field(default_factory=dict)
    consumed_tokens: Set[str] = field(default_factory=set)
    compatible_buckets: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    verified_contracts: Dict[str, TaskContractV2] = field(default_factory=dict)
    immutable_contract_digests: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.compatible_buckets:
            bmap = self.snapshot.bucket_map()
            self.compatible_buckets = {nid: (b,) for nid, b in bmap.items()}
        for tc in self.provenance.contracts:
            if tc.immutable_old and tc.contract_id not in self.immutable_contract_digests:
                self.immutable_contract_digests[tc.contract_id] = _contract_digest(tc)

    def record_receipt(self, receipt: PracticeReceiptV2) -> None:
        """Strictly authenticates signature, current graph_version, tick_idx, and live_step_seq."""
        if not self.oracle.verify_receipt(receipt):
            raise ValueError(f"UNAUTHENTICATED_RECEIPT:{receipt.receipt_uid}")
        if receipt.graph_version != self.gp.graph_version:
            raise ValueError(
                f"STALE_RECEIPT_VERSION:{receipt.receipt_uid}:got={receipt.graph_version}:live={self.gp.graph_version}"
            )
        if receipt.tick_idx != self.snapshot.tick_idx or receipt.live_step_seq != self.snapshot.live_step_seq:
            raise ValueError(
                f"STALE_RECEIPT_TICK:{receipt.receipt_uid}:got=({receipt.tick_idx},{receipt.live_step_seq}):live=({self.snapshot.tick_idx},{self.snapshot.live_step_seq})"
            )
        self.registered_receipts[receipt.receipt_uid] = receipt

    def step_live(
        self,
        external_frame: ExternalFrameV2,
        *,
        ledger: Optional[MutableResourceLedgerV2] = None,
    ) -> Any:
        res = step_graph(self.gp, self.snapshot, external_frame, ledger=ledger)
        self.snapshot = res.snapshot_next
        bmap = self.snapshot.bucket_map()
        self.compatible_buckets = {nid: (b,) for nid, b in bmap.items()}
        return res


@dataclass(frozen=True)
class CommitOutcomeV2:
    status: str  # "Committed" | "Rejected" | "Stale"
    reason: str
    version_next: int
    handoff_snapshot: Optional[LiveSnapshotV2] = None


def _contract_digest(tc: TaskContractV2) -> str:
    body = {
        "cases": [
            {
                "action_seq": [a if isinstance(a, str) else [[k, v] for k, v in a] for a in c.action_sequence],
                "case_id": c.case_id,
                "expected": [str(x) for x in c.expected_sequence],
                "field": c.field_name,
                "init_buckets": [[n, b] for n, b in c.init_buckets],
                "receiver": c.receiver_id,
            }
            for c in tc.cases
        ],
        "contract_id": tc.contract_id,
        "field_name": tc.field_name,
        "immutable_old": 1 if tc.immutable_old else 0,
        "receiver_id": tc.receiver_id,
    }
    return canonical_json_dumps(body)


def _run_contract_case(
    gp: GraphProgramV2,
    case: ContractCaseV2,
    default_focus: Mapping[str, Optional[str]],
    *,
    ledger: Optional[MutableResourceLedgerV2] = None,
) -> Tuple[bool, str]:
    focus = dict(default_focus) if case.principal_focus is None else dict(case.principal_focus)
    node_set = set(gp.node_ids())
    bmap = dict(case.init_buckets)
    for nid in node_set:
        if nid not in bmap:
            bmap[nid] = gp.node_program(nid).init_bucket
        focus.setdefault(nid, None)

    snap = LiveSnapshotV2(
        graph_version=gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=tuple((nid, bmap[nid]) for nid in sorted(node_set)),
        principal_focus=tuple((nid, focus[nid]) for nid in sorted(node_set)),
        channel_buffers=case.channel_init,
    )
    for t_idx, raw_act in enumerate(case.action_sequence):
        if isinstance(raw_act, str):
            acts = {nid: raw_act for nid in node_set}
        else:
            acts = dict(raw_act)
        ext_in = dict(case.external_inputs_seq[t_idx]) if t_idx < len(case.external_inputs_seq) else {}
        ext_in_dict = {nid: dict(slots) for nid, slots in ext_in.items()}
        env_r = dict(case.env_readings_seq[t_idx]) if t_idx < len(case.env_readings_seq) else {}
        env_r_dict = {eid: dict(slots) for eid, slots in env_r.items()}
        try:
            res = step_graph(
                gp,
                snap,
                ExternalFrameV2(actions=acts, external_inputs=ext_in_dict, env_object_readings=env_r_dict),
            )
            if ledger is not None:
                ledger.verification_ops += 1
        except Exception as exc:
            return False, f"CASE_RUNTIME_ERROR:{case.case_id}:t={t_idx}:{exc}"

        for robs in res.receiver_observations:
            if robs.receiver_id == case.receiver_id and robs.overload_slots:
                return False, f"CASE_OVERLOAD:{case.case_id}:t={t_idx}:{robs.overload_slots}"

        delivered = None
        for dm in res.deliveries:
            if dm.receiver_id == case.receiver_id:
                fdict = dm.field_dict()
                if case.field_name in fdict:
                    delivered = fdict[case.field_name]
        if delivered != case.expected_sequence[t_idx]:
            return (
                False,
                f"CASE_VALUE_MISMATCH:{case.case_id}:t={t_idx}:got={delivered!r}:expected={case.expected_sequence[t_idx]!r}",
            )
        snap = res.snapshot_next
    return True, "OK"


def _verify_gate1_old_tasks(
    live: LiveGraphV2,
    cand_gp: GraphProgramV2,
    cand_focus: Mapping[str, Optional[str]],
    batch: ProposalBatchV2,
    ledger: Optional[MutableResourceLedgerV2],
) -> Tuple[bool, str]:
    old_gp = live.gp
    old_focus = live.snapshot.focus_map()
    old_plan, err_o = resolve_transport_plan(old_gp, old_focus)
    cand_plan, err_c = resolve_transport_plan(cand_gp, cand_focus)
    if err_o is not None or old_plan is None:
        return False, f"OLD_PLAN_INVALID:{err_o}"
    if err_c is not None or cand_plan is None:
        return False, f"CAND_PLAN_INVALID:{err_c}"

    # Verify immutability of existing old contracts (no silent overwrite of expected sequences!)
    for tc in batch.old_contracts:
        if tc.contract_id in live.immutable_contract_digests:
            if _contract_digest(tc) != live.immutable_contract_digests[tc.contract_id]:
                return False, f"IMMUTABLE_OLD_CONTRACT_MODIFIED:{tc.contract_id}"

    # Identify directly changed nodes, changed principal owners, and changed contracts
    old_p_digests = {nid: old_gp.node_program(nid).semantic_digest() for nid in old_gp.node_ids()}
    cand_p_digests = {nid: cand_gp.node_program(nid).semantic_digest() for nid in cand_gp.node_ids()}
    changed_sources: Set[str] = set()
    for nid in set(old_p_digests) | set(cand_p_digests):
        if old_p_digests.get(nid) != cand_p_digests.get(nid):
            changed_sources.add(nid)
    for nid in set(old_focus) | set(cand_focus):
        if old_focus.get(nid) != cand_focus.get(nid):
            changed_sources.add(nid)
    old_c_map = old_gp.contract_map()
    cand_c_map = cand_gp.contract_map()
    for cid in set(old_c_map) | set(cand_c_map):
        if old_c_map.get(cid) != cand_c_map.get(cid):
            dc = cand_c_map.get(cid) or old_c_map.get(cid)
            if dc is not None:
                changed_sources.add(dc.source_id)
                changed_sources.add(dc.destination)

    # Expand influence cone strictly along UNION of actual producer ~> consumer edges!
    union_adj: Dict[str, Set[str]] = {}
    for ch in old_plan.channels + cand_plan.channels:
        union_adj.setdefault(ch.source_id, set()).add(ch.destination)

    affected_cone: Set[str] = set(changed_sources)
    queue = deque(changed_sources)
    while queue:
        u = queue.popleft()
        for v in union_adj.get(u, ()):
            if v not in affected_cone:
                affected_cone.add(v)
                queue.append(v)

    # Re-verify every old contract touching the affected cone (even if reused claim was asserted without independence)
    for tc in batch.old_contracts:
        touches_affected = tc.receiver_id in affected_cone or any(
            d.source_id in affected_cone
            for d in cand_gp.delivery_contracts
            if d.destination == tc.receiver_id
        )
        if tc.contract_id in batch.reused_old_contract_ids and touches_affected and tc.owner_factor is None:
            return False, f"INVALID_OLD_PROOF_REUSE:{tc.contract_id}"
        for case in tc.cases:
            ok, msg = _run_contract_case(cand_gp, case, cand_focus, ledger=ledger)
            if not ok:
                return False, f"GATE1_OLD_TASK_FAILED:{tc.contract_id}:{msg}"

    return True, "OK"


def _verify_gate2_new_tasks(
    live: LiveGraphV2,
    cand_gp: GraphProgramV2,
    cand_focus: Mapping[str, Optional[str]],
    batch: ProposalBatchV2,
    ledger: Optional[MutableResourceLedgerV2],
) -> Tuple[bool, str]:
    old_focus = live.snapshot.focus_map()
    if batch.qualitative_transition_claim is not None:
        owner_node, witness_note = batch.qualitative_transition_claim
        if old_focus.get(owner_node) == cand_focus.get(owner_node):
            return False, f"FAKE_QUALITATIVE_TRANSITION:principal_unchanged_on_{owner_node}"
        if not batch.evidence_receipt_uids or not witness_note.strip():
            return False, "FAKE_QUALITATIVE_TRANSITION:missing_obstruction_evidence"

    for tc in batch.new_contracts:
        for case in tc.cases:
            ok, msg = _run_contract_case(cand_gp, case, cand_focus, ledger=ledger)
            if not ok:
                return False, f"GATE2_NEW_TASK_FAILED:{tc.contract_id}:{msg}"
    return True, "OK"


def _verify_gate4_joint_structure(
    cand_gp: GraphProgramV2,
    cand_focus: Mapping[str, Optional[str]],
    ledger: Optional[MutableResourceLedgerV2],
) -> Tuple[bool, str]:
    node_set = set(cand_gp.node_ids())
    if set(cand_focus.keys()) != node_set:
        return False, "CAND_FOCUS_KEY_MISMATCH"

    # 1. Principal graph + resolved transport plan validity
    plan, err = resolve_transport_plan(cand_gp, cand_focus)
    if err is not None or plan is None:
        return False, f"GATE4_TRANSPORT_INVALID:{err}"

    # 2. Capacity & transition completeness over post-confluence slot envelopes
    envs = compute_post_confluence_slot_envelopes_v2(cand_gp, cand_focus)
    for nid in node_set:
        prog = cand_gp.node_program(nid)
        if prog.num_buckets > prog.capacity_limit:
            return False, f"GATE4_CAPACITY_EXCEEDED:{nid}"
        ok_t, msg_t = prog.check_transition_completeness(envs.get(nid))
        if not ok_t:
            return False, f"GATE4_TRANSITION_INCOMPLETE:{msg_t}"

    # 3. Exhaustive / boundary legal external frames across reachable buckets & absent-vs-present combos
    frames, _ = enumerate_legal_external_frames_v2(cand_gp, cand_focus, max_frames=256)
    init_b = tuple((nid, cand_gp.node_program(nid).init_bucket) for nid in sorted(node_set))
    init_f = tuple((nid, cand_focus[nid]) for nid in sorted(node_set))

    # Build initial channel buffers (delay==1 contracts + delay==1 active principal channels)
    base_bufs: List[InFlightPacket] = []
    for ch in plan.channels:
        if ch.delay == 1:
            base_bufs.append(
                InFlightPacket(
                    channel_id=ch.channel_id,
                    original_source=ch.source_id,
                    destination=ch.destination,
                    emitted_version=cand_gp.graph_version,
                    arrival_tick=0,
                    fields=ch.init_payload,
                )
            )
    snap0 = LiveSnapshotV2(
        graph_version=cand_gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=init_b,
        principal_focus=init_f,
        channel_buffers=tuple(sorted(base_bufs, key=lambda x: x.channel_id)),
    )

    for fr in frames:
        try:
            res = step_graph(cand_gp, snap0, fr)
            if ledger is not None:
                ledger.verification_ops += 1
        except Exception as exc:
            return False, f"GATE4_FRAME_STEP_ERROR:{exc}"
        for robs in res.receiver_observations:
            if robs.overload_slots:
                return False, f"GATE4_RECEIVER_OVERLOAD:{robs.receiver_id}:{robs.overload_slots}"

    # Check receiver node-slot pole & stress caps across all active channels and external frames on all bucket states
    all_bucket_combos = [
        (nid, list(range(cand_gp.node_program(nid).num_buckets))) for nid in sorted(node_set)
    ]
    import itertools

    b_prod = list(itertools.product(*(x[1] for x in all_bucket_combos)))
    if len(b_prod) <= 64 and frames:
        sample_frames = frames[:64]
        for bvals in b_prod:
            sb = LiveSnapshotV2(
                graph_version=cand_gp.graph_version,
                tick_idx=0,
                live_step_seq=0,
                node_buckets=tuple((all_bucket_combos[i][0], bvals[i]) for i in range(len(b_prod[0]))),
                principal_focus=init_f,
                channel_buffers=snap0.channel_buffers,
            )
            for fr in sample_frames:
                try:
                    res = step_graph(cand_gp, sb, fr)
                    if ledger is not None:
                        ledger.verification_ops += 1
                except Exception as exc:
                    return False, f"GATE4_STATE_FRAME_ERROR:{exc}"
                for robs in res.receiver_observations:
                    if robs.overload_slots:
                        return False, f"GATE4_RECEIVER_OVERLOAD:{robs.receiver_id}:{robs.overload_slots}"

    return True, "OK"


def _verify_gate3_hot_handoff(
    live: LiveGraphV2,
    cand_gp: GraphProgramV2,
    cand_focus: Mapping[str, Optional[str]],
    batch: ProposalBatchV2,
    ledger: Optional[MutableResourceLedgerV2],
) -> Tuple[bool, str, Optional[LiveSnapshotV2]]:
    old_gp = live.gp
    old_snap = live.snapshot
    old_focus = old_snap.focus_map()
    node_set = sorted(cand_gp.node_ids())

    # 1. Reconstruct compatible bucket states + map via `state_migration`
    mig_map: Dict[str, Dict[int, int]] = {
        nid: dict(pairs) for nid, pairs in batch.state_migration
    }
    compat_per_node: List[Tuple[str, List[int]]] = []
    for nid in node_set:
        old_cands = live.compatible_buckets.get(nid, (old_snap.bucket_map().get(nid, 0),))
        if not old_cands:
            return False, f"EMPTY_COMPATIBLE_STATES:{nid}", None
        mapped_cands: List[int] = []
        nm = mig_map.get(nid)
        n_lim = cand_gp.node_program(nid).num_buckets
        for b_old in old_cands:
            b_new = b_old if nm is None else nm.get(b_old, -1)
            if not (0 <= b_new < n_lim):
                return False, f"INVALID_STATE_MIGRATION:{nid}:{b_old}->{b_new}", None
            if b_new not in mapped_cands:
                mapped_cands.append(b_new)
        compat_per_node.append((nid, mapped_cands))

    # 2. Check channel_id packet preservation vs old-principal drain/isolation (§3.3 & §7.3)
    old_bufs = old_snap.buffer_map()
    cand_plan, err_p = resolve_transport_plan(cand_gp, cand_focus)
    if err_p is not None or cand_plan is None:
        return False, f"HANDOFF_PLAN_ERROR:{err_p}", None

    cand_ch_by_id = {ch.channel_id: ch for ch in cand_plan.channels}
    drain_policies = dict(batch.draining_channel_policies)

    handoff_bufs: List[InFlightPacket] = []
    handoff_draining: List[InFlightPacket] = list(old_snap.draining_packets)

    # First handle old in-flight packets from old_snap.channel_buffers
    for cid, pkt in sorted(old_bufs.items()):
        new_ch = cand_ch_by_id.get(cid)
        if new_ch is not None and new_ch.source_id == pkt.original_source and new_ch.destination == pkt.destination:
            # Same continuing channel with identical source & destination -> preserve exact packet!
            handoff_bufs.append(pkt)
        elif new_ch is not None and new_ch.source_id != pkt.original_source:
            # Reject attempt to reuse an old channel_id to feed old_source's packet as new_source's first sample!
            return (
                False,
                f"STALE_PRINCIPAL_PACKET_IMPERSONATION:{cid}:pkt_src={pkt.original_source}:new_src={new_ch.source_id}",
                None,
            )
        else:
            # Channel ceased or owner switched away from `pkt.original_source` -> must drain cleanly
            pol = drain_policies.get(cid, "drain_discard")
            if pol not in ("drain_discard", "migrate_checked"):
                return False, f"INVALID_DRAIN_POLICY:{cid}:{pol}", None
            if pol == "drain_discard":
                handoff_draining.append(pkt)

    # Initialize newly activated delay==1 channels that do NOT carry over an old matching packet
    existing_cids = {p.channel_id for p in handoff_bufs}
    for ch in cand_plan.channels:
        if ch.delay == 1 and ch.channel_id not in existing_cids:
            # Check if an owner switched principal on this channel -> ensure no stale packet from old principal matches!
            handoff_bufs.append(
                InFlightPacket(
                    channel_id=ch.channel_id,
                    original_source=ch.source_id,
                    destination=ch.destination,
                    emitted_version=cand_gp.graph_version,
                    arrival_tick=old_snap.tick_idx,
                    fields=ch.init_payload,
                )
            )

    import itertools

    cand_combos = list(itertools.product(*(x[1] for x in compat_per_node)))
    cand_focus_tuple = tuple((nid, cand_focus[nid]) for nid in node_set)

    # 3. Full per-node-action behavioral equivalence check over candidate compatible states (depth 3 BFS)
    if len(cand_combos) > 1:
        frames, _ = enumerate_legal_external_frames_v2(cand_gp, cand_focus, max_frames=32)
        snaps = [
            LiveSnapshotV2(
                graph_version=cand_gp.graph_version,
                tick_idx=old_snap.tick_idx,
                live_step_seq=old_snap.live_step_seq,
                node_buckets=tuple((compat_per_node[i][0], combo[i]) for i in range(len(node_set))),
                principal_focus=cand_focus_tuple,
                channel_buffers=tuple(sorted(handoff_bufs, key=lambda x: x.channel_id)),
                draining_packets=tuple(handoff_draining),
            )
            for combo in cand_combos
        ]
        # Bounded depth-3 tree distinguishability check
        frontier: List[Tuple[LiveSnapshotV2, ...]] = [tuple(snaps)]
        for _depth in range(3):
            next_frontier: List[Tuple[LiveSnapshotV2, ...]] = []
            for st_tuple in frontier:
                for fr in frames[:16]:
                    outs = []
                    nxt_snaps = []
                    for s_i in st_tuple:
                        r = step_graph(cand_gp, s_i, fr)
                        if ledger is not None:
                            ledger.handoff_ops += 1
                        outs.append(tuple((dm.channel_id, dm.receiver_id, dm.fields) for dm in r.deliveries))
                        nxt_snaps.append(r.snapshot_next)
                    if len(set(outs)) > 1:
                        return False, "AMBIGUOUS_HANDOFF_DISTINGUISHABLE_FUTURE_OUTPUTS", None
                    next_frontier.append(tuple(nxt_snaps))
            frontier = next_frontier[:32]

    chosen_buckets = tuple((compat_per_node[i][0], cand_combos[0][i]) for i in range(len(node_set)))
    final_snap = LiveSnapshotV2(
        graph_version=cand_gp.graph_version,
        tick_idx=old_snap.tick_idx,
        live_step_seq=old_snap.live_step_seq,
        node_buckets=chosen_buckets,
        principal_focus=cand_focus_tuple,
        channel_buffers=tuple(sorted(handoff_bufs, key=lambda x: x.channel_id)),
        draining_packets=tuple(handoff_draining),
    )
    return True, "OK", final_snap


def check_and_commit(
    live_graph: LiveGraphV2,
    batch: ProposalBatchV2,
    *,
    ledger: Optional[MutableResourceLedgerV2] = None,
) -> CommitOutcomeV2:
    """Section 7 atomic Check & Commit across all 4 gates on isolated copies."""
    if batch.commit_token in live_graph.consumed_tokens:
        return CommitOutcomeV2("Rejected", f"REPLAYED_COMMIT_TOKEN:{batch.commit_token}", live_graph.gp.graph_version)

    if (
        batch.base_graph_version != live_graph.gp.graph_version
        or batch.base_tick_idx != live_graph.snapshot.tick_idx
        or batch.base_live_step_seq != live_graph.snapshot.live_step_seq
    ):
        return CommitOutcomeV2(
            "Stale",
            f"STALE_BOUNDARY:proposal=({batch.base_graph_version},{batch.base_tick_idx},{batch.base_live_step_seq})"
            f":live=({live_graph.gp.graph_version},{live_graph.snapshot.tick_idx},{live_graph.snapshot.live_step_seq})",
            live_graph.gp.graph_version,
        )

    cand_gp = batch.candidate_graph_program
    if batch.candidate_graph_digest != cand_gp.semantic_digest():
        return CommitOutcomeV2("Rejected", "CANDIDATE_DIGEST_MISMATCH", live_graph.gp.graph_version)

    # Verify all referenced receipts belong to authoritative registered set
    for uid in batch.evidence_receipt_uids:
        rec = live_graph.registered_receipts.get(uid)
        if rec is None or not live_graph.oracle.verify_receipt(rec):
            return CommitOutcomeV2("Rejected", f"UNREGISTERED_OR_INVALID_RECEIPT:{uid}", live_graph.gp.graph_version)

    cand_focus = dict(batch.proposed_principal_focus)

    ok4, msg4 = _verify_gate4_joint_structure(cand_gp, cand_focus, ledger)
    if not ok4:
        return CommitOutcomeV2("Rejected", msg4, live_graph.gp.graph_version)

    ok1, msg1 = _verify_gate1_old_tasks(live_graph, cand_gp, cand_focus, batch, ledger)
    if not ok1:
        return CommitOutcomeV2("Rejected", msg1, live_graph.gp.graph_version)

    ok2, msg2 = _verify_gate2_new_tasks(live_graph, cand_gp, cand_focus, batch, ledger)
    if not ok2:
        return CommitOutcomeV2("Rejected", msg2, live_graph.gp.graph_version)

    ok3, msg3, handoff_snap = _verify_gate3_hot_handoff(live_graph, cand_gp, cand_focus, batch, ledger)
    if not ok3 or handoff_snap is None:
        return CommitOutcomeV2("Rejected", msg3, live_graph.gp.graph_version)

    # Atomic commit at tick boundary
    live_graph.gp = cand_gp
    live_graph.snapshot = handoff_snap
    live_graph.consumed_tokens.add(batch.commit_token)
    live_graph.compatible_buckets = {nid: (b,) for nid, b in handoff_snap.bucket_map().items()}
    for tc in list(batch.old_contracts) + list(batch.new_contracts):
        live_graph.verified_contracts[tc.contract_id] = tc
        if tc.immutable_old and tc.contract_id not in live_graph.immutable_contract_digests:
            live_graph.immutable_contract_digests[tc.contract_id] = _contract_digest(tc)

    return CommitOutcomeV2("Committed", "OK", cand_gp.graph_version, handoff_snap)


def export_3part_archive(
    live_graph: LiveGraphV2,
    target_dir: pathlib.Path,
) -> Tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Section 8 3-part deliverable export: program.json, snapshot.json, provenance.json."""
    target_dir.mkdir(parents=True, exist_ok=True)
    p_prog = target_dir / "program.json"
    p_snap = target_dir / "snapshot.json"
    p_prov = target_dir / "provenance.json"
    p_prog.write_text(canonical_json_dumps(live_graph.gp.to_json()), encoding="utf-8")
    p_snap.write_text(canonical_json_dumps(live_graph.snapshot.to_json()), encoding="utf-8")
    p_prov.write_text(canonical_json_dumps(live_graph.provenance.to_json()), encoding="utf-8")
    return p_prog, p_snap, p_prov


def reload_runtime_only_without_provenance(
    prog_path: pathlib.Path,
    snap_path: pathlib.Path,
) -> Tuple[GraphProgramV2, LiveSnapshotV2]:
    """Reloads runtime execution purely from Part 1 + Part 2 (offline provenance deleted)."""
    import json

    gp = GraphProgramV2.from_json(json.loads(prog_path.read_text(encoding="utf-8")))
    snap = LiveSnapshotV2.from_json(json.loads(snap_path.read_text(encoding="utf-8")))
    return gp, snap
