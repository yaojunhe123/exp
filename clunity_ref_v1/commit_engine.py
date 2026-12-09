"""CLUnity Reference Implementation v1 — Hardened LiveGraph, 4-Gate `check_and_commit`, and 3-Part JSON Persistence.

Stage-1 Hardened Guarantees (Sections 1, 7, 8):
- Immutable old contracts can NEVER be overwritten by a same-ID `new_contract` (`CONTRACT_ID_COLLISION_FORBIDDEN`).
- Existing `ReceiverSpec` capacities/slots can NEVER be weakened or tampered with by a proposal (`RECEIVER_SPEC_TAMPERED`).
- Multi-proposal batches reject conflicting `program_id` definitions (`BATCH_CONFLICTING_PROGRAM_ID`) and
  overlapping `target_nodes`, merging all `delayed_migration` entries cleanly.
- Gate 4 verifies:
  * single active out-edge (`deg^+ <= 1`), capacities, port/field validity,
  * multi-sender scalar slot collision rejection (`SCALAR_SLOT_MULTI_SENDER_COLLISION`),
  * upstream-exceeds-downstream-port-domain rejection (`UPSTREAM_EXCEEDS_PORT_DOMAIN`),
  * replay-verification of every `CertifiedZeroTickCycle` (never trusts boolean flags blindly!),
  * `delay == 1` `initial_delayed_fields` pole-wise load check (`INITIAL_DELAYED_OVERLOAD`),
  * pole-wise multi-sender summation over ALL optional-port presence/absence corners BEFORE stress/pole caps.
- Gate 3 (Hot Handoff):
  * Includes BOTH node buckets AND pending `delayed_buffers` in handoff state `(node_buckets, delayed_buffers)`.
  * Verifies pending live delayed deliveries are preserved (never silently dropped or corrupted).
  * When `active_mismatch_targets` is non-empty, expands compatible set to full concrete domain filtered
    strictly by engine-authenticated receipts (never trusts a corrupted old bucket fiber!).
  * Cross-checks `state_migration_map` against candidate provenance (blocks lying migration maps).
  * When multiple mapped handoff states `(buckets, delayed)` differ, performs bounded **BFS pair-state
    successor exploration** across ALL legal actions and legal external inputs (`handoff_equiv_budget`):
    - Proven equivalent iff BFS closes with 0 distinguishing outputs;
    - Rejects with concrete trace witness if distinguishable at ANY depth (including depth 3+!);
    - Rejects conservatively (`HANDOFF_EQUIV_BUDGET_EXHAUSTED_NEED_OBSERVATION`) if budget runs out.
"""

from __future__ import annotations

import itertools
import json
import pathlib
from collections import deque
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .runtime import compute_zero_tick_schedule, enumerate_legal_external_frames, step_graph, verify_fixed_point_cert
from .types_and_algebra import (
    ABSENT,
    BIPOLAR_ZERO,
    Binding,
    Bipolar,
    CertifiedZeroTickCycle,
    CommitResult,
    Committed,
    ContractCase,
    ExternalFrame,
    GraphProgram,
    LiveSnapshot,
    NodeProgram,
    PortSpec,
    PracticeRecord,
    Proposal,
    ReceiptAuthority,
    ReceiverSpec,
    Rejected,
    ResourceLedger,
    Stale,
    StructuralProvenance,
    TaskContract,
    assert_no_floats,
    canonical_json_dumps,
    encode_payload_val,
    make_initial_snapshot,
)


# ---------------------------------------------------------------------------
# LiveGraph Container (All 5 Authorities Held with Strict Separation)
# ---------------------------------------------------------------------------

class LiveGraph:
    """Authoritative live runtime host separating compiled program, snapshot, provenance, and receipts."""

    def __init__(
        self,
        graph_program: GraphProgram,
        provenance: StructuralProvenance,
        *,
        initial_snapshot: Optional[LiveSnapshot] = None,
        contracts: Sequence[TaskContract] = (),
        secret_seed: str = "clunity_ref_v1_authority",
    ) -> None:
        self.graph_program: GraphProgram = graph_program
        self.snapshot: LiveSnapshot = (
            make_initial_snapshot(graph_program) if initial_snapshot is None else initial_snapshot
        )
        self.provenance: StructuralProvenance = provenance
        self.contracts: List[TaskContract] = list(contracts)
        self.receipt_authority: ReceiptAuthority = ReceiptAuthority(secret_seed=secret_seed)
        self.ledger: ResourceLedger = ResourceLedger()
        self.ledger.snapshot_graph_footprint(graph_program)
        self.public_history: List[Dict[str, Any]] = []
        self.active_mismatch_targets: Set[str] = set()
        self._delivery_oracle: Optional[Callable[[int, ExternalFrame, Dict[str, Dict[str, Any]]], Tuple[bool, Any]]] = None

    def register_delivery_oracle(
        self,
        oracle_fn: Callable[[int, ExternalFrame, Dict[str, Dict[str, Any]]], Tuple[bool, Any]],
    ) -> None:
        self._delivery_oracle = oracle_fn

    def step_live(self, external_frame: ExternalFrame) -> Tuple[Any, Optional[PracticeRecord]]:
        """Executes one live network clock tick, publishes `snapshot_next`, and records public receipt."""
        res = step_graph(self.graph_program, self.snapshot, external_frame, ledger=self.ledger)
        rec_slots = {r.receiver_id: r.slot_dict() for r in res.receiver_observations}
        rec_overloads = {r.receiver_id: r.overload_slots for r in res.receiver_observations}

        prev_tick = self.snapshot.tick_idx
        self.snapshot = res.snapshot_next

        receipt: Optional[PracticeRecord] = None
        if self._delivery_oracle is not None:
            ok, target_obs = self._delivery_oracle(prev_tick, external_frame, rec_slots)
            any_overload = any(bool(ov) for ov in rec_overloads.values())
            final_ok = bool(ok) and not any_overload
            receipt = self.receipt_authority.issue(
                graph_version=self.graph_program.graph_version,
                tick_idx=self.snapshot.tick_idx,
                live_step_seq=self.snapshot.live_step_seq,
                target_id=",".join(sorted(rec_slots.keys())),
                request_kind="LIVE_DELIVERY",
                request_payload={"actions": dict(external_frame.actions)},
                source_id="ENV_DELIVERY_ORACLE",
                observed_value=target_obs,
                delivery_ok=final_ok,
                actual_cost_ops=1,
                feedback_scalars=1,
                feedback_bits=32,
            )
            self.ledger.external_calls += 1
            self.ledger.feedback_scalars += receipt.feedback_scalars
            self.ledger.feedback_bits += receipt.feedback_bits
            self.ledger.feedback_traffic_bits += receipt.feedback_bits
            if not final_ok:
                self.active_mismatch_targets.update(rec_slots.keys())

        self.public_history.append(
            {
                "actions": dict(external_frame.actions),
                "deliveries": {
                    rid: {k: encode_payload_val(v) for k, v in slots.items()}
                    for rid, slots in sorted(rec_slots.items())
                },
                "graph_version": self.graph_program.graph_version,
                "live_step_seq": self.snapshot.live_step_seq,
                "overloads": {rid: list(ov) for rid, ov in sorted(rec_overloads.items())},
                "receipt_uid": None if receipt is None else receipt.receipt_uid,
                "tick_idx": self.snapshot.tick_idx,
            }
        )
        return res, receipt

    def execute_billed_probe(
        self,
        *,
        probe_oracle_fn: Callable[[Mapping[str, Any]], Tuple[Any, int, int]],
        target_id: str,
        request_payload: Mapping[str, Any],
        request_kind: str = "PROBE",
        probe_cost_ops: int = 1,
        is_rejected_or_pending: bool = False,
    ) -> PracticeRecord:
        """Executes a billed environment probe and issues an authenticated PracticeRecord."""
        obs_val, fb_scalars, fb_bits = probe_oracle_fn(request_payload)
        rec = self.receipt_authority.issue(
            graph_version=self.graph_program.graph_version,
            tick_idx=self.snapshot.tick_idx,
            live_step_seq=self.snapshot.live_step_seq,
            target_id=target_id,
            request_kind=request_kind,
            request_payload=request_payload,
            source_id="ENV_PROBE_ORACLE",
            observed_value=obs_val,
            delivery_ok=True,
            actual_cost_ops=probe_cost_ops,
            feedback_scalars=fb_scalars,
            feedback_bits=fb_bits,
        )
        self.ledger.external_calls += 1
        self.ledger.feedback_scalars += fb_scalars
        self.ledger.feedback_bits += fb_bits
        self.ledger.feedback_traffic_bits += fb_bits
        if is_rejected_or_pending:
            self.ledger.rejected_or_pending_probe_ops += probe_cost_ops
        self.public_history.append({"probe_receipt": rec.public_view()})
        return rec

    def save_deliverables(self, out_dir: Union[str, pathlib.Path]) -> Dict[str, str]:
        """Saves the 3 independent canonical integer JSON deliverables (Section 8)."""
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        prog_path = out / "program.json"
        snap_path = out / "snapshot.json"
        prov_path = out / "provenance_and_receipts.json"

        prog_obj = self.graph_program.to_json()
        snap_obj = self.snapshot.to_json()
        prov_obj = {
            "ledger": self.ledger.to_json(),
            "provenance": self.provenance.to_json(),
            "receipts": [r.to_json() for r in self.receipt_authority.all_records()],
        }
        assert_no_floats(prog_obj)
        assert_no_floats(snap_obj)
        assert_no_floats(prov_obj)

        prog_path.write_text(canonical_json_dumps(prog_obj), encoding="utf-8")
        snap_path.write_text(canonical_json_dumps(snap_obj), encoding="utf-8")
        prov_path.write_text(canonical_json_dumps(prov_obj), encoding="utf-8")
        return {
            "program_json": str(prog_path),
            "snapshot_json": str(snap_path),
            "provenance_and_receipts_json": str(prov_path),
        }

    @staticmethod
    def load_runtime_only(
        program_path: Union[str, pathlib.Path],
        snapshot_path: Union[str, pathlib.Path],
    ) -> Tuple[GraphProgram, LiveSnapshot]:
        """Loads ONLY compiled program & snapshot (without provenance) and verifies digests & index domains."""
        p_data = json.loads(pathlib.Path(program_path).read_text(encoding="utf-8"))
        s_data = json.loads(pathlib.Path(snapshot_path).read_text(encoding="utf-8"))
        gp = GraphProgram.from_json(p_data)
        snap = LiveSnapshot.from_json(s_data)
        if snap.graph_version != gp.graph_version:
            raise ValueError(f"Snapshot version {snap.graph_version} != GraphProgram version {gp.graph_version}")
        bmap = snap.bucket_map()
        if set(bmap.keys()) != set(gp.node_ids()):
            raise ValueError("Snapshot node_buckets keys do not match GraphProgram node_ids")
        for nid, b in bmap.items():
            prog = gp.node_program(nid)
            if not (0 <= b < prog.num_buckets):
                raise ValueError(f"Snapshot bucket {b} out of range for node {nid!r}")
            ok_t, msg_t = prog.check_transition_completeness()
            if not ok_t:
                raise ValueError(f"Loaded program failed transition completeness: {msg_t}")
            binding = gp.binding_map()[nid]
            for cert in prog.fixed_point_certs:
                ok_c, msg_c = verify_fixed_point_cert(prog, binding, cert)
                if not ok_c:
                    raise ValueError(f"Loaded program failed fixed-point cert replay: {msg_c}")
        return gp, snap


# ---------------------------------------------------------------------------
# Internal Gate Helpers
# ---------------------------------------------------------------------------

def _verify_receivers_not_tampered(
    base_gp: GraphProgram,
    cand_gp: GraphProgram,
) -> Tuple[bool, str]:
    """Ensures proposals cannot weaken or tamper with existing environment ReceiverSpecs."""
    base_recs = base_gp.receiver_map()
    cand_recs = cand_gp.receiver_map()
    for rid, br in base_recs.items():
        if rid not in cand_recs:
            return False, f"RECEIVER_SPEC_REMOVED:{rid}"
        cr = cand_recs[rid]
        if cr != br:
            # Allow strictly adding a brand-new optional slot ONLY if all existing slots are byte-for-byte identical
            b_slots = br.slot_map()
            c_slots = cr.slot_map()
            for sid, bs in b_slots.items():
                if sid not in c_slots or c_slots[sid] != bs:
                    return False, f"RECEIVER_SPEC_TAMPERED:{rid}.{sid}"
    return True, "OK"


def _merge_proposal_batch(
    base_gp: GraphProgram,
    proposals: Sequence[Proposal],
    ledger: ResourceLedger,
) -> Tuple[Optional[GraphProgram], Optional[str]]:
    """Merges a batch of 1+ proposals onto `base_gp`, bumping `graph_version = base_version + 1`."""
    if not proposals:
        return None, "EMPTY_PROPOSAL_BATCH"

    version_next = base_gp.graph_version + 1
    if len(proposals) == 1:
        cand = proposals[0].candidate_graph
        ok_rec, msg_rec = _verify_receivers_not_tampered(base_gp, cand)
        if not ok_rec:
            return None, msg_rec
        if cand.graph_version != version_next:
            cand = GraphProgram(
                format_version=cand.format_version,
                graph_version=version_next,
                programs=cand.programs,
                node_to_program=cand.node_to_program,
                bindings=cand.bindings,
                receivers=cand.receivers,
                certified_cycles=cand.certified_cycles,
            )
        ledger.digest_ops += 1
        return cand, None

    # Multi-proposal batch merge: reject overlapping target_nodes & conflicting program_id bodies
    claimed_targets: Set[str] = set()
    claimed_progs: Dict[str, str] = {}  # pid -> semantic_digest
    for prop in proposals:
        ok_rec, msg_rec = _verify_receivers_not_tampered(base_gp, prop.candidate_graph)
        if not ok_rec:
            return None, msg_rec
        for tn in prop.target_nodes:
            if tn in claimed_targets:
                return None, f"BATCH_CONFLICTING_TARGET_NODE:{tn}"
            claimed_targets.add(tn)

    prog_map: Dict[str, NodeProgram] = base_gp.program_map()
    node_to_prog: Dict[str, str] = dict(base_gp.node_to_program)
    bindings: Dict[str, Optional[Binding]] = base_gp.binding_map()
    rec_map: Dict[str, ReceiverSpec] = base_gp.receiver_map()
    cert_cycles: Dict[str, CertifiedZeroTickCycle] = {c.component_id: c for c in base_gp.certified_cycles}

    for prop in proposals:
        cg = prop.candidate_graph
        cg_pmap = cg.program_map()
        cg_n2p = dict(cg.node_to_program)
        cg_bmap = cg.binding_map()
        cg_rmap = cg.receiver_map()
        base_nodes = set(base_gp.node_ids())
        new_nodes = set(cg.node_ids()) - base_nodes
        removed_nodes = set(prop.target_nodes) - set(cg.node_ids())
        for rn in removed_nodes:
            node_to_prog.pop(rn, None)
            bindings.pop(rn, None)
        for nid in sorted((set(prop.target_nodes) & set(cg.node_ids())) | new_nodes):
            pid = cg_n2p[nid]
            p_obj = cg_pmap[pid]
            p_dig = p_obj.semantic_digest()
            if pid in claimed_progs and claimed_progs[pid] != p_dig:
                return None, f"BATCH_CONFLICTING_PROGRAM_ID:{pid}"
            claimed_progs[pid] = p_dig
            prog_map[pid] = p_obj
            node_to_prog[nid] = pid
            bindings[nid] = cg_bmap[nid]
        for rid, rspec in cg_rmap.items():
            if rid not in rec_map:
                rec_map[rid] = rspec
        for c in cg.certified_cycles:
            cert_cycles[c.component_id] = c

    used_pids = set(node_to_prog.values())
    active_progs = tuple(prog_map[pid] for pid in sorted(used_pids))
    try:
        merged = GraphProgram(
            format_version=1,
            graph_version=version_next,
            programs=active_progs,
            node_to_program=tuple(sorted(node_to_prog.items())),
            bindings=tuple(sorted(bindings.items())),
            receivers=tuple(rec_map[rid] for rid in sorted(rec_map.keys())),
            certified_cycles=tuple(cert_cycles[cid] for cid in sorted(cert_cycles.keys())),
        )
    except Exception as exc:
        return None, f"BATCH_MERGE_INVALID_GRAPH:{exc}"
    ledger.digest_ops += len(proposals)
    return merged, None


def _run_contract_case(
    gp: GraphProgram,
    case: ContractCase,
    ledger: ResourceLedger,
) -> Tuple[bool, str]:
    """Executes one ContractCase on `gp` and verifies every tick's expected delivery and zero overload."""
    init_b = dict(case.init_buckets)
    if set(init_b.keys()) != set(gp.node_ids()):
        return False, f"CASE_INIT_NODE_MISMATCH:{case.case_id}:{sorted(init_b.keys())}!={sorted(gp.node_ids())}"
    snap = LiveSnapshot(
        graph_version=gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=tuple(sorted(init_b.items())),
        delayed_buffers=case.delayed_init,
    )
    for t_idx, act in enumerate(case.action_sequence):
        ext_in: Dict[str, Dict[str, Any]] = {}
        if t_idx < len(case.external_inputs_seq):
            for nid, slots in case.external_inputs_seq[t_idx]:
                ext_in[nid] = dict(slots)
        frame = ExternalFrame(actions={"*": act}, external_inputs=ext_in)
        try:
            res = step_graph(gp, snap, frame, ledger=ledger)
        except Exception as exc:
            return False, f"CASE_EXEC_ERROR:{case.case_id}:t={t_idx}:{exc}"
        ledger.verification_ops += 1
        rmap = {r.receiver_id: r for r in res.receiver_observations}
        if case.receiver_id not in rmap:
            return False, f"CASE_MISSING_RECEIVER:{case.case_id}:{case.receiver_id}"
        robs = rmap[case.receiver_id]
        if robs.overload_slots:
            return False, f"CASE_RECEIVER_OVERLOAD:{case.case_id}:t={t_idx}:{robs.overload_slots}"
        sdict = robs.slot_dict()
        actual = sdict.get(case.field_name, ABSENT)
        expected = case.expected_sequence[t_idx]
        if actual != expected:
            return (
                False,
                f"CASE_VALUE_MISMATCH:{case.case_id}:t={t_idx}:got={actual!r},expected={expected!r}",
            )
        snap = res.snapshot_next
    return True, "OK"


def _verify_gate4_joint_structure_and_envelopes(
    gp: GraphProgram,
    ledger: ResourceLedger,
) -> Tuple[bool, str]:
    """Gate 4: single out-edge, valid bindings/ports, scalar slot collision guard, cycle replay,
    capacities, initial delayed-buffer load check, and pole-wise multi-sender envelope check.
    """
    node_set = set(gp.node_ids())
    rec_map = gp.receiver_map()
    bmap = gp.binding_map()

    # 1. Node capacities, transition completeness, fixed-point cert replay, binding/port validity & scalar collision
    scalar_slot_senders: Dict[Tuple[str, str], List[str]] = {}
    for nid in sorted(node_set):
        prog = gp.node_program(nid)
        if prog.num_buckets > prog.capacity_limit:
            return False, f"CAPACITY_EXCEEDED:{nid}:{prog.num_buckets}>{prog.capacity_limit}"
        ok_t, msg_t = prog.check_transition_completeness()
        if not ok_t:
            return False, msg_t
        b = bmap[nid]
        if b is None:
            continue
        if b.delay not in (0, 1):
            return False, f"INVALID_DELAY:{nid}:{b.delay}"
        fmap = prog.output_field_map()
        if b.receiver_id in node_set:
            dst_slots = {p.port_id: p for p in gp.node_program(b.receiver_id).input_ports}
        elif b.receiver_id in rec_map:
            dst_slots = rec_map[b.receiver_id].slot_map()
        else:
            return False, f"UNKNOWN_RECEIVER:{nid}->{b.receiver_id}"
        for fr in b.field_routes:
            if fr.output_field not in fmap:
                return False, f"UNKNOWN_OUTPUT_FIELD:{nid}.{fr.output_field}"
            if fr.target_slot not in dst_slots:
                return False, f"UNKNOWN_TARGET_SLOT:{b.receiver_id}.{fr.target_slot}"
            if dst_slots[fr.target_slot].kind == "scalar":
                scalar_slot_senders.setdefault((b.receiver_id, fr.target_slot), []).append(nid)

    for (dst_id, slot_id), senders in sorted(scalar_slot_senders.items()):
        if len(senders) > 1:
            return False, f"SCALAR_SLOT_MULTI_SENDER_COLLISION:{dst_id}.{slot_id}:{senders}"

    # 1B. Replay-verify EVERY FixedPointCert on every active NodeProgram (supports shared multi-instance programs!)
    prog_to_nodes: Dict[str, List[str]] = {}
    for nid in sorted(node_set):
        prog_to_nodes.setdefault(gp.node_program(nid).program_id, []).append(nid)
    for pid, nids_using in sorted(prog_to_nodes.items()):
        prog = gp.program_map()[pid]
        for cert in prog.fixed_point_certs:
            matched_any = False
            last_err = f"INVALID_FIXED_POINT_CERT:{pid}"
            for nid in nids_using:
                ok_c, msg_c = verify_fixed_point_cert(prog, bmap[nid], cert)
                ledger.verification_ops += 1
                if ok_c:
                    matched_any = True
                    break
                last_err = msg_c
            if not matched_any:
                return False, last_err

    # 2. Zero-tick schedule & uncertified cycle rejection
    schedule, bad_cycle = compute_zero_tick_schedule(gp)
    if bad_cycle is not None:
        return False, f"UNCERTIFIED_ZERO_TICK_CYCLE:{bad_cycle}"

    # 2B. Replay-verify EVERY CertifiedZeroTickCycle across ALL member+upstream buckets AND ALL legal external
    # frames from the unified `enumerate_legal_external_frames(gp)` (per-node actions + legal external inputs!)
    if gp.certified_cycles:
        cyc_frames, cyc_frames_exhaustive = enumerate_legal_external_frames(gp)
        for cyc in gp.certified_cycles:
            if not cyc.verified_unique_convergence:
                return False, f"CYCLE_NOT_VERIFIED:{cyc.component_id}"
            relevant_nodes: Set[str] = set(cyc.member_nodes)
            changed = True
            while changed:
                changed = False
                for sid, b in gp.bindings:
                    if b is not None and b.receiver_id in relevant_nodes and sid not in relevant_nodes:
                        relevant_nodes.add(sid)
                        changed = True
            rel_sorted = sorted(relevant_nodes)
            rel_ranges = [range(gp.node_program(m).num_buckets) for m in rel_sorted]
            base_snap = make_initial_snapshot(gp)
            base_b = base_snap.bucket_map()
            for m_combo in itertools.product(*rel_ranges):
                test_b = dict(base_b)
                for m, mb in zip(rel_sorted, m_combo):
                    test_b[m] = mb
                test_snap = LiveSnapshot(
                    gp.graph_version, 0, 0, tuple(sorted(test_b.items())), base_snap.delayed_buffers
                )
                for frame in cyc_frames:
                    try:
                        step_graph(gp, test_snap, frame, ledger=ledger)
                        ledger.verification_ops += 1
                    except Exception as exc:
                        return False, f"CYCLE_REPLAY_CONVERGENCE_FAILED:{cyc.component_id}:{exc}"
            if not cyc_frames_exhaustive:
                return False, f"CYCLE_REPLAY_NON_EXHAUSTIVE_INPUT_DOMAIN:{cyc.component_id}"

    # 3. Exact per-node maximum emitted bipolar pole envelope over ALL buckets & ALL 2^{|P_opt|} input corners
    node_field_envelope: Dict[str, Dict[str, Tuple[int, int]]] = {}

    def _port_test_values(port: PortSpec, combined_env: Optional[Tuple[int, int]]) -> List[Any]:
        vals: List[Any] = []
        if port.optional:
            vals.append(ABSENT)
        if port.kind == "bipolar":
            hi_p, hi_n = (port.max_val, port.max_val) if combined_env is None else combined_env
            candidates = [
                BIPOLAR_ZERO,
                Bipolar(hi_p, 0),
                Bipolar(0, hi_n),
                Bipolar(hi_p, hi_n),
            ]
            seen: Set[Bipolar] = set()
            for c in candidates:
                if c not in seen:
                    seen.add(c)
                    vals.append(c)
        else:
            for c in sorted({0, port.min_val, port.max_val}):
                vals.append(c)
        return vals

    incoming_to_node: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for sid, b in sorted(gp.bindings, key=lambda x: x[0]):
        if b is not None and b.receiver_id in node_set:
            for fr in b.field_routes:
                incoming_to_node.setdefault((b.receiver_id, fr.target_slot), []).append((sid, fr.output_field))

    ordered_nids: List[str] = []
    for unit in schedule:
        if isinstance(unit, str):
            ordered_nids.append(unit)
        else:
            ordered_nids.extend(unit.eval_order)

    for nid in ordered_nids:
        prog = gp.node_program(nid)
        b = bmap[nid]
        fmap = prog.output_field_map()
        slot_val_lists: List[Tuple[str, List[Any]]] = []
        for port in prog.input_ports:
            inc = incoming_to_node.get((nid, port.port_id))
            if inc:
                sum_p, sum_n = 0, 0
                all_ready = True
                for src_id, src_field in inc:
                    if src_id in node_field_envelope and src_field in node_field_envelope[src_id]:
                        mp, mn = node_field_envelope[src_id][src_field]
                        sum_p += mp
                        sum_n += mn
                    else:
                        all_ready = False
                        break
                if all_ready:
                    if sum_p > port.max_val or sum_n > port.max_val:
                        return (
                            False,
                            f"UPSTREAM_EXCEEDS_PORT_DOMAIN:{nid}.{port.port_id}:({sum_p},{sum_n})>max_val={port.max_val}",
                        )
                    # Runtime `_assemble_node_inputs` sums legal external inputs (up to port.max_val per pole)
                    # pole-wise WITH internal bipolar deliveries on the same slot -> NEVER shrink envelope!
                    if port.kind == "bipolar":
                        comb_p = sum_p + port.max_val
                        comb_n = sum_n + port.max_val
                        in_stress = min(comb_p, comb_n)
                        if port.stress_cap is not None and in_stress > port.stress_cap:
                            return (
                                False,
                                f"JOINT_NODE_SLOT_STRESS_OVERLOAD:{nid}.{port.port_id}:stress={in_stress}>cap={port.stress_cap}",
                            )
                        if port.max_pole_cap is not None and max(comb_p, comb_n) > port.max_pole_cap:
                            return (
                                False,
                                f"JOINT_NODE_SLOT_POLE_OVERLOAD:{nid}.{port.port_id}:max_pole={max(comb_p,comb_n)}>cap={port.max_pole_cap}",
                            )
                        inc_env: Optional[Tuple[int, int]] = (comb_p, comb_n)
                    else:
                        inc_env = (sum_p, sum_n)
                else:
                    # Conservative worst-case if part of certified cycle/delay==1: internal up to max_val + external max_val
                    inc_env = (2 * port.max_val, 2 * port.max_val) if port.kind == "bipolar" else None
            else:
                inc_env = None
            slot_val_lists.append((port.port_id, _port_test_values(port, inc_env)))

        field_max: Dict[str, Tuple[int, int]] = {}
        port_names = [x[0] for x in slot_val_lists]
        val_combos = list(itertools.product(*[x[1] for x in slot_val_lists])) if slot_val_lists else [()]

        for q in range(prog.num_buckets):
            for combo in val_combos:
                in_dict = dict(zip(port_names, combo))
                z = prog.bias[q]
                for idx, port in enumerate(prog.input_ports):
                    raw_v = in_dict.get(port.port_id, ABSENT)
                    if raw_v is ABSENT:
                        if port.absent_behavior == "error":
                            continue
                        bip_in = port.default_bipolar if port.absent_behavior == "default_bipolar" else BIPOLAR_ZERO
                    elif isinstance(raw_v, Bipolar):
                        bip_in = raw_v
                    else:
                        bip_in = Bipolar(raw_v, 0) if raw_v >= 0 else Bipolar(0, -raw_v)
                    z = z.add(prog.weights[q][idx].mul(bip_in))
                ledger.verification_ops += 1
                if b is not None:
                    for fr in b.field_routes:
                        rule = fmap[fr.output_field]
                        val = rule.evaluate(z)
                        if isinstance(val, Bipolar):
                            vp, vn = val.pos, val.neg
                        else:
                            vp, vn = (val, 0) if val >= 0 else (0, -val)
                        prev_p, prev_n = field_max.get(fr.output_field, (0, 0))
                        field_max[fr.output_field] = (max(prev_p, vp), max(prev_n, vn))
        # Also include delay==1 initial_delayed_fields in the sender's pole envelope!
        if b is not None and b.delay == 1 and b.initial_delayed_fields is not None:
            for fk, fv in b.initial_delayed_fields:
                if isinstance(fv, Bipolar):
                    vp, vn = fv.pos, fv.neg
                elif isinstance(fv, int) and not isinstance(fv, bool):
                    vp, vn = (fv, 0) if fv >= 0 else (0, -fv)
                else:
                    continue
                prev_p, prev_n = field_max.get(fk, (0, 0))
                field_max[fk] = (max(prev_p, vp), max(prev_n, vn))
        node_field_envelope[nid] = field_max

    # 3B. Post-pass over ALL internal edges: enforce upstream port domains, build exact post-confluence slot
    # envelopes `(comb_p, comb_n)` for EVERY node, and re-check transition completeness over post-confluence domains!
    post_conf_envelopes: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for nid in sorted(node_set):
        prog = gp.node_program(nid)
        per_slot: Dict[str, Tuple[int, int]] = {}
        for port in prog.input_ports:
            if port.kind == "bipolar":
                senders = incoming_to_node.get((nid, port.port_id), [])
                sum_p = sum(node_field_envelope.get(sid, {}).get(sf, (0, 0))[0] for sid, sf in senders)
                sum_n = sum(node_field_envelope.get(sid, {}).get(sf, (0, 0))[1] for sid, sf in senders)
                if sum_p > port.max_val or sum_n > port.max_val:
                    return (
                        False,
                        f"UPSTREAM_EXCEEDS_PORT_DOMAIN:{nid}.{port.port_id}:({sum_p},{sum_n})>max_val={port.max_val}",
                    )
                comb_p, comb_n = sum_p + port.max_val, sum_n + port.max_val
                if port.stress_cap is not None and min(comb_p, comb_n) > port.stress_cap:
                    return (
                        False,
                        f"JOINT_NODE_SLOT_STRESS_OVERLOAD:{nid}.{port.port_id}:stress={min(comb_p,comb_n)}>cap={port.stress_cap}",
                    )
                if port.max_pole_cap is not None and max(comb_p, comb_n) > port.max_pole_cap:
                    return (
                        False,
                        f"JOINT_NODE_SLOT_POLE_OVERLOAD:{nid}.{port.port_id}:max_pole={max(comb_p,comb_n)}>cap={port.max_pole_cap}",
                    )
                per_slot[port.port_id] = (comb_p, comb_n)
            else:
                senders = incoming_to_node.get((nid, port.port_id), [])
                if senders:
                    sum_p = sum(node_field_envelope.get(sid, {}).get(sf, (0, 0))[0] for sid, sf in senders)
                    sum_n = sum(node_field_envelope.get(sid, {}).get(sf, (0, 0))[1] for sid, sf in senders)
                    if sum_p > port.max_val or sum_n > max(0, -port.min_val):
                        return (
                            False,
                            f"UPSTREAM_EXCEEDS_PORT_DOMAIN:{nid}.{port.port_id}:({sum_p},{sum_n})>domain=[{port.min_val},{port.max_val}]",
                        )
        post_conf_envelopes[nid] = per_slot
        ok_pc, msg_pc = prog.check_transition_completeness(slot_pole_envelopes=per_slot)
        if not ok_pc:
            return False, msg_pc

    # 4. Receiver-side pole-wise multi-sender summation BEFORE stress_cap & max_pole_cap check!
    for rid in sorted(rec_map.keys()):
        rspec = rec_map[rid]
        for slot in rspec.slots:
            if slot.kind != "bipolar":
                continue
            total_p = 0
            total_n = 0
            for sid, b in sorted(gp.bindings, key=lambda x: x[0]):
                if b is None or b.receiver_id != rid:
                    continue
                for fr in b.field_routes:
                    if fr.target_slot == slot.port_id:
                        mp, mn = node_field_envelope.get(sid, {}).get(fr.output_field, (0, 0))
                        total_p += mp
                        total_n += mn
            worst_stress = min(total_p, total_n)
            ledger.verification_ops += 1
            if slot.stress_cap is not None and worst_stress > slot.stress_cap:
                return (
                    False,
                    f"JOINT_RECEIVER_STRESS_OVERLOAD:{rid}.{slot.port_id}:stress={worst_stress}>cap={slot.stress_cap}",
                )
            if slot.max_pole_cap is not None and max(total_p, total_n) > slot.max_pole_cap:
                return (
                    False,
                    f"JOINT_RECEIVER_POLE_OVERLOAD:{rid}.{slot.port_id}:max_pole={max(total_p,total_n)}>cap={slot.max_pole_cap}",
                )

    return True, "OK"


def _verify_local_factor_proof_reuse(
    old_gp: GraphProgram,
    cand_gp: GraphProgram,
    old_prov: StructuralProvenance,
    cand_prov: StructuralProvenance,
    contract: TaskContract,
    factor_name: str,
    ledger: ResourceLedger,
) -> bool:
    """Independently verifies Section 6's proof-reuse criteria for an unchanged factor (e.g. `F`).

    Supports BOTH:
    - Real separately-stored `FactoredTransitionProgram` (Stage 2: direct table equality + `dep_factors == ()`!), AND
    - Flat transition tables with provenance factor digest check.
    """
    if old_gp.node_ids() != cand_gp.node_ids() or len(old_gp.node_ids()) != 1:
        return False
    nid = old_gp.node_ids()[0]
    if old_gp.binding_map()[nid] != cand_gp.binding_map()[nid]:
        return False

    old_prog = old_gp.node_program(nid)
    cand_prog = cand_gp.node_program(nid)
    if old_prog.actions != cand_prog.actions or old_prog.input_ports or cand_prog.input_ports:
        return False
    old_fmap = old_prog.output_field_map()
    cand_fmap = cand_prog.output_field_map()
    if contract.field_name not in old_fmap or contract.field_name not in cand_fmap:
        return False

    # Fast exact path when NodeProgram uses separately-stored FactoredTransitionProgram (Stage 2!)
    if old_prog.factored_transition is not None and cand_prog.factored_transition is not None:
        old_ft = old_prog.factored_transition.factor_map().get(factor_name)
        cand_ft = cand_prog.factored_transition.factor_map().get(factor_name)
        if old_ft is None or cand_ft is None:
            return False
        if old_ft != cand_ft or cand_ft.dep_factors != () or cand_ft.ext_cond_indices != ():
            return False
        # Verify old_field readout depends ONLY on `factor_name`'s coordinate and equals old readout!
        if old_prog.bias == cand_prog.bias and old_fmap[contract.field_name] == cand_fmap[contract.field_name]:
            # Check readout invariance across other factors for each local_val of factor_name
            stride = cand_ft.stride
            dsize = cand_ft.domain_size
            rule = cand_fmap[contract.field_name]
            ref_by_val: Dict[int, Any] = {}
            for q in range(cand_prog.num_buckets):
                val_f = (q // stride) % dsize
                out_v = rule.evaluate(cand_prog.bias[q])
                ledger.verification_ops += 1
                if val_f in ref_by_val:
                    if ref_by_val[val_f] != out_v:
                        return False
                else:
                    ref_by_val[val_f] = out_v
            return True
        return False

    # Flat transition table fallback verification
    old_f = next((f for f in old_prov.factors if f.factor_name == factor_name), None)
    cand_f = next((f for f in cand_prov.factors if f.factor_name == factor_name), None)
    if old_f is None or cand_f is None or old_f.rule_digest != cand_f.rule_digest or old_f.depends_on != ():
        return False

    old_s2b = old_prov.state_map_for(nid)
    cand_s2b = cand_prov.state_map_for(nid)
    if old_s2b != cand_s2b or not old_s2b:
        return False

    old_tmap = old_prog.transition_map()
    cand_tmap = cand_prog.transition_map()
    b_to_v: Dict[int, int] = {}
    for state_tup, b in cand_s2b.items():
        if not state_tup:
            return False
        v = state_tup[0]
        if b in b_to_v and b_to_v[b] != v:
            return False
        b_to_v[b] = v

    for b in range(cand_prog.num_buckets):
        ledger.verification_ops += 1
        old_val = old_fmap[contract.field_name].evaluate(old_prog.bias[b])
        cand_val = cand_fmap[contract.field_name].evaluate(cand_prog.bias[b])
        if old_val != cand_val:
            return False
        for act in cand_prog.actions:
            old_nxt_v = b_to_v[old_tmap[(b, act, ())]]
            cand_nxt_v = b_to_v[cand_tmap[(b, act, ())]]
            if old_nxt_v != cand_nxt_v:
                return False
    return True


def _canonical_handoff_state(
    buckets: Mapping[str, int],
    delayed: Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...],
) -> Tuple[Tuple[Tuple[str, int], ...], Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...]]:
    return (tuple(sorted(buckets.items())), tuple(sorted(delayed, key=lambda x: x[0])))


def _check_behavioral_equivalence_bfs(
    cand_gp: GraphProgram,
    state_a: Tuple[Tuple[Tuple[str, int], ...], Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...]],
    state_b: Tuple[Tuple[Tuple[str, int], ...], Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...]],
    ledger: ResourceLedger,
    handoff_equiv_budget: int = 256,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Full BFS pair-state successor exploration over ALL legal per-node actions & inputs (unified with runtime).

    Checks full state `(node_buckets, delayed_buffers)`!
    Returns:
      - `("EQUIVALENT", None)` iff `state_a == state_b`, OR BFS exhaustively covers ALL legal per-node
        actions and legal external inputs over the entire reachable pair space with zero divergences;
      - `("DISTINGUISHABLE", witness_dict)` if any finite legal input sequence separates `state_a` and `state_b`;
      - `("BUDGET_EXHAUSTED", details_dict)` if `handoff_equiv_budget` runs out OR the legal frame space
        was too large for exhaustive verification (caller MUST wait for next observation!).
    """
    if state_a == state_b:
        return "EQUIVALENT", None

    frames, all_ports_exhaustive = enumerate_legal_external_frames(cand_gp)
    visited: Set[Tuple[Any, Any]] = {(state_a, state_b)}
    queue: deque[Tuple[Any, Any, Tuple[int, ...]]] = deque([(state_a, state_b, ())])
    steps_used = 0

    while queue:
        cur_a, cur_b, trace_path = queue.popleft()
        for f_idx, frame in enumerate(frames):
            if steps_used >= handoff_equiv_budget:
                return "BUDGET_EXHAUSTED", {
                    "budget": handoff_equiv_budget,
                    "reason": "BFS_STEP_BUDGET_EXHAUSTED",
                    "steps_used": steps_used,
                    "visited_pairs": len(visited),
                }
            steps_used += 1
            ledger.handoff_ops += 1
            sa = LiveSnapshot(cand_gp.graph_version, 0, 0, cur_a[0], cur_a[1])
            sb = LiveSnapshot(cand_gp.graph_version, 0, 0, cur_b[0], cur_b[1])
            ra = step_graph(cand_gp, sa, frame, ledger=ledger)
            rb = step_graph(cand_gp, sb, frame, ledger=ledger)

            obs_a = [(r.receiver_id, r.slot_values, r.slot_stresses, r.overload_slots) for r in ra.receiver_observations]
            obs_b = [(r.receiver_id, r.slot_values, r.slot_stresses, r.overload_slots) for r in rb.receiver_observations]
            if obs_a != obs_b:
                return "DISTINGUISHABLE", {
                    "actions_at_divergence": dict(frame.actions),
                    "depth": len(trace_path) + 1,
                    "external_inputs_at_divergence": str(frame.external_inputs),
                    "frame_indices": list(trace_path + (f_idx,)),
                    "obs_a": str(obs_a),
                    "obs_b": str(obs_b),
                }

            nxt_a = (ra.snapshot_next.node_buckets, ra.snapshot_next.delayed_buffers)
            nxt_b = (rb.snapshot_next.node_buckets, rb.snapshot_next.delayed_buffers)
            if nxt_a != nxt_b:
                pair = (nxt_a, nxt_b) if nxt_a < nxt_b else (nxt_b, nxt_a)
                if pair not in visited:
                    visited.add(pair)
                    queue.append((nxt_a, nxt_b, trace_path + (f_idx,)))

    if not all_ports_exhaustive:
        return "BUDGET_EXHAUSTED", {
            "budget": handoff_equiv_budget,
            "reason": "INCOMPLETE_INPUT_DOMAIN_NEED_OBSERVATION",
            "steps_used": steps_used,
            "visited_pairs": len(visited),
        }

    return "EQUIVALENT", None


def _build_merged_delayed_buffers(
    live_graph: LiveGraph,
    staged_gp: GraphProgram,
    proposals: Sequence[Proposal],
) -> Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...]:
    """Merges live delayed buffers with all proposal `delayed_migration` overrides for `staged_gp`."""
    merged_delayed: Dict[str, Optional[Tuple[Tuple[str, Any], ...]]] = dict(live_graph.snapshot.delayed_buffers)
    for prop in proposals:
        for sid, payload in prop.delayed_migration:
            merged_delayed[sid] = payload
    staged_bmap = staged_gp.binding_map()
    out: List[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]]] = []
    for sid in sorted(staged_gp.node_ids()):
        b = staged_bmap[sid]
        if b is not None and b.delay == 1:
            if sid in merged_delayed:
                out.append((sid, merged_delayed[sid]))
            else:
                out.append((sid, b.initial_delayed_fields))
    return tuple(out)


def _verify_pending_delayed_deliveries_preserved(
    live_graph: LiveGraph,
    staged_gp: GraphProgram,
    next_delayed: Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...],
) -> Tuple[bool, str]:
    """Ensures pending 1-tick delayed deliveries (BOTH external AND internal!) already in flight are NOT lost or altered."""
    old_bmap = live_graph.graph_program.binding_map()
    old_dmap = dict(live_graph.snapshot.delayed_buffers)
    new_bmap = staged_gp.binding_map()
    new_dmap = dict(next_delayed)
    rec_ids = set(live_graph.graph_program.receiver_map().keys())
    staged_nids = set(staged_gp.node_ids())

    # 1. Verify pending external receiver deliveries are preserved
    old_pending_by_rec: Dict[Tuple[str, str], Any] = {}
    for sid, payload in sorted(old_dmap.items()):
        if payload is None:
            continue
        b = old_bmap.get(sid)
        if b is not None and b.delay == 1 and b.receiver_id in rec_ids:
            pdict = dict(payload)
            for fr in b.field_routes:
                if fr.output_field in pdict:
                    old_pending_by_rec[(b.receiver_id, fr.target_slot)] = pdict[fr.output_field]

    if old_pending_by_rec:
        new_pending_by_rec: Dict[Tuple[str, str], Any] = {}
        for sid, payload in sorted(new_dmap.items()):
            if payload is None:
                continue
            b = new_bmap.get(sid)
            if b is not None and b.delay == 1 and b.receiver_id in rec_ids:
                pdict = dict(payload)
                for fr in b.field_routes:
                    if fr.output_field in pdict:
                        new_pending_by_rec[(b.receiver_id, fr.target_slot)] = pdict[fr.output_field]

        for key, old_val in sorted(old_pending_by_rec.items()):
            if key not in new_pending_by_rec or new_pending_by_rec[key] != old_val:
                return (
                    False,
                    f"HANDOFF_PENDING_DELAYED_MESSAGE_LOST_OR_ALTERED:{key}:old={old_val!r},new={new_pending_by_rec.get(key)!r}",
                )

    # 2. ALWAYS verify internal delay==1 edges (even when old_pending_by_rec is empty!)
    old_internal_by_slot: Dict[Tuple[str, str], Any] = {}
    for sid, payload in sorted(old_dmap.items()):
        if payload is None:
            continue
        ob = old_bmap.get(sid)
        if ob is None or ob.delay != 1 or ob.receiver_id in rec_ids:
            continue
        nb = new_bmap.get(sid)
        if nb is not None and nb.delay == 1 and nb.receiver_id == ob.receiver_id:
            if new_dmap.get(sid) != payload:
                return (
                    False,
                    f"HANDOFF_INTERNAL_DELAYED_MESSAGE_LOST_OR_ALTERED:{sid}->{ob.receiver_id}:old={payload!r},new={new_dmap.get(sid)!r}",
                )
        pdict = dict(payload)
        for fr in ob.field_routes:
            if fr.output_field in pdict and ob.receiver_id in staged_nids:
                old_internal_by_slot[(ob.receiver_id, fr.target_slot)] = pdict[fr.output_field]

    if old_internal_by_slot:
        new_internal_by_slot: Dict[Tuple[str, str], Any] = {}
        for sid, payload in sorted(new_dmap.items()):
            if payload is None:
                continue
            nb = new_bmap.get(sid)
            if nb is not None and nb.delay == 1 and nb.receiver_id in staged_nids:
                pdict = dict(payload)
                for fr in nb.field_routes:
                    if fr.output_field in pdict:
                        new_internal_by_slot[(nb.receiver_id, fr.target_slot)] = pdict[fr.output_field]
        for key, old_val in sorted(old_internal_by_slot.items()):
            if key not in new_internal_by_slot or new_internal_by_slot[key] != old_val:
                return (
                    False,
                    f"HANDOFF_INTERNAL_DELAYED_MESSAGE_LOST_OR_ALTERED:{key}:old={old_val!r},new={new_internal_by_slot.get(key)!r}",
                )

    return True, "OK"


# ---------------------------------------------------------------------------
# Public Entrypoint: check_and_commit (Section 1 & 7 — Stage-1 Hardened)
# ---------------------------------------------------------------------------

def check_and_commit(
    live_graph: LiveGraph,
    proposal_batch: Union[Proposal, Sequence[Proposal]],
    *,
    handoff_equiv_budget: int = 256,
) -> CommitResult:
    """Atomic 4-gate commit engine on tick boundary (Stage-1 Hardened).

    Returns `Committed(version_next, snapshot_next)`, `Rejected(reason, gate)`, or `Stale(...)`.
    On `Rejected` or `Stale`, leaves live_graph program, bindings, snapshot, provenance, contracts,
    and consumed receipts 100% unchanged (`0` half-commits!).
    """
    proposals: Tuple[Proposal, ...] = (
        (proposal_batch,) if isinstance(proposal_batch, Proposal) else tuple(proposal_batch)
    )
    if not proposals:
        return Rejected(reason="EMPTY_PROPOSAL_BATCH", gate="PRECHECK")

    base_ver = live_graph.graph_program.graph_version
    base_seq = live_graph.snapshot.live_step_seq
    ledger = live_graph.ledger

    # 0A. Tick-boundary freshness check -> Stale
    for prop in proposals:
        if prop.base_version != base_ver or prop.base_live_step_seq != base_seq:
            return Stale(
                reason="BASE_VERSION_OR_STEP_SEQ_MOVED",
                expected_version=prop.base_version,
                actual_version=base_ver,
                expected_step_seq=prop.base_live_step_seq,
                actual_step_seq=base_seq,
            )

    # 0B. Hard forbid overwriting ANY existing contract with a same-ID new contract!
    existing_contract_ids = {c.contract_id for c in live_graph.contracts}
    seen_new_cids: Set[str] = set()
    for prop in proposals:
        for nc in prop.new_contracts:
            if nc.contract_id in existing_contract_ids:
                return Rejected(
                    reason=f"CONTRACT_ID_COLLISION_FORBIDDEN:{nc.contract_id}",
                    gate="GATE1_OLD_TASK",
                )
            if nc.contract_id in seen_new_cids:
                return Rejected(
                    reason=f"DUPLICATE_NEW_CONTRACT_ID_IN_BATCH:{nc.contract_id}",
                    gate="PRECHECK",
                )
            seen_new_cids.add(nc.contract_id)

    # 0C. Verify all referenced receipts via ReceiptAuthority (zero forgery, zero replay)
    all_receipt_uids: List[str] = []
    seen_uids: Set[str] = set()
    verified_all_records: List[PracticeRecord] = []
    verified_disambig_records: List[PracticeRecord] = []
    for prop in proposals:
        for uid in prop.receipt_uids:
            if uid in seen_uids:
                return Rejected(reason=f"DUPLICATE_RECEIPT_IN_BATCH:{uid}", gate="PRECHECK")
            seen_uids.add(uid)
            all_receipt_uids.append(uid)
            rec = next((r for r in live_graph.receipt_authority.all_records() if r.receipt_uid == uid), None)
            if rec is None:
                return Rejected(reason=f"RECEIPT_UNREGISTERED:{uid}", gate="PRECHECK")
            req_seq = base_seq if rec.request_kind == "DISAMBIGUATION" else None
            ok, msg = live_graph.receipt_authority.verify_record(
                rec,
                expected_graph_version=base_ver,
                expected_live_step_seq=req_seq,
                require_unconsumed=True,
            )
            if not ok:
                return Rejected(reason=f"{msg}:{uid}", gate="PRECHECK")
            verified_all_records.append(rec)
            if rec.request_kind in ("DISAMBIGUATION", "LIVE_DELIVERY") and rec.live_step_seq == base_seq:
                verified_disambig_records.append(rec)

    # 0D. Stage merged candidate graph on copy-on-write replica (includes receiver tamper check!)
    staged_gp, merge_err = _merge_proposal_batch(live_graph.graph_program, proposals, ledger)
    if merge_err is not None or staged_gp is None:
        return Rejected(reason=str(merge_err), gate="PRECHECK")

    # Gate 4: Joint Structure, Single Out-Edge, Cycles, Capacity & Pole-Wise Load Envelopes
    g4_ok, g4_msg = _verify_gate4_joint_structure_and_envelopes(staged_gp, ledger)
    if not g4_ok:
        return Rejected(reason=g4_msg, gate="GATE4_JOINT_STRUCTURE")

    # Prepare merged provenance
    merged_prov = proposals[0].candidate_provenance
    if len(proposals) > 1:
        s2b_map: Dict[str, Tuple[Tuple[Tuple[int, ...], int], ...]] = dict(live_graph.provenance.state_to_bucket)
        for prop in proposals:
            for nid, pairs in prop.candidate_provenance.state_to_bucket:
                if nid in staged_gp.node_ids():
                    s2b_map[nid] = pairs
        for nid in list(s2b_map.keys()):
            if nid not in staged_gp.node_ids():
                del s2b_map[nid]
        merged_prov = StructuralProvenance(
            graph_version=staged_gp.graph_version,
            state_to_bucket=tuple(sorted(s2b_map.items())),
            factors=proposals[-1].candidate_provenance.factors,
            contracts=tuple(live_graph.contracts) + tuple(c for p in proposals for c in p.new_contracts),
            public_history=tuple(live_graph.public_history),
        )

    # Gate 1: Old Task Gate (Union of old & candidate dependency graphs + verified proof reuse)
    reused_verified: List[str] = []
    claimed_reused: Set[str] = set()
    for p in proposals:
        claimed_reused.update(p.reused_factor_proofs)

    # Authenticated receiver-switch migrations (ONLY permitted for SWITCH_OUT_EDGE with verified receipts!)
    rswitch_map: Dict[str, Tuple[str, str, str]] = {}
    for prop in proposals:
        for cid, old_rec, new_rec, new_fld in prop.receiver_switch_migrations:
            if prop.revision_kind != "SWITCH_OUT_EDGE":
                return Rejected(
                    reason=f"RECEIVER_SWITCH_MIGRATION_FORBIDDEN:{prop.revision_kind}",
                    gate="GATE1_OLD_TASK",
                )
            rswitch_map[cid] = (old_rec, new_rec, new_fld)

    # Combine 1-to-1 `state_migration_map` and 1-to-many `state_refinement_map`
    ref_map_merged: Dict[Tuple[int, ...], List[Dict[str, int]]] = {}
    has_refinement_map = False
    for prop in proposals:
        for old_s, new_b_pairs in prop.state_migration_map:
            bdict = dict(new_b_pairs)
            bucket_list = ref_map_merged.setdefault(old_s, [])
            if bdict not in bucket_list:
                bucket_list.append(bdict)
        if prop.state_refinement_map:
            has_refinement_map = True
            for old_s, cand_list in prop.state_refinement_map:
                bucket_list = ref_map_merged.setdefault(old_s, [])
                for cand_pairs in cand_list:
                    bdict = dict(cand_pairs)
                    if bdict not in bucket_list:
                        bucket_list.append(bdict)

    migrated_old_contracts: List[TaskContract] = []
    for contract in live_graph.contracts:
        if contract.contract_id in rswitch_map:
            old_rec, new_rec, new_fld = rswitch_map[contract.contract_id]
            if contract.receiver_id != old_rec:
                return Rejected(
                    reason=f"SWITCH_MIGRATION_RECEIVER_MISMATCH:{contract.contract_id}:{contract.receiver_id}!={old_rec}",
                    gate="GATE1_OLD_TASK",
                )
            if new_rec not in staged_gp.receiver_map():
                return Rejected(
                    reason=f"SWITCH_MIGRATION_MISSING_NEW_RECEIVER:{new_rec}",
                    gate="GATE1_OLD_TASK",
                )
            # Require authenticated environment witness proving `old_rec` failed/overloaded
            has_old_unsat = any(
                rec.target_id == old_rec
                and (
                    (isinstance(rec.observed_value, dict) and rec.observed_value.get("overload") == 1)
                    or (not rec.delivery_ok)
                )
                for rec in verified_all_records
            )
            if not has_old_unsat:
                return Rejected(
                    reason=f"SWITCH_OUT_EDGE_MISSING_AUTH_INFEASIBILITY_WITNESS:{old_rec}",
                    gate="GATE1_OLD_TASK",
                )
            # Require authenticated calibration receipt on `new_rec` proving overload==0 & exact gain gamma
            gamma_auth: Optional[int] = None
            for rec in verified_all_records:
                if (
                    rec.target_id == new_rec
                    and isinstance(rec.observed_value, dict)
                    and rec.observed_value.get("overload") == 0
                    and "obs_net" in rec.observed_value
                ):
                    req_d = dict(rec.request_payload)
                    if "p" in req_d and "n" in req_d:
                        raw_net = int(req_d["p"]) - int(req_d["n"])
                        obs_net = int(rec.observed_value["obs_net"])
                        if raw_net > 0 and obs_net > 0 and obs_net % raw_net == 0:
                            gamma_auth = obs_net // raw_net
                            break
            if gamma_auth is None:
                return Rejected(
                    reason=f"SWITCH_OUT_EDGE_MISSING_AUTH_NEW_RECEIVER_CALIBRATION:{new_rec}",
                    gate="GATE1_OLD_TASK",
                )
            switched_cases: List[ContractCase] = []
            for case in contract.cases:
                scaled_exp: List[Any] = []
                for ev in case.expected_sequence:
                    if not (isinstance(ev, int) and not isinstance(ev, bool) and ev % gamma_auth == 0):
                        return Rejected(
                            reason=f"SWITCH_OLD_CONTRACT_NON_DIVISIBLE_BY_GAIN:{contract.contract_id}:{ev}/{gamma_auth}",
                            gate="GATE1_OLD_TASK",
                        )
                    scaled_exp.append(ev // gamma_auth)
                scase = ContractCase(
                    case_id=f"{case.case_id}@switch_{new_rec}",
                    init_buckets=case.init_buckets,
                    action_sequence=case.action_sequence,
                    receiver_id=new_rec,
                    field_name=new_fld,
                    expected_sequence=tuple(scaled_exp),
                    external_inputs_seq=case.external_inputs_seq,
                    delayed_init=case.delayed_init,
                )
                ok, msg = _run_contract_case(staged_gp, scase, ledger)
                if not ok:
                    return Rejected(
                        reason=f"OLD_CONTRACT_BROKEN_ON_NEW_RECEIVER:{contract.contract_id}:{msg}",
                        gate="GATE1_OLD_TASK",
                    )
                switched_cases.append(scase)
            migrated_old_contracts.append(
                TaskContract(
                    contract_id=contract.contract_id,
                    receiver_id=new_rec,
                    field_name=new_fld,
                    cases=tuple(switched_cases),
                    immutable_old=contract.immutable_old,
                    scope_tag=contract.scope_tag,
                    owner_factor=contract.owner_factor,
                )
            )
            continue

        if contract.owner_factor is not None and contract.owner_factor in claimed_reused:
            if _verify_local_factor_proof_reuse(
                live_graph.graph_program,
                staged_gp,
                live_graph.provenance,
                merged_prov,
                contract,
                contract.owner_factor,
                ledger,
            ):
                reused_verified.append(f"{contract.contract_id}:{contract.owner_factor}")
                migrated_old_contracts.append(contract)
                continue
        new_cases_for_contract: List[ContractCase] = []
        seen_case_keys: Set[Any] = set()
        for case in contract.cases:
            need_translate = (
                set(dict(case.init_buckets).keys()) != set(staged_gp.node_ids())
                or bool(ref_map_merged)
            )
            if need_translate and ref_map_merged:
                old_bdict = dict(case.init_buckets)
                matching_concrete: List[Tuple[int, ...]] = []
                fiber_sets: List[Set[Tuple[int, ...]]] = []
                for onid, ob in old_bdict.items():
                    fiber_sets.append(set(live_graph.provenance.fiber_for(onid, ob)))
                if fiber_sets:
                    matching_concrete = sorted(set.intersection(*fiber_sets))
                if not matching_concrete:
                    return Rejected(
                        reason=f"OLD_CONTRACT_UNMAPPABLE_INIT:{contract.contract_id}:{case.case_id}",
                        gate="GATE1_OLD_TASK",
                    )
                for cs in matching_concrete:
                    if cs not in ref_map_merged or not ref_map_merged[cs]:
                        return Rejected(
                            reason=f"OLD_CONTRACT_MISSING_MIGRATION:{contract.contract_id}:{cs}",
                            gate="GATE1_OLD_TASK",
                        )
                    for t_idx, cand_b in enumerate(ref_map_merged[cs]):
                        mapped_init = tuple(sorted(cand_b.items()))
                        mapped_case = ContractCase(
                            case_id=f"{case.case_id}@mig{cs}_{t_idx}",
                            init_buckets=mapped_init,
                            action_sequence=case.action_sequence,
                            receiver_id=case.receiver_id,
                            field_name=case.field_name,
                            expected_sequence=case.expected_sequence,
                            external_inputs_seq=case.external_inputs_seq,
                            delayed_init=case.delayed_init,
                        )
                        ok, msg = _run_contract_case(staged_gp, mapped_case, ledger)
                        if not ok:
                            return Rejected(reason=f"OLD_CONTRACT_BROKEN:{contract.contract_id}:{msg}", gate="GATE1_OLD_TASK")
                        ck = (mapped_init, case.action_sequence, case.receiver_id, case.field_name, case.expected_sequence)
                        if ck not in seen_case_keys:
                            seen_case_keys.add(ck)
                            new_cases_for_contract.append(mapped_case)
            else:
                ok, msg = _run_contract_case(staged_gp, case, ledger)
                if not ok:
                    return Rejected(reason=f"OLD_CONTRACT_BROKEN:{contract.contract_id}:{msg}", gate="GATE1_OLD_TASK")
                new_cases_for_contract.append(case)
        migrated_old_contracts.append(
            TaskContract(
                contract_id=contract.contract_id,
                receiver_id=contract.receiver_id,
                field_name=contract.field_name,
                cases=tuple(new_cases_for_contract),
                immutable_old=contract.immutable_old,
                scope_tag=contract.scope_tag,
                owner_factor=contract.owner_factor,
            )
        )

    # Gate 2: New Task Gate
    all_new_contracts = tuple(c for prop in proposals for c in prop.new_contracts)
    for contract in all_new_contracts:
        for case in contract.cases:
            ok, msg = _run_contract_case(staged_gp, case, ledger)
            if not ok:
                return Rejected(reason=f"NEW_CONTRACT_FAILED:{contract.contract_id}:{msg}", gate="GATE2_NEW_TASK")

    # Gate 3: Full-State Hot Handoff Gate (node_buckets + pending delayed_buffers + full BFS pair exploration!)
    next_delayed_buffers = _build_merged_delayed_buffers(live_graph, staged_gp, proposals)
    del_ok, del_msg = _verify_pending_delayed_deliveries_preserved(live_graph, staged_gp, next_delayed_buffers)
    if not del_ok:
        return Rejected(reason=del_msg, gate="GATE3_HANDOFF")

    old_cur_buckets = live_graph.snapshot.bucket_map()
    # Guard: if provenance state_to_bucket changed (bucket reindexing!) without a migration/refinement map, REJECT!
    if not ref_map_merged and live_graph.provenance.state_to_bucket and merged_prov.state_to_bucket:
        if live_graph.provenance.state_to_bucket != merged_prov.state_to_bucket:
            return Rejected(
                reason="HANDOFF_MISSING_MIGRATION_MAP_FOR_REINDEXED_BUCKETS",
                gate="GATE3_HANDOFF",
            )

    if ref_map_merged:
        # When coarse-to-fine `state_refinement_map` is used, enforce FULL coverage invariant so
        # no candidate state/bucket can be silently dropped to spoof disambiguation!
        prov_joint_buckets: Set[Tuple[Tuple[str, int], ...]] = set()
        if has_refinement_map:
            staged_nids = sorted(staged_gp.node_ids())
            node_s2b: Dict[str, Dict[Tuple[int, ...], int]] = {}
            for nid in staged_nids:
                pm = merged_prov.state_map_for(nid)
                expected_buckets = set(range(staged_gp.node_program(nid).num_buckets))
                if not expected_buckets.issubset(set(pm.values())):
                    return Rejected(
                        reason=f"HANDOFF_REFINEMENT_PROVENANCE_MISSING_BUCKETS:{nid}",
                        gate="GATE3_HANDOFF",
                    )
                node_s2b[nid] = pm
            common_fs = set.intersection(*(set(node_s2b[nid].keys()) for nid in staged_nids)) if staged_nids else set()
            for fs in common_fs:
                prov_joint_buckets.add(tuple((nid, node_s2b[nid][fs]) for nid in staged_nids))
            covered_joint: Set[Tuple[Tuple[str, int], ...]] = set()
            for targets in ref_map_merged.values():
                for cb in targets:
                    covered_joint.add(tuple(sorted(cb.items())))
            if not prov_joint_buckets.issubset(covered_joint):
                return Rejected(
                    reason="HANDOFF_REFINEMENT_INCOMPLETE_COVERAGE",
                    gate="GATE3_HANDOFF",
                )

        fiber_sets = []
        for onid, ob in sorted(old_cur_buckets.items()):
            fset = set(live_graph.provenance.fiber_for(onid, ob))
            if fset:
                fiber_sets.append(fset)
        if not fiber_sets:
            return Rejected(reason="HANDOFF_NO_OLD_PROVENANCE_FIBER", gate="GATE3_HANDOFF")
        compatible_concrete: List[Tuple[int, ...]] = sorted(set.intersection(*fiber_sets))
        # ALWAYS expand to full concrete domain if a live mismatch occurred (never trust corrupted old bucket!)
        if live_graph.active_mismatch_targets:
            all_conc: Set[Tuple[int, ...]] = set()
            for _, pairs in live_graph.provenance.state_to_bucket:
                for cs, _ in pairs:
                    all_conc.add(cs)
            compatible_concrete = sorted(all_conc)

        if not compatible_concrete:
            return Rejected(reason="HANDOFF_EMPTY_COMPATIBLE_SET", gate="GATE3_HANDOFF")

        state_del_map: Dict[Tuple[int, ...], Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...]] = {}
        for prop in proposals:
            for cs_k, d_bufs in prop.state_delayed_migration_map:
                state_del_map[cs_k] = d_bufs

        filtered_candidates: List[Tuple[Tuple[int, ...], Dict[str, int]]] = []
        for cs in compatible_concrete:
            if cs not in ref_map_merged or not ref_map_merged[cs]:
                return Rejected(reason=f"HANDOFF_UNMAPPED_CONCRETE_STATE:{cs}", gate="GATE3_HANDOFF")
            for cand_b in ref_map_merged[cs]:
                if set(cand_b.keys()) != set(staged_gp.node_ids()):
                    return Rejected(reason=f"HANDOFF_INCOMPLETE_TARGET_BUCKETS:{cs}", gate="GATE3_HANDOFF")
                for tn_id, tb in cand_b.items():
                    if not (0 <= tb < staged_gp.node_program(tn_id).num_buckets):
                        return Rejected(
                            reason=f"HANDOFF_TARGET_BUCKET_OUT_OF_RANGE:{cs}:{tn_id}:{tb}",
                            gate="GATE3_HANDOFF",
                        )
                    prov_map_tn = merged_prov.state_map_for(tn_id)
                    if not has_refinement_map and prov_map_tn and cs in prov_map_tn and prov_map_tn[cs] != tb:
                        return Rejected(
                            reason=f"HANDOFF_MIGRATION_PROVENANCE_MISMATCH:{cs}:{tn_id}:{tb}!={prov_map_tn[cs]}",
                            gate="GATE3_HANDOFF",
                        )
                if has_refinement_map and tuple(sorted(cand_b.items())) not in prov_joint_buckets:
                    return Rejected(
                        reason=f"HANDOFF_REFINEMENT_PHANTOM_BUCKET:{cs}:{sorted(cand_b.items())}",
                        gate="GATE3_HANDOFF",
                    )
                # Filter strictly by engine-verified current-step disambiguation receipts
                consistent = True
                cand_del = state_del_map.get(cs, next_delayed_buffers)
                for rec in verified_disambig_records:
                    if rec.request_kind == "DISAMBIGUATION":
                        req_d = dict(rec.request_payload)
                        probe_act = str(req_d.get("action", "HOLD"))
                        probe_field = str(req_d.get("field_name", "new_field"))
                        probe_rec = str(req_d.get("receiver_id", rec.target_id))
                        test_snap = LiveSnapshot(
                            staged_gp.graph_version, 0, 0, tuple(sorted(cand_b.items())), cand_del
                        )
                        step_r = step_graph(staged_gp, test_snap, ExternalFrame(actions={"*": probe_act}), ledger=ledger)
                        ledger.handoff_ops += 1
                        rmap = {r.receiver_id: r.slot_dict() for r in step_r.receiver_observations}
                        got_val = rmap.get(probe_rec, {}).get(probe_field, ABSENT)
                        if got_val != rec.observed_value:
                            consistent = False
                            break
                if consistent:
                    filtered_candidates.append((cs, cand_b))

        if not filtered_candidates:
            return Rejected(reason="HANDOFF_EMPTY_AFTER_RECEIPT_FILTER", gate="GATE3_HANDOFF")

        # Full-state BFS pair-successor equivalence check over ALL legal subsequent inputs!
        mapped_full_states = [
            _canonical_handoff_state(
                cand_b,
                state_del_map.get(cs, next_delayed_buffers),
            )
            for cs, cand_b in filtered_candidates
        ]
        rep_state = mapped_full_states[0]
        for other_state in mapped_full_states[1:]:
            verdict, info = _check_behavioral_equivalence_bfs(
                staged_gp,
                rep_state,
                other_state,
                ledger,
                handoff_equiv_budget=handoff_equiv_budget,
            )
            if verdict == "DISTINGUISHABLE":
                return Rejected(
                    reason="HANDOFF_AMBIGUOUS_DISTINGUISHABLE_SUCCESSORS",
                    gate="GATE3_HANDOFF",
                    details={
                        "compatible_states": [[list(cs), sorted(cb.items())] for cs, cb in filtered_candidates],
                        "distinguishing_witness": info or {},
                    },
                )
            if verdict == "BUDGET_EXHAUSTED":
                return Rejected(
                    reason="HANDOFF_EQUIV_BUDGET_EXHAUSTED_NEED_OBSERVATION",
                    gate="GATE3_HANDOFF",
                    details=info or {},
                )
        next_node_buckets = rep_state[0]
        next_delayed_buffers = rep_state[1]
    else:
        if set(old_cur_buckets.keys()) != set(staged_gp.node_ids()):
            return Rejected(reason="HANDOFF_MISSING_MIGRATION_MAP_FOR_TOPOLOGY_CHANGE", gate="GATE3_HANDOFF")
        for nid, ob in old_cur_buckets.items():
            if not (0 <= ob < staged_gp.node_program(nid).num_buckets):
                return Rejected(reason=f"HANDOFF_BUCKET_OUT_OF_RANGE:{nid}:{ob}", gate="GATE3_HANDOFF")
        next_node_buckets = tuple(sorted(old_cur_buckets.items()))

    # Final tick-boundary re-check before atomic swap
    if live_graph.graph_program.graph_version != base_ver or live_graph.snapshot.live_step_seq != base_seq:
        return Stale(
            reason="CONCURRENT_TICK_OR_VERSION_CHANGE",
            expected_version=base_ver,
            actual_version=live_graph.graph_program.graph_version,
            expected_step_seq=base_seq,
            actual_step_seq=live_graph.snapshot.live_step_seq,
        )

    # Atomic commit!
    next_snapshot = LiveSnapshot(
        graph_version=staged_gp.graph_version,
        tick_idx=live_graph.snapshot.tick_idx,
        live_step_seq=live_graph.snapshot.live_step_seq,
        node_buckets=next_node_buckets,
        delayed_buffers=next_delayed_buffers,
    )
    live_graph.receipt_authority.consume(all_receipt_uids)
    live_graph.graph_program = staged_gp
    live_graph.snapshot = next_snapshot
    live_graph.provenance = merged_prov
    # Append new contracts WITHOUT ever overwriting existing contracts (collision already rejected above!)
    existing_by_id = {c.contract_id: c for c in migrated_old_contracts}
    for nc in all_new_contracts:
        existing_by_id[nc.contract_id] = nc
    live_graph.contracts = [existing_by_id[cid] for cid in sorted(existing_by_id.keys())]
    live_graph.active_mismatch_targets.clear()
    live_graph.ledger.snapshot_graph_footprint(staged_gp)

    return Committed(
        version_next=staged_gp.graph_version,
        snapshot_next=next_snapshot,
        reused_proofs_verified=tuple(sorted(reused_verified)),
    )
