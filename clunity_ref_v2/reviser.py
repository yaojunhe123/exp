"""CLUnity v2 Unified Reviser: Cost-Benefit Principal Selection, Minimax Probing & Relation Proposals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .runtime import step_graph
from .types_and_algebra import (
    Bipolar,
    CandidateRelation,
    DeliveryContract,
    ExternalFrameV2,
    FactoredTransitionProgram,
    FieldRoute,
    GraphProgramV2,
    MutableResourceLedgerV2,
    NodeProgram,
    ProposalBatchV2,
    ReceiverSpec,
    TaskContractV2,
    make_initial_snapshot_v2,
)


@dataclass(frozen=True)
class PrincipalCandidateEval:
    target_id: Optional[str]  # target_id or None for ⊥
    delta_defect: int
    action_cost: int


@dataclass(frozen=True)
class MinimaxProbeOption:
    probe_id: str
    cost: int
    predict_fn: Callable[[Any], Any]


@dataclass(frozen=True)
class ReviseOutcomeV2:
    kind: str  # "PROPOSAL" | "NEED_PROBE" | "UNKNOWN" | "INFEASIBLE"
    proposal: Optional[ProposalBatchV2] = None
    probe_id: Optional[str] = None
    scope: Optional[str] = None
    witness: Optional[Tuple[Any, ...]] = None
    chosen_principal: Optional[str] = None


def select_principal_target(
    candidate_evals: Sequence[PrincipalCandidateEval],
    *,
    current_principal: Optional[str],
    stress_clues: Mapping[str, int] = (),
) -> Tuple[Optional[str], Optional[str]]:
    """Section 6: exact pure-integer cost-benefit ranking over `ΔL_Aj / c_Aj` (zero floats).

    Returns `(chosen_target_or_None_for_bottom, status)`.
      - Picks strictly positive `ΔL_Aj / c_Aj` maximizing `ΔL * c_best` vs `ΔL_best * c`.
      - If all proven non-positive (`ΔL <= 0`), returns `(None, "PROVEN_NONE_POSITIVE")` => ⊥.
      - Ties prefer `current_principal`, then higher `stress_clues[target_id]`, then lexicographic `target_id`.
    """
    positives = [e for e in candidate_evals if e.delta_defect > 0 and e.action_cost > 0]
    if not positives:
        return None, "PROVEN_NONE_POSITIVE"

    best = positives[0]
    for cand in positives[1:]:
        lhs = cand.delta_defect * best.action_cost
        rhs = best.delta_defect * cand.action_cost
        if lhs > rhs:
            best = cand
        elif lhs == rhs:
            if cand.target_id == current_principal and best.target_id != current_principal:
                best = cand
            elif best.target_id != current_principal and cand.target_id != current_principal:
                c_st = stress_clues.get(cand.target_id or "", 0) if stress_clues else 0
                b_st = stress_clues.get(best.target_id or "", 0) if stress_clues else 0
                if (c_st, -(0 if cand.target_id is None else 1), best.target_id or "") > (
                    b_st,
                    -(0 if best.target_id is None else 1),
                    cand.target_id or "",
                ):
                    best = cand
    return best.target_id, "SELECTED"


def select_minimax_probe(
    candidates: Sequence[Any],
    probes: Sequence[MinimaxProbeOption],
    *,
    budget_remaining: int,
    ledger: Optional[MutableResourceLedgerV2] = None,
) -> Optional[MinimaxProbeOption]:
    """Section 6 deterministic minimax probe maximizing `(|C| - max_y |C_{p,y}|) / c(p)` via integers."""
    n = len(candidates)
    if n <= 1 or budget_remaining <= 0:
        return None
    best_p: Optional[MinimaxProbeOption] = None
    best_gain = -1
    best_cost = 1

    for p in sorted(probes, key=lambda pr: pr.probe_id):
        if p.cost <= 0 or p.cost > budget_remaining:
            continue
        counts: Dict[Any, int] = {}
        for h in candidates:
            y = p.predict_fn(h)
            counts[y] = counts.get(y, 0) + 1
            if ledger is not None:
                ledger.structure_search_ops += 1
        max_bucket = max(counts.values()) if counts else n
        gain = n - max_bucket
        if gain <= 0:
            continue
        if best_p is None or (gain * best_cost > best_gain * p.cost) or (
            gain * best_cost == best_gain * p.cost and p.probe_id < best_p.probe_id
        ):
            best_p = p
            best_gain = gain
            best_cost = p.cost
    return best_p


def build_switch_principal_proposal(
    *,
    proposal_id: str,
    gp: GraphProgramV2,
    live_tick_idx: int,
    live_step_seq: int,
    commit_token: str,
    owner_node: str,
    current_focus: Mapping[str, Optional[str]],
    new_principal: Optional[str],
    old_contracts: Tuple[TaskContractV2, ...],
    new_contracts: Tuple[TaskContractV2, ...],
    receipt_uids: Tuple[str, ...],
    draining_channel_policies: Tuple[Tuple[str, str], ...] = (),
    new_owner_program: Optional[NodeProgram] = None,
    reused_old_contract_ids: Tuple[str, ...] = (),
    qualitative_transition_claim: Optional[Tuple[str, str]] = None,
) -> ProposalBatchV2:
    """Constructs a `SwitchPrincipal(A, B, C)` proposal leaving delivery contracts intact unless compounded."""
    old_p = current_focus.get(owner_node)
    new_focus = dict(current_focus)
    new_focus[owner_node] = new_principal

    new_progs = list(gp.programs)
    if new_owner_program is not None:
        old_pid = gp.node_program(owner_node).program_id
        new_progs = [new_owner_program if p.program_id == old_pid else p for p in gp.programs]

    cand_gp = GraphProgramV2(
        format_version=2,
        graph_version=gp.graph_version + 1,
        programs=tuple(new_progs),
        node_to_program=gp.node_to_program,
        candidate_relations=gp.candidate_relations,
        delivery_contracts=gp.delivery_contracts,
        receivers=gp.receivers,
        certified_cycles=gp.certified_cycles,
        composite_interface=gp.composite_interface,
        legacy_undetermined_focus_note=gp.legacy_undetermined_focus_note,
    )
    return ProposalBatchV2(
        proposal_id=proposal_id,
        base_graph_version=gp.graph_version,
        base_tick_idx=live_tick_idx,
        base_live_step_seq=live_step_seq,
        commit_token=commit_token,
        target_scope=f"SwitchPrincipal({owner_node}:{old_p}->{new_principal})",
        candidate_graph_program=cand_gp,
        candidate_graph_digest=cand_gp.semantic_digest(),
        proposed_principal_focus=tuple((k, new_focus[k]) for k in sorted(new_focus)),
        old_contracts=old_contracts,
        new_contracts=new_contracts,
        evidence_receipt_uids=receipt_uids,
        draining_channel_policies=draining_channel_policies,
        reused_old_contract_ids=reused_old_contract_ids,
        qualitative_transition_claim=qualitative_transition_claim,
        operations_summary=(f"SwitchPrincipal({owner_node},{old_p},{new_principal})",),
    )


def build_rebind_delivery_proposal(
    *,
    proposal_id: str,
    gp: GraphProgramV2,
    live_tick_idx: int,
    live_step_seq: int,
    commit_token: str,
    channel_id: str,
    new_destination: str,
    current_focus: Mapping[str, Optional[str]],
    old_contracts: Tuple[TaskContractV2, ...],
    new_contracts: Tuple[TaskContractV2, ...],
    receipt_uids: Tuple[str, ...],
    new_field_routes: Optional[Tuple[FieldRoute, ...]] = None,
    new_delay: Optional[int] = None,
    new_programs: Optional[Tuple[NodeProgram, ...]] = None,
    extra_receivers: Tuple[ReceiverSpec, ...] = (),
) -> ProposalBatchV2:
    """Constructs a `RebindDelivery(channel_id, new_destination)` proposal without modifying principal_focus."""
    new_dcs = []
    found = False
    for dc in gp.delivery_contracts:
        if dc.channel_id == channel_id:
            found = True
            new_dcs.append(
                DeliveryContract(
                    channel_id=dc.channel_id,
                    source_id=dc.source_id,
                    destination=new_destination,
                    field_routes=dc.field_routes if new_field_routes is None else new_field_routes,
                    delay=dc.delay if new_delay is None else new_delay,
                    contract_kind=dc.contract_kind,
                    init_payload=dc.init_payload,
                    task_scope=dc.task_scope,
                    immutable_old=dc.immutable_old,
                )
            )
        else:
            new_dcs.append(dc)
    if not found:
        raise KeyError(f"Unknown delivery channel_id {channel_id!r}")

    rec_map = gp.receiver_map()
    for er in extra_receivers:
        rec_map[er.receiver_id] = er

    cand_gp = GraphProgramV2(
        format_version=2,
        graph_version=gp.graph_version + 1,
        programs=gp.programs if new_programs is None else new_programs,
        node_to_program=gp.node_to_program,
        candidate_relations=gp.candidate_relations,
        delivery_contracts=tuple(new_dcs),
        receivers=tuple(rec_map[k] for k in sorted(rec_map)),
        certified_cycles=gp.certified_cycles,
        composite_interface=gp.composite_interface,
        legacy_undetermined_focus_note=gp.legacy_undetermined_focus_note,
    )
    return ProposalBatchV2(
        proposal_id=proposal_id,
        base_graph_version=gp.graph_version,
        base_tick_idx=live_tick_idx,
        base_live_step_seq=live_step_seq,
        commit_token=commit_token,
        target_scope=f"RebindDelivery({channel_id}->{new_destination})",
        candidate_graph_program=cand_gp,
        candidate_graph_digest=cand_gp.semantic_digest(),
        proposed_principal_focus=tuple((k, current_focus[k]) for k in sorted(current_focus)),
        old_contracts=old_contracts,
        new_contracts=new_contracts,
        evidence_receipt_uids=receipt_uids,
        operations_summary=(f"RebindDelivery({channel_id},{new_destination})",),
    )


def revise(
    gp: GraphProgramV2,
    *,
    current_focus: Mapping[str, Optional[str]],
    candidates: Sequence[Any],
    consistent_mask_fn: Callable[[Any], bool],
    probes: Sequence[MinimaxProbeOption],
    budget_remaining: int,
    candidate_to_proposal_fn: Callable[[Any], ProposalBatchV2],
    exhaustive_obstruction_witness: Optional[Tuple[Any, ...]] = None,
    scope_tag: str = "declared_scope",
    ledger: Optional[MutableResourceLedgerV2] = None,
) -> ReviseOutcomeV2:
    """Section 6 unified `revise(version, public_history, budget) -> Proposal | NeedProbe | Unknown | Infeasible`."""
    consistent = [c for c in candidates if consistent_mask_fn(c)]
    if not consistent:
        if exhaustive_obstruction_witness is not None:
            return ReviseOutcomeV2(
                kind="INFEASIBLE",
                scope=scope_tag,
                witness=exhaustive_obstruction_witness,
            )
        return ReviseOutcomeV2(kind="UNKNOWN", scope=scope_tag)

    if len(consistent) == 1:
        prop = candidate_to_proposal_fn(consistent[0])
        return ReviseOutcomeV2(kind="PROPOSAL", proposal=prop, scope=scope_tag)

    # Check if all consistent hypotheses already map to the same concrete proposal digest
    digests = {candidate_to_proposal_fn(c).candidate_graph_digest for c in consistent}
    if len(digests) == 1:
        prop = candidate_to_proposal_fn(consistent[0])
        return ReviseOutcomeV2(kind="PROPOSAL", proposal=prop, scope=scope_tag)

    probe = select_minimax_probe(consistent, probes, budget_remaining=budget_remaining, ledger=ledger)
    if probe is not None:
        return ReviseOutcomeV2(kind="NEED_PROBE", probe_id=probe.probe_id, scope=scope_tag)

    return ReviseOutcomeV2(kind="UNKNOWN", scope=scope_tag)
