"""CLUnity Reference Implementation v1 — Unified Depth-Agnostic `revise` Engine (Section 6).

Strictly obeys Section 6 of the CLUnity Engineering Specification:
- Same `revise(...)` codepath operates on root nodes AND child nodes (zero depth-branching!).
- Deterministic minimax-split reference policy over declared finite candidate domains:
    maximize (|C| - max_y |C_{p, y}|) / c(p)   (exact integer cross-multiplication, zero floats)
    tie-break by canonical public probe_id.
- Skips probing immediately when all consistent hypotheses in `C` agree on a valid candidate edit.
- Terminates cleanly with `Unknown` when budget is exhausted or all legal probes yield 0 gain while
  delivery-relevant ambiguity persists, and `Infeasible(scope, witness)` when consistent set is empty
  or all allowed candidates in the declared scope violate hard contracts.
- Includes unified proposal builders for all 5 evidence-driven edit types:
  1. Local parameter / factor rule (`G`-only repair with `F` proof-reuse claim verified by Gate 1)
  2. Bucket refinement & `4 -> 4` concept rotation via Moore re-quotienting (`/~`)
  3. Capacity-forced or cost-justified peer mitosis `1 -> 2` (`V -> W`) via `discover_product_factors` (`×`)
  4. Active out-edge switch (`SwitchOutEdge`) with recalibration & same-target `Infeasible` witness
  5. Pending disambiguation (`NeedProbe` for Gate 3 hot handoff) & `Unknown` / `Infeasible` abstention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .compiler import (
    ConcreteMachineSpec,
    build_section5_peer_two_node,
    build_section5_single_node,
    compile_behavioral_quotient,
    compile_factor_rule_table,
    discover_product_factors,
)
from .types_and_algebra import (
    BIPOLAR_ZERO,
    Binding,
    Bipolar,
    ContractCase,
    FactorDependency,
    FieldRoute,
    GraphProgram,
    Infeasible,
    InputCondSpec,
    LiveSnapshot,
    NeedProbe,
    NodeProgram,
    PortSpec,
    PracticeRecord,
    ProjectionRule,
    Proposal,
    ReceiverSpec,
    ResourceLedger,
    ReviseResult,
    StructuralProvenance,
    TaskContract,
    TransitionEntry,
    Unknown,
    canonical_sha256,
    encode_payload_val,
    require_nonneg_int,
)


# ---------------------------------------------------------------------------
# Candidate Hypothesis & Legal Probe Descriptors (Declared Finite Domain)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateHypothesis:
    """One member of the declared finite candidate interpretation domain `C`."""

    hypothesis_id: str
    # Predicts the exact public observation for a given probe_id
    probe_predictions: Tuple[Tuple[str, Any], ...]
    # Signature identifying which repair proposal this hypothesis authorizes (equal sig => same edit!)
    repair_key: str
    # Builds the concrete Proposal (or None if this hypothesis proves the scope infeasible)
    proposal_builder: Optional[Callable[[Tuple[str, ...]], Proposal]] = None
    infeasible_witness: Optional[Dict[str, Any]] = None

    def predict(self, probe_id: str) -> Any:
        for pid, val in self.probe_predictions:
            if pid == probe_id:
                return val
        raise KeyError(f"Hypothesis {self.hypothesis_id!r} missing prediction for probe {probe_id!r}")


@dataclass(frozen=True)
class LegalProbeSpec:
    """One legal billed probe permitted by the environment contract."""

    probe_id: str
    target_id: str
    request_payload: Tuple[Tuple[str, Any], ...]
    cost: int

    def __post_init__(self) -> None:
        c = require_nonneg_int(self.cost, "LegalProbeSpec.cost")
        if c <= 0:
            raise ValueError(f"Probe cost must be > 0, got {c}")


def select_minimax_probe(
    consistent_hypotheses: Sequence[CandidateHypothesis],
    legal_probes: Sequence[LegalProbeSpec],
    executed_probe_ids: Sequence[str],
    remaining_budget: int,
    *,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[Optional[LegalProbeSpec], int, bool]:
    """Deterministic minimax-split selector (Section 6): maximizes `(|C| - max_y |C_{p,y}|) / c(p)`.

    Uses exact integer cross-multiplication `(gain_a * cost_b > gain_b * cost_a)` (zero floats!),
    tie-breaking strictly by ascending `probe_id`.

    Returns `(best_probe_or_None, best_worst_case_split, any_positive_gain_ignoring_budget)`.
    """
    n_c = len(consistent_hypotheses)
    done = set(executed_probe_ids)
    best_probe: Optional[LegalProbeSpec] = None
    best_gain = 0
    best_cost = 1
    best_worst = n_c
    any_pos_unbudgeted = False

    for probe in sorted(legal_probes, key=lambda p: p.probe_id):
        if probe.probe_id in done:
            continue
        counts: Dict[str, int] = {}
        for hyp in consistent_hypotheses:
            obs_key = canonical_sha256(encode_payload_val(hyp.predict(probe.probe_id)))
            counts[obs_key] = counts.get(obs_key, 0) + 1
            if ledger is not None:
                ledger.structure_search_ops += 1
        worst_case = max(counts.values()) if counts else n_c
        gain = n_c - worst_case
        if gain <= 0:
            continue
        any_pos_unbudgeted = True
        if probe.cost > remaining_budget:
            continue
        # Exact rational comparison: gain / probe.cost > best_gain / best_cost
        if best_probe is None:
            is_better = True
        else:
            lhs = gain * best_cost
            rhs = best_gain * probe.cost
            if lhs > rhs:
                is_better = True
            elif lhs == rhs:
                is_better = probe.probe_id < best_probe.probe_id
            else:
                is_better = False
        if is_better:
            best_probe = probe
            best_gain = gain
            best_cost = probe.cost
            best_worst = worst_case

    return best_probe, best_worst, any_pos_unbudgeted


# ---------------------------------------------------------------------------
# Unified Entrypoint: revise (Section 1 & 6 — Same Code for Root & Child Nodes)
# ---------------------------------------------------------------------------

def revise(
    graph_version: int,
    public_history: Sequence[Mapping[str, Any]],
    budget: int,
    *,
    scope_name: str,
    candidate_hypotheses: Sequence[CandidateHypothesis],
    legal_probes: Sequence[LegalProbeSpec],
    used_receipt_uids: Sequence[str] = (),
    ledger: Optional[ResourceLedger] = None,
) -> ReviseResult:
    """Unified depth-agnostic `revise` entrypoint (Section 1 & 6).

    `revise(version, public_history, budget, ...) -> Proposal | NeedProbe | Unknown | Infeasible(scope, witness)`

    Filters `candidate_hypotheses` strictly against observed public probe receipts in `public_history`:
    1. Empty consistent set -> `Infeasible(scope, witness)`.
    2. All consistent hypotheses agree on the same feasible `repair_key` -> `Proposal` immediately.
    3. All consistent hypotheses prove infeasibility -> `Infeasible(scope, witness)`.
    4. Otherwise selects the minimax-split probe maximizing `(|C| - max_y |C_{p,y}|) / c(p)`:
       - Returns `NeedProbe` if an affordable positive-gain probe exists;
       - Returns `Unknown` if budget is insufficient or no legal probe can distinguish remaining hypotheses.
    """
    require_nonneg_int(graph_version, "graph_version")
    require_nonneg_int(budget, "budget")

    # Extract already-observed probe outcomes & spent budget strictly from public_history
    legal_probe_ids = {p.probe_id for p in legal_probes}
    observed_by_probe: Dict[str, Any] = {}
    executed_ids: List[str] = []
    spent = 0
    collected_receipt_uids: List[str] = list(used_receipt_uids)

    for entry in public_history:
        pr = entry.get("probe_receipt")
        if not isinstance(pr, Mapping):
            continue
        if pr.get("graph_version") != graph_version:
            continue
        req_pairs = pr.get("request_payload", ())
        req_dict = {str(p[0]): p[1] for p in req_pairs} if isinstance(req_pairs, (list, tuple)) else {}
        pid = req_dict.get("probe_id")
        if pid is not None:
            pid_s = str(pid)
            spent += int(pr.get("actual_cost_ops", 0))
            if legal_probe_ids and pid_s not in legal_probe_ids:
                continue
            observed_by_probe[pid_s] = pr.get("observed_value")
            if pid_s not in executed_ids:
                executed_ids.append(pid_s)
            ruid = pr.get("receipt_uid")
            if ruid is not None and str(ruid) not in collected_receipt_uids:
                collected_receipt_uids.append(str(ruid))

    # Filter candidate hypotheses against all public probe observations, recording explicit refutation witnesses
    consistent: List[CandidateHypothesis] = []
    refutations: List[Dict[str, Any]] = []
    for hyp in candidate_hypotheses:
        ok = True
        for pid_s, obs_enc in observed_by_probe.items():
            pred_enc = encode_payload_val(hyp.predict(pid_s))
            if pred_enc != obs_enc:
                ok = False
                refutations.append(
                    {
                        "hypothesis_id": hyp.hypothesis_id,
                        "observed": obs_enc,
                        "predicted": pred_enc,
                        "probe_id": pid_s,
                    }
                )
                break
            if ledger is not None:
                ledger.structure_search_ops += 1
        if ok:
            consistent.append(hyp)

    # Case 1: Empty consistent set -> Infeasible in declared scope (with independently replayable per-candidate witness!)
    if not consistent:
        return Infeasible(
            scope=scope_name,
            reason="ALL_CANDIDATES_REFUTED_BY_PUBLIC_HISTORY",
            witness={
                "executed_probes": executed_ids,
                "graph_version": graph_version,
                "kind": "DECLARED_SCOPE_REFUTATION_WITNESS",
                "observed_by_probe": observed_by_probe,
                "refutations": refutations,
                "total_candidates_checked": len(candidate_hypotheses),
            },
        )

    # Case 2: All consistent hypotheses agree on the same repair_key -> skip extra probes!
    repair_keys = sorted({h.repair_key for h in consistent})
    if len(repair_keys) == 1:
        rep = consistent[0]
        if rep.proposal_builder is None:
            return Infeasible(
                scope=scope_name,
                reason=f"ALL_CONSISTENT_HYPOTHESES_INFEASIBLE:{rep.repair_key}",
                witness={
                    "consistent_hypotheses": [h.hypothesis_id for h in consistent],
                    "details": rep.infeasible_witness or {},
                },
            )
        return rep.proposal_builder(tuple(collected_receipt_uids))

    # Case 3: Ambiguity persists -> deterministic minimax probe selection
    remaining_budget = max(0, budget - spent)
    best_probe, best_worst, any_pos_unbudgeted = select_minimax_probe(
        consistent,
        legal_probes,
        executed_ids,
        remaining_budget,
        ledger=ledger,
    )

    if best_probe is None:
        reason = (
            "BUDGET_EXHAUSTED_WITH_REMAINING_AMBIGUITY"
            if any_pos_unbudgeted
            else "INDISTINGUISHABLE_UNDER_ALLOWED_PROBES"
        )
        return Unknown(
            reason=reason,
            remaining_candidates=len(consistent),
            budget_spent=spent,
        )

    return NeedProbe(
        probe_id=best_probe.probe_id,
        target_id=best_probe.target_id,
        probe_request=best_probe.request_payload,
        estimated_cost=best_probe.cost,
        remaining_candidates=len(consistent),
        expected_worst_case_split=best_worst,
        reason=f"MINIMAX_DISCRIMINATE:{len(consistent)}->{best_worst}",
    )


# ---------------------------------------------------------------------------
# Concrete 5-Primitive Revision Proposal Builders (Root & Child Uniform)
# ---------------------------------------------------------------------------

def build_local_g_rule_proposal(
    *,
    base_gp: GraphProgram,
    base_prov: StructuralProvenance,
    base_step_seq: int,
    target_node_id: str,
    new_g_step: Callable[[int, str, int], int],
    new_u_cond_classes: Tuple[int, ...],
    new_contracts: Tuple[TaskContract, ...],
    receipt_uids: Tuple[str, ...],
    m_size: int = 4,
    f_step: Optional[Callable[[int, str], int]] = None,
) -> Proposal:
    """Builds a local `G`-only rule revision proposal working identically on:
      - a factored single node (`A`, claiming `F` proof reuse!), OR
      - a peer child node (`W` inside `V -> W -> B`, leaving `V` untouched!).
    """
    ver_next = base_gp.graph_version + 1
    if len(base_gp.node_ids()) == 1 and target_node_id == base_gp.node_ids()[0]:
        # Stage 2: TRUE in-node local G replacement! Replaces ONLY G's FactorRuleTable
        # inside `old_prog.factored_transition` — F's table is untouched, ZERO flat joint table generated!
        old_prog = base_gp.node_program(target_node_id)
        if old_prog.factored_transition is not None and "G" in old_prog.factored_transition.factor_map():
            old_g = old_prog.factored_transition.factor_map()["G"]
            new_g = compile_factor_rule_table(
                factor_name="G",
                domain_size=old_g.domain_size,
                stride=old_g.stride,
                actions=old_prog.actions,
                dep_factors=old_g.dep_factors,
                dep_cond_tables=(new_u_cond_classes,),
                rule_fn=lambda w, act, dc: new_g_step(w, act, dc[0]),
            )
            new_ft = old_prog.factored_transition.with_replaced_factor(new_g)
            new_prog = NodeProgram(
                program_id=old_prog.program_id,
                version=ver_next,
                num_buckets=old_prog.num_buckets,
                capacity_limit=old_prog.capacity_limit,
                init_bucket=old_prog.init_bucket,
                actions=old_prog.actions,
                input_ports=old_prog.input_ports,
                bias=old_prog.bias,
                weights=old_prog.weights,
                input_conds=old_prog.input_conds,
                transitions=(),
                output_fields=old_prog.output_fields,
                factored_transition=new_ft,
                fixed_point_certs=(),
            )
            cand_gp = GraphProgram(
                format_version=1,
                graph_version=ver_next,
                programs=(new_prog,),
                node_to_program=base_gp.node_to_program,
                bindings=base_gp.bindings,
                receivers=base_gp.receivers,
                certified_cycles=base_gp.certified_cycles,
            )
            old_f_dep = next(f for f in base_prov.factors if f.factor_name == "F")
            cand_prov = StructuralProvenance(
                graph_version=ver_next,
                state_to_bucket=base_prov.state_to_bucket,
                factors=(
                    old_f_dep,
                    FactorDependency("G", old_g.domain_size, ("F",), (("F", new_u_cond_classes),), new_g.rule_digest()),
                ),
                contracts=base_prov.contracts + new_contracts,
                public_history=base_prov.public_history,
            )
        else:
            old_b = base_gp.binding_map()[target_node_id]
            rec_id = old_b.receiver_id if old_b is not None else "B"
            cand_gp, cand_prov = build_section5_single_node(
                version=ver_next,
                m_size=m_size,
                capacity_limit=old_prog.capacity_limit,
                init_vw=(old_prog.init_bucket // m_size, old_prog.init_bucket % m_size),
                receiver_id=rec_id,
                f_step=f_step,
                g_step=new_g_step,
                u_cond_classes=new_u_cond_classes,
            )
        # Identity concrete state migration (v, w) -> A: m_size*v + w
        mig = tuple(((v, w), ((target_node_id, m_size * v + w),)) for v in range(m_size) for w in range(m_size))
        return Proposal(
            proposal_id=f"local_g_single_v{ver_next}",
            base_version=base_gp.graph_version,
            base_live_step_seq=base_step_seq,
            target_nodes=(target_node_id,),
            revision_kind="LOCAL_FACTOR_RULE",
            candidate_graph=cand_gp,
            candidate_provenance=cand_prov,
            new_contracts=new_contracts,
            receipt_uids=receipt_uids,
            state_migration_map=mig,
            reused_factor_proofs=("F",),
            split_reason="NONE",
        )

    # Child node `W` inside `V -> W -> B`: identical local G revision touching ONLY `W`!
    old_w = base_gp.node_program(target_node_id)
    old_v_id = next(nid for nid in base_gp.node_ids() if nid != target_node_id)
    old_v = base_gp.node_program(old_v_id)
    old_w_bind = base_gp.binding_map()[target_node_id]
    rec_id = old_w_bind.receiver_id if old_w_bind is not None else "B"

    # Keep V program completely untouched (same program_id & semantic digest!)
    unique_cls = sorted(set(new_u_cond_classes))
    new_v_cond = InputCondSpec(
        slot_id="v_in",
        op="net_map",
        value_map=tuple((v, new_u_cond_classes[v]) for v in range(m_size)),
        absent_class=-1,
        default_class=0,
        cond_cost=1,
    )
    w_trans = tuple(
        TransitionEntry(q=w, action=act, cond_tuple=(c,), q_next=new_g_step(w, act, c))
        for w in range(m_size)
        for act in old_w.actions
        for c in unique_cls
    )
    new_prog_w = NodeProgram(
        program_id=old_w.program_id,
        version=ver_next,
        num_buckets=old_w.num_buckets,
        capacity_limit=old_w.capacity_limit,
        init_bucket=old_w.init_bucket,
        actions=old_w.actions,
        input_ports=old_w.input_ports,
        bias=old_w.bias,
        weights=old_w.weights,
        input_conds=(new_v_cond,),
        transitions=w_trans,
        output_fields=old_w.output_fields,
    )
    cand_gp = GraphProgram(
        format_version=1,
        graph_version=ver_next,
        programs=(old_v, new_prog_w),
        node_to_program=base_gp.node_to_program,
        bindings=base_gp.bindings,
        receivers=base_gp.receivers,
        certified_cycles=base_gp.certified_cycles,
    )
    g_table = {f"{w}:{act}:{c}": new_g_step(w, act, c) for w in range(m_size) for act in old_w.actions for c in unique_cls}
    old_f = next(f for f in base_prov.factors if f.factor_name == "F")
    cand_prov = StructuralProvenance(
        graph_version=ver_next,
        state_to_bucket=base_prov.state_to_bucket,
        factors=(
            old_f,
            FactorDependency("G", m_size, ("F",), (("F", new_u_cond_classes),), canonical_sha256(g_table)),
        ),
        contracts=base_prov.contracts + new_contracts,
        public_history=base_prov.public_history,
    )
    mig = tuple(
        ((v, w), ((old_v_id, v), (target_node_id, w)))
        for v in range(m_size)
        for w in range(m_size)
    )
    return Proposal(
        proposal_id=f"local_g_child_{target_node_id}_v{ver_next}",
        base_version=base_gp.graph_version,
        base_live_step_seq=base_step_seq,
        target_nodes=(target_node_id,),
        revision_kind="LOCAL_FACTOR_RULE",
        candidate_graph=cand_gp,
        candidate_provenance=cand_prov,
        new_contracts=new_contracts,
        receipt_uids=receipt_uids,
        state_migration_map=mig,
        reused_factor_proofs=(),  # Section 6: v traverses modified node W -> must re-verify old delivery path!
        split_reason="NONE",
    )


def build_capacity_mitosis_proposal(
    *,
    base_gp: GraphProgram,
    base_step_seq: int,
    target_node_id: str,
    m_size: int,
    node_capacity_limit: int,
    f_step: Callable[[int, str], int],
    g_step: Callable[[int, str, int], int],
    u_cond_classes: Tuple[int, ...],
    new_contracts: Tuple[TaskContract, ...],
    receipt_uids: Tuple[str, ...],
    split_reason: str = "CAPACITY_FORCED",
    receiver_id: str = "B",
    init_vw: Tuple[int, int] = (2, 1),
) -> Proposal:
    """Builds a `1 -> 2` peer mitosis proposal (`A -> (V -> W -> B)`) with exact state migration map."""
    ver_next = base_gp.graph_version + 1
    cand_gp, cand_prov = build_section5_peer_two_node(
        version=ver_next,
        m_size=m_size,
        node_capacity_limit=node_capacity_limit,
        init_vw=init_vw,
        receiver_id=receiver_id,
        f_step=f_step,
        g_step=g_step,
        u_cond_classes=u_cond_classes,
    )
    mig = tuple(((v, w), (("V", v), ("W", w))) for v in range(m_size) for w in range(m_size))
    return Proposal(
        proposal_id=f"mitosis_{target_node_id}_v{ver_next}",
        base_version=base_gp.graph_version,
        base_live_step_seq=base_step_seq,
        target_nodes=(target_node_id,),
        revision_kind="MITOSIS_SPLIT",
        candidate_graph=cand_gp,
        candidate_provenance=cand_prov,
        new_contracts=new_contracts,
        receipt_uids=receipt_uids,
        state_migration_map=mig,
        split_reason=split_reason,
    )


def build_requotient_or_rotate_proposal(
    *,
    base_gp: GraphProgram,
    base_step_seq: int,
    target_node_id: str,
    concrete_spec: ConcreteMachineSpec,
    capacity_limit: int,
    bias_for_bucket_fn: Callable[[int, Tuple[Tuple[int, ...], ...]], Bipolar],
    output_fields: Tuple[ProjectionRule, ...],
    receiver_binding: Binding,
    receivers: Tuple[ReceiverSpec, ...],
    new_contracts: Tuple[TaskContract, ...],
    receipt_uids: Tuple[str, ...],
    ledger: Optional[ResourceLedger] = None,
) -> Union[Proposal, Infeasible]:
    """Re-compiles a node via Moore right-congruence (`/~`), supporting BOTH refinement and `4 -> 4` rotation.

    Returns `Infeasible(scope="SINGLE_NODE_CAPACITY", witness=...)` if minimal quotient exceeds `capacity_limit`.
    """
    cq = compile_behavioral_quotient(concrete_spec, ledger=ledger)
    if cq.num_buckets > capacity_limit:
        return Infeasible(
            scope="SINGLE_NODE_CAPACITY",
            reason=f"MINIMAL_QUOTIENT_EXCEEDS_CAPACITY:{cq.num_buckets}>{capacity_limit}",
            witness={
                "capacity_limit": capacity_limit,
                "minimal_buckets": cq.num_buckets,
                "target_node_id": target_node_id,
            },
        )
    ver_next = base_gp.graph_version + 1
    fibers = dict(cq.bucket_to_fiber)
    bias = tuple(bias_for_bucket_fn(b, fibers[b]) for b in range(cq.num_buckets))
    weights = tuple(() for _ in range(cq.num_buckets))
    transitions = tuple(
        TransitionEntry(q=q, action=act, cond_tuple=(), q_next=qn)
        for (q, act, _inp), qn in cq.bucket_transitions
    )
    prog = NodeProgram(
        program_id=f"prog_{target_node_id}_q{cq.num_buckets}_v{ver_next}",
        version=ver_next,
        num_buckets=cq.num_buckets,
        capacity_limit=capacity_limit,
        init_bucket=0,
        actions=concrete_spec.actions,
        input_ports=(),
        bias=bias,
        weights=weights,
        input_conds=(),
        transitions=transitions,
        output_fields=output_fields,
    )
    cand_gp = GraphProgram(
        format_version=1,
        graph_version=ver_next,
        programs=(prog,),
        node_to_program=((target_node_id, prog.program_id),),
        bindings=((target_node_id, receiver_binding),),
        receivers=receivers,
    )
    cand_prov = StructuralProvenance(
        graph_version=ver_next,
        state_to_bucket=((target_node_id, cq.state_to_bucket),),
        factors=(),
        contracts=new_contracts,
    )
    mig = tuple((cs, ((target_node_id, b),)) for cs, b in cq.state_to_bucket)
    return Proposal(
        proposal_id=f"requotient_{target_node_id}_v{ver_next}",
        base_version=base_gp.graph_version,
        base_live_step_seq=base_step_seq,
        target_nodes=(target_node_id,),
        revision_kind="REFINE_OR_ROTATE",
        candidate_graph=cand_gp,
        candidate_provenance=cand_prov,
        new_contracts=new_contracts,
        receipt_uids=receipt_uids,
        state_migration_map=mig,
    )


def build_switch_out_edge_proposal(
    *,
    base_gp: GraphProgram,
    base_prov: StructuralProvenance,
    base_step_seq: int,
    target_node_id: str,
    new_binding: Binding,
    recalibrated_bias: Optional[Tuple[Bipolar, ...]] = None,
    recalibrated_weights: Optional[Tuple[Tuple[Bipolar, ...], ...]] = None,
    new_contracts: Tuple[TaskContract, ...],
    receipt_uids: Tuple[str, ...],
    receiver_switch_migrations: Tuple[Tuple[str, str, str, str], ...] = (),
) -> Proposal:
    """Switches a node's single active out-edge to an alternative receiver with optional gain recalibration."""
    ver_next = base_gp.graph_version + 1
    old_prog = base_gp.node_program(target_node_id)
    new_prog = NodeProgram(
        program_id=old_prog.program_id,
        version=ver_next,
        num_buckets=old_prog.num_buckets,
        capacity_limit=old_prog.capacity_limit,
        init_bucket=old_prog.init_bucket,
        actions=old_prog.actions,
        input_ports=old_prog.input_ports,
        bias=old_prog.bias if recalibrated_bias is None else recalibrated_bias,
        weights=old_prog.weights if recalibrated_weights is None else recalibrated_weights,
        input_conds=old_prog.input_conds,
        transitions=old_prog.transitions,
        output_fields=old_prog.output_fields,
    )
    pmap = base_gp.program_map()
    pmap[new_prog.program_id] = new_prog
    bmap = base_gp.binding_map()
    bmap[target_node_id] = new_binding
    cand_gp = GraphProgram(
        format_version=1,
        graph_version=ver_next,
        programs=tuple(pmap[k] for k in sorted(pmap.keys())),
        node_to_program=base_gp.node_to_program,
        bindings=tuple(sorted(bmap.items())),
        receivers=base_gp.receivers,
        certified_cycles=base_gp.certified_cycles,
    )
    cand_prov = StructuralProvenance(
        graph_version=ver_next,
        state_to_bucket=base_prov.state_to_bucket,
        factors=base_prov.factors,
        contracts=base_prov.contracts + new_contracts,
        public_history=base_prov.public_history,
    )
    return Proposal(
        proposal_id=f"switch_edge_{target_node_id}_to_{new_binding.receiver_id}_v{ver_next}",
        base_version=base_gp.graph_version,
        base_live_step_seq=base_step_seq,
        target_nodes=(target_node_id,),
        revision_kind="SWITCH_OUT_EDGE",
        candidate_graph=cand_gp,
        candidate_provenance=cand_prov,
        new_contracts=new_contracts,
        receipt_uids=receipt_uids,
        state_migration_map=(),
        receiver_switch_migrations=receiver_switch_migrations,
    )
