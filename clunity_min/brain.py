"""Unified Minimal Evidence-Driven Brain: Zero Mode Switches, Single Check/Commit Escalation Ladder."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from .gate import CommitOutcome, LiveSystem, check_and_commit
from .kernel import PullbackReport, SupervisionTarget, detect_same_visible_conflict, run_pullback_revision
from .model import ContractCase, Frame, Graph, InFlightPacket, Obstruction, Proposal, Snapshot, TaskContract
from .structure import diagnose_and_rewire_principal, discover_product_and_mitosis, grow_expressivity_branches, refine_quotient_suffix
@dataclass(frozen=True)
class RevisionBudget:
    max_param: int = 8
    weight_caps: Optional[Mapping[str, int]] = None
    bias_caps: Optional[Mapping[str, int]] = None
    n_epochs: int = 160
    n_restarts: int = 4
    max_probes: int = 36
    max_seq_queries: int = 320
    rmse_cap: Optional[int] = None
    max_err_cap: Optional[int] = None
    growth_branches: int = 3
    use_anchor_init: bool = False
    learner_seed: int = 1
@dataclass(frozen=True)
class BrainOutcome:
    status: str  # "Committed" | "Unknown" | "Infeasible"
    edit_kind: str
    commit_outcome: Optional[CommitOutcome]
    pullback_report: Optional[PullbackReport]
    obstruction: Optional[Obstruction]
    probes_used: int
    training_ops: int
def _drain_pipe_contracts(live: LiveSystem, cand_g: Graph) -> Tuple[TaskContract, ...]:
    """Builds exact Gate 1 drain checks for any active delay=1 immutable_old packets."""
    out: List[TaskContract] = []
    bufs = live.snapshot.buffer_map()
    all_nids = tuple(sorted(cand_g.node_ids()))
    focus = live.snapshot.focus_map()
    for ch in cand_g.channels:
        if ch.delay == 1 and ch.immutable_old and ch.channel_id in bufs:
            pkt = bufs[ch.channel_id]
            out.append(
                TaskContract(
                    contract_id=f"drain_{ch.channel_id}",
                    receiver_id=pkt.dest_id,
                    slot_name=ch.dest_slot,
                    cases=(
                        ContractCase(
                            case_id=f"drain_case_{ch.channel_id}",
                            init_buckets=tuple((nid, 0) for nid in all_nids),
                            frames=(Frame(actions={nid: cand_g.node(nid).actions[0] for nid in all_nids}),),
                            receiver_id=pkt.dest_id,
                            slot_name=ch.dest_slot,
                            expected_seq=(pkt.value,),
                            focus=tuple((nid, focus.get(nid)) for nid in all_nids),
                            channel_init=(InFlightPacket(pkt.channel_id, pkt.source_id, pkt.dest_id, 0, pkt.value, cand_g.version),),
                        ),
                    ),
                )
            )
    return tuple(out)
def _submit_candidate(
    live: LiveSystem,
    cand_g: Graph,
    new_contract: Optional[TaskContract],
    receipt_uids: Sequence[str],
    edit_kind: str,
    token_prefix: str,
    *,
    proposed_focus: Optional[Mapping[str, Optional[str]]] = None,
    state_migration: Optional[Tuple[Tuple[str, Tuple[Tuple[int, int], ...]], ...]] = None,
) -> CommitOutcome:
    focus = dict(live.snapshot.focus_map()) if proposed_focus is None else dict(proposed_focus)
    for nid in cand_g.node_ids():
        focus.setdefault(nid, None)
    mig = state_migration or tuple((nid, ((b, b),)) for nid, b in live.snapshot.bucket_map().items())
    drain_cts = _drain_pipe_contracts(live, cand_g)
    new_cts = (new_contract,) if new_contract is not None else ()
    prop = Proposal(
        proposal_id=f"{token_prefix}_v{live.graph.version}",
        base_version=live.graph.version,
        commit_token=f"{token_prefix}_{live.snapshot.live_step_seq}_{cand_g.semantic_digest()[:8]}",
        candidate_graph=cand_g,
        proposed_focus=tuple(sorted(focus.items())),
        old_contracts=drain_cts,
        new_contracts=new_cts,
        receipt_uids=tuple(receipt_uids),
        state_migration=mig,
        edit_kind=edit_kind,
    )
    return check_and_commit(live, prop)
class UnifiedBrain:
    """Single zero-mode evidence-driven coordinator: Pullback -> Causal Rewire / `/~` Quotient / `×` Mitosis / Expressivity Growth -> Check/Commit."""
    def revise_and_commit(
        self,
        live: LiveSystem,
        *,
        target_node: str,
        episodes: Sequence[Tuple[Snapshot, Sequence[Frame], Sequence[SupervisionTarget]]],
        new_contract: Optional[TaskContract],
        receipt_uids: Sequence[str],
        trainable_nodes: Optional[Sequence[str]] = None,
        candidate_principals: Sequence[str] = (),
        probe_principal_fn: Optional[Callable[[str, int, int], Tuple[int, int]]] = None,
        sequential_actions: Sequence[str] = (),
        probe_seq_fn: Optional[Callable[[Tuple[str, ...]], int]] = None,
        live_prefix: Tuple[str, ...] = (),
        allow_expressivity_growth: bool = False,
        budget: RevisionBudget = RevisionBudget(),
        token_prefix: str = "unified",
    ) -> BrainOutcome:
        probes_used = 0
        ops_used = 0
        g0 = live.graph
        t_nodes = tuple(trainable_nodes) if trainable_nodes is not None else (target_node,)
        # Evidence step 0: check for same-visible conflict before wasting parameter updates
        conflict = detect_same_visible_conflict(g0, episodes, target_node) if episodes else None
        pb_rep: Optional[PullbackReport] = None
        # Step 1: Parameter & Learnable-Port Pullback (if input-output evidence has no obvious same-visible contradiction)
        if conflict is None and episodes:
            pb_rep = run_pullback_revision(
                g0,
                episodes,
                trainable_nodes=t_nodes,
                max_param=budget.max_param,
                weight_caps=budget.weight_caps,
                bias_caps=budget.bias_caps,
                n_epochs=budget.n_epochs,
                n_restarts=budget.n_restarts,
                learner_seed=budget.learner_seed,
                rmse_cap=budget.rmse_cap,
                max_err_cap=budget.max_err_cap,
                use_anchor_init=budget.use_anchor_init,
            )
            ops_used += pb_rep.training_ops
            if pb_rep.obstruction.kind == "NONE":
                out = _submit_candidate(live, pb_rep.candidate_graph, new_contract, receipt_uids, "param_patch", f"{token_prefix}_pb")
                if out.status == "Committed":
                    return BrainOutcome("Committed", "param_patch", out, pb_rep, None, probes_used, ops_used)
                conflict = Obstruction("EXPRESSIVITY_INSUFFICIENT", target_node, out.reason)
            else:
                conflict = pb_rep.obstruction
        # Step 2: Same-visible conflict with candidate external sources -> Causal Principal Rewiring
        if conflict is not None and conflict.kind == "SAME_VISIBLE_CONFLICT" and candidate_principals and probe_principal_fn is not None:
            rw = diagnose_and_rewire_principal(candidate_principals, probe_principal_fn, max_probes=budget.max_probes)
            probes_used += rw.probes_used
            if not rw.ok or rw.chosen_principal is None:
                return BrainOutcome("Unknown", "rewire_principal", None, pb_rep, rw.obstruction, probes_used, ops_used)
            new_focus = dict(live.snapshot.focus_map())
            new_focus[target_node] = rw.chosen_principal
            # Re-solve parameters on episodes updated with the newly discovered focus
            rewired_eps = tuple(
                (
                    Snapshot(s.version, s.tick_idx, s.live_step_seq, s.buckets, tuple(sorted(new_focus.items())), s.buffers, s.draining),
                    frs,
                    tgs,
                )
                for s, frs, tgs in episodes
            )
            rewired_ct = (
                TaskContract(
                    contract_id=new_contract.contract_id,
                    receiver_id=new_contract.receiver_id,
                    slot_name=new_contract.slot_name,
                    cases=tuple(
                        ContractCase(c.case_id, c.init_buckets, c.frames, c.receiver_id, c.slot_name, c.expected_seq, tuple(sorted(new_focus.items())), c.channel_init)
                        for c in new_contract.cases
                    ),
                    immutable_old=new_contract.immutable_old,
                    rmse_cap=new_contract.rmse_cap,
                    max_err_cap=new_contract.max_err_cap,
                )
                if new_contract is not None
                else None
            )
            pb2 = run_pullback_revision(
                g0,
                rewired_eps,
                trainable_nodes=t_nodes,
                max_param=budget.max_param,
                weight_caps=budget.weight_caps,
                bias_caps=budget.bias_caps,
                n_epochs=budget.n_epochs,
                n_restarts=budget.n_restarts,
                learner_seed=budget.learner_seed,
                rmse_cap=budget.rmse_cap,
                max_err_cap=budget.max_err_cap,
                use_anchor_init=budget.use_anchor_init,
            )
            ops_used += pb2.training_ops
            out = _submit_candidate(
                live, pb2.candidate_graph, rewired_ct, receipt_uids, "rewire_principal", f"{token_prefix}_rw", proposed_focus=new_focus
            )
            if out.status == "Committed":
                return BrainOutcome("Committed", "rewire_principal", out, pb2, None, probes_used, ops_used)
            return BrainOutcome("Unknown", "rewire_principal", out, pb2, Obstruction("UNKNOWN", target_node, out.reason), probes_used, ops_used)
        # Step 3: Sequential action alphabet available -> try `×` Product/Mitosis (when multi-action) then `/~` Adaptive Deep Suffix
        if sequential_actions and probe_seq_fn is not None:
            cap = g0.node(target_node).capacity_limit
            pm = None
            if len(sequential_actions) >= 2:
                pm = discover_product_and_mitosis(
                    g0, target_node, sequential_actions, probe_seq_fn, capacity_limit=cap, max_queries=max(40, budget.max_seq_queries), live_prefix=live_prefix
                )
                probes_used += pm.probes_used
                if pm.ok and pm.candidate_graph is not None:
                    out = _submit_candidate(
                        live, pm.candidate_graph, new_contract, receipt_uids, pm.edit_kind, f"{token_prefix}_pm", state_migration=pm.state_migration
                    )
                    if out.status == "Committed":
                        return BrainOutcome("Committed", pm.edit_kind, out, pb_rep, None, probes_used, ops_used)
                    return BrainOutcome("Unknown", pm.edit_kind, out, pb_rep, Obstruction("UNKNOWN", target_node, out.reason), probes_used, ops_used)
            qo = refine_quotient_suffix(
                g0, target_node, sequential_actions, probe_seq_fn, max_buckets=cap, max_queries=budget.max_seq_queries, seed=budget.learner_seed
            )
            probes_used += qo.probes_used
            if qo.ok and qo.candidate_graph is not None:
                mig = ((target_node, ((0, 0),)),)
                out = _submit_candidate(
                    live, qo.candidate_graph, new_contract, receipt_uids, "quotient_refine", f"{token_prefix}_quot", state_migration=mig
                )
                if out.status == "Committed":
                    return BrainOutcome("Committed", "quotient_refine", out, pb_rep, None, probes_used, ops_used)
            if pm is not None and pm.obstruction is not None and pm.obstruction.kind == "COUPLED_INFEASIBLE":
                return BrainOutcome("Infeasible", pm.edit_kind, None, pb_rep, pm.obstruction, probes_used, ops_used)
            if pm is not None and pm.obstruction is not None:
                return BrainOutcome("Unknown", pm.edit_kind, None, pb_rep, pm.obstruction, probes_used, ops_used)
            if qo.obstruction is not None:
                return BrainOutcome("Unknown", "quotient_refine", None, pb_rep, qo.obstruction, probes_used, ops_used)
        # Step 4: Insufficient single-node expressivity (no visible conflict, non-sequential) -> Grow homogeneous branches & Pullback!
        if allow_expressivity_growth and (conflict is None or conflict.kind == "EXPRESSIVITY_INSUFFICIENT"):
            grown_g = grow_expressivity_branches(
                g0, target_node, num_branches=budget.growth_branches, learnable_branches=False, seed=budget.learner_seed
            )
            grown_t_nodes = tuple(f"{target_node}_H{i + 1}" for i in range(budget.growth_branches)) + (target_node,)
            grown_w_caps = dict(budget.weight_caps or {})
            grown_b_caps = dict(budget.bias_caps or {})
            for bn in grown_t_nodes[:-1]:
                grown_w_caps.setdefault(bn, max(budget.max_param, 4))
                grown_b_caps.setdefault(bn, max(budget.max_param, 4))
            grown_w_caps.setdefault(target_node, max(budget.max_param, 4))
            grown_b_caps.setdefault(target_node, max(budget.max_param, 4))
            # Run pullback with grown network (reset snapshot buckets for new branch nodes while preserving existing focus/buckets)
            g_eps = tuple(
                (
                    Snapshot(grown_g.version, s.tick_idx, s.live_step_seq, tuple((nid, s.bucket_map().get(nid, 0)) for nid in sorted(grown_g.node_ids())), tuple((nid, s.focus_map().get(nid)) for nid in sorted(grown_g.node_ids())), s.buffers, s.draining),
                    frs,
                    tgs,
                )
                for s, frs, tgs in episodes
            )
            pb_g = run_pullback_revision(
                grown_g,
                g_eps,
                trainable_nodes=grown_t_nodes,
                max_param=budget.max_param,
                weight_caps=grown_w_caps,
                bias_caps=grown_b_caps,
                n_epochs=max(budget.n_epochs, 200),
                n_restarts=max(budget.n_restarts, 8),
                learner_seed=budget.learner_seed,
                rmse_cap=budget.rmse_cap,
                max_err_cap=budget.max_err_cap,
                use_anchor_init=budget.use_anchor_init,
            )
            ops_used += pb_g.training_ops
            if pb_g.obstruction.kind == "NONE":
                live_b = live.snapshot.bucket_map()
                mig = tuple((nid, ((live_b[nid], live_b[nid]),) if nid in live_b else ((0, 0),)) for nid in grown_t_nodes)
                out = _submit_candidate(
                    live, pb_g.candidate_graph, new_contract, receipt_uids, "grow_branch", f"{token_prefix}_gb", state_migration=mig
                )
                if out.status == "Committed":
                    return BrainOutcome("Committed", "grow_branch", out, pb_g, None, probes_used, ops_used)
                return BrainOutcome("Unknown", "grow_branch", out, pb_g, Obstruction("UNKNOWN", target_node, out.reason), probes_used, ops_used)
            return BrainOutcome("Unknown", "grow_branch", None, pb_g, pb_g.obstruction, probes_used, ops_used)
        return BrainOutcome("Unknown", "none", None, pb_rep, conflict or Obstruction("UNKNOWN", target_node), probes_used, ops_used)
