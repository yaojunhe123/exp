"""Stage 6 Online Causal Principal Drift (`B -> C` with Adversarial Decoy `D` & Live Check/Commit)."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from clunity_ref_v2 import (
    BIPOLAR_ZERO,
    Bipolar,
    CandidateRelation,
    CommitOutcomeV2,
    ContractCaseV2,
    DeliveryContract,
    ExternalFrameV2,
    FieldRoute,
    GraphProgramV2,
    InFlightPacket,
    LiveGraphV2,
    LiveSnapshotV2,
    MutableResourceLedgerV2,
    NodeProgram,
    PortSpec,
    PracticeOracleAuthority,
    ProjectionRule,
    ProposalBatchV2,
    ReceiverSpec,
    StructuralProvenanceV2,
    TaskContractV2,
    TransitionEntry,
    assert_no_floats,
    canonical_sha256,
    check_and_commit,
    make_initial_snapshot_v2,
    step_graph,
)

from .isolated_host import IsolationRunResultV2, _stage_minimal_sandbox


def _lcg_next(state: int) -> int:
    return (6364136223846793005 * state + 1442695040888963407) & ((1 << 64) - 1)


def _encode_net_bipolar(target_net: int) -> Bipolar:
    """Encodes integer net in [-5, 5] as opposing non-zero Bipolar inside [1..6]^2."""
    if target_net >= 0:
        return Bipolar(target_net + 1, 1)
    return Bipolar(1, -target_net + 1)


@dataclass(frozen=True)
class OnlinePrincipalDriftTask:
    stage_id: str
    seed: int
    total_ticks: int
    max_probes: int
    pr_delay: int
    candidate_relations: Tuple[CandidateRelation, ...]
    registered_env_receivers: Tuple[ReceiverSpec, ...]
    input_ports_spec: Tuple[PortSpec, ...]
    x_ord_stream: Tuple[Bipolar, ...]
    env_stream: Tuple[Mapping[str, Mapping[str, Bipolar]], ...]
    # Private ground-truth secrets (never exposed to learner!)
    t_drift: int
    true_pre_principal: str
    true_post_principal: str
    decoy_principal: str
    b_pre: int
    w_ord_pre: int
    w_pr_pre: int
    b_post: int
    w_ord_post: int
    w_pr_post: int
    task_summary: Mapping[str, Any] = field(default_factory=dict)

    def fn_pre(self, x_ord: Bipolar, p_b: Bipolar) -> int:
        return self.b_pre + self.w_ord_pre * x_ord.net + self.w_pr_pre * p_b.net

    def fn_post(self, x_ord: Bipolar, p_c: Bipolar) -> int:
        return self.b_post + self.w_ord_post * x_ord.net + self.w_pr_post * p_c.net

    def public_spec(self) -> Dict[str, Any]:
        return {
            "actions": ["STEP"],
            "candidate_relations": [c.to_json() for c in self.candidate_relations],
            "has_sequence_actions": 0,
            "input_ports": [p.to_json() for p in self.input_ports_spec],
            "max_episode_len": 1,
            "max_probes": self.max_probes,
            "max_queries": self.max_probes,
            "output_max": 64,
            "output_min": -64,
            "pr_delay": self.pr_delay,
            "query_bounds": {"x_ord": [0, 4]},
            "registered_env_receivers": [r.to_json() for r in self.registered_env_receivers],
            "total_ticks": self.total_ticks,
        }


def generate_online_drift_task_v2(seed: int, *, max_probes: int = 36) -> OnlinePrincipalDriftTask:
    """Generates a deterministic online causal drift episode `B -> C` with passive-collinear decoy `D`."""
    rng = ((seed + 1) * 900049 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    k_cands = 6
    perm = list(range(k_cands))
    for i in range(k_cands - 1, 0, -1):
        j = rand_int(i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    true_pre = f"E{perm[0]}"
    true_post = f"E{perm[1]}"
    decoy_id = f"E{perm[2]}"

    pr_delay = 1 if (seed % 4 == 0) else 0
    t_drift = (14, 16, 18, 20)[rand_int(4)]
    total_ticks = 36
    max_probes_eff = max(0, int(max_probes))

    b_pre = (-2, -1, 0, 1, 2)[rand_int(5)]
    w_ord_pre = (-2, -1, 1, 2)[rand_int(4)]
    w_pr_pre = (-1, 1)[rand_int(2)]

    b_post = (-2, -1, 0, 1, 2)[rand_int(5)]
    w_ord_post = (-2, -1, 1, 2)[rand_int(4)]
    w_pr_post = (-1, 1)[rand_int(2)]
    d_off_pre = (-1, 1)[rand_int(2)]
    d_off_post = (-1, 1)[rand_int(2)]

    cand_rels = tuple(
        CandidateRelation(
            owner_node="N0",
            target_id=f"E{j}",
            task_scope="main",
            channel_id=f"ch_E{j}_to_N0",
            permitted_routes=(FieldRoute("p_val", "p_in"),),
            delay=pr_delay,
            target_is_external=True,
            init_payload=(("p_val", BIPOLAR_ZERO),),
        )
        for j in range(k_cands)
    )
    reg_recs = tuple(
        ReceiverSpec(
            receiver_id=f"E{j}",
            ports=(PortSpec("p_val", "bipolar", min_val=0, max_val=6, bit_width=8),),
            is_registered_env_object=True,
            readable_fields=("p_val",),
        )
        for j in range(k_cands)
    )
    in_ports = (
        PortSpec("x_ord", "bipolar", min_val=0, max_val=4, bit_width=8, optional=False, absent_behavior="zero", accepts_external=True),
        PortSpec("p_in", "bipolar", min_val=0, max_val=6, bit_width=8, optional=True, absent_behavior="zero", accepts_external=False),
    )

    x_stream: List[Bipolar] = []
    env_stream: List[Dict[str, Dict[str, Bipolar]]] = []
    for t in range(total_ticks):
        # Opposing-pole ordinary input in [1..3] x [0..2] -> natural confluence stress τ_fwd > 0
        x_t = Bipolar(1 + rand_int(3), rand_int(3))
        x_stream.append(x_t)

        ed: Dict[str, Dict[str, Bipolar]] = {}
        for j in range(k_cands):
            eid = f"E{j}"
            # Keep net in [-2, 2] so decoy offset +-1 stays cleanly within [1..4]^2
            p_v = 1 + rand_int(3)
            n_v = 1 + rand_int(3)
            if t > 0 and p_v - n_v == env_stream[-1][eid]["p_val"].net:
                p_v = (p_v % 3) + 1
            ed[eid] = {"p_val": Bipolar(p_v, n_v)}

        # Make decoy D perfectly passive-collinear with true_pre (for t < t_drift) and true_post (for t >= t_drift)!
        src_t = true_pre if t < t_drift else true_post
        off_t = d_off_pre if t < t_drift else d_off_post
        ed[decoy_id] = {"p_val": _encode_net_bipolar(ed[src_t]["p_val"].net + off_t)}
        env_stream.append(ed)

    # Ensure observable live mismatch at t_drift (and t_drift + 1) if pre/post laws happen to coincide
    for adj_t in (t_drift - pr_delay, t_drift + 1 - pr_delay):
        t_obs = adj_t + pr_delay
        if 0 <= adj_t < total_ticks and 0 <= t_obs < total_ticks:
            x_o = x_stream[t_obs]
            pb = env_stream[adj_t][true_pre]["p_val"]
            pc = env_stream[adj_t][true_post]["p_val"]
            y_pre = b_pre + w_ord_pre * x_o.net + w_pr_pre * pb.net
            y_post = b_post + w_ord_post * x_o.net + w_pr_post * pc.net
            if y_pre == y_post:
                new_net = 2 if pc.net <= 0 else -2
                env_stream[adj_t][true_post] = {"p_val": _encode_net_bipolar(new_net)}
                if adj_t >= t_drift:
                    env_stream[adj_t][decoy_id] = {"p_val": _encode_net_bipolar(new_net + d_off_post)}

    return OnlinePrincipalDriftTask(
        stage_id="stage6_online_principal_drift",
        seed=seed,
        total_ticks=total_ticks,
        max_probes=max_probes_eff,
        pr_delay=pr_delay,
        candidate_relations=cand_rels,
        registered_env_receivers=reg_recs,
        input_ports_spec=in_ports,
        x_ord_stream=tuple(x_stream),
        env_stream=tuple(env_stream),
        t_drift=t_drift,
        true_pre_principal=true_pre,
        true_post_principal=true_post,
        decoy_principal=decoy_id,
        b_pre=b_pre,
        w_ord_pre=w_ord_pre,
        w_pr_pre=w_pr_pre,
        b_post=b_post,
        w_ord_post=w_ord_post,
        w_pr_post=w_pr_post,
        task_summary={
            "B": true_pre,
            "C": true_post,
            "D": decoy_id,
            "b_post": b_post,
            "b_pre": b_pre,
            "pr_delay": pr_delay,
            "t_drift": t_drift,
            "total_ticks": total_ticks,
            "w_ord_post": w_ord_post,
            "w_ord_pre": w_ord_pre,
            "w_pr_post": w_pr_post,
            "w_pr_pre": w_pr_pre,
        },
    )


def _build_initial_online_live_graph(
    task: OnlinePrincipalDriftTask,
    *,
    init_buckets: int,
    max_buckets: int,
) -> Tuple[GraphProgramV2, LiveGraphV2, TaskContractV2]:
    t_n0 = tuple(TransitionEntry(q, "STEP", (), q) for q in range(init_buckets))
    p_n0 = NodeProgram(
        program_id="prog_N0",
        version=1,
        num_buckets=init_buckets,
        capacity_limit=max_buckets,
        init_bucket=0,
        actions=("STEP",),
        input_ports=task.input_ports_spec,
        bias=tuple(BIPOLAR_ZERO for _ in range(init_buckets)),
        weights=tuple((BIPOLAR_ZERO, BIPOLAR_ZERO) for _ in range(init_buckets)),
        input_conds=(),
        transitions=t_n0,
        output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=16),),
    )
    p_hold = NodeProgram(
        program_id="prog_H_OLD",
        version=1,
        num_buckets=1,
        capacity_limit=1,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(task.input_ports_spec[0],),
        bias=(BIPOLAR_ZERO,),
        weights=((Bipolar(1, 0),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("old_out", "net", param_a=0, result_kind="scalar", bit_width=16),),
    )
    recs = (
        ReceiverSpec("OUT_MAIN", (PortSpec("out", "scalar", min_val=-64, max_val=64, bit_width=16),)),
        ReceiverSpec("OUT_OLD", (PortSpec("old_out", "scalar", min_val=-64, max_val=64, bit_width=16),)),
    ) + task.registered_env_receivers
    dcs = (
        DeliveryContract("out_main", "N0", "OUT_MAIN", (FieldRoute("out", "out"),), delay=0, contract_kind="fixed_delivery"),
        DeliveryContract(
            "ch_old_pipe",
            "H_OLD",
            "OUT_OLD",
            (FieldRoute("old_out", "old_out"),),
            delay=1,
            contract_kind="fixed_delivery",
            init_payload=(("old_out", 0),),
        ),
    )
    gp = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(p_hold, p_n0),
        node_to_program=(("H_OLD", "prog_H_OLD"), ("N0", "prog_N0")),
        candidate_relations=task.candidate_relations,
        delivery_contracts=dcs,
        receivers=recs,
    )
    old_contract = TaskContractV2(
        contract_id="old_task_H_OLD",
        receiver_id="OUT_OLD",
        field_name="old_out",
        cases=(
            ContractCaseV2(
                case_id="old_pipe_3tick",
                init_buckets=(("H_OLD", 0), ("N0", 0)),
                action_sequence=("STEP", "STEP", "STEP"),
                receiver_id="OUT_OLD",
                field_name="old_out",
                expected_sequence=(0, 2, -3),
                external_inputs_seq=(
                    (("H_OLD", (("x_ord", Bipolar(2, 0)),)), ("N0", (("x_ord", Bipolar(1, 0)),))),
                    (("H_OLD", (("x_ord", Bipolar(0, 3)),)), ("N0", (("x_ord", Bipolar(0, 1)),))),
                    (("H_OLD", (("x_ord", Bipolar(3, 1)),)), ("N0", (("x_ord", Bipolar(1, 1)),))),
                ),
                channel_init=(
                    InFlightPacket("ch_old_pipe", "H_OLD", "OUT_OLD", 1, 0, (("old_out", 0),)),
                ),
            ),
        ),
        immutable_old=True,
    )
    snap0 = make_initial_snapshot_v2(gp, {"H_OLD": None, "N0": None})
    prov = StructuralProvenanceV2(1, (), (old_contract,))
    oracle = PracticeOracleAuthority(f"phase1_2_stage6_seed_{task.seed}")
    lg = LiveGraphV2(gp, snap0, prov, oracle)
    return gp, lg, old_contract


def _apply_deterministic_perturbation(base_b: Bipolar, delta: Sequence[int]) -> Bipolar:
    """Perturbs a candidate source strictly within [0..6]^2 ensuring perturbed.net != base_b.net."""
    dp = int(delta[0]) if len(delta) >= 1 else 2
    dn = int(delta[1]) if len(delta) >= 2 else 0
    if dp == dn:
        dp += 2
    p2 = max(0, min(6, base_b.pos + dp))
    n2 = max(0, min(6, base_b.neg + dn))
    if (p2 - n2) == base_b.net:
        # Flip direction inside [0..6]^2 so net strictly changes!
        p2 = max(0, min(6, base_b.pos - 2)) if base_b.pos >= 2 else min(6, base_b.pos + 2)
        n2 = base_b.neg
        if (p2 - n2) == base_b.net:
            n2 = max(0, min(6, base_b.neg - 2)) if base_b.neg >= 2 else min(6, base_b.neg + 2)
    return Bipolar(p2, n2)


def _has_causal_intervention_witness(
    new_pr: str,
    cand_ids: Sequence[str],
    valid_ev_items: Sequence[Tuple[str, Any, Tuple[Bipolar, Mapping[str, Mapping[str, Bipolar]], int]]],
) -> bool:
    """Public-receipt check: requires two receipts matching x_ord & non-target sources where perturbing `new_pr` changes y."""
    for i in range(len(valid_ev_items)):
        _u1, reg1, (x1, env1, y1) = valid_ev_items[i]
        for j in range(i + 1, len(valid_ev_items)):
            _u2, reg2, (x2, env2, y2) = valid_ev_items[j]
            if not (
                (reg1.direction == "probe" and reg1.target_id == new_pr)
                or (reg2.direction == "probe" and reg2.target_id == new_pr)
            ):
                continue
            if x1 != x2:
                continue
            if any(env1[eid]["p_val"] != env2[eid]["p_val"] for eid in cand_ids if eid != new_pr):
                continue
            if env1[new_pr]["p_val"].net == env2[new_pr]["p_val"].net:
                continue
            if y1 != y2:
                return True
    return False


def validate_and_commit_online_proposal(
    *,
    live_graph: LiveGraphV2,
    gp0: GraphProgramV2,
    old_contract: TaskContractV2,
    cand_gp: GraphProgramV2,
    proposed_focus: Mapping[str, Optional[str]],
    evidence_receipt_uids: Sequence[str],
    receipt_evidence_map: Mapping[str, Tuple[Bipolar, Mapping[str, Mapping[str, Bipolar]], int]],
    qualitative_transition_claim: Optional[Tuple[str, str]],
    draining_channel_policies: Sequence[Tuple[str, str]],
    commit_token: str,
    proposal_id: str,
    max_buckets: int,
    pr_delay: int,
    commit_ledger: Optional[MutableResourceLedgerV2] = None,
) -> CommitOutcomeV2:
    """Host-enforced online proposal validator: ignores any proposer flags, verifies causal witness + Gate 1..4."""
    if cand_gp.node_program("H_OLD").semantic_digest() != gp0.node_program("H_OLD").semantic_digest():
        return CommitOutcomeV2("Rejected", "CANDIDATE_MODIFIED_H_OLD", live_graph.gp.graph_version)
    if (
        sorted(cand_gp.candidate_relations, key=lambda c: c.channel_id)
        != sorted(gp0.candidate_relations, key=lambda c: c.channel_id)
        or sorted(cand_gp.delivery_contracts, key=lambda d: d.channel_id)
        != sorted(gp0.delivery_contracts, key=lambda d: d.channel_id)
    ):
        return CommitOutcomeV2("Rejected", "CANDIDATE_MODIFIED_GRAPH_CONTRACTS", live_graph.gp.graph_version)
    if cand_gp.node_program("N0").num_buckets > max_buckets:
        return CommitOutcomeV2("Rejected", "CANDIDATE_EXCEEDED_MAX_BUCKETS", live_graph.gp.graph_version)

    uids = tuple(str(u) for u in evidence_receipt_uids)
    # 1. Verify every explicitly cited receipt UID is authentic (reject forged/stale UIDs)
    for uid in uids:
        reg = live_graph.registered_receipts.get(uid)
        if (
            reg is None
            or uid not in receipt_evidence_map
            or reg.graph_version != live_graph.gp.graph_version
            or reg.tick_idx != live_graph.snapshot.tick_idx
            or reg.live_step_seq != live_graph.snapshot.live_step_seq
            or not live_graph.oracle.verify_receipt(reg)
        ):
            return CommitOutcomeV2("Rejected", f"INVALID_OR_STALE_RECEIPT:{uid}", live_graph.gp.graph_version)

    # 2. Authoritative boundary closure: pull ALL registered receipts at current (version, tick, seq)
    #    so a proposer can NEVER hide a conflicting receipt by omitting its UID!
    all_boundary_ev_items: List[Tuple[str, Any, Tuple[Bipolar, Mapping[str, Mapping[str, Bipolar]], int]]] = []
    for uid, reg in sorted(live_graph.registered_receipts.items()):
        if (
            uid in receipt_evidence_map
            and reg.graph_version == live_graph.gp.graph_version
            and reg.tick_idx == live_graph.snapshot.tick_idx
            and reg.live_step_seq == live_graph.snapshot.live_step_seq
            and live_graph.oracle.verify_receipt(reg)
        ):
            all_boundary_ev_items.append((uid, reg, receipt_evidence_map[uid]))

    cur_focus = live_graph.snapshot.focus_map()
    cur_pr = cur_focus.get("N0")
    new_pr = proposed_focus.get("N0")
    principal_changed = new_pr != cur_pr
    cand_ids = tuple(cr.target_id for cr in gp0.candidate_relations)

    if principal_changed:
        if (
            new_pr is None
            or len(all_boundary_ev_items) < 2
            or not _has_causal_intervention_witness(new_pr, cand_ids, all_boundary_ev_items)
        ):
            return CommitOutcomeV2("Rejected", "INSUFFICIENT_CAUSAL_PRINCIPAL_EVIDENCE", live_graph.gp.graph_version)
    else:
        if cur_pr is None:
            return CommitOutcomeV2("Rejected", "NO_PRINCIPAL_BOUND_FOR_PATCH", live_graph.gp.graph_version)
        if not all_boundary_ev_items:
            return CommitOutcomeV2("Rejected", "MISSING_BOUNDARY_RECEIPTS", live_graph.gp.graph_version)

    # 3. Unconditionally construct Gate 2 new_contracts over ALL boundary receipts (for both switches AND patches!)
    cases_new: List[ContractCaseV2] = []
    cur_bmap = live_graph.snapshot.bucket_map()
    eff_pr = new_pr
    for idx_u, (_uid, _reg, (x_ev, env_ev, y_ev)) in enumerate(all_boundary_ev_items):
        ch_inits = [
            InFlightPacket("ch_old_pipe", "H_OLD", "OUT_OLD", cand_gp.graph_version, 0, (("old_out", 0),))
        ]
        if pr_delay == 1 and eff_pr is not None:
            ch_inits.append(
                InFlightPacket(
                    f"ch_{eff_pr}_to_N0",
                    eff_pr,
                    "N0",
                    cand_gp.graph_version,
                    0,
                    (("p_val", env_ev[eff_pr]["p_val"]),),
                )
            )
        cases_new.append(
            ContractCaseV2(
                case_id=f"{proposal_id}_ev_{idx_u}",
                init_buckets=(("H_OLD", cur_bmap["H_OLD"]), ("N0", cur_bmap["N0"])),
                action_sequence=("STEP",),
                receiver_id="OUT_MAIN",
                field_name="out",
                expected_sequence=(y_ev,),
                principal_focus=tuple(sorted(proposed_focus.items())),
                external_inputs_seq=((("H_OLD", (("x_ord", x_ev),)), ("N0", (("x_ord", x_ev),))),),
                env_readings_seq=(
                    tuple((eid, (("p_val", fm["p_val"]),)) for eid, fm in sorted(env_ev.items())),
                ),
                channel_init=tuple(ch_inits),
            )
        )

    new_contracts_t = (TaskContractV2("new_main_verified", "OUT_MAIN", "out", tuple(cases_new)),)
    auth_uids = tuple(u for u, _, _ in all_boundary_ev_items)
    mig = tuple(
        (nid, tuple((b, b) for b in live_graph.compatible_buckets.get(nid, (live_graph.snapshot.bucket_map()[nid],))))
        for nid in sorted(cand_gp.node_ids())
    )
    batch = ProposalBatchV2(
        proposal_id=proposal_id,
        base_graph_version=live_graph.gp.graph_version,
        base_tick_idx=live_graph.snapshot.tick_idx,
        base_live_step_seq=live_graph.snapshot.live_step_seq,
        commit_token=commit_token,
        target_scope="main",
        candidate_graph_program=cand_gp,
        candidate_graph_digest=cand_gp.semantic_digest(),
        proposed_principal_focus=tuple(sorted(proposed_focus.items())),
        old_contracts=(old_contract,),
        new_contracts=new_contracts_t,
        evidence_receipt_uids=auth_uids,
        draining_channel_policies=tuple(draining_channel_policies),
        state_migration=mig,
        qualitative_transition_claim=qualitative_transition_claim,
    )
    return check_and_commit(live_graph, batch, ledger=commit_ledger)


def _eval_counterfactual_pairs(
    gp: GraphProgramV2,
    live_snap: LiveSnapshotV2,
    *,
    vary_target: str,
    true_principal: str,
    law_fn: Callable[[Bipolar, Bipolar], int],
    pr_delay: int,
    n_pairs: int,
    seed_tag: int,
) -> Dict[str, Any]:
    """Runs matched replay pairs holding ALL inputs, time & non-target sources identical while varying `vary_target`."""
    rng = (seed_tag * 1315423911 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rint(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    traj_len = 4
    t_eval = range(pr_delay, traj_len)
    pairs_ok = 0
    step_ok = 0
    step_tot = 0
    sample_pair: Optional[Dict[str, Any]] = None

    clean_snap = make_initial_snapshot_v2(gp, live_snap.focus_map())
    clean_snap = LiveSnapshotV2(
        graph_version=gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=live_snap.node_buckets,
        principal_focus=clean_snap.principal_focus,
        channel_buffers=clean_snap.channel_buffers,
        draining_packets=(),
    )

    for p_idx in range(n_pairs):
        xs: List[Bipolar] = []
        env1: List[Dict[str, Dict[str, Bipolar]]] = []
        env2: List[Dict[str, Dict[str, Bipolar]]] = []
        for _ in range(traj_len):
            xs.append(Bipolar(1 + rint(3), 1 + rint(3)))
            base = {f"E{j}": {"p_val": Bipolar(1 + rint(3), 1 + rint(3))} for j in range(6)}
            v1 = Bipolar(1 + rint(4), 1 + rint(4))
            v2 = Bipolar(1 + rint(4), 1 + rint(4))
            while v2.net == v1.net:
                v2 = Bipolar(1 + rint(4), 1 + rint(4))
            e1 = {k: dict(v) for k, v in base.items()}
            e2 = {k: dict(v) for k, v in base.items()}
            e1[vary_target] = {"p_val": v1}
            e2[vary_target] = {"p_val": v2}
            env1.append(e1)
            env2.append(e2)

        def run_one(env_seq: Sequence[Mapping[str, Mapping[str, Bipolar]]]) -> List[Tuple[Optional[int], bool]]:
            sn = clean_snap
            outs: List[Tuple[Optional[int], bool]] = []
            for tk in range(traj_len):
                res = step_graph(
                    gp,
                    sn,
                    ExternalFrameV2(
                        actions={"N0": "STEP", "H_OLD": "STEP"},
                        external_inputs={"N0": {"x_ord": xs[tk]}, "H_OLD": {"x_ord": xs[tk]}},
                        env_object_readings=env_seq[tk],
                    ),
                )
                ov = any(ro.receiver_id == "OUT_MAIN" and bool(ro.overload_slots) for ro in res.receiver_observations)
                pv: Optional[int] = None
                for dm in res.deliveries:
                    if dm.receiver_id == "OUT_MAIN":
                        pv = dm.field_dict().get("out")
                outs.append((pv, not ov))
                sn = res.snapshot_next
            return outs

        o1 = run_one(env1)
        o2 = run_one(env2)
        exp1 = [law_fn(xs[tk], env1[tk - pr_delay][true_principal]["p_val"]) for tk in range(traj_len)]
        exp2 = [law_fn(xs[tk], env2[tk - pr_delay][true_principal]["p_val"]) for tk in range(traj_len)]

        pair_good = True
        for tk in t_eval:
            step_tot += 2
            ok1 = o1[tk][1] and o1[tk][0] == exp1[tk]
            ok2 = o2[tk][1] and o2[tk][0] == exp2[tk]
            if ok1:
                step_ok += 1
            else:
                pair_good = False
            if ok2:
                step_ok += 1
            else:
                pair_good = False
        if pair_good:
            pairs_ok += 1
        if p_idx == 0:
            sample_pair = {
                "exp_tau1": [exp1[tk] for tk in t_eval],
                "exp_tau2": [exp2[tk] for tk in t_eval],
                "got_tau1": [o1[tk][0] for tk in t_eval],
                "got_tau2": [o2[tk][0] for tk in t_eval],
                "pair_ok": 1 if pair_good else 0,
                "vary_target": vary_target,
            }

    return {
        "pairs_ok": pairs_ok,
        "pairs_total": n_pairs,
        "sample_pair": sample_pair,
        "step_correct": step_ok,
        "step_total": step_tot,
    }


def _eval_independent_frames(
    gp: GraphProgramV2,
    live_snap: LiveSnapshotV2,
    *,
    true_principal: str,
    law_fn: Callable[[Bipolar, Bipolar], int],
    pr_delay: int,
    n_trials: int,
    seed_tag: int,
) -> Dict[str, int]:
    """Evaluates completely independent random readings across all 6 env objects E0..E5."""
    rng = (seed_tag * 2654435761 + 0x517CC1B727220A95) & ((1 << 64) - 1)

    def rint(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    clean_snap = make_initial_snapshot_v2(gp, live_snap.focus_map())
    clean_snap = LiveSnapshotV2(
        graph_version=gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=live_snap.node_buckets,
        principal_focus=clean_snap.principal_focus,
        channel_buffers=clean_snap.channel_buffers,
        draining_packets=(),
    )
    ok_cnt = 0
    for _ in range(n_trials):
        sn = clean_snap
        prev_env: Optional[Dict[str, Dict[str, Bipolar]]] = None
        last_ok = False
        for tk in range(pr_delay + 1):
            xt = Bipolar(1 + rint(3), 1 + rint(3))
            env_t = {f"E{j}": {"p_val": Bipolar(1 + rint(4), 1 + rint(4))} for j in range(6)}
            res = step_graph(
                gp,
                sn,
                ExternalFrameV2(
                    actions={"N0": "STEP", "H_OLD": "STEP"},
                    external_inputs={"N0": {"x_ord": xt}, "H_OLD": {"x_ord": xt}},
                    env_object_readings=env_t,
                ),
            )
            eff = env_t if pr_delay == 0 else (env_t if prev_env is None else prev_env)
            exp = law_fn(xt, eff[true_principal]["p_val"])
            ov = any(ro.receiver_id == "OUT_MAIN" and bool(ro.overload_slots) for ro in res.receiver_observations)
            pv = None
            for dm in res.deliveries:
                if dm.receiver_id == "OUT_MAIN":
                    pv = dm.field_dict().get("out")
            last_ok = (not ov) and (pv == exp)
            prev_env = env_t
            sn = res.snapshot_next
        if last_ok:
            ok_cnt += 1
    return {"correct": ok_cnt, "total": n_trials}


def run_isolated_online_drift_episode(
    task: OnlinePrincipalDriftTask,
    *,
    group_name: str,
    scheduler: str,
    init_buckets: int,
    max_buckets: int,
    allow_post_init_principal_switch: bool,
    learner_seed: int,
    eval_seed: int,
    timeout_sec: int = 60,
    include_replay_bundle: bool = False,
) -> IsolationRunResultV2:
    """Runs an isolated `-I -B` online drift episode calling real `check_and_commit` & paired counterfactual referee."""
    t_start_ns = time.perf_counter_ns()
    gp0, live_graph, old_contract = _build_initial_online_live_graph(
        task, init_buckets=init_buckets, max_buckets=max_buckets
    )
    snap0 = live_graph.snapshot
    commit_ledger = MutableResourceLedgerV2()

    probes_used = 0
    symbols_queried = 0
    probe_sequence_log: List[Any] = []
    commit_events_log: List[Dict[str, Any]] = []
    failure_reason = "OK"

    host_nonzero_stress_steps = 0
    host_total_live_steps = 0
    old_task_violations = 0
    pre_bootstrap_loss = 0
    pre_steady_loss = 0
    pre_steady_total = 0
    drift_repair_loss = 0
    drift_repair_ticks = 0
    post_steady_loss = 0
    post_steady_total = 0

    pre_commit_tick: Optional[int] = None
    post_commit_tick: Optional[int] = None
    drift_to_commit_ticks = -1
    first_post_commit_old_ok = -1
    first_post_commit_main_raw_ok = -1
    first_post_commit_main_effective_ok = -1
    live_commits_committed = 0
    live_commits_rejected = 0
    in_flight_old_pkt_preserved = 0
    in_flight_old_principal_drained = 0

    pre_committed_gp = gp0
    pre_committed_snap = snap0

    # Active receipt evidence bound to `(graph_version, tick_idx, live_step_seq)`
    receipt_evidence_map: Dict[str, Tuple[Bipolar, Dict[str, Dict[str, Bipolar]], int]] = {}
    commit_seq = 0
    learner_telemetry: Dict[str, Any] = {}

    init_msg = {
        "allow_post_init_principal_switch": 1 if allow_post_init_principal_switch else 0,
        "cmd": "init",
        "group_name": group_name,
        "init_buckets": int(init_buckets),
        "initial_program_json": gp0.to_json(),
        "initial_snapshot_json": snap0.to_json(),
        "learner_seed": int(learner_seed),
        "max_buckets": int(max_buckets),
        "max_probes": int(task.max_probes),
        "mode": "online_drift",
        "pr_delay": int(task.pr_delay),
        "public_spec": task.public_spec(),
        "scheduler": scheduler,
    }

    minimal_env: Dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP"):
        if key in os.environ:
            minimal_env[key] = os.environ[key]

    with tempfile.TemporaryDirectory() as sandbox_tmp, tempfile.TemporaryDirectory() as empty_cwd:
        sandbox_root = pathlib.Path(sandbox_tmp)
        _stage_minimal_sandbox(sandbox_root)
        worker_script = sandbox_root / "native_clunity_v2" / "learner" / "worker.py"
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(worker_script), str(sandbox_root)],
            cwd=empty_cwd,
            env=minimal_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(init_msg, ensure_ascii=False) + "\n")
            proc.stdin.flush()

            for t in range(task.total_ticks):
                x_t = task.x_ord_stream[t]
                env_t = task.env_stream[t]
                frame_t = ExternalFrameV2(
                    actions={"H_OLD": "STEP", "N0": "STEP"},
                    external_inputs={"H_OLD": {"x_ord": x_t}, "N0": {"x_ord": x_t}},
                    env_object_readings=env_t,
                )
                step_res = live_graph.step_live(frame_t, ledger=commit_ledger)
                host_total_live_steps += 1
                if any(o.stress > 0 for o in step_res.node_observations):
                    host_nonzero_stress_steps += 1

                dmap = {dm.receiver_id: dm.field_dict() for dm in step_res.deliveries}
                pred_main = dmap.get("OUT_MAIN", {}).get("out")
                pred_old = dmap.get("OUT_OLD", {}).get("old_out")
                overload_main = any(ro.receiver_id == "OUT_MAIN" and bool(ro.overload_slots) for ro in step_res.receiver_observations)
                overload_old = any(ro.receiver_id == "OUT_OLD" and bool(ro.overload_slots) for ro in step_res.receiver_observations)

                true_old = 0 if t == 0 else task.x_ord_stream[t - 1].net
                if overload_old or pred_old != true_old:
                    old_task_violations += 1

                if task.pr_delay == 0:
                    eff_env = env_t
                else:
                    eff_env = {f"E{j}": {"p_val": BIPOLAR_ZERO} for j in range(6)} if t == 0 else task.env_stream[t - 1]
                true_main = (
                    task.fn_pre(x_t, eff_env[task.true_pre_principal]["p_val"])
                    if t < task.t_drift
                    else task.fn_post(x_t, eff_env[task.true_post_principal]["p_val"])
                )
                main_ok = (not overload_main) and (pred_main == true_main)

                if t < task.t_drift:
                    if pre_commit_tick is None:
                        if not main_ok:
                            pre_bootstrap_loss += 1
                    else:
                        pre_steady_total += 1
                        if not main_ok:
                            pre_steady_loss += 1
                else:
                    if post_commit_tick is None or t < post_commit_tick:
                        drift_repair_ticks += 1
                        if not main_ok:
                            drift_repair_loss += 1
                    if post_commit_tick is not None:
                        if t == post_commit_tick:
                            first_post_commit_old_ok = 1 if (not overload_old and pred_old == true_old) else 0
                            first_post_commit_main_raw_ok = 1 if main_ok else 0
                        if t == post_commit_tick + task.pr_delay:
                            first_post_commit_main_effective_ok = 1 if main_ok else 0
                        if t >= post_commit_tick + task.pr_delay:
                            post_steady_total += 1
                            if not main_ok:
                                post_steady_loss += 1

                live_uid = f"live_t{t}_v{live_graph.gp.graph_version}"
                rec_live = live_graph.oracle.issue_receipt(
                    receipt_uid=live_uid,
                    graph_version=live_graph.gp.graph_version,
                    tick_idx=live_graph.snapshot.tick_idx,
                    live_step_seq=live_graph.snapshot.live_step_seq,
                    direction="delivery",
                    task_scope="main",
                    source_id="N0",
                    target_id="OUT_MAIN",
                    request_id=f"tick_{t}",
                    request_payload=(("tick", t),),
                    observed_value=true_main,
                    delivery_ok=main_ok,
                    actual_cost_ops=1,
                )
                live_graph.record_receipt(rec_live)
                receipt_evidence_map[live_uid] = (x_t, {k: dict(v) for k, v in eff_env.items()}, true_main)

                tick_msg = {
                    "cmd": "live_tick",
                    "delivery_ok": 1 if main_ok else 0,
                    "env_readings": {eid: {"p_val": fmap["p_val"].to_json()} for eid, fmap in sorted(env_t.items())},
                    "live_step_seq": live_graph.snapshot.live_step_seq,
                    "observed_main": true_main,
                    "observed_old": true_old,
                    "pred_main": pred_main,
                    "pred_old": pred_old,
                    "probes_remaining": task.max_probes - probes_used,
                    "receipt_uid": live_uid,
                    "tick_idx": t,
                    "x_ord": x_t.to_json(),
                }
                proc.stdin.write(json.dumps(tick_msg, ensure_ascii=False) + "\n")
                proc.stdin.flush()

                while True:
                    wline = proc.stdout.readline()
                    if not wline:
                        break
                    wmsg = json.loads(wline)
                    wcmd = wmsg.get("cmd")
                    if wcmd == "advance":
                        break
                    if wcmd == "probe_perturb":
                        tgt_id = str(wmsg["target_id"])
                        if probes_used >= task.max_probes:
                            resp = {"ok": False, "error": "PROBE_BUDGET_EXHAUSTED", "probes_remaining": 0}
                        elif tgt_id not in {cr.target_id for cr in task.candidate_relations}:
                            resp = {"ok": False, "error": f"ILLEGAL_TARGET:{tgt_id}", "probes_remaining": task.max_probes - probes_used}
                        else:
                            x_raw = wmsg.get("x_ord", x_t.to_json())
                            x_prb = Bipolar.from_json(x_raw) if isinstance(x_raw, list) else x_t
                            x_prb = Bipolar(max(0, min(4, x_prb.pos)), max(0, min(4, x_prb.neg)))
                            delta_raw = wmsg.get("delta", [2, 0])
                            base_env = task.env_stream[t] if task.pr_delay == 0 else task.env_stream[max(0, t - 1)]
                            pert_env = {k: dict(v) for k, v in base_env.items()}
                            pert_val = _apply_deterministic_perturbation(pert_env[tgt_id]["p_val"], delta_raw)
                            pert_env[tgt_id] = {"p_val": pert_val}

                            pert_y = (
                                task.fn_pre(x_prb, pert_env[task.true_pre_principal]["p_val"])
                                if t < task.t_drift
                                else task.fn_post(x_prb, pert_env[task.true_post_principal]["p_val"])
                            )
                            probes_used += 1
                            symbols_queried += 1
                            probe_sequence_log.append(
                                {"delta": list(delta_raw), "target_id": tgt_id, "tick": t, "x_ord": x_prb.to_json()}
                            )

                            p_uid = f"probe_t{t}_n{probes_used}_v{live_graph.gp.graph_version}"
                            rec_p = live_graph.oracle.issue_receipt(
                                receipt_uid=p_uid,
                                graph_version=live_graph.gp.graph_version,
                                tick_idx=live_graph.snapshot.tick_idx,
                                live_step_seq=live_graph.snapshot.live_step_seq,
                                direction="probe",
                                task_scope="main",
                                source_id="N0",
                                target_id=tgt_id,
                                request_id=f"probe_{probes_used}",
                                request_payload=(("target_id", tgt_id), ("x_ord", x_prb)),
                                observed_value=pert_y,
                                delivery_ok=True,
                                actual_cost_ops=1,
                            )
                            live_graph.record_receipt(rec_p)
                            receipt_evidence_map[p_uid] = (x_prb, pert_env, pert_y)
                            resp = {
                                "env_readings": {eid: {"p_val": fmap["p_val"].to_json()} for eid, fmap in sorted(pert_env.items())},
                                "observed_y": pert_y,
                                "ok": True,
                                "probes_remaining": task.max_probes - probes_used,
                                "receipt_uid": p_uid,
                            }
                        proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                        proc.stdin.flush()
                    elif wcmd == "propose_commit":
                        commit_seq += 1
                        prop_focus = {str(k): (None if v is None else str(v)) for k, v in wmsg["proposed_principal_focus"].items()}
                        cur_focus = live_graph.snapshot.focus_map()
                        pre_old_pkt = live_graph.snapshot.buffer_map().get("ch_old_pipe")
                        pre_old_pr = cur_focus.get("N0")
                        pre_old_pr_pkt = live_graph.snapshot.buffer_map().get(f"ch_{pre_old_pr}_to_N0") if pre_old_pr else None

                        if (
                            pre_commit_tick is not None
                            and not allow_post_init_principal_switch
                            and prop_focus.get("N0") != cur_focus.get("N0")
                        ):
                            live_commits_rejected += 1
                            outcome = CommitOutcomeV2("Rejected", "FIXED_PRINCIPAL_POLICY", live_graph.gp.graph_version)
                            commit_events_log.append(
                                {
                                    "new_principal": prop_focus.get("N0"),
                                    "old_principal": pre_old_pr,
                                    "reason": outcome.reason,
                                    "status": outcome.status,
                                    "tick": t,
                                    "version_next": outcome.version_next,
                                }
                            )
                            resp = {
                                "ok": False,
                                "reason": outcome.reason,
                                "status": outcome.status,
                                "version_next": outcome.version_next,
                            }
                            proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                            proc.stdin.flush()
                            continue

                        try:
                            cand_gp = GraphProgramV2.from_json(wmsg["candidate_program_json"])
                            uids = tuple(str(u) for u in wmsg.get("evidence_receipt_uids", ()))
                            q_claim_raw = wmsg.get("qualitative_transition_claim")
                            q_claim = (str(q_claim_raw[0]), str(q_claim_raw[1])) if q_claim_raw else None
                            drain_pols = tuple(
                                (str(k), str(v)) for k, v in sorted(wmsg.get("draining_channel_policies", {}).items())
                            )

                            outcome = validate_and_commit_online_proposal(
                                live_graph=live_graph,
                                gp0=gp0,
                                old_contract=old_contract,
                                cand_gp=cand_gp,
                                proposed_focus=prop_focus,
                                evidence_receipt_uids=uids,
                                receipt_evidence_map=receipt_evidence_map,
                                qualitative_transition_claim=q_claim,
                                draining_channel_policies=drain_pols,
                                commit_token=f"tok_{task.seed}_{group_name}_{commit_seq}",
                                proposal_id=f"prop_{commit_seq}",
                                max_buckets=max_buckets,
                                pr_delay=task.pr_delay,
                                commit_ledger=commit_ledger,
                            )
                            if outcome.status == "Committed":
                                live_commits_committed += 1
                                if pre_old_pkt is not None and live_graph.snapshot.buffer_map().get("ch_old_pipe") == pre_old_pkt:
                                    in_flight_old_pkt_preserved = 1
                                if pre_old_pr is not None and prop_focus.get("N0") != pre_old_pr and pre_old_pr_pkt is not None:
                                    if (
                                        pre_old_pr_pkt in live_graph.snapshot.draining_packets
                                        and pre_old_pr_pkt.channel_id not in live_graph.snapshot.buffer_map()
                                    ):
                                        in_flight_old_principal_drained = 1
                                if t < task.t_drift and pre_commit_tick is None:
                                    pre_commit_tick = t + 1
                                    pre_committed_gp = live_graph.gp
                                    pre_committed_snap = live_graph.snapshot
                                if t >= task.t_drift and post_commit_tick is None:
                                    post_commit_tick = t + 1
                                    drift_to_commit_ticks = (t + 1) - task.t_drift
                            else:
                                live_commits_rejected += 1

                            commit_events_log.append(
                                {
                                    "new_principal": prop_focus.get("N0"),
                                    "old_principal": pre_old_pr,
                                    "reason": outcome.reason,
                                    "status": outcome.status,
                                    "tick": t,
                                    "version_next": outcome.version_next,
                                }
                            )
                            resp = {
                                "ok": outcome.status == "Committed",
                                "reason": outcome.reason,
                                "snapshot_json": live_graph.snapshot.to_json(),
                                "status": outcome.status,
                                "version_next": outcome.version_next,
                            }
                        except Exception as exc:
                            live_commits_rejected += 1
                            commit_events_log.append(
                                {
                                    "new_principal": prop_focus.get("N0"),
                                    "old_principal": pre_old_pr,
                                    "reason": str(exc),
                                    "status": "Rejected",
                                    "tick": t,
                                    "version_next": live_graph.gp.graph_version,
                                }
                            )
                            resp = {"ok": False, "reason": str(exc), "status": "Rejected", "version_next": live_graph.gp.graph_version}
                        proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                        proc.stdin.flush()
                    else:
                        failure_reason = f"UNKNOWN_ONLINE_CMD:{wcmd}"
                        break

            # Notify worker stream finished & collect telemetry
            try:
                proc.stdin.write(json.dumps({"cmd": "done"}) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
            end_line = proc.stdout.readline()
            if end_line:
                emsg = json.loads(end_line)
                if emsg.get("cmd") == "submit_online":
                    learner_telemetry = dict(emsg.get("telemetry", {}))

            stderr_txt = proc.communicate(timeout=timeout_sec)[1]
            if proc.returncode != 0 and failure_reason == "OK":
                clean_err = stderr_txt.strip()
                clean_err = clean_err.replace(str(sandbox_root.resolve()), "<SANDBOX>").replace(str(sandbox_tmp), "<SANDBOX>")
                clean_err = re.sub(r'[A-Za-z]:\\[^"\r\n\s]+\\(native_clunity_v2|clunity_ref_v2)', r"<SANDBOX>/\1", clean_err)
                failure_reason = f"WORKER_EXIT_{proc.returncode}:{clean_err[:240]}"
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            failure_reason = "WORKER_TIMEOUT"
        except Exception as exc:
            proc.kill()
            proc.communicate()
            failure_reason = f"HOST_EXCEPTION:{exc}"

    t_end_ns = time.perf_counter_ns()
    wall_time_us = (t_end_ns - t_start_ns) // 1000

    # Independent Paired Counterfactual Referee (pre-drift & post-drift)
    pre_focus = pre_committed_snap.focus_map().get("N0")
    post_focus = live_graph.snapshot.focus_map().get("N0")
    pre_principal_exact = 1 if pre_focus == task.true_pre_principal else 0
    post_principal_exact = 1 if post_focus == task.true_post_principal else 0

    pre_b_cf = _eval_counterfactual_pairs(
        pre_committed_gp,
        pre_committed_snap,
        vary_target=task.true_pre_principal,
        true_principal=task.true_pre_principal,
        law_fn=task.fn_pre,
        pr_delay=task.pr_delay,
        n_pairs=8,
        seed_tag=eval_seed * 13 + 1,
    )
    pre_d_cf = _eval_counterfactual_pairs(
        pre_committed_gp,
        pre_committed_snap,
        vary_target=task.decoy_principal,
        true_principal=task.true_pre_principal,
        law_fn=task.fn_pre,
        pr_delay=task.pr_delay,
        n_pairs=8,
        seed_tag=eval_seed * 13 + 2,
    )
    post_c_cf = _eval_counterfactual_pairs(
        live_graph.gp,
        live_graph.snapshot,
        vary_target=task.true_post_principal,
        true_principal=task.true_post_principal,
        law_fn=task.fn_post,
        pr_delay=task.pr_delay,
        n_pairs=10,
        seed_tag=eval_seed * 13 + 3,
    )
    post_d_cf = _eval_counterfactual_pairs(
        live_graph.gp,
        live_graph.snapshot,
        vary_target=task.decoy_principal,
        true_principal=task.true_post_principal,
        law_fn=task.fn_post,
        pr_delay=task.pr_delay,
        n_pairs=10,
        seed_tag=eval_seed * 13 + 4,
    )
    post_indep = _eval_independent_frames(
        live_graph.gp,
        live_graph.snapshot,
        true_principal=task.true_post_principal,
        law_fn=task.fn_post,
        pr_delay=task.pr_delay,
        n_trials=24,
        seed_tag=eval_seed * 13 + 5,
    )

    prog_raw = json.dumps(live_graph.gp.to_json(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    snap_raw = json.dumps(live_graph.snapshot.to_json(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    storage_bytes = len(prog_raw) + len(snap_raw)

    overall_solved = (
        1
        if (
            failure_reason == "OK"
            and old_task_violations == 0
            and pre_principal_exact == 1
            and post_principal_exact == 1
            and post_c_cf["pairs_ok"] == post_c_cf["pairs_total"]
            and post_d_cf["pairs_ok"] == post_d_cf["pairs_total"]
            and post_indep["correct"] == post_indep["total"]
            and post_steady_total > 0
            and post_steady_loss == 0
            and first_post_commit_old_ok == 1
            and first_post_commit_main_effective_ok == 1
        )
        else 0
    )
    if failure_reason == "OK":
        failure_reason = "SOLVED" if overall_solved == 1 else "INACCURATE(ONLINE_DRIFT)"

    det_rec: Dict[str, Any] = {
        "chosen_post_principal": post_focus,
        "chosen_pre_principal": pre_focus,
        "drift_repair_loss": drift_repair_loss,
        "drift_repair_ticks": drift_repair_ticks,
        "drift_to_commit_ticks": drift_to_commit_ticks,
        "exact_match": overall_solved,
        "failure_reason": failure_reason,
        "first_post_commit_main_effective_ok": first_post_commit_main_effective_ok,
        "first_post_commit_main_raw_ok": first_post_commit_main_raw_ok,
        "first_post_commit_old_ok": first_post_commit_old_ok,
        "group_name": group_name,
        "host_nonzero_stress_steps": host_nonzero_stress_steps,
        "host_probe_sequence_digest": canonical_sha256(probe_sequence_log),
        "host_probes_used": probes_used,
        "host_storage_bytes": storage_bytes,
        "host_symbols_queried": symbols_queried,
        "host_total_live_steps": host_total_live_steps,
        "in_flight_old_pkt_preserved": in_flight_old_pkt_preserved,
        "in_flight_old_principal_drained": in_flight_old_principal_drained,
        "learner_nonzero_stress_practice_steps": int(learner_telemetry.get("nonzero_stress_practice_steps", 0)),
        "learner_reported_search_ops": int(learner_telemetry.get("reported_search_ops", 0)),
        "learner_unknown_count": int(learner_telemetry.get("unknown_count", 0)),
        "live_commits_committed": live_commits_committed,
        "live_commits_rejected": live_commits_rejected,
        "old_task_violations": old_task_violations,
        "post_all_indep_correct": post_indep["correct"],
        "post_all_indep_total": post_indep["total"],
        "post_C_cf_pairs_ok": post_c_cf["pairs_ok"],
        "post_C_cf_pairs_total": post_c_cf["pairs_total"],
        "post_C_cf_step_correct": post_c_cf["step_correct"],
        "post_C_cf_step_total": post_c_cf["step_total"],
        "post_D_cf_pairs_ok": post_d_cf["pairs_ok"],
        "post_D_cf_pairs_total": post_d_cf["pairs_total"],
        "post_commit_tick": -1 if post_commit_tick is None else post_commit_tick,
        "post_principal_exact": post_principal_exact,
        "post_steady_loss": post_steady_loss,
        "post_steady_total": post_steady_total,
        "pr_delay": task.pr_delay,
        "pre_B_cf_pairs_ok": pre_b_cf["pairs_ok"],
        "pre_B_cf_pairs_total": pre_b_cf["pairs_total"],
        "pre_D_cf_pairs_ok": pre_d_cf["pairs_ok"],
        "pre_D_cf_pairs_total": pre_d_cf["pairs_total"],
        "pre_bootstrap_loss": pre_bootstrap_loss,
        "pre_commit_tick": -1 if pre_commit_tick is None else pre_commit_tick,
        "pre_principal_exact": pre_principal_exact,
        "pre_steady_loss": pre_steady_loss,
        "pre_steady_total": pre_steady_total,
        "scheduler": scheduler,
        "seed": int(task.seed),
        "stage_id": task.stage_id,
        "task_summary": dict(task.task_summary),
    }
    assert_no_floats(det_rec)

    replay = None
    if include_replay_bundle:
        replay = {
            "commit_events": commit_events_log,
            "counterfactual_samples": {
                "post_C_pair0": post_c_cf["sample_pair"],
                "post_D_pair0": post_d_cf["sample_pair"],
                "pre_B_pair0": pre_b_cf["sample_pair"],
            },
            "final_program": live_graph.gp.to_json(),
            "final_snapshot": live_graph.snapshot.to_json(),
            "group_name": group_name,
            "probe_sequence_log": probe_sequence_log,
            "seed": int(task.seed),
            "stage_id": task.stage_id,
            "task_summary": dict(task.task_summary),
        }
        assert_no_floats(replay)

    return IsolationRunResultV2(deterministic_record=det_rec, wall_time_us=wall_time_us, replay_bundle=replay)
