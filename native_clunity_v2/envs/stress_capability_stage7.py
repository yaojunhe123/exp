"""Stage 7 Equal-Net Varying-Stress Capability Benchmark (`τ = min(P, N)` as Functional Evidence & Material)."""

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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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


@dataclass(frozen=True)
class StressCapabilityTask:
    stage_id: str
    seed: int
    total_ticks: int
    max_probes: int
    mode: str  # "stress_threshold" | "stress_net_joint"
    w_net: int
    w_st: int
    theta: int
    pol: int
    x_in_stream: Tuple[Bipolar, ...]
    task_summary: Mapping[str, Any] = field(default_factory=dict)

    def eval_action(self, x: Bipolar) -> int:
        if self.mode == "stress_threshold":
            raw = 1 if x.stress >= self.theta else 0
            return raw ^ self.pol
        return 1 if (self.w_net * x.net + self.w_st * x.stress >= self.theta) else 0

    def public_spec(self) -> Dict[str, Any]:
        return {
            "actions": ["STEP"],
            "has_sequence_actions": 0,
            "input_bounds": [0, 8],
            "max_probes": self.max_probes,
            "output_max": 1,
            "output_min": 0,
            "total_ticks": self.total_ticks,
        }


def generate_stress_capability_task_v2(seed: int, *, max_probes: int = 32) -> StressCapabilityTask:
    """Generates randomized equal-net varying-stress action tasks preserving old net delivery."""
    rng = ((seed + 1) * 700079 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    total_ticks = 36
    max_probes_eff = max(0, int(max_probes))

    if seed % 2 == 0:
        mode = "stress_threshold"
        theta = (2, 3, 4)[rand_int(3)]
        pol = rand_int(2)
        w_net = 0
        w_st = -1 if pol == 1 else 1
    else:
        mode = "stress_net_joint"
        pol = 0
        w_net = (-1, 1)[rand_int(2)]
        w_st = (-2, -1, 1, 2)[rand_int(4)]
        # Pick theta guaranteeing >= 10 distinct equal-net / varying-stress flip pairs in [0..7]^2
        valid_thetas: List[int] = []
        pts = [Bipolar(p, n) for p in range(8) for n in range(8)]
        for th_c in range(-2, 6):
            ones = sum(1 for pt in pts if w_net * pt.net + w_st * pt.stress >= th_c)
            if not (10 <= ones <= 54):
                continue
            flip_nets = 0
            for net_v in range(-5, 6):
                vals_n = {1 if (w_net * pt.net + w_st * pt.stress >= th_c) else 0 for pt in pts if pt.net == net_v}
                if len(vals_n) == 2:
                    flip_nets += 1
            if flip_nets >= 6:
                valid_thetas.append(th_c)
        theta = valid_thetas[rand_int(len(valid_thetas))] if valid_thetas else (1 if w_st > 0 else -1)

    def eval_a(pt: Bipolar) -> int:
        if mode == "stress_threshold":
            return (1 if pt.stress >= theta else 0) ^ pol
        return 1 if (w_net * pt.net + w_st * pt.stress >= theta) else 0

    stream: List[Bipolar] = []
    for t in range(total_ticks):
        p = rand_int(7)
        n = rand_int(7)
        if t == 0:
            # Ensure varied stress/net early so bootstrap triggers immediately
            while eval_a(Bipolar(p, n)) == 0:
                p = rand_int(7)
                n = rand_int(7)
        stream.append(Bipolar(p, n))

    return StressCapabilityTask(
        stage_id="stage7_equal_net_stress_capability",
        seed=seed,
        total_ticks=total_ticks,
        max_probes=max_probes_eff,
        mode=mode,
        w_net=w_net,
        w_st=w_st,
        theta=theta,
        pol=pol,
        x_in_stream=tuple(stream),
        task_summary={
            "mode": mode,
            "pol": pol,
            "theta": theta,
            "total_ticks": total_ticks,
            "w_net": w_net,
            "w_st": w_st,
        },
    )


def _build_initial_stress_live_graph(
    task: StressCapabilityTask,
    *,
    init_buckets: int,
    max_buckets: int,
) -> Tuple[GraphProgramV2, LiveGraphV2, TaskContractV2]:
    # Node N0: Core bipolar node delivering immutable old net task & exposing z_stress via candidate relation
    p_n0 = NodeProgram(
        program_id="prog_N0",
        version=1,
        num_buckets=1,
        capacity_limit=1,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(
            PortSpec("x_in", "bipolar", min_val=0, max_val=8, bit_width=8, optional=False, absent_behavior="zero", accepts_external=True),
        ),
        bias=(BIPOLAR_ZERO,),
        weights=((Bipolar(1, 0),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(
            ProjectionRule("old_out", "net", param_a=0, result_kind="scalar", bit_width=16),
            ProjectionRule("z_stress", "stress", param_a=0, result_kind="scalar", bit_width=16),
        ),
    )
    # Node N_ACT: Action node starting net-only (principal_focus[N_ACT] = None, zero initial weights)
    t_act = tuple(TransitionEntry(q, "STEP", (), q) for q in range(init_buckets))
    p_act = NodeProgram(
        program_id="prog_N_ACT",
        version=1,
        num_buckets=init_buckets,
        capacity_limit=max_buckets,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(
            PortSpec("in_net", "scalar", min_val=-8, max_val=8, bit_width=16, optional=False, absent_behavior="zero", accepts_external=False),
            PortSpec("in_stress", "scalar", min_val=0, max_val=8, bit_width=16, optional=True, absent_behavior="zero", accepts_external=False),
        ),
        bias=tuple(BIPOLAR_ZERO for _ in range(init_buckets)),
        weights=tuple((BIPOLAR_ZERO, BIPOLAR_ZERO) for _ in range(init_buckets)),
        input_conds=(),
        transitions=t_act,
        output_fields=(
            ProjectionRule("act_out", "net_ge", param_a=0, result_kind="scalar", bit_width=4),
        ),
    )
    cand_rels = (
        CandidateRelation(
            owner_node="N_ACT",
            target_id="N0",
            task_scope="stress_ctrl",
            channel_id="ch_N0_stress",
            permitted_routes=(FieldRoute("z_stress", "in_stress"),),
            delay=0,
            target_is_external=False,
        ),
    )
    dcs = (
        DeliveryContract(
            "ch_N0_net",
            "N0",
            "N_ACT",
            (FieldRoute("old_out", "in_net"),),
            delay=0,
            contract_kind="ordinary_input",
        ),
        DeliveryContract(
            "ch_old_pipe",
            "N0",
            "OUT_OLD",
            (FieldRoute("old_out", "old_out"),),
            delay=1,
            contract_kind="fixed_delivery",
            init_payload=(("old_out", 0),),
        ),
        DeliveryContract(
            "out_act",
            "N_ACT",
            "OUT_ACT",
            (FieldRoute("act_out", "act_out"),),
            delay=0,
            contract_kind="fixed_delivery",
        ),
    )
    recs = (
        ReceiverSpec("OUT_ACT", (PortSpec("act_out", "scalar", min_val=0, max_val=1, bit_width=4),)),
        ReceiverSpec("OUT_OLD", (PortSpec("old_out", "scalar", min_val=-32, max_val=32, bit_width=16),)),
    )
    gp = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(p_n0, p_act),
        node_to_program=(("N0", "prog_N0"), ("N_ACT", "prog_N_ACT")),
        candidate_relations=cand_rels,
        delivery_contracts=dcs,
        receivers=recs,
    )
    old_contract = TaskContractV2(
        contract_id="old_task_net_pipe",
        receiver_id="OUT_OLD",
        field_name="old_out",
        cases=(
            ContractCaseV2(
                case_id="old_net_3tick",
                init_buckets=(("N0", 0), ("N_ACT", 0)),
                action_sequence=("STEP", "STEP", "STEP"),
                receiver_id="OUT_OLD",
                field_name="old_out",
                expected_sequence=(0, 2, -3),
                external_inputs_seq=(
                    (("N0", (("x_in", Bipolar(5, 3)),)),),
                    (("N0", (("x_in", Bipolar(1, 4)),)),),
                    (("N0", (("x_in", Bipolar(4, 1)),)),),
                ),
                channel_init=(
                    InFlightPacket("ch_old_pipe", "N0", "OUT_OLD", 1, 0, (("old_out", 0),)),
                ),
            ),
        ),
        immutable_old=True,
    )
    snap0 = make_initial_snapshot_v2(gp, {"N0": None, "N_ACT": None})
    prov = StructuralProvenanceV2(1, (), (old_contract,))
    oracle = PracticeOracleAuthority(f"phase1_3_stage7_seed_{task.seed}")
    lg = LiveGraphV2(gp, snap0, prov, oracle)
    return gp, lg, old_contract


def _has_equal_net_stress_witness(
    epoch_ev_items: Sequence[Tuple[str, Any, Tuple[Bipolar, int]]],
) -> bool:
    """Public-receipt witness: equal net `x1.net == x2.net`, distinct stress `x1.stress != x2.stress`, distinct output."""
    for i in range(len(epoch_ev_items)):
        _u1, _r1, (x1, y1) = epoch_ev_items[i]
        for j in range(i + 1, len(epoch_ev_items)):
            _u2, _r2, (x2, y2) = epoch_ev_items[j]
            if x1.net == x2.net and x1.stress != x2.stress and y1 != y2:
                return True
    return False


def validate_and_commit_stress_proposal(
    *,
    live_graph: LiveGraphV2,
    gp0: GraphProgramV2,
    old_contract: TaskContractV2,
    cand_gp: GraphProgramV2,
    proposed_focus: Mapping[str, Optional[str]],
    evidence_receipt_uids: Sequence[str],
    receipt_evidence_map: Mapping[str, Tuple[Bipolar, int]],
    qualitative_transition_claim: Optional[Tuple[str, str]],
    commit_token: str,
    proposal_id: str,
    max_buckets: int,
    allow_stress_channel: bool,
    commit_ledger: Optional[MutableResourceLedgerV2] = None,
) -> CommitOutcomeV2:
    """Host-enforced Stage 7 proposal gate: equal-net stress witness + ALL accumulated stationary epoch receipts."""
    if cand_gp.node_program("N0").semantic_digest() != gp0.node_program("N0").semantic_digest():
        return CommitOutcomeV2("Rejected", "CANDIDATE_MODIFIED_N0", live_graph.gp.graph_version)
    if (
        sorted(cand_gp.candidate_relations, key=lambda c: c.channel_id)
        != sorted(gp0.candidate_relations, key=lambda c: c.channel_id)
        or sorted(cand_gp.delivery_contracts, key=lambda d: d.channel_id)
        != sorted(gp0.delivery_contracts, key=lambda d: d.channel_id)
    ):
        return CommitOutcomeV2("Rejected", "CANDIDATE_MODIFIED_GRAPH_CONTRACTS", live_graph.gp.graph_version)
    if cand_gp.node_program("N_ACT").num_buckets > max_buckets:
        return CommitOutcomeV2("Rejected", "CANDIDATE_EXCEEDED_MAX_BUCKETS", live_graph.gp.graph_version)

    cur_focus = live_graph.snapshot.focus_map()
    new_act_pr = proposed_focus.get("N_ACT")
    if not allow_stress_channel and new_act_pr is not None:
        return CommitOutcomeV2("Rejected", "SCALAR_NET_BASELINE_FORBIDS_STRESS_CHANNEL", live_graph.gp.graph_version)
    if new_act_pr not in (None, "N0"):
        return CommitOutcomeV2("Rejected", f"ILLEGAL_STRESS_PRINCIPAL:{new_act_pr}", live_graph.gp.graph_version)

    # Validate explicitly listed UIDs against authoritative registry
    for uid in evidence_receipt_uids:
        reg = live_graph.registered_receipts.get(str(uid))
        if reg is None or str(uid) not in receipt_evidence_map or not live_graph.oracle.verify_receipt(reg):
            return CommitOutcomeV2("Rejected", f"INVALID_OR_FORGED_RECEIPT:{uid}", live_graph.gp.graph_version)

    # Stationary epoch closure: collect ALL verified receipts issued across the episode up to current boundary!
    all_epoch_ev_items: List[Tuple[str, Any, Tuple[Bipolar, int]]] = []
    for uid, reg in sorted(live_graph.registered_receipts.items()):
        if uid in receipt_evidence_map and live_graph.oracle.verify_receipt(reg):
            all_epoch_ev_items.append((uid, reg, receipt_evidence_map[uid]))
    if not all_epoch_ev_items:
        return CommitOutcomeV2("Rejected", "MISSING_EPOCH_RECEIPTS", live_graph.gp.graph_version)

    if new_act_pr == "N0" and cur_focus.get("N_ACT") != "N0":
        if not _has_equal_net_stress_witness(all_epoch_ev_items):
            return CommitOutcomeV2("Rejected", "INSUFFICIENT_STRESS_CAUSAL_EVIDENCE", live_graph.gp.graph_version)

    # Construct Gate 2 new_contracts over ALL epoch receipts unconditionally!
    cases_new: List[ContractCaseV2] = []
    cur_bmap = live_graph.snapshot.bucket_map()
    for idx_u, (_uid, _reg, (x_ev, y_ev)) in enumerate(all_epoch_ev_items):
        cases_new.append(
            ContractCaseV2(
                case_id=f"{proposal_id}_ep_{idx_u}",
                init_buckets=(("N0", cur_bmap["N0"]), ("N_ACT", cur_bmap["N_ACT"])),
                action_sequence=("STEP",),
                receiver_id="OUT_ACT",
                field_name="act_out",
                expected_sequence=(y_ev,),
                principal_focus=tuple(sorted(proposed_focus.items())),
                external_inputs_seq=((("N0", (("x_in", x_ev),)),),),
                channel_init=(
                    InFlightPacket("ch_old_pipe", "N0", "OUT_OLD", cand_gp.graph_version, 0, (("old_out", 0),)),
                ),
            )
        )
    new_contracts_t = (TaskContractV2("new_act_all_epoch", "OUT_ACT", "act_out", tuple(cases_new)),)
    boundary_uids = tuple(
        u
        for u, r, _ in all_epoch_ev_items
        if r.graph_version == live_graph.gp.graph_version
        and r.tick_idx == live_graph.snapshot.tick_idx
        and r.live_step_seq == live_graph.snapshot.live_step_seq
    )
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
        target_scope="stress_ctrl",
        candidate_graph_program=cand_gp,
        candidate_graph_digest=cand_gp.semantic_digest(),
        proposed_principal_focus=tuple(sorted(proposed_focus.items())),
        old_contracts=(old_contract,),
        new_contracts=new_contracts_t,
        evidence_receipt_uids=boundary_uids,
        draining_channel_policies=(),
        state_migration=mig,
        qualitative_transition_claim=qualitative_transition_claim,
    )
    return check_and_commit(live_graph, batch, ledger=commit_ledger)


def _eval_stage7_counterfactual_and_grid(
    gp: GraphProgramV2,
    snap: LiveSnapshotV2,
    task: StressCapabilityTask,
    *,
    eval_seed: int,
) -> Dict[str, Any]:
    """Evaluates equal-net/varying-stress pairs, fixed-stress/varying-net pairs, and [0..6]^2 full grid."""
    rng = (eval_seed * 1140071481 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rint(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    clean_snap = make_initial_snapshot_v2(gp, snap.focus_map())
    clean_snap = LiveSnapshotV2(
        graph_version=gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=snap.node_buckets,
        principal_focus=clean_snap.principal_focus,
        channel_buffers=clean_snap.channel_buffers,
        draining_packets=(),
    )

    # Pre-enumerate legal [0..8]^2 equal-net and fixed-stress flip pairs
    all_pts = [Bipolar(p, n) for p in range(9) for n in range(9)]
    eq_net_pairs: List[Tuple[Bipolar, Bipolar]] = []
    fix_stress_pairs: List[Tuple[Bipolar, Bipolar]] = []
    for i, x1 in enumerate(all_pts):
        y1 = task.eval_action(x1)
        for x2 in all_pts[i + 1 :]:
            y2 = task.eval_action(x2)
            if x1.net == x2.net and x1.stress != x2.stress and y1 != y2:
                eq_net_pairs.append((x1, x2))
            if x1.stress == x2.stress and x1.net != x2.net and y1 != y2:
                fix_stress_pairs.append((x1, x2))

    def eval_single_point(xp: Bipolar) -> Tuple[bool, bool, Optional[int], Optional[int]]:
        # Step 2 ticks with same xp so delay=1 ch_old_pipe delivers xp.net on tick 1 and OUT_ACT checks tick 0 & 1
        r0 = step_graph(gp, clean_snap, ExternalFrameV2({"N0": "STEP", "N_ACT": "STEP"}, {"N0": {"x_in": xp}}))
        r1 = step_graph(gp, r0.snapshot_next, ExternalFrameV2({"N0": "STEP", "N_ACT": "STEP"}, {"N0": {"x_in": xp}}))
        ov0 = any(bool(ro.overload_slots) for ro in r0.receiver_observations)
        ov1 = any(bool(ro.overload_slots) for ro in r1.receiver_observations)
        dm0 = {dm.receiver_id: dm.field_dict() for dm in r0.deliveries}
        dm1 = {dm.receiver_id: dm.field_dict() for dm in r1.deliveries}
        act0 = dm0.get("OUT_ACT", {}).get("act_out")
        act1 = dm1.get("OUT_ACT", {}).get("act_out")
        old1 = dm1.get("OUT_OLD", {}).get("old_out")
        act_ok = (not ov0) and (not ov1) and (act0 == task.eval_action(xp)) and (act1 == task.eval_action(xp))
        old_ok = (not ov1) and (old1 == xp.net)
        return act_ok, old_ok, act0, old1

    # 1. Equal-net / varying-stress counterfactual pairs (10 pairs)
    eq_pairs_ok = 0
    eq_step_ok = 0
    eq_step_tot = 0
    eq_sample = None
    for idx_p in range(min(10, len(eq_net_pairs))):
        x1, x2 = eq_net_pairs[(idx_p * max(1, len(eq_net_pairs) // 10) + rint(len(eq_net_pairs))) % len(eq_net_pairs)]
        ok_a1, ok_o1, p1, o1 = eval_single_point(x1)
        ok_a2, ok_o2, p2, o2 = eval_single_point(x2)
        eq_step_tot += 2
        if ok_a1 and ok_o1:
            eq_step_ok += 1
        if ok_a2 and ok_o2:
            eq_step_ok += 1
        if ok_a1 and ok_o1 and ok_a2 and ok_o2:
            eq_pairs_ok += 1
        if idx_p == 0:
            eq_sample = {
                "exp_act": [task.eval_action(x1), task.eval_action(x2)],
                "got_act": [p1, p2],
                "got_old": [o1, o2],
                "x1": x1.to_json(),
                "x2": x2.to_json(),
            }

    # 2. Fixed-stress / varying-net counterfactual pairs (10 pairs)
    fs_pairs_ok = 0
    fs_tot = min(10, len(fix_stress_pairs))
    for idx_f in range(fs_tot):
        x1, x2 = fix_stress_pairs[(idx_f * max(1, len(fix_stress_pairs) // 10) + rint(len(fix_stress_pairs))) % len(fix_stress_pairs)]
        ok_a1, ok_o1, _, _ = eval_single_point(x1)
        ok_a2, ok_o2, _, _ = eval_single_point(x2)
        if ok_a1 and ok_o1 and ok_a2 and ok_o2:
            fs_pairs_ok += 1

    # 3. Exhaustive [0..6]^2 grid (49 points)
    grid_ok = 0
    old_grid_ok = 0
    for pv in range(7):
        for nv in range(7):
            ok_a, ok_o, _, _ = eval_single_point(Bipolar(pv, nv))
            if ok_a:
                grid_ok += 1
            if ok_o:
                old_grid_ok += 1

    return {
        "eq_net_pairs_ok": eq_pairs_ok,
        "eq_net_pairs_total": min(10, len(eq_net_pairs)),
        "eq_net_sample": eq_sample,
        "eq_net_step_correct": eq_step_ok,
        "eq_net_step_total": eq_step_tot,
        "fix_stress_pairs_ok": fs_pairs_ok,
        "fix_stress_pairs_total": fs_tot,
        "grid_act_correct": grid_ok,
        "grid_old_correct": old_grid_ok,
        "grid_total": 49,
    }


def run_isolated_stress_capability_episode(
    task: StressCapabilityTask,
    *,
    group_name: str,
    init_buckets: int,
    max_buckets: int,
    allow_stress_channel: bool,
    learner_seed: int,
    eval_seed: int,
    timeout_sec: int = 60,
    include_replay_bundle: bool = False,
) -> IsolationRunResultV2:
    """Runs an isolated `-I -B` Stage 7 episode testing equal-net varying-stress action learning & old net conservation."""
    t_start_ns = time.perf_counter_ns()
    gp0, live_graph, old_contract = _build_initial_stress_live_graph(
        task, init_buckets=init_buckets, max_buckets=max_buckets
    )
    commit_ledger = MutableResourceLedgerV2()

    probes_used = 0
    symbols_queried = 0
    probe_sequence_log: List[Any] = []
    commit_events_log: List[Dict[str, Any]] = []
    failure_reason = "OK"

    host_nonzero_stress_steps = 0
    host_total_live_steps = 0
    old_task_violations = 0
    live_act_loss = 0
    tick_act_ok_hist: List[bool] = []
    live_commits_committed = 0
    live_commits_rejected = 0
    in_flight_old_pkt_preserved = 0
    first_commit_tick = -1
    last_commit_tick = -1

    receipt_evidence_map: Dict[str, Tuple[Bipolar, int]] = {}
    commit_seq = 0
    learner_telemetry: Dict[str, Any] = {}

    init_msg = {
        "allow_stress_channel": 1 if allow_stress_channel else 0,
        "cmd": "init",
        "group_name": group_name,
        "init_buckets": int(init_buckets),
        "initial_program_json": gp0.to_json(),
        "initial_snapshot_json": live_graph.snapshot.to_json(),
        "learner_seed": int(learner_seed),
        "max_buckets": int(max_buckets),
        "max_probes": int(task.max_probes),
        "mode": "stress_capability",
        "public_spec": task.public_spec(),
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
                x_t = task.x_in_stream[t]
                frame_t = ExternalFrameV2(
                    actions={"N0": "STEP", "N_ACT": "STEP"},
                    external_inputs={"N0": {"x_in": x_t}},
                    env_object_readings={},
                )
                step_res = live_graph.step_live(frame_t, ledger=commit_ledger)
                host_total_live_steps += 1
                if any(o.stress > 0 for o in step_res.node_observations):
                    host_nonzero_stress_steps += 1

                dmap = {dm.receiver_id: dm.field_dict() for dm in step_res.deliveries}
                pred_act = dmap.get("OUT_ACT", {}).get("act_out")
                pred_old = dmap.get("OUT_OLD", {}).get("old_out")
                ov_act = any(ro.receiver_id == "OUT_ACT" and bool(ro.overload_slots) for ro in step_res.receiver_observations)
                ov_old = any(ro.receiver_id == "OUT_OLD" and bool(ro.overload_slots) for ro in step_res.receiver_observations)

                true_old = 0 if t == 0 else task.x_in_stream[t - 1].net
                if ov_old or pred_old != true_old:
                    old_task_violations += 1

                true_act = task.eval_action(x_t)
                act_ok = (not ov_act) and (pred_act == true_act)
                if not act_ok:
                    live_act_loss += 1
                tick_act_ok_hist.append(act_ok)

                live_uid = f"s7_live_t{t}_v{live_graph.gp.graph_version}"
                rec_live = live_graph.oracle.issue_receipt(
                    receipt_uid=live_uid,
                    graph_version=live_graph.gp.graph_version,
                    tick_idx=live_graph.snapshot.tick_idx,
                    live_step_seq=live_graph.snapshot.live_step_seq,
                    direction="delivery",
                    task_scope="stress_ctrl",
                    source_id="N_ACT",
                    target_id="OUT_ACT",
                    request_id=f"s7_tick_{t}",
                    request_payload=(("tick", t), ("x_in", x_t)),
                    observed_value=true_act,
                    delivery_ok=act_ok,
                    actual_cost_ops=1,
                )
                live_graph.record_receipt(rec_live)
                receipt_evidence_map[live_uid] = (x_t, true_act)

                tick_msg = {
                    "cmd": "live_tick",
                    "delivery_ok": 1 if act_ok else 0,
                    "observed_act": true_act,
                    "observed_old": true_old,
                    "pred_act": pred_act,
                    "pred_old": pred_old,
                    "probes_remaining": task.max_probes - probes_used,
                    "receipt_uid": live_uid,
                    "tick_idx": t,
                    "x_in": x_t.to_json(),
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
                    if wcmd in ("probe_stress_shift", "probe_point"):
                        if probes_used >= task.max_probes:
                            resp = {"ok": False, "error": "PROBE_BUDGET_EXHAUSTED", "probes_remaining": 0}
                        else:
                            if wcmd == "probe_stress_shift":
                                xb = Bipolar.from_json(wmsg["x_base"])
                                dc = int(wmsg.get("delta_c", 3))
                                if dc == 0:
                                    dc = 3
                                lo_shift = -min(xb.pos, xb.neg)
                                hi_shift = 8 - max(xb.pos, xb.neg)
                                c_eff = max(lo_shift, min(hi_shift, dc))
                                if c_eff == 0:
                                    c_eff = hi_shift if hi_shift > 0 else lo_shift
                                xp = Bipolar(xb.pos + c_eff, xb.neg + c_eff)
                            else:
                                xraw = Bipolar.from_json(wmsg["x_in"])
                                xp = Bipolar(max(0, min(8, xraw.pos)), max(0, min(8, xraw.neg)))
                            y_p = task.eval_action(xp)
                            probes_used += 1
                            symbols_queried += 1
                            probe_sequence_log.append({"cmd": wcmd, "tick": t, "x_in": xp.to_json()})
                            p_uid = f"s7_probe_t{t}_n{probes_used}_v{live_graph.gp.graph_version}"
                            rec_p = live_graph.oracle.issue_receipt(
                                receipt_uid=p_uid,
                                graph_version=live_graph.gp.graph_version,
                                tick_idx=live_graph.snapshot.tick_idx,
                                live_step_seq=live_graph.snapshot.live_step_seq,
                                direction="probe",
                                task_scope="stress_ctrl",
                                source_id="N_ACT",
                                target_id="N0",
                                request_id=f"s7_p_{probes_used}",
                                request_payload=(("x_in", xp),),
                                observed_value=y_p,
                                delivery_ok=True,
                                actual_cost_ops=1,
                            )
                            live_graph.record_receipt(rec_p)
                            receipt_evidence_map[p_uid] = (xp, y_p)
                            resp = {
                                "observed_y": y_p,
                                "ok": True,
                                "probes_remaining": task.max_probes - probes_used,
                                "receipt_uid": p_uid,
                                "x_in": xp.to_json(),
                            }
                        proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                        proc.stdin.flush()
                    elif wcmd == "propose_commit":
                        commit_seq += 1
                        prop_focus = {str(k): (None if v is None else str(v)) for k, v in wmsg["proposed_principal_focus"].items()}
                        pre_old_pkt = live_graph.snapshot.buffer_map().get("ch_old_pipe")
                        try:
                            cand_gp = GraphProgramV2.from_json(wmsg["candidate_program_json"])
                            uids = tuple(str(u) for u in wmsg.get("evidence_receipt_uids", ()))
                            q_raw = wmsg.get("qualitative_transition_claim")
                            q_claim = (str(q_raw[0]), str(q_raw[1])) if q_raw else None
                            outcome = validate_and_commit_stress_proposal(
                                live_graph=live_graph,
                                gp0=gp0,
                                old_contract=old_contract,
                                cand_gp=cand_gp,
                                proposed_focus=prop_focus,
                                evidence_receipt_uids=uids,
                                receipt_evidence_map=receipt_evidence_map,
                                qualitative_transition_claim=q_claim,
                                commit_token=f"s7tok_{task.seed}_{group_name}_{commit_seq}",
                                proposal_id=f"s7prop_{commit_seq}",
                                max_buckets=max_buckets,
                                allow_stress_channel=allow_stress_channel,
                                commit_ledger=commit_ledger,
                            )
                            if outcome.status == "Committed":
                                live_commits_committed += 1
                                if pre_old_pkt is not None and live_graph.snapshot.buffer_map().get("ch_old_pipe") == pre_old_pkt:
                                    in_flight_old_pkt_preserved = 1
                                if first_commit_tick < 0:
                                    first_commit_tick = t + 1
                                last_commit_tick = t + 1
                            else:
                                live_commits_rejected += 1
                            commit_events_log.append(
                                {
                                    "new_act_principal": prop_focus.get("N_ACT"),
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
                            commit_events_log.append({"reason": str(exc), "status": "Rejected", "tick": t})
                            resp = {"ok": False, "reason": str(exc), "status": "Rejected", "version_next": live_graph.gp.graph_version}
                        proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                        proc.stdin.flush()
                    else:
                        failure_reason = f"UNKNOWN_S7_CMD:{wcmd}"
                        break

            try:
                proc.stdin.write(json.dumps({"cmd": "done"}) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
            end_line = proc.stdout.readline()
            if end_line:
                emsg = json.loads(end_line)
                if emsg.get("cmd") == "submit_stress":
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

    cf = _eval_stage7_counterfactual_and_grid(live_graph.gp, live_graph.snapshot, task, eval_seed=eval_seed)
    act_pr_final = live_graph.snapshot.focus_map().get("N_ACT")
    stress_channel_active = 1 if act_pr_final == "N0" else 0

    prog_raw = json.dumps(live_graph.gp.to_json(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    snap_raw = json.dumps(live_graph.snapshot.to_json(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    storage_bytes = len(prog_raw) + len(snap_raw)

    post_final_slice = tick_act_ok_hist[last_commit_tick:] if last_commit_tick >= 0 else []
    steady_act_total = len(post_final_slice)
    steady_act_loss = sum(1 for ok_s in post_final_slice if not ok_s)
    solved = (
        1
        if (
            failure_reason == "OK"
            and old_task_violations == 0
            and stress_channel_active == 1
            and cf["eq_net_pairs_ok"] == cf["eq_net_pairs_total"]
            and cf["fix_stress_pairs_ok"] == cf["fix_stress_pairs_total"]
            and cf["grid_act_correct"] == cf["grid_total"]
            and cf["grid_old_correct"] == cf["grid_total"]
            and steady_act_total > 0
            and steady_act_loss == 0
        )
        else 0
    )
    if failure_reason == "OK":
        failure_reason = "SOLVED" if solved == 1 else "INACCURATE(STRESS_CAPABILITY)"

    det_rec: Dict[str, Any] = {
        "allow_stress_channel": 1 if allow_stress_channel else 0,
        "eq_net_pairs_ok": cf["eq_net_pairs_ok"],
        "eq_net_pairs_total": cf["eq_net_pairs_total"],
        "eq_net_step_correct": cf["eq_net_step_correct"],
        "eq_net_step_total": cf["eq_net_step_total"],
        "exact_match": solved,
        "failure_reason": failure_reason,
        "first_commit_tick": first_commit_tick,
        "last_commit_tick": last_commit_tick,
        "fix_stress_pairs_ok": cf["fix_stress_pairs_ok"],
        "fix_stress_pairs_total": cf["fix_stress_pairs_total"],
        "grid_act_correct": cf["grid_act_correct"],
        "grid_old_correct": cf["grid_old_correct"],
        "grid_total": cf["grid_total"],
        "group_name": group_name,
        "host_nonzero_stress_steps": host_nonzero_stress_steps,
        "host_probe_sequence_digest": canonical_sha256(probe_sequence_log),
        "host_probes_used": probes_used,
        "host_storage_bytes": storage_bytes,
        "host_symbols_queried": symbols_queried,
        "host_total_live_steps": host_total_live_steps,
        "in_flight_old_pkt_preserved": in_flight_old_pkt_preserved,
        "learner_nonzero_stress_practice_steps": int(learner_telemetry.get("nonzero_stress_practice_steps", 0)),
        "learner_reported_search_ops": int(learner_telemetry.get("reported_search_ops", 0)),
        "learner_unknown_count": int(learner_telemetry.get("unknown_count", 0)),
        "live_act_loss": live_act_loss,
        "live_commits_committed": live_commits_committed,
        "live_commits_rejected": live_commits_rejected,
        "old_task_violations": old_task_violations,
        "seed": int(task.seed),
        "stage_id": task.stage_id,
        "steady_act_loss": steady_act_loss,
        "steady_act_total": steady_act_total,
        "stress_channel_active": stress_channel_active,
        "task_summary": dict(task.task_summary),
    }
    assert_no_floats(det_rec)

    replay = None
    if include_replay_bundle:
        replay = {
            "commit_events": commit_events_log,
            "eq_net_sample": cf["eq_net_sample"],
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
