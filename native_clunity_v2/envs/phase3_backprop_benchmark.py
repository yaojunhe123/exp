"""Phase 3 Authoritative Check/Commit Parameter Patch Validator & 3-Module Continuous/Nonlinear Backprop Suite."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from clunity_ref_v2 import (
    BIPOLAR_ZERO,
    Bipolar,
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
from clunity_ref_v2.types_and_algebra import encode_payload_val
from native_clunity_v2.learner.bipolar_backprop import serialize_external_frame

from .isolated_host import IsolationRunResultV2, _stage_minimal_sandbox
from .stage_generators_v2 import _lcg_next


def _serialize_target(
    tick_idx: int,
    receiver_id: str,
    field_name: str,
    target_value: Any,
    loss_weight: int = 1,
    loss_kind: str = "sq",
) -> Dict[str, Any]:
    return {
        "field_name": field_name,
        "loss_kind": loss_kind,
        "loss_weight": int(loss_weight),
        "receiver_id": receiver_id,
        "target_value": encode_payload_val(target_value),
        "tick_idx": int(tick_idx),
    }


def _signed_bipolar(val: int) -> Bipolar:
    return Bipolar(val, 0) if val >= 0 else Bipolar(0, -val)


def validate_and_commit_phase3_param_patch(
    *,
    live_graph: LiveGraphV2,
    cand_gp: GraphProgramV2,
    trainable_nodes: Sequence[str],
    old_contracts: Sequence[TaskContractV2],
    new_train_cases: Sequence[ContractCaseV2],
    evidence_receipt_uids: Sequence[str],
    commit_token: str,
    proposal_id: str,
    allow_readout_op_fit: bool = False,
    require_exact_new_train: bool = True,
    commit_ledger: Optional[MutableResourceLedgerV2] = None,
) -> CommitOutcomeV2:
    """Validates strict parameter-only patch scope (fixed topology/buckets/focus) and runs real `check_and_commit`."""
    gp0 = live_graph.gp
    if set(cand_gp.node_ids()) != set(gp0.node_ids()):
        return CommitOutcomeV2("Rejected", "PARAM_PATCH_ILLEGAL_STRUCTURAL_EDIT:node_ids", gp0.graph_version)
    if set(cand_gp.candidate_relations) != set(gp0.candidate_relations):
        return CommitOutcomeV2("Rejected", "PARAM_PATCH_ILLEGAL_STRUCTURAL_EDIT:candidate_relations", gp0.graph_version)
    if set(cand_gp.delivery_contracts) != set(gp0.delivery_contracts):
        return CommitOutcomeV2("Rejected", "PARAM_PATCH_ILLEGAL_STRUCTURAL_EDIT:delivery_contracts", gp0.graph_version)
    if set(cand_gp.receivers) != set(gp0.receivers):
        return CommitOutcomeV2("Rejected", "PARAM_PATCH_ILLEGAL_STRUCTURAL_EDIT:receivers", gp0.graph_version)

    tset = set(trainable_nodes)
    for nid in gp0.node_ids():
        po = gp0.node_program(nid)
        pc = cand_gp.node_program(nid)
        if nid not in tset:
            if pc != po:
                return CommitOutcomeV2("Rejected", f"PARAM_PATCH_ILLEGAL_STRUCTURAL_EDIT:non_trainable_{nid}", gp0.graph_version)
            continue
        if (
            pc.program_id != po.program_id
            or pc.num_buckets != po.num_buckets
            or pc.capacity_limit != po.capacity_limit
            or pc.init_bucket != po.init_bucket
            or pc.actions != po.actions
            or pc.input_ports != po.input_ports
            or pc.input_conds != po.input_conds
            or pc.transitions != po.transitions
            or pc.factored_transition != po.factored_transition
        ):
            return CommitOutcomeV2("Rejected", f"PARAM_PATCH_ILLEGAL_STRUCTURAL_EDIT:prog_structure_{nid}", gp0.graph_version)
        if not allow_readout_op_fit and pc.output_fields != po.output_fields:
            return CommitOutcomeV2("Rejected", f"PARAM_PATCH_ILLEGAL_STRUCTURAL_EDIT:output_fields_{nid}", gp0.graph_version)

    for uid in evidence_receipt_uids:
        rec = live_graph.registered_receipts.get(str(uid))
        if rec is None or not live_graph.oracle.verify_receipt(rec):
            return CommitOutcomeV2("Rejected", f"UNREGISTERED_OR_INVALID_RECEIPT:{uid}", gp0.graph_version)

    focus_pairs = tuple(sorted(live_graph.snapshot.focus_map().items()))
    mig = tuple((nid, ((live_graph.snapshot.bucket_map()[nid], live_graph.snapshot.bucket_map()[nid]),)) for nid in gp0.node_ids())

    if require_exact_new_train:
        new_ct = (TaskContractV2("phase3_new_train_receipts", new_train_cases[0].receiver_id, new_train_cases[0].field_name, tuple(new_train_cases)),) if new_train_cases else ()
    else:
        # Check exact replay on cases that pass while requiring strict L1 improvement over gp0 (checked below)
        new_ct = ()

    batch = ProposalBatchV2(
        proposal_id=proposal_id,
        base_graph_version=gp0.graph_version,
        base_tick_idx=live_graph.snapshot.tick_idx,
        base_live_step_seq=live_graph.snapshot.live_step_seq,
        commit_token=commit_token,
        target_scope="phase3_param_patch",
        candidate_graph_program=cand_gp,
        candidate_graph_digest=cand_gp.semantic_digest(),
        proposed_principal_focus=focus_pairs,
        old_contracts=tuple(old_contracts),
        new_contracts=new_ct,
        evidence_receipt_uids=tuple(str(u) for u in evidence_receipt_uids),
        draining_channel_policies=(),
        state_migration=mig,
        qualitative_transition_claim=None,
    )
    return check_and_commit(live_graph, batch, ledger=commit_ledger)


def _run_isolated_param_worker(
    *,
    gp0: GraphProgramV2,
    trainable_nodes: Sequence[str],
    strategy: str,
    episodes_payload: Sequence[Dict[str, Any]],
    use_old_supervision: bool,
    max_param: int,
    n_epochs: int,
    n_restarts: int,
    learner_seed: int,
    allow_readout_op_fit: bool = False,
    timeout_sec: int = 60,
) -> Tuple[Optional[GraphProgramV2], Dict[str, Any], str]:
    init_msg = {
        "allow_readout_op_fit": 1 if allow_readout_op_fit else 0,
        "cmd": "init",
        "episodes": list(episodes_payload),
        "learner_seed": int(learner_seed),
        "max_param": int(max_param),
        "mode": "param_backprop_patch",
        "n_epochs": int(n_epochs),
        "n_restarts": int(n_restarts),
        "program_json": gp0.to_json(),
        "strategy": strategy,
        "trainable_nodes": list(trainable_nodes),
        "use_old_supervision": 1 if use_old_supervision else 0,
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
            out_line = proc.stdout.readline()
            stderr_txt = proc.communicate(timeout=timeout_sec)[1]
            if proc.returncode != 0 or not out_line:
                clean_err = re.sub(r'[A-Za-z]:\\[^"\r\n\s]+\\(native_clunity_v2|clunity_ref_v2)', r"<SANDBOX>/\1", stderr_txt.strip())
                return None, {}, f"WORKER_EXIT_{proc.returncode}:{clean_err[:240]}"
            msg = json.loads(out_line)
            if msg.get("cmd") != "submit_param_patch":
                return None, {}, f"UNKNOWN_CMD:{msg.get('cmd')}"
            cand_gp = GraphProgramV2.from_json(msg["candidate_program_json"])
            return cand_gp, dict(msg.get("telemetry", {})), "OK"
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return None, {}, "WORKER_TIMEOUT"
        except Exception as exc:
            proc.kill()
            proc.communicate()
            return None, {}, f"HOST_EXCEPTION:{exc}"


# ===========================================================================
# Module 3.1: 6-Port Nonlinear-Feature Regression (R1 Coord vs Bipolar Backprop)
# ===========================================================================


@dataclass(frozen=True)
class Phase3SixPortTask:
    stage_id: str
    seed: int
    true_bias: int
    true_weights: Tuple[int, ...]
    true_old_weight: int
    train_xs: Tuple[Tuple[int, int, int], ...]
    eval_xs: Tuple[Tuple[int, int, int], ...]
    task_summary: Mapping[str, Any] = field(default_factory=dict)

    @staticmethod
    def features_of(x0: int, x1: int, x2: int) -> Tuple[int, ...]:
        return (x0, x1, x2, x0 * x1, abs(x0 - x1), x1 * x2)

    def eval_new(self, x0: int, x1: int, x2: int) -> int:
        feats = self.features_of(x0, x1, x2)
        return self.true_bias + sum(w * f for w, f in zip(self.true_weights, feats))

    def eval_old(self, x0: int) -> int:
        return self.true_old_weight * x0


def generate_phase3_6port_task(seed: int) -> Phase3SixPortTask:
    rng = ((seed + 1) * 1400143 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    true_b = rand_int(13) - 6
    tw = [rand_int(9) - 4 for _ in range(6)]
    if sum(1 for v in tw if v != 0) < 4:
        for i in range(4):
            if tw[i] == 0:
                tw[i] = 1 if (i % 2 == 0) else -1
    if tw[3] == 0:
        tw[3] = (1, -1)[rand_int(2)]
    if tw[4] == 0:
        tw[4] = (1, -1)[rand_int(2)]
    true_old_w = (1, 2, -1, -2)[rand_int(4)]

    # 18 diverse deterministic training points in [-2, 2]^3 spanning full rank across 6 features
    base_pts: List[Tuple[int, int, int]] = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, -1, 0),
        (0, 1, 1),
        (0, 1, -1),
        (2, 1, -1),
        (-2, 1, 2),
        (2, -2, 1),
        (-1, -2, -1),
    ]
    seen_t = set(base_pts)
    while len(base_pts) < 18:
        pt = (rand_int(5) - 2, rand_int(5) - 2, rand_int(5) - 2)
        if pt not in seen_t:
            seen_t.add(pt)
            base_pts.append(pt)

    eval_pts: List[Tuple[int, int, int]] = []
    seen_e = set(base_pts)
    while len(eval_pts) < 100:
        pt = (rand_int(9) - 4, rand_int(9) - 4, rand_int(9) - 4)
        if pt not in seen_e and (abs(pt[0]) >= 3 or abs(pt[1]) >= 3 or abs(pt[2]) >= 3):
            seen_e.add(pt)
            eval_pts.append(pt)

    return Phase3SixPortTask(
        stage_id="phase3_6port_nonlinear_features",
        seed=seed,
        true_bias=true_b,
        true_weights=tuple(tw),
        true_old_weight=true_old_w,
        train_xs=tuple(base_pts),
        eval_xs=tuple(eval_pts),
        task_summary={"num_eval": len(eval_pts), "num_ports": 6, "num_train": len(base_pts), "seed": seed},
    )


def _build_6port_live_graph(task: Phase3SixPortTask) -> Tuple[GraphProgramV2, LiveGraphV2, Tuple[TaskContractV2, ...]]:
    in_ports = tuple(
        PortSpec(f"f{i}", "bipolar", min_val=0, max_val=64, bit_width=8, optional=False, absent_behavior="zero", accepts_external=True)
        for i in range(6)
    )
    prog_n0 = NodeProgram(
        program_id="prog_N0",
        version=1,
        num_buckets=1,
        capacity_limit=4,
        init_bucket=0,
        actions=("STEP",),
        input_ports=in_ports,
        bias=(BIPOLAR_ZERO,),
        weights=(tuple(BIPOLAR_ZERO for _ in range(6)),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=12),),
    )
    prog_old = NodeProgram(
        program_id="prog_H_OLD",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(PortSpec("x0", "bipolar", min_val=0, max_val=16, bit_width=8, optional=False, absent_behavior="zero", accepts_external=True),),
        bias=(BIPOLAR_ZERO,),
        weights=((_signed_bipolar(task.true_old_weight),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("old_out", "net", param_a=0, result_kind="scalar", bit_width=8),),
    )
    gp0 = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(prog_n0, prog_old),
        node_to_program=(("N0", "prog_N0"), ("H_OLD", "prog_H_OLD")),
        candidate_relations=(),
        delivery_contracts=(
            DeliveryContract("ch_new", "N0", "OUT_NEW", (FieldRoute("out", "out"),), delay=0, contract_kind="fixed_delivery"),
            DeliveryContract("ch_old", "H_OLD", "OUT_OLD", (FieldRoute("old_out", "out"),), delay=0, contract_kind="fixed_delivery", immutable_old=True),
        ),
        receivers=(
            ReceiverSpec("OUT_NEW", (PortSpec("out", "scalar", min_val=-2048, max_val=2048, bit_width=12),)),
            ReceiverSpec("OUT_OLD", (PortSpec("out", "scalar", min_val=-256, max_val=256, bit_width=8),)),
        ),
    )
    snap0 = make_initial_snapshot_v2(gp0, {"N0": None, "H_OLD": None})
    old_cases = tuple(
        ContractCaseV2(
            case_id=f"m1_old_{idx}",
            init_buckets=(("H_OLD", 0), ("N0", 0)),
            action_sequence=("STEP",),
            receiver_id="OUT_OLD",
            field_name="out",
            expected_sequence=(task.eval_old(xv),),
            principal_focus=(("H_OLD", None), ("N0", None)),
            external_inputs_seq=((("H_OLD", (("x0", _signed_bipolar(xv)),)),),),
        )
        for idx, xv in enumerate((-4, -2, 0, 2, 4))
    )
    old_ct = (TaskContractV2("old_task_linear", "OUT_OLD", "out", old_cases, immutable_old=True),)
    prov = StructuralProvenanceV2(1, (), old_ct)
    oracle = PracticeOracleAuthority(f"p3_m1_{task.seed}")
    return gp0, LiveGraphV2(gp0, snap0, prov, oracle), old_ct


def run_isolated_phase3_6port_episode(
    task: Phase3SixPortTask,
    *,
    group_name: str,
    strategy: str,
    learner_seed: int,
    include_replay_bundle: bool = False,
) -> IsolationRunResultV2:
    t0 = time.perf_counter_ns()
    gp0, lg, old_ct = _build_6port_live_graph(task)
    commit_ledger = MutableResourceLedgerV2()
    snap_clean = make_initial_snapshot_v2(gp0, {"N0": None, "H_OLD": None})

    episodes_payload: List[Dict[str, Any]] = []
    train_cases: List[ContractCaseV2] = []
    uids: List[str] = []
    for idx, (x0, x1, x2) in enumerate(task.train_xs):
        feats = task.features_of(x0, x1, x2)
        yt = task.eval_new(x0, x1, x2)
        in_map = {f"f{j}": _signed_bipolar(feats[j]) for j in range(6)}
        fr = ExternalFrameV2(actions={"N0": "STEP", "H_OLD": "STEP"}, external_inputs={"N0": in_map, "H_OLD": {"x0": _signed_bipolar(x0)}})
        uid = f"m1_pr_{idx}"
        rec = lg.oracle.issue_receipt(
            receipt_uid=uid, graph_version=1, tick_idx=0, live_step_seq=0,
            direction="probe", task_scope="mix_deliver", source_id="N0", target_id="OUT_NEW",
            request_id=f"tr_{idx}", request_payload=(), observed_value=yt, delivery_ok=True, actual_cost_ops=1,
        )
        lg.record_receipt(rec)
        uids.append(uid)
        episodes_payload.append({
            "frames": [serialize_external_frame(fr)],
            "new_targets": [_serialize_target(0, "OUT_NEW", "out", yt)],
            "old_targets": [_serialize_target(0, "OUT_OLD", "out", task.eval_old(x0))],
            "snapshot_json": snap_clean.to_json(),
        })
        train_cases.append(
            ContractCaseV2(
                case_id=f"m1_tr_{idx}",
                init_buckets=(("H_OLD", 0), ("N0", 0)),
                action_sequence=("STEP",),
                receiver_id="OUT_NEW",
                field_name="out",
                expected_sequence=(yt,),
                principal_focus=(("H_OLD", None), ("N0", None)),
                external_inputs_seq=((("H_OLD", (("x0", _signed_bipolar(x0)),)), ("N0", tuple(sorted(in_map.items())))),),
            )
        )

    cand_gp, tel, status_msg = _run_isolated_param_worker(
        gp0=gp0,
        trainable_nodes=("N0",),
        strategy=strategy,
        episodes_payload=episodes_payload,
        use_old_supervision=True,
        max_param=6,
        n_epochs=100,
        n_restarts=1,
        learner_seed=learner_seed,
    )

    committed = 0
    rejected = 0
    commit_reason = status_msg
    if cand_gp is not None:
        out = validate_and_commit_phase3_param_patch(
            live_graph=lg,
            cand_gp=cand_gp,
            trainable_nodes=("N0",),
            old_contracts=old_ct,
            new_train_cases=train_cases,
            evidence_receipt_uids=uids,
            commit_token=f"p3m1_{task.seed}_{group_name}",
            proposal_id=f"p3m1_{group_name}",
            commit_ledger=commit_ledger,
        )
        commit_reason = out.reason
        if out.status == "Committed":
            committed = 1
        else:
            rejected = 1

    eval_gp = cand_gp if cand_gp is not None else gp0
    unseen_ok = 0
    unseen_l1 = 0
    cand_unseen_l1 = 0
    old_viols = 0
    eval_snap = make_initial_snapshot_v2(eval_gp, {"N0": None, "H_OLD": None})
    live_eval_snap = make_initial_snapshot_v2(lg.gp, {"N0": None, "H_OLD": None})
    for x0, x1, x2 in task.eval_xs:
        feats = task.features_of(x0, x1, x2)
        fr = ExternalFrameV2(
            actions={"N0": "STEP", "H_OLD": "STEP"},
            external_inputs={"N0": {f"f{j}": _signed_bipolar(feats[j]) for j in range(6)}, "H_OLD": {"x0": _signed_bipolar(x0)}},
        )
        res = step_graph(lg.gp, live_eval_snap, fr)
        dm = {d.receiver_id: d.field_dict()["out"] for d in res.deliveries}
        yt = task.eval_new(x0, x1, x2)
        if dm["OUT_NEW"] == yt:
            unseen_ok += 1
        live_err = abs(int(dm["OUT_NEW"]) - yt)
        unseen_l1 += live_err
        if committed:
            cand_unseen_l1 += live_err
        else:
            cres = step_graph(eval_gp, eval_snap, fr)
            cdm = {d.receiver_id: d.field_dict()["out"] for d in cres.deliveries}
            cand_unseen_l1 += abs(int(cdm["OUT_NEW"]) - yt)
        if dm["OUT_OLD"] != task.eval_old(x0):
            old_viols += 1

    solved = 1 if (committed == 1 and unseen_ok == len(task.eval_xs) and old_viols == 0) else 0
    t1 = time.perf_counter_ns()
    det_rec = {
        "cand_unseen_l1_error": cand_unseen_l1,
        "commit_reason": commit_reason,
        "exact_match": solved,
        "failure_reason": "SOLVED" if (solved and status_msg == "OK") else (status_msg if status_msg != "OK" else commit_reason),
        "group_name": group_name,
        "host_commits_committed": committed,
        "host_commits_rejected": rejected,
        "host_queries_used": len(task.train_xs),
        "host_verification_ops": int(commit_ledger.verification_ops),
        "new_train_exact_errors": int(tel.get("new_train_exact_errors", len(task.train_xs))),
        "old_task_violations": old_viols,
        "seed": int(task.seed),
        "stage_id": task.stage_id,
        "task_summary": dict(task.task_summary),
        "training_ops": int(tel.get("training_ops", 0)),
        "unseen_exact_count": unseen_ok,
        "unseen_exact_permille": (1000 * unseen_ok) // len(task.eval_xs),
        "unseen_l1_error": unseen_l1,
        "unseen_total": len(task.eval_xs),
    }
    assert_no_floats(det_rec)
    replay = {"group_name": group_name, "program_json": eval_gp.to_json(), "seed": int(task.seed), "stage_id": task.stage_id} if include_replay_bundle else None
    if replay is not None:
        assert_no_floats(replay)
    return IsolationRunResultV2(det_rec, (t1 - t0) // 1000, replay)


# ===========================================================================
# Module 3.2: 2-Layer Acyclic Native Nonlinear Piecewise Fitting
# ===========================================================================


@dataclass(frozen=True)
class Phase3TwoLayerNonlinearTask:
    stage_id: str
    seed: int
    b_out: int
    c1: int
    u1: Tuple[int, int]
    d1: int
    c2: int
    u2: Tuple[int, int]
    d2: int
    true_old_w1: int
    true_old_w2: int
    train_pts: Tuple[Tuple[int, int], ...]
    eval_pts: Tuple[Tuple[int, int], ...]
    task_summary: Mapping[str, Any] = field(default_factory=dict)

    def eval_new(self, x1: int, x2: int) -> int:
        h1 = max(0, self.u1[0] * x1 + self.u1[1] * x2 + self.d1)
        h2 = max(0, self.u2[0] * x1 + self.u2[1] * x2 + self.d2)
        return self.b_out + self.c1 * h1 + self.c2 * h2

    def eval_old(self, x1: int, x2: int) -> int:
        return self.true_old_w1 * x1 + self.true_old_w2 * x2


def generate_phase3_2layer_nonlinear_task(seed: int) -> Phase3TwoLayerNonlinearTask:
    rng = ((seed + 1) * 1500167 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    non_zero_vecs = [(a, b) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2) if (a, b) != (0, 0)]
    u1 = non_zero_vecs[rand_int(len(non_zero_vecs))]
    non_collinear = [v for v in non_zero_vecs if (u1[0] * v[1] - u1[1] * v[0]) != 0]
    u2 = non_collinear[rand_int(len(non_collinear))]

    d1 = (-1, 0, 1)[rand_int(3)]
    d2 = (-1, 0, 1)[rand_int(3)]
    c1 = (1, 2)[rand_int(2)]
    c2 = (-2, -1, 1, 2)[rand_int(4)]
    b_out = rand_int(5) - 2
    ow1 = (1, -1, 2)[rand_int(3)]
    ow2 = (1, -2, 2)[rand_int(3)]

    train_pts = tuple((x1, x2) for x1 in range(-2, 3) for x2 in range(-2, 3))
    train_set = set(train_pts)
    eval_pts = tuple((x1, x2) for x1 in range(-5, 6) for x2 in range(-5, 6) if (x1, x2) not in train_set)

    return Phase3TwoLayerNonlinearTask(
        stage_id="phase3_2layer_piecewise_nonlinear",
        seed=seed,
        b_out=b_out,
        c1=c1,
        u1=u1,
        d1=d1,
        c2=c2,
        u2=u2,
        d2=d2,
        true_old_w1=ow1,
        true_old_w2=ow2,
        train_pts=train_pts,
        eval_pts=eval_pts,
        task_summary={"num_eval": len(eval_pts), "num_train": len(train_pts), "seed": seed},
    )


def _build_2layer_live_graph(task: Phase3TwoLayerNonlinearTask, *, single_node: bool) -> Tuple[GraphProgramV2, LiveGraphV2, Tuple[TaskContractV2, ...]]:
    ext_x_ports = (
        PortSpec("x1", "bipolar", min_val=0, max_val=16, bit_width=8, optional=False, absent_behavior="zero", accepts_external=True),
        PortSpec("x2", "bipolar", min_val=0, max_val=16, bit_width=8, optional=False, absent_behavior="zero", accepts_external=True),
    )
    prog_old = NodeProgram(
        program_id="prog_H_OLD",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=ext_x_ports,
        bias=(BIPOLAR_ZERO,),
        weights=((_signed_bipolar(task.true_old_w1), _signed_bipolar(task.true_old_w2)),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("old_out", "net", param_a=0, result_kind="scalar", bit_width=8),),
    )
    recs = (
        ReceiverSpec("OUT_NEW", (PortSpec("out", "scalar", min_val=-4096, max_val=4096, bit_width=12),)),
        ReceiverSpec("OUT_OLD", (PortSpec("out", "scalar", min_val=-256, max_val=256, bit_width=8),)),
        ReceiverSpec("OUT_OLD_PIPE", (PortSpec("out", "scalar", min_val=-256, max_val=256, bit_width=8),)),
    )

    if single_node:
        prog_n0 = NodeProgram(
            program_id="prog_N0",
            version=1,
            num_buckets=1,
            capacity_limit=4,
            init_bucket=0,
            actions=("STEP",),
            input_ports=ext_x_ports,
            bias=(BIPOLAR_ZERO,),
            weights=((BIPOLAR_ZERO, BIPOLAR_ZERO),),
            input_conds=(),
            transitions=(TransitionEntry(0, "STEP", (), 0),),
            output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=12),),
        )
        gp0 = GraphProgramV2(
            format_version=2,
            graph_version=1,
            programs=(prog_n0, prog_old),
            node_to_program=(("N0", "prog_N0"), ("H_OLD", "prog_H_OLD")),
            candidate_relations=(),
            delivery_contracts=(
                DeliveryContract("ch_new", "N0", "OUT_NEW", (FieldRoute("out", "out"),), delay=0, contract_kind="fixed_delivery"),
                DeliveryContract("ch_old", "H_OLD", "OUT_OLD", (FieldRoute("old_out", "out"),), delay=0, contract_kind="fixed_delivery", immutable_old=True),
                DeliveryContract("ch_old_pipe", "H_OLD", "OUT_OLD_PIPE", (FieldRoute("old_out", "out"),), delay=1, contract_kind="fixed_delivery", init_payload=(("old_out", 0),), immutable_old=True),
            ),
            receivers=recs,
        )
        focus = {"N0": None, "H_OLD": None}
        all_nids = ("H_OLD", "N0")
    else:
        # 3 hidden relu_pos nodes -> OUT_NODE(net), keeping distinct non-degenerate initial hinges so backprop never stalls
        hidden_inits = (
            (Bipolar(0, 0), (Bipolar(1, 0), Bipolar(0, 0))),
            (Bipolar(0, 0), (Bipolar(0, 0), Bipolar(1, 0))),
            (Bipolar(1, 0), (Bipolar(1, 0), Bipolar(0, 1))),
        )
        h_progs = tuple(
            NodeProgram(
                program_id=f"prog_H{idx + 1}",
                version=1,
                num_buckets=1,
                capacity_limit=4,
                init_bucket=0,
                actions=("STEP",),
                input_ports=ext_x_ports,
                bias=(hb,),
                weights=(hw,),
                input_conds=(),
                transitions=(TransitionEntry(0, "STEP", (), 0),),
                output_fields=(ProjectionRule("h_val", "relu_pos", param_a=0, result_kind="scalar", bit_width=10),),
            )
            for idx, (hb, hw) in enumerate(hidden_inits)
        )
        out_ports = tuple(
            PortSpec(f"in_h{i + 1}", "bipolar", min_val=0, max_val=256, bit_width=10, optional=False, absent_behavior="zero", accepts_external=False)
            for i in range(3)
        )
        prog_out = NodeProgram(
            program_id="prog_OUT_NODE",
            version=1,
            num_buckets=1,
            capacity_limit=4,
            init_bucket=0,
            actions=("STEP",),
            input_ports=out_ports,
            bias=(BIPOLAR_ZERO,),
            weights=((Bipolar(1, 0), Bipolar(1, 0), BIPOLAR_ZERO),),
            input_conds=(),
            transitions=(TransitionEntry(0, "STEP", (), 0),),
            output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=12),),
        )
        gp0 = GraphProgramV2(
            format_version=2,
            graph_version=1,
            programs=h_progs + (prog_out, prog_old),
            node_to_program=(("H1", "prog_H1"), ("H2", "prog_H2"), ("H3", "prog_H3"), ("OUT_NODE", "prog_OUT_NODE"), ("H_OLD", "prog_H_OLD")),
            candidate_relations=(),
            delivery_contracts=(
                DeliveryContract("ch_h1_out", "H1", "OUT_NODE", (FieldRoute("h_val", "in_h1"),), delay=0, contract_kind="ordinary_input"),
                DeliveryContract("ch_h2_out", "H2", "OUT_NODE", (FieldRoute("h_val", "in_h2"),), delay=0, contract_kind="ordinary_input"),
                DeliveryContract("ch_h3_out", "H3", "OUT_NODE", (FieldRoute("h_val", "in_h3"),), delay=0, contract_kind="ordinary_input"),
                DeliveryContract("ch_new", "OUT_NODE", "OUT_NEW", (FieldRoute("out", "out"),), delay=0, contract_kind="fixed_delivery"),
                DeliveryContract("ch_old", "H_OLD", "OUT_OLD", (FieldRoute("old_out", "out"),), delay=0, contract_kind="fixed_delivery", immutable_old=True),
                DeliveryContract("ch_old_pipe", "H_OLD", "OUT_OLD_PIPE", (FieldRoute("old_out", "out"),), delay=1, contract_kind="fixed_delivery", init_payload=(("old_out", 0),), immutable_old=True),
            ),
            receivers=recs,
        )
        focus = {"H1": None, "H2": None, "H3": None, "OUT_NODE": None, "H_OLD": None}
        all_nids = ("H1", "H2", "H3", "H_OLD", "OUT_NODE")

    snap0 = make_initial_snapshot_v2(gp0, focus)
    old_cases = tuple(
        ContractCaseV2(
            case_id=f"m2_old_{idx}",
            init_buckets=tuple((nid, 0) for nid in sorted(all_nids)),
            action_sequence=("STEP",),
            receiver_id="OUT_OLD",
            field_name="out",
            expected_sequence=(task.eval_old(x1, x2),),
            principal_focus=tuple(sorted(focus.items())),
            external_inputs_seq=((("H_OLD", (("x1", _signed_bipolar(x1)), ("x2", _signed_bipolar(x2)))),),),
        )
        for idx, (x1, x2) in enumerate(((-3, 2), (0, 0), (3, -2), (4, 1)))
    )
    old_ct = (TaskContractV2("m2_old_immutable", "OUT_OLD", "out", old_cases, immutable_old=True),)
    prov = StructuralProvenanceV2(1, (), old_ct)
    oracle = PracticeOracleAuthority(f"p3_m2_{task.seed}_{1 if single_node else 2}")
    return gp0, LiveGraphV2(gp0, snap0, prov, oracle), old_ct


def run_isolated_phase3_2layer_episode(
    task: Phase3TwoLayerNonlinearTask,
    *,
    group_name: str,
    arm_kind: str,  # "single_r1" | "frozen_hidden_r1" | "backprop_2layer"
    learner_seed: int,
    include_replay_bundle: bool = False,
) -> IsolationRunResultV2:
    t0 = time.perf_counter_ns()
    is_single = arm_kind == "single_r1"
    gp0, lg, old_ct = _build_2layer_live_graph(task, single_node=is_single)
    commit_ledger = MutableResourceLedgerV2()

    # Step 2 live ticks first so an active in-flight H_OLD packet sits in ch_old_pipe!
    live_pts = ((2, -1), (-1, 2))
    pre_pipe_val = 0
    for x1_l, x2_l in live_pts:
        in_d = {nid: {"x1": _signed_bipolar(x1_l), "x2": _signed_bipolar(x2_l)} for nid in gp0.node_ids() if any(p.accepts_external for p in gp0.node_program(nid).input_ports)}
        acts = {nid: "STEP" for nid in gp0.node_ids()}
        lg.step_live(ExternalFrameV2(actions=acts, external_inputs=in_d))
        pre_pipe_val = task.eval_old(x1_l, x2_l)

    focus_map = lg.snapshot.focus_map()
    snap_clean = make_initial_snapshot_v2(gp0, focus_map)

    episodes_payload: List[Dict[str, Any]] = []
    train_cases: List[ContractCaseV2] = []
    uids: List[str] = []
    for idx, (x1, x2) in enumerate(task.train_pts):
        yt = task.eval_new(x1, x2)
        ext_in: Dict[str, Dict[str, Any]] = {}
        for nid in gp0.node_ids():
            if any(p.accepts_external for p in gp0.node_program(nid).input_ports):
                ext_in[nid] = {"x1": _signed_bipolar(x1), "x2": _signed_bipolar(x2)}
        acts = {nid: "STEP" for nid in gp0.node_ids()}
        fr = ExternalFrameV2(actions=acts, external_inputs=ext_in)
        uid = f"m2_pr_{idx}"
        rec = lg.oracle.issue_receipt(
            receipt_uid=uid,
            graph_version=lg.gp.graph_version,
            tick_idx=lg.snapshot.tick_idx,
            live_step_seq=lg.snapshot.live_step_seq,
            direction="probe",
            task_scope="mix_deliver",
            source_id="N0" if is_single else "OUT_NODE",
            target_id="OUT_NEW",
            request_id=f"tr2_{idx}",
            request_payload=(),
            observed_value=yt,
            delivery_ok=True,
            actual_cost_ops=1,
        )
        lg.record_receipt(rec)
        uids.append(uid)
        episodes_payload.append({
            "frames": [serialize_external_frame(fr)],
            "new_targets": [_serialize_target(0, "OUT_NEW", "out", yt)],
            "old_targets": [_serialize_target(0, "OUT_OLD", "out", task.eval_old(x1, x2))],
            "snapshot_json": snap_clean.to_json(),
        })
        ext_in_pairs = tuple((nid, tuple(sorted(d.items()))) for nid, d in sorted(ext_in.items()))
        train_cases.append(
            ContractCaseV2(
                case_id=f"m2_tr_{idx}",
                init_buckets=tuple((nid, 0) for nid in sorted(gp0.node_ids())),
                action_sequence=("STEP",),
                receiver_id="OUT_NEW",
                field_name="out",
                expected_sequence=(yt,),
                principal_focus=tuple(sorted(focus_map.items())),
                external_inputs_seq=(ext_in_pairs,),
            )
        )

    if arm_kind == "single_r1":
        t_nodes = ("N0",)
        strat = "r1_coord_frozen"
        allow_op = True
        ne, nr = 1, 1
    elif arm_kind == "frozen_hidden_r1":
        t_nodes = ("OUT_NODE",)
        strat = "r1_coord_expanded"
        allow_op = False
        ne, nr = 1, 1
    elif arm_kind == "backprop_2layer":
        t_nodes = ("H1", "H2", "H3", "OUT_NODE")
        strat = "bipolar_backprop"
        allow_op = False
        ne, nr = 180, 8
    else:
        raise ValueError(f"Unknown arm_kind {arm_kind!r}")

    cand_gp, tel, status_msg = _run_isolated_param_worker(
        gp0=gp0,
        trainable_nodes=t_nodes,
        strategy=strat,
        episodes_payload=episodes_payload,
        use_old_supervision=True,
        max_param=4,
        n_epochs=ne,
        n_restarts=nr,
        learner_seed=learner_seed,
        allow_readout_op_fit=allow_op,
    )

    # Add delayed pipe drain check on live snapshot
    pre_pkt = lg.snapshot.buffer_map().get("ch_old_pipe")
    pipe_drain_ct: List[TaskContractV2] = []
    if pre_pkt is not None and pre_pkt.fields is not None:
        pipe_val = int(dict(pre_pkt.fields)["old_out"])
        case_pkt = InFlightPacket("ch_old_pipe", "H_OLD", "OUT_OLD_PIPE", 2, 0, pre_pkt.fields)
        pipe_drain_ct.append(
            TaskContractV2(
                "m2_pipe_drain",
                "OUT_OLD_PIPE",
                "out",
                (
                    ContractCaseV2(
                        "m2_pipe_drain_0",
                        tuple((nid, 0) for nid in sorted(gp0.node_ids())),
                        ("STEP",),
                        "OUT_OLD_PIPE",
                        "out",
                        (pipe_val,),
                        principal_focus=tuple(sorted(focus_map.items())),
                        external_inputs_seq=(tuple((nid, (("x1", BIPOLAR_ZERO), ("x2", BIPOLAR_ZERO))) for nid in sorted(gp0.node_ids()) if any(p.accepts_external for p in gp0.node_program(nid).input_ports)),),
                        channel_init=(case_pkt,),
                    ),
                ),
            )
        )

    committed = 0
    rejected = 0
    pkt_preserved = 0
    commit_reason = status_msg
    if cand_gp is not None:
        out = validate_and_commit_phase3_param_patch(
            live_graph=lg,
            cand_gp=cand_gp,
            trainable_nodes=t_nodes,
            old_contracts=list(old_ct) + pipe_drain_ct,
            new_train_cases=train_cases,
            evidence_receipt_uids=uids,
            commit_token=f"p3m2_{task.seed}_{group_name}",
            proposal_id=f"p3m2_{group_name}",
            allow_readout_op_fit=allow_op,
            require_exact_new_train=True,
            commit_ledger=commit_ledger,
        )
        commit_reason = out.reason
        if out.status == "Committed":
            committed = 1
            if pre_pkt is not None and lg.snapshot.buffer_map().get("ch_old_pipe") == pre_pkt:
                pkt_preserved = 1
        else:
            rejected = 1

    # Check live pipe delivery right after commit tick
    x_first = (1, -1)
    in_first = {nid: {"x1": _signed_bipolar(x_first[0]), "x2": _signed_bipolar(x_first[1])} for nid in lg.gp.node_ids() if any(p.accepts_external for p in lg.gp.node_program(nid).input_ports)}
    res_first = lg.step_live(ExternalFrameV2(actions={nid: "STEP" for nid in lg.gp.node_ids()}, external_inputs=in_first))
    d_first = {d.receiver_id: d.field_dict()["out"] for d in res_first.deliveries}
    old_viols = 0
    if d_first["OUT_OLD"] != task.eval_old(x_first[0], x_first[1]):
        old_viols += 1
    if d_first.get("OUT_OLD_PIPE") != pre_pipe_val:
        old_viols += 1

    # Evaluate deployed gp on unseen extrapolation [-5, 5]^2 \ [-2, 2]^2; also record candidate's unseen L1
    unseen_ok = 0
    unseen_l1 = 0
    cand_unseen_l1 = 0
    eval_snap_dep = make_initial_snapshot_v2(lg.gp, lg.snapshot.focus_map())
    cand_eval_gp = cand_gp if cand_gp is not None else lg.gp
    eval_snap_cand = make_initial_snapshot_v2(cand_eval_gp, lg.snapshot.focus_map())
    for x1, x2 in task.eval_pts:
        yt = task.eval_new(x1, x2)
        ext_e = {nid: {"x1": _signed_bipolar(x1), "x2": _signed_bipolar(x2)} for nid in lg.gp.node_ids() if any(p.accepts_external for p in lg.gp.node_program(nid).input_ports)}
        fr_e = ExternalFrameV2(actions={nid: "STEP" for nid in lg.gp.node_ids()}, external_inputs=ext_e)
        r_dep = step_graph(lg.gp, eval_snap_dep, fr_e)
        dm_dep = {d.receiver_id: d.field_dict()["out"] for d in r_dep.deliveries}
        if dm_dep["OUT_NEW"] == yt:
            unseen_ok += 1
        unseen_l1 += abs(int(dm_dep["OUT_NEW"]) - yt)
        if dm_dep["OUT_OLD"] != task.eval_old(x1, x2):
            old_viols += 1

        r_cnd = step_graph(cand_eval_gp, eval_snap_cand, fr_e)
        dm_cnd = {d.receiver_id: d.field_dict()["out"] for d in r_cnd.deliveries}
        cand_unseen_l1 += abs(int(dm_cnd["OUT_NEW"]) - yt)

    solved = 1 if (committed == 1 and unseen_ok == len(task.eval_pts) and old_viols == 0 and pkt_preserved == 1) else 0
    t1 = time.perf_counter_ns()
    det_rec = {
        "cand_unseen_l1_error": cand_unseen_l1,
        "commit_reason": commit_reason,
        "exact_match": solved,
        "failure_reason": "SOLVED" if (solved and status_msg == "OK") else (status_msg if status_msg != "OK" else commit_reason),
        "group_name": group_name,
        "host_commits_committed": committed,
        "host_commits_rejected": rejected,
        "host_queries_used": len(task.train_pts),
        "host_verification_ops": int(commit_ledger.verification_ops),
        "in_flight_old_pkt_preserved": pkt_preserved,
        "new_train_exact_errors": int(tel.get("new_train_exact_errors", len(task.train_pts))),
        "old_task_violations": old_viols,
        "seed": int(task.seed),
        "stage_id": task.stage_id,
        "task_summary": dict(task.task_summary),
        "train_l1_error": int(tel.get("new_train_l1_loss", 0)),
        "training_ops": int(tel.get("training_ops", 0)),
        "unseen_exact_count": unseen_ok,
        "unseen_exact_permille": (1000 * unseen_ok) // len(task.eval_pts),
        "unseen_l1_error": unseen_l1,
        "unseen_total": len(task.eval_pts),
    }
    assert_no_floats(det_rec)
    replay = {"group_name": group_name, "program_json": cand_eval_gp.to_json(), "seed": int(task.seed), "stage_id": task.stage_id} if include_replay_bundle else None
    if replay is not None:
        assert_no_floats(replay)
    return IsolationRunResultV2(det_rec, (t1 - t0) // 1000, replay)


# ===========================================================================
# Module 3.3: Shared-Upstream Dual-Contract Stress Calibration
# ===========================================================================


@dataclass(frozen=True)
class Phase3SharedStressTask:
    stage_id: str
    seed: int
    w_old: int
    b_old: int
    delta_stress: int
    train_inputs: Tuple[Tuple[int, int], ...]
    eval_inputs: Tuple[Tuple[int, int], ...]
    task_summary: Mapping[str, Any] = field(default_factory=dict)

    def eval_old_net(self, xp: int, xn: int) -> int:
        return self.b_old + self.w_old * (xp - xn)

    def eval_new_stress(self, xp: int, xn: int) -> int:
        wp = self.w_old if self.w_old > 0 else 0
        wn = -self.w_old if self.w_old < 0 else 0
        bp = self.b_old if self.b_old > 0 else 0
        bn = -self.b_old if self.b_old < 0 else 0
        p0 = bp + wp * xp + wn * xn
        n0 = bn + wp * xn + wn * xp
        return min(p0, n0) + self.delta_stress


def generate_phase3_shared_stress_task(seed: int) -> Phase3SharedStressTask:
    rng = ((seed + 1) * 1600177 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    w_old = (1, 2, -1, -2)[rand_int(4)]
    b_old = (-2, -1, 1, 2)[rand_int(4)]
    delta_stress = (2, 3, 4)[rand_int(3)]

    # Strictly positive-dominant initial polarity (P_0 >= N_0 + 5 > N_0 + delta_stress)
    base_pos = (
        (7, 0),
        (8, 0),
        (9, 0),
        (9, 1),
        (10, 1),
        (10, 2),
        (11, 1),
        (11, 2),
        (12, 2),
        (12, 3),
    )
    train_in = base_pos if w_old > 0 else tuple((xn_v, xp_v) for xp_v, xn_v in base_pos)
    eval_pts: List[Tuple[int, int]] = []
    seen = set(train_in)
    for xp in range(0, 8):
        for xn in range(0, 8):
            if (xp, xn) not in seen:
                eval_pts.append((xp, xn))

    return Phase3SharedStressTask(
        stage_id="phase3_shared_upstream_stress_contract",
        seed=seed,
        w_old=w_old,
        b_old=b_old,
        delta_stress=delta_stress,
        train_inputs=train_in,
        eval_inputs=tuple(eval_pts[:48]),
        task_summary={"b_old": b_old, "delta_stress": delta_stress, "seed": seed, "w_old": w_old},
    )


def _build_shared_stress_live_graph(task: Phase3SharedStressTask) -> Tuple[GraphProgramV2, LiveGraphV2, Tuple[TaskContractV2, ...]]:
    prog_shared = NodeProgram(
        program_id="prog_N_SHARED",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(PortSpec("x_in", "bipolar", min_val=0, max_val=16, bit_width=8, optional=False, absent_behavior="zero", accepts_external=True),),
        bias=(_signed_bipolar(task.b_old),),
        weights=((_signed_bipolar(task.w_old),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(
            ProjectionRule("out_net", "net", param_a=0, result_kind="scalar", bit_width=8),
            ProjectionRule("out_bip", "bipolar", param_a=0, result_kind="bipolar", bit_width=12),
        ),
    )
    prog_new = NodeProgram(
        program_id="prog_N_NEW",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(PortSpec("in_bip", "bipolar", min_val=0, max_val=128, bit_width=12, optional=False, absent_behavior="zero", accepts_external=False),),
        bias=(BIPOLAR_ZERO,),
        weights=((Bipolar(1, 0),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("out_stress", "stress", param_a=0, result_kind="scalar", bit_width=8),),
    )
    gp0 = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(prog_shared, prog_new),
        node_to_program=(("N_NEW", "prog_N_NEW"), ("N_SHARED", "prog_N_SHARED")),
        candidate_relations=(),
        delivery_contracts=(
            DeliveryContract("ch_sh_to_new", "N_SHARED", "N_NEW", (FieldRoute("out_bip", "in_bip"),), delay=0, contract_kind="ordinary_input"),
            DeliveryContract("ch_old", "N_SHARED", "OUT_OLD", (FieldRoute("out_net", "out"),), delay=0, contract_kind="fixed_delivery", immutable_old=True),
            DeliveryContract("ch_old_pipe", "N_SHARED", "OUT_OLD_PIPE", (FieldRoute("out_net", "out"),), delay=1, contract_kind="fixed_delivery", init_payload=(("out_net", 0),), immutable_old=True),
            DeliveryContract("ch_new", "N_NEW", "OUT_NEW", (FieldRoute("out_stress", "out"),), delay=0, contract_kind="fixed_delivery"),
        ),
        receivers=(
            ReceiverSpec("OUT_OLD", (PortSpec("out", "scalar", min_val=-256, max_val=256, bit_width=8),)),
            ReceiverSpec("OUT_OLD_PIPE", (PortSpec("out", "scalar", min_val=-256, max_val=256, bit_width=8),)),
            ReceiverSpec("OUT_NEW", (PortSpec("out", "scalar", min_val=0, max_val=256, bit_width=8),)),
        ),
    )
    snap0 = make_initial_snapshot_v2(gp0, {"N_NEW": None, "N_SHARED": None})
    old_cases = tuple(
        ContractCaseV2(
            case_id=f"m3_old_{idx}",
            init_buckets=(("N_NEW", 0), ("N_SHARED", 0)),
            action_sequence=("STEP",),
            receiver_id="OUT_OLD",
            field_name="out",
            expected_sequence=(task.eval_old_net(xp, xn),),
            principal_focus=(("N_NEW", None), ("N_SHARED", None)),
            external_inputs_seq=((("N_SHARED", (("x_in", Bipolar(xp, xn)),)),),),
        )
        for idx, (xp, xn) in enumerate(task.train_inputs)
    )
    old_ct = (TaskContractV2("m3_old_net_immutable", "OUT_OLD", "out", old_cases, immutable_old=True),)
    prov = StructuralProvenanceV2(1, (), old_ct)
    oracle = PracticeOracleAuthority(f"p3_m3_{task.seed}")
    return gp0, LiveGraphV2(gp0, snap0, prov, oracle), old_ct


def run_isolated_phase3_shared_stress_episode(
    task: Phase3SharedStressTask,
    *,
    group_name: str,
    use_old_supervision: bool,
    learner_seed: int,
    include_replay_bundle: bool = False,
) -> IsolationRunResultV2:
    t0 = time.perf_counter_ns()
    gp0, lg, old_ct = _build_shared_stress_live_graph(task)
    commit_ledger = MutableResourceLedgerV2()

    # Run 2 live ticks so pre-commit packet sits in ch_old_pipe
    pre_pipe_val = 0
    for xp_l, xn_l in ((3, 1), (4, 1)):
        lg.step_live(ExternalFrameV2(actions={"N_NEW": "STEP", "N_SHARED": "STEP"}, external_inputs={"N_SHARED": {"x_in": Bipolar(xp_l, xn_l)}}))
        pre_pipe_val = task.eval_old_net(xp_l, xn_l)

    snap_clean = make_initial_snapshot_v2(gp0, {"N_NEW": None, "N_SHARED": None})
    episodes_payload: List[Dict[str, Any]] = []
    train_cases: List[ContractCaseV2] = []
    uids: List[str] = []
    for idx, (xp, xn) in enumerate(task.train_inputs):
        y_old = task.eval_old_net(xp, xn)
        y_new = task.eval_new_stress(xp, xn)
        fr = ExternalFrameV2(actions={"N_NEW": "STEP", "N_SHARED": "STEP"}, external_inputs={"N_SHARED": {"x_in": Bipolar(xp, xn)}})
        uid = f"m3_pr_{idx}"
        rec = lg.oracle.issue_receipt(
            receipt_uid=uid, graph_version=lg.gp.graph_version, tick_idx=lg.snapshot.tick_idx, live_step_seq=lg.snapshot.live_step_seq,
            direction="probe", task_scope="mix_deliver", source_id="N_NEW", target_id="OUT_NEW",
            request_id=f"tr3_{idx}", request_payload=(), observed_value=y_new, delivery_ok=True, actual_cost_ops=1,
        )
        lg.record_receipt(rec)
        uids.append(uid)
        episodes_payload.append({
            "frames": [serialize_external_frame(fr)],
            "new_targets": [_serialize_target(0, "OUT_NEW", "out", y_new)],
            "old_targets": [_serialize_target(0, "OUT_OLD", "out", y_old)],
            "snapshot_json": snap_clean.to_json(),
        })
        train_cases.append(
            ContractCaseV2(
                case_id=f"m3_tr_{idx}",
                init_buckets=(("N_NEW", 0), ("N_SHARED", 0)),
                action_sequence=("STEP",),
                receiver_id="OUT_NEW",
                field_name="out",
                expected_sequence=(y_new,),
                principal_focus=(("N_NEW", None), ("N_SHARED", None)),
                external_inputs_seq=((("N_SHARED", (("x_in", Bipolar(xp, xn)),)),),),
            )
        )

    cand_gp, tel, status_msg = _run_isolated_param_worker(
        gp0=gp0,
        trainable_nodes=("N_SHARED",),
        strategy="bipolar_backprop",
        episodes_payload=episodes_payload,
        use_old_supervision=use_old_supervision,
        max_param=8,
        n_epochs=160,
        n_restarts=2,
        learner_seed=learner_seed,
    )

    pre_pkt = lg.snapshot.buffer_map().get("ch_old_pipe")
    pipe_drain_ct: List[TaskContractV2] = []
    if pre_pkt is not None and pre_pkt.fields is not None:
        pipe_val = int(dict(pre_pkt.fields)["out_net"])
        case_pkt = InFlightPacket("ch_old_pipe", "N_SHARED", "OUT_OLD_PIPE", 2, 0, pre_pkt.fields)
        pipe_drain_ct.append(
            TaskContractV2(
                "m3_pipe_drain",
                "OUT_OLD_PIPE",
                "out",
                (
                    ContractCaseV2(
                        "m3_pipe_drain_0",
                        (("N_NEW", 0), ("N_SHARED", 0)),
                        ("STEP",),
                        "OUT_OLD_PIPE",
                        "out",
                        (pipe_val,),
                        principal_focus=(("N_NEW", None), ("N_SHARED", None)),
                        external_inputs_seq=((("N_SHARED", (("x_in", BIPOLAR_ZERO),)),),),
                        channel_init=(case_pkt,),
                    ),
                ),
            )
        )

    committed = 0
    rejected = 0
    pkt_preserved = 0
    commit_reason = status_msg
    if cand_gp is not None:
        out = validate_and_commit_phase3_param_patch(
            live_graph=lg,
            cand_gp=cand_gp,
            trainable_nodes=("N_SHARED",),
            old_contracts=list(old_ct) + pipe_drain_ct,
            new_train_cases=train_cases,
            evidence_receipt_uids=uids,
            commit_token=f"p3m3_{task.seed}_{group_name}",
            proposal_id=f"p3m3_{group_name}",
            commit_ledger=commit_ledger,
        )
        commit_reason = out.reason
        if out.status == "Committed":
            committed = 1
            if pre_pkt is not None and lg.snapshot.buffer_map().get("ch_old_pipe") == pre_pkt:
                pkt_preserved = 1
        else:
            rejected = 1

    # Check live pipe delivery & unseen generalization
    res_first = lg.step_live(ExternalFrameV2(actions={"N_NEW": "STEP", "N_SHARED": "STEP"}, external_inputs={"N_SHARED": {"x_in": Bipolar(2, 1)}}))
    d_first = {d.receiver_id: d.field_dict()["out"] for d in res_first.deliveries}
    old_viols = 0
    if d_first["OUT_OLD"] != task.eval_old_net(2, 1):
        old_viols += 1
    if d_first.get("OUT_OLD_PIPE") != pre_pipe_val:
        old_viols += 1

    unseen_ok = 0
    unseen_l1 = 0
    eval_snap = make_initial_snapshot_v2(lg.gp, lg.snapshot.focus_map())
    for xp, xn in task.eval_inputs:
        r_ev = step_graph(lg.gp, eval_snap, ExternalFrameV2(actions={"N_NEW": "STEP", "N_SHARED": "STEP"}, external_inputs={"N_SHARED": {"x_in": Bipolar(xp, xn)}}))
        dm_ev = {d.receiver_id: d.field_dict()["out"] for d in r_ev.deliveries}
        yt_new = task.eval_new_stress(xp, xn)
        if dm_ev["OUT_NEW"] == yt_new:
            unseen_ok += 1
        unseen_l1 += abs(int(dm_ev["OUT_NEW"]) - yt_new)
        if dm_ev["OUT_OLD"] != task.eval_old_net(xp, xn):
            old_viols += 1

    solved = 1 if (committed == 1 and unseen_ok == len(task.eval_inputs) and old_viols == 0 and pkt_preserved == 1) else 0
    t1 = time.perf_counter_ns()
    det_rec = {
        "commit_reason": commit_reason,
        "exact_match": solved,
        "failure_reason": "SOLVED" if (solved and status_msg == "OK") else (status_msg if status_msg != "OK" else commit_reason),
        "group_name": group_name,
        "host_commits_committed": committed,
        "host_commits_rejected": rejected,
        "host_queries_used": len(task.train_inputs),
        "host_verification_ops": int(commit_ledger.verification_ops),
        "in_flight_old_pkt_preserved": pkt_preserved,
        "new_train_exact_errors": int(tel.get("new_train_exact_errors", len(task.train_inputs))),
        "old_task_violations": old_viols,
        "old_train_violations_learner": int(tel.get("old_train_violations", 0)),
        "seed": int(task.seed),
        "stage_id": task.stage_id,
        "task_summary": dict(task.task_summary),
        "training_ops": int(tel.get("training_ops", 0)),
        "unseen_exact_count": unseen_ok,
        "unseen_exact_permille": (1000 * unseen_ok) // len(task.eval_inputs),
        "unseen_l1_error": unseen_l1,
        "unseen_total": len(task.eval_inputs),
    }
    assert_no_floats(det_rec)
    replay = {"group_name": group_name, "program_json": (cand_gp if cand_gp is not None else lg.gp).to_json(), "seed": int(task.seed), "stage_id": task.stage_id} if include_replay_bundle else None
    if replay is not None:
        assert_no_floats(replay)
    return IsolationRunResultV2(det_rec, (t1 - t0) // 1000, replay)
