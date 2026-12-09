"""Phase 3.1 Zero-Leak/Zero-Float AST, Compiled Shadow Equivalence, Gauge Quotienting, Dead Pruning & Smooth 1D/2D Continuous Tests."""

from __future__ import annotations

import ast
import pathlib
from typing import Any, Dict, List

from clunity_ref_v2 import (
    BIPOLAR_ZERO,
    Bipolar,
    ContractCaseV2,
    DeliveryContract,
    ExternalFrameV2,
    FieldRoute,
    GraphProgramV2,
    LiveGraphV2,
    NodeProgram,
    PortSpec,
    PracticeOracleAuthority,
    ProjectionRule,
    ReceiverSpec,
    StructuralProvenanceV2,
    TaskContractV2,
    TransitionEntry,
    assert_no_floats,
    make_initial_snapshot_v2,
    step_graph,
)
from native_clunity_v2.envs import (
    ALL_V2_STAGES,
    generate_phase3_2layer_nonlinear_task,
    generate_phase3_smooth_continuous_task,
    run_isolated_phase3_2layer_episode,
    run_isolated_phase3_smooth_continuous_episode,
    validate_and_commit_phase3_param_patch,
)
from native_clunity_v2.envs.phase3_backprop_benchmark import _build_2layer_live_graph, _build_smooth_continuous_live_graph, _signed_bipolar
from native_clunity_v2.learner.bipolar_backprop import (
    SCALE,
    SupervisionTarget,
    _compile_static_shadow_graph,
    _compiled_shadow_forward_backward,
    _shadow_forward_backward_epoch,
    align_homogeneous_gauges,
    backward_graph_tape,
    prune_dead_and_redundant_nodes,
    replay_graph_with_tape,
    serialize_external_frame,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_phase3_1_ast_zero_leak_and_zero_float_in_learner():
    """Verifies learner/ has zero floats, zero forbidden imports, zero L*/RPNI, and zero benchmark stage/family names."""
    learner_dir = REPO_ROOT / "native_clunity_v2" / "learner"
    forbidden_tokens = (
        "blackbox_learner",
        "native_clunity.",
        "native_clunity_v2.envs",
        "clunity_ref_v1",
        "commit_engine",
        "compiler",
        "reviser",
    )
    forbidden_stages = tuple(ALL_V2_STAGES) + (
        "phase3_6port_nonlinear_features",
        "phase3_2layer_piecewise_nonlinear",
        "phase3_shared_upstream_stress_contract",
        "phase3_4_smooth_continuous_fitting",
        "1D_trig_mix",
        "1D_runge_bump",
        "1D_osc_envelope",
        "2D_wave_surface",
        "2D_nonsep_poly_bump",
    )
    forbidden_algos = ("rpni", "l_star", "lstar", "hankel", "equivalence_oracle")
    for pyf in sorted(learner_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                assert not isinstance(node.value, float), f"Float literal in {pyf.name}: {node.value!r}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert all(ft not in alias.name for ft in forbidden_tokens)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert all(ft not in node.module for ft in forbidden_tokens)
            elif isinstance(node, ast.Name):
                low_id = node.id.lower()
                assert low_id != "float", f"float identifier in {pyf.name}"
                tokens = set(low_id.split("_"))
                assert not (tokens & {"rpni", "lstar", "hankel"}) and low_id not in forbidden_algos
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                low_name = node.name.lower()
                tokens = set(low_name.split("_"))
                assert not (tokens & {"rpni", "lstar", "hankel"}) and low_name not in forbidden_algos
        for st_name in forbidden_stages:
            assert st_name not in src


def test_phase3_1_compiled_shadow_matches_dynamic_and_floordiv_grad():
    """Verifies bit-for-bit equality between compiled shadow evaluator and reference dynamic shadow pass."""
    p_hub = NodeProgram(
        program_id="prog_HUB",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(PortSpec("x", "bipolar", min_val=0, max_val=64, bit_width=8, accepts_external=True),),
        bias=(BIPOLAR_ZERO,),
        weights=((Bipolar(1, 0),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("val", "bipolar", param_a=0, result_kind="bipolar", bit_width=16),),
    )
    p_h = NodeProgram(
        program_id="prog_H",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(PortSpec("in_x", "bipolar", min_val=0, max_val=64, bit_width=8, accepts_external=False),),
        bias=(Bipolar(2, 1),),
        weights=((Bipolar(3, 1),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(
            ProjectionRule("h_rel", "relu_pos", param_a=0, result_kind="scalar", bit_width=16),
            ProjectionRule("h_st", "stress", param_a=0, result_kind="scalar", bit_width=16),
        ),
    )
    p_out = NodeProgram(
        program_id="prog_OUT",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(
            PortSpec("a", "bipolar", min_val=0, max_val=2048, bit_width=16, accepts_external=False),
            PortSpec("b", "bipolar", min_val=0, max_val=2048, bit_width=16, accepts_external=False),
        ),
        bias=(Bipolar(10, 3),),
        weights=((Bipolar(5, 0), Bipolar(0, 2)),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("y", "floordiv_net", param_a=16, result_kind="scalar", bit_width=16),),
    )
    gp = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(p_hub, p_h, p_out),
        node_to_program=(("H", "prog_H"), ("HUB", "prog_HUB"), ("OUT", "prog_OUT")),
        candidate_relations=(),
        delivery_contracts=(
            DeliveryContract("c_hx", "HUB", "H", (FieldRoute("val", "in_x"),), delay=0, contract_kind="ordinary_input"),
            DeliveryContract("c_oa", "H", "OUT", (FieldRoute("h_rel", "a"),), delay=0, contract_kind="ordinary_input"),
            DeliveryContract("c_ob", "H", "OUT", (FieldRoute("h_st", "b"),), delay=1, contract_kind="ordinary_input", init_payload=(("h_st", 2),)),
            DeliveryContract("c_out", "OUT", "OUT_R", (FieldRoute("y", "out"),), delay=0, contract_kind="fixed_delivery"),
        ),
        receivers=(ReceiverSpec("OUT_R", (PortSpec("out", "scalar", min_val=-10000, max_val=10000, bit_width=16),)),),
    )
    snap0 = make_initial_snapshot_v2(gp, {"H": None, "HUB": None, "OUT": None})
    frames = (
        ExternalFrameV2({"H": "STEP", "HUB": "STEP", "OUT": "STEP"}, {"HUB": {"x": Bipolar(7, 2)}}),
        ExternalFrameV2({"H": "STEP", "HUB": "STEP", "OUT": "STEP"}, {"HUB": {"x": Bipolar(1, 9)}}),
    )
    episodes = [(snap0, frames, (SupervisionTarget(0, "OUT_R", "out", 4), SupervisionTarget(1, "OUT_R", "out", -3)), ())]
    sh_b = {("H", 0): [3 * SCALE + 211, 1 * SCALE - 99], ("OUT", 0): [12 * SCALE, 4 * SCALE + 100]}
    sh_w = {("H", 0, 0): [4 * SCALE + 333, 2 * SCALE + 77], ("OUT", 0, 0): [6 * SCALE - 120, 0], ("OUT", 0, 1): [1 * SCALE, 3 * SCALE + 40]}
    tset = {"H", "OUT"}
    ss = {"H", "OUT"}

    cplan = _compile_static_shadow_graph(gp, episodes, use_old_supervision=True)
    assert cplan is not None
    gb_dyn, gw_dyn, loss_dyn, _ = _shadow_forward_backward_epoch(
        gp, tset, ss, sh_b, sh_w, episodes, use_old_supervision=True, leaky_div=8
    )
    gb_cmp, gw_cmp, loss_cmp, _ = _compiled_shadow_forward_backward(
        cplan, tset, ss, sh_b, sh_w, leaky_div=8
    )
    assert loss_cmp == loss_dyn
    assert gb_cmp == gb_dyn
    assert gw_cmp == gw_dyn
    # Verify non-zero floordiv_net gradient flows to both bias and weights
    assert any(v[0] != 0 or v[1] != 0 for v in gb_cmp.values())
    assert any(v[0] != 0 or v[1] != 0 for v in gw_cmp.values())


def test_phase3_1_gauge_alignment_and_phantom_dead_pruning():
    """Tests exact algebraic rescaling `(α W_in, α b_in; W_out / α)` and pruning of dead phantom ReLU units."""
    task = generate_phase3_2layer_nonlinear_task(7103)
    gp0, lg, _ = _build_2layer_live_graph(task, single_node=False)
    snap = lg.snapshot
    episodes = [
        (
            snap,
            (ExternalFrameV2({nid: "STEP" for nid in gp0.node_ids()}, {nid: {"x1": _signed_bipolar(x1), "x2": _signed_bipolar(x2)} for nid in ("H1", "H2", "H3", "H_OLD")}),),
            (SupervisionTarget(0, "OUT_NEW", "out", task.eval_new(x1, x2)),),
            (),
        )
        for x1, x2 in task.train_pts
    ]

    # Put true seed 7103 orbit at non-integer gauge α=1.54 and add phantom dead unit H2 (relu(-x1 - 3) with outgoing c2=-3)
    # True 7103: b_out=-2, c1=2, u1=(-2,-1), d1=1; c2=2, u2=(1,2), d2=1
    a1 = 154  # 1.54 * 100 -> scale H1 by 100/154, H1_out * 154/100
    b_h1 = (1 * 100 * SCALE) // a1
    w_h1 = [(-2 * 100 * SCALE) // a1, (-1 * 100 * SCALE) // a1]
    c_1 = (2 * a1 * SCALE) // 100

    sh_b = {
        ("H1", 0): [max(0, b_h1), max(0, -b_h1)],
        ("H2", 0): [0, 3 * SCALE],  # -x1 - 3 is <= 0 on [-2, 2]^2 (dead in-dist), active at x1=-4,-5!
        ("H3", 0): [1 * SCALE, 0],
        ("OUT_NODE", 0): [0, 2 * SCALE],
    }
    sh_w = {
        ("H1", 0, 0): [max(0, w_h1[0]), max(0, -w_h1[0])],
        ("H1", 0, 1): [max(0, w_h1[1]), max(0, -w_h1[1])],
        ("H2", 0, 0): [0, 1 * SCALE],
        ("H2", 0, 1): [0, 0],
        ("H3", 0, 0): [1 * SCALE, 0],
        ("H3", 0, 1): [2 * SCALE, 0],
        ("OUT_NODE", 0, 0): [max(0, c_1), max(0, -c_1)],
        ("OUT_NODE", 0, 1): [0, 3 * SCALE],  # phantom weight!
        ("OUT_NODE", 0, 2): [2 * SCALE, 0],
    }
    w_caps = {"H1": 4, "H2": 4, "H3": 4, "OUT_NODE": 4}
    b_caps = {"H1": 4, "H2": 4, "H3": 4, "OUT_NODE": 4}
    int_b, int_w = align_homogeneous_gauges(
        gp0, ("H1", "H2", "H3", "OUT_NODE"), sh_b, sh_w, w_caps, b_caps, set(), episodes
    )
    # H1 gauge should snap back to exact (-2, -1, b=1) & c1=2 or an exact integer multiple
    assert int_b[("H1", 0)] == (1, 0)
    assert int_w[("H1", 0, 0)] == (0, 2)
    assert int_w[("H1", 0, 1)] == (0, 1)
    assert int_w[("OUT_NODE", 0, 0)] == (2, 0)

    # Build gp with phantom H2 intact -> verify pruning zeroes H2 and achieves 1000pm on [-5, 5]^2
    from native_clunity_v2.learner.bipolar_backprop import _build_patched_gp

    gp_pre = _build_patched_gp(gp0, ("H1", "H2", "H3", "OUT_NODE"), int_b, int_w, 2)
    gp_pruned = prune_dead_and_redundant_nodes(
        gp_pre, gp0, ("H1", "H2", "H3", "OUT_NODE"), episodes, use_old_supervision=False, stress_sensitive=set()
    )
    assert gp_pruned.node_program("H2").bias[0] == BIPOLAR_ZERO
    assert gp_pruned.node_program("OUT_NODE").weights[0][1] == BIPOLAR_ZERO
    snap_eval = make_initial_snapshot_v2(gp_pruned, lg.snapshot.focus_map())
    for x1, x2 in task.eval_pts:
        fr = ExternalFrameV2({nid: "STEP" for nid in gp_pruned.node_ids()}, {nid: {"x1": _signed_bipolar(x1), "x2": _signed_bipolar(x2)} for nid in ("H1", "H2", "H3", "H_OLD")})
        dm = {d.receiver_id: d.field_dict()["out"] for d in step_graph(gp_pruned, snap_eval, fr).deliveries}
        assert dm["OUT_NEW"] == task.eval_new(x1, x2)


def test_phase3_1_module2_unseen_extrapolation_and_ablation():
    """Verifies upgraded 2-layer backprop solves fresh unseen seeds cleanly with 0 old violations."""
    solved_cnt = 0
    for s in (8100, 8101, 8102, 8103):
        task = generate_phase3_2layer_nonlinear_task(s)
        res = run_isolated_phase3_2layer_episode(
            task, group_name="TwoLayer_BipolarBackprop", arm_kind="backprop_2layer", learner_seed=971000 + s
        )
        assert_no_floats(res.deterministic_record)
        assert res.deterministic_record["old_task_violations"] == 0
        solved_cnt += int(res.deterministic_record["exact_match"])
        if res.deterministic_record["host_commits_committed"] == 1:
            assert res.deterministic_record["in_flight_old_pkt_preserved"] == 1
    assert solved_cnt >= 3


def test_phase3_1_module4_smooth_1d_and_2d_matches_float_mlp_and_preserves_old_pipe():
    """Verifies Module 3.4 smooth 1D & 2D nonlinear regression matches Float64 MLP, commits, and preserves OUT_OLD_PIPE."""
    for s in (8300, 8303, 8304):  # 1D_trig_mix, 2D_wave_surface, 2D_nonsep_poly_bump
        task = generate_phase3_smooth_continuous_task(s)
        r_single = run_isolated_phase3_smooth_continuous_episode(
            task, group_name="SingleNode_R1_Coord", arm_kind="single_r1", learner_seed=984000 + s
        )
        r_cl = run_isolated_phase3_smooth_continuous_episode(
            task, group_name="CLUnity_2Layer_H16_IntBackprop", arm_kind="clunity_int_backprop", learner_seed=984000 + s
        )
        r_mlp = run_isolated_phase3_smooth_continuous_episode(
            task, group_name="Float64_MLP_H16_Ref", arm_kind="float64_mlp_ref", learner_seed=984000 + s
        )
        assert_no_floats(r_cl.deterministic_record)
        assert_no_floats(r_mlp.deterministic_record)
        d_cl = r_cl.deterministic_record
        d_s1 = r_single.deterministic_record
        assert d_cl["host_commits_committed"] == 1
        assert d_cl["in_flight_old_pkt_preserved"] == 1
        assert d_cl["old_task_violations"] == 0
        assert d_cl["unseen_r2_permille"] >= 900
        assert d_cl["unseen_rmse_milli"] < d_s1["unseen_rmse_milli"]
        assert abs(d_cl["unseen_rmse_milli"] - r_mlp.deterministic_record["unseen_rmse_milli"]) <= 40


def test_phase3_1_module4_redteam_precision_contract_and_old_task_rejection():
    """Red-team: Gate 2 rejects precision-cap breaches; Gate 1 rejects tampering with immutable H_OLD."""
    task = generate_phase3_smooth_continuous_task(8301)
    gp0, lg, old_ct = _build_smooth_continuous_live_graph(task, single_node=False, hidden_width=16)
    focus_map = lg.snapshot.focus_map()
    all_nids = tuple(sorted(gp0.node_ids()))

    uid = "rt_m4_0"
    rec = lg.oracle.issue_receipt(
        receipt_uid=uid, graph_version=gp0.graph_version, tick_idx=lg.snapshot.tick_idx, live_step_seq=lg.snapshot.live_step_seq,
        direction="probe", task_scope="mix_deliver", source_id="OUT_NODE", target_id="OUT_NEW",
        request_id="rt4", request_payload=(), observed_value=task.train_ys[0], delivery_ok=True, actual_cost_ops=1,
    )
    lg.record_receipt(rec)
    t_cases = tuple(
        ContractCaseV2(
            case_id=f"rt_m4_{i}",
            init_buckets=tuple((nid, 0) for nid in all_nids),
            action_sequence=("STEP",),
            receiver_id="OUT_NEW",
            field_name="out",
            expected_sequence=(yt,),
            principal_focus=tuple(sorted(focus_map.items())),
            external_inputs_seq=((("IN_X1", (("x1", _signed_bipolar(int(pt[0]))),)),),),
        )
        for i, (pt, yt) in enumerate(zip(task.train_pts, task.train_ys))
    )

    # 1. Precision-contract failure: tweak OUT_NODE bias slightly (+640) so RMSE >> cap=75 -> Gate 2 must reject
    p_out = gp0.node_program("OUT_NODE")
    p_bad_out = NodeProgram(
        p_out.program_id, 2, p_out.num_buckets, p_out.capacity_limit, p_out.init_bucket, p_out.actions,
        p_out.input_ports, (Bipolar(640, 0),), p_out.weights, p_out.input_conds, p_out.transitions, p_out.output_fields
    )
    gp_bad_prec = GraphProgramV2(
        gp0.format_version, 2, tuple(p_bad_out if p.program_id == "prog_OUT_NODE" else p for p in gp0.programs),
        gp0.node_to_program, gp0.candidate_relations, gp0.delivery_contracts, gp0.receivers
    )
    out_prec = validate_and_commit_phase3_param_patch(
        live_graph=lg,
        cand_gp=gp_bad_prec,
        trainable_nodes=tuple(f"H{i + 1}" for i in range(16)) + ("OUT_NODE",),
        old_contracts=old_ct,
        new_train_cases=t_cases,
        evidence_receipt_uids=(uid,),
        commit_token="rt_m4_prec_fail",
        proposal_id="rt_m4_prec_fail",
        require_exact_new_train=False,
        new_train_rmse_cap=75,
        new_train_max_err_cap=180,
    )
    assert out_prec.status == "Rejected"
    assert "GATE2_PRECISION_CONTRACT" in out_prec.reason

    # 2. Tampering with immutable H_OLD (even claiming H_OLD is trainable) -> Gate 1 MUST reject
    p_old = gp0.node_program("H_OLD")
    p_tamper = NodeProgram(
        p_old.program_id, 2, p_old.num_buckets, p_old.capacity_limit, p_old.init_bucket, p_old.actions,
        p_old.input_ports, (Bipolar(9, 0),), p_old.weights, p_old.input_conds, p_old.transitions, p_old.output_fields
    )
    gp_bad_old = GraphProgramV2(
        gp0.format_version, 2, tuple(p_tamper if p.program_id == "prog_H_OLD" else p for p in gp0.programs),
        gp0.node_to_program, gp0.candidate_relations, gp0.delivery_contracts, gp0.receivers
    )
    out_old = validate_and_commit_phase3_param_patch(
        live_graph=lg,
        cand_gp=gp_bad_old,
        trainable_nodes=("H_OLD", "OUT_NODE"),
        old_contracts=old_ct,
        new_train_cases=(),
        evidence_receipt_uids=(uid,),
        commit_token="rt_m4_old_fail",
        proposal_id="rt_m4_old_fail",
        require_exact_new_train=False,
    )
    assert out_old.status == "Rejected"
    assert "GATE1" in out_old.reason
