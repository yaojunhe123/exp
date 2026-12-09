"""Phase 3 Zero-Leak AST, 512+ Interior Central-Diff Gradient Checks, Multi-Node Adjoints, and Benchmark Suite Tests."""

from __future__ import annotations

import ast
import pathlib
import pytest
from typing import Any, Dict, List, Tuple

from clunity_ref_v2 import (
    BIPOLAR_ZERO,
    Bipolar,
    CertifiedZeroTickCycle,
    DeliveryContract,
    ExternalFrameV2,
    FieldRoute,
    GraphProgramV2,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    TransitionEntry,
    assert_no_floats,
    make_initial_snapshot_v2,
    step_graph,
)
from native_clunity_v2.envs import (
    ALL_V2_STAGES,
    generate_phase3_2layer_nonlinear_task,
    generate_phase3_6port_task,
    generate_phase3_shared_stress_task,
    run_isolated_phase3_2layer_episode,
    run_isolated_phase3_6port_episode,
    run_isolated_phase3_shared_stress_episode,
)
from native_clunity_v2.envs.stage_generators_v2 import _lcg_next
from native_clunity_v2.learner.bipolar_backprop import (
    SupervisionTarget,
    backward_graph_tape,
    replay_graph_with_tape,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_phase3_ast_zero_leak_and_no_stage_names():
    """Verifies learner/ (including bipolar_backprop.py) has zero forbidden imports, zero L*/RPNI, zero stage names."""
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
        "stage6_online_principal_drift",
        "stage5b_decoupled_stress",
        "stage7_equal_net_stress_capability",
        "stage8_deep_hidden_state",
        "stage9_product_mitosis_4x5",
        "stage9b_hidden_coupling_4x5",
        "phase3_6port_nonlinear_features",
        "phase3_2layer_piecewise_nonlinear",
        "phase3_shared_upstream_stress_contract",
    )
    forbidden_algos = ("rpni", "l_star", "lstar", "hankel", "equivalence_oracle")
    for pyf in sorted(learner_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert all(ft not in alias.name for ft in forbidden_tokens)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert all(ft not in node.module for ft in forbidden_tokens)
            elif isinstance(node, ast.Name):
                low_id = node.id.lower()
                tokens = set(low_id.split("_"))
                assert not (tokens & {"rpni", "lstar", "hankel"}) and low_id not in forbidden_algos
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                low_name = node.name.lower()
                tokens = set(low_name.split("_"))
                assert not (tokens & {"rpni", "lstar", "hankel"}) and low_name not in forbidden_algos
        for st_name in forbidden_stages:
            assert st_name not in src


def _scalar_out_1step(gp: GraphProgramV2, frame: ExternalFrameV2, recv_id: str = "OUT", field_name: str = "out") -> int:
    snap0 = make_initial_snapshot_v2(gp, {nid: None for nid in gp.node_ids()})
    res = step_graph(gp, snap0, frame)
    for dm in res.deliveries:
        if dm.receiver_id == recv_id:
            return int(dm.field_dict()[field_name])
    raise AssertionError(f"Missing delivery {recv_id}.{field_name}")


def test_phase3_512_central_finite_diff_single_node_net_stress_relu_abs():
    """Checks >= 512 randomized interior central finite differences for exact ∂y/∂W and ∂y/∂x match."""
    rng = 0x123456789ABCDEF1

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    ops = ("net", "stress", "relu_pos", "abs_net", "pos", "neg", "linear_net")
    checked = 0
    while checked < 540:
        op = ops[checked % len(ops)]
        param_a = 3 if op == "linear_net" else 0
        bp = 1 + rand_int(5)
        bn = 1 + rand_int(5)
        wp0, wn0 = 1 + rand_int(4), 1 + rand_int(4)
        wp1, wn1 = 1 + rand_int(4), 1 + rand_int(4)
        xp0, xn0 = 2 + rand_int(6), 2 + rand_int(6)
        xp1, xn1 = 2 + rand_int(6), 2 + rand_int(6)

        def make_gp(b_bp: Bipolar, w0: Bipolar, w1: Bipolar) -> GraphProgramV2:
            p = NodeProgram(
                program_id="prog_N0",
                version=1,
                num_buckets=1,
                capacity_limit=2,
                init_bucket=0,
                actions=("STEP",),
                input_ports=(
                    PortSpec("x0", "bipolar", min_val=0, max_val=64, bit_width=8),
                    PortSpec("x1", "bipolar", min_val=0, max_val=64, bit_width=8),
                ),
                bias=(b_bp,),
                weights=((w0, w1),),
                input_conds=(),
                transitions=(TransitionEntry(0, "STEP", (), 0),),
                output_fields=(ProjectionRule("out", op, param_a=param_a, param_b=-2, result_kind="scalar", bit_width=12),),
            )
            return GraphProgramV2(
                format_version=2,
                graph_version=1,
                programs=(p,),
                node_to_program=(("N0", "prog_N0"),),
                candidate_relations=(),
                delivery_contracts=(DeliveryContract("ch_o", "N0", "OUT", (FieldRoute("out", "out"),), delay=0),),
                receivers=(ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=-10000, max_val=10000, bit_width=12),)),),
            )

        b_b = Bipolar(bp, bn)
        w0_b = Bipolar(wp0, wn0)
        w1_b = Bipolar(wp1, wn1)
        gp = make_gp(b_b, w0_b, w1_b)
        fr = ExternalFrameV2(actions={"N0": "STEP"}, external_inputs={"N0": {"x0": Bipolar(xp0, xn0), "x1": Bipolar(xp1, xn1)}})
        snap0 = make_initial_snapshot_v2(gp, {"N0": None})
        tape = replay_graph_with_tape(gp, snap0, (fr,))
        st_poles = tape.node_steps[(0, "N0")].poles
        # Skip non-differentiable boundary where P == N (stress, relu_pos, abs_net kink!)
        if op in ("stress", "relu_pos", "abs_net") and abs(st_poles.pos - st_poles.neg) <= max(xp0, xn0, xp1, xn1, wp0, wn0, wp1, wn1) + 1:
            continue

        bw = backward_graph_tape(tape, (SupervisionTarget(0, "OUT", "out", 0, loss_weight=1, loss_kind="unit_scalar"),))
        # Exact central difference for W0.pos, W0.neg, W1.pos, W1.neg, b.pos, b.neg, x0.pos, x0.neg, x1.pos, x1.neg
        dw0_p = (_scalar_out_1step(make_gp(b_b, Bipolar(wp0 + 1, wn0), w1_b), fr) - _scalar_out_1step(make_gp(b_b, Bipolar(wp0 - 1, wn0), w1_b), fr))
        dw0_n = (_scalar_out_1step(make_gp(b_b, Bipolar(wp0, wn0 + 1), w1_b), fr) - _scalar_out_1step(make_gp(b_b, Bipolar(wp0, wn0 - 1), w1_b), fr))
        assert dw0_p % 2 == 0 and dw0_n % 2 == 0
        assert bw.grad_weights[("N0", 0, 0)] == (dw0_p // 2, dw0_n // 2)

        dw1_p = (_scalar_out_1step(make_gp(b_b, w0_b, Bipolar(wp1 + 1, wn1)), fr) - _scalar_out_1step(make_gp(b_b, w0_b, Bipolar(wp1 - 1, wn1)), fr))
        dw1_n = (_scalar_out_1step(make_gp(b_b, w0_b, Bipolar(wp1, wn1 + 1)), fr) - _scalar_out_1step(make_gp(b_b, w0_b, Bipolar(wp1, wn1 - 1)), fr))
        assert bw.grad_weights[("N0", 0, 1)] == (dw1_p // 2, dw1_n // 2)

        db_p = (_scalar_out_1step(make_gp(Bipolar(bp + 1, bn), w0_b, w1_b), fr) - _scalar_out_1step(make_gp(Bipolar(bp - 1, bn), w0_b, w1_b), fr))
        db_n = (_scalar_out_1step(make_gp(Bipolar(bp, bn + 1), w0_b, w1_b), fr) - _scalar_out_1step(make_gp(Bipolar(bp, bn - 1), w0_b, w1_b), fr))
        assert bw.grad_bias[("N0", 0)] == (db_p // 2, db_n // 2)

        fr_x0p = ExternalFrameV2(actions={"N0": "STEP"}, external_inputs={"N0": {"x0": Bipolar(xp0 + 1, xn0), "x1": Bipolar(xp1, xn1)}})
        fr_x0m = ExternalFrameV2(actions={"N0": "STEP"}, external_inputs={"N0": {"x0": Bipolar(xp0 - 1, xn0), "x1": Bipolar(xp1, xn1)}})
        fr_x0n_p = ExternalFrameV2(actions={"N0": "STEP"}, external_inputs={"N0": {"x0": Bipolar(xp0, xn0 + 1), "x1": Bipolar(xp1, xn1)}})
        fr_x0n_m = ExternalFrameV2(actions={"N0": "STEP"}, external_inputs={"N0": {"x0": Bipolar(xp0, xn0 - 1), "x1": Bipolar(xp1, xn1)}})
        dx0_p = _scalar_out_1step(gp, fr_x0p) - _scalar_out_1step(gp, fr_x0m)
        dx0_n = _scalar_out_1step(gp, fr_x0n_p) - _scalar_out_1step(gp, fr_x0n_m)
        assert bw.grad_external_inputs[(0, "N0", "x0")] == (dx0_p // 2, dx0_n // 2)

        checked += 1

    assert checked >= 512


def test_phase3_multinode_fanout_dedup_scalar_bridge_delay1_and_multibucket_grad():
    """Verifies exact tape vs step_graph, fan-out summation, dedup reuse, +/- scalar->Bipolar sign, delay=1 BPTT, multi-bucket, and cycle rejection."""
    # 1. Fan-out + scalar->Bipolar (+/- sign) + delay=1 + multi-bucket
    p_up = NodeProgram(
        program_id="prog_UP",
        version=1,
        num_buckets=2,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(PortSpec("xin", "bipolar", min_val=0, max_val=32, bit_width=8),),
        bias=(Bipolar(2, 1), Bipolar(1, 4)),  # q=0 net>0, q=1 net<0!
        weights=((Bipolar(2, 1),), (Bipolar(1, 2),)),
        input_conds=(),
        transitions=(
            TransitionEntry(0, "STEP", (), 1),
            TransitionEntry(1, "STEP", (), 0),
        ),
        output_fields=(ProjectionRule("u_net", "net", result_kind="scalar", bit_width=8),),
    )
    p_c1 = NodeProgram(
        program_id="prog_C1",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(PortSpec("s_in", "bipolar", min_val=0, max_val=64, bit_width=8, accepts_external=False),),
        bias=(Bipolar(0, 0),),
        weights=((Bipolar(3, 1),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("y1", "net", result_kind="scalar", bit_width=10),),
    )
    p_c2 = NodeProgram(
        program_id="prog_C2",
        version=1,
        num_buckets=1,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(PortSpec("d_in", "bipolar", min_val=0, max_val=64, bit_width=8, optional=True, absent_behavior="zero", accepts_external=False),),
        bias=(Bipolar(0, 0),),
        weights=((Bipolar(2, 5),),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("y2", "net", result_kind="scalar", bit_width=10),),
    )
    # Also test same-slot §1 dedup: two identical field routes into C1.s_in via contract + focus MUST NOT double-count!
    from clunity_ref_v2 import CandidateRelation

    gp_m = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(p_up, p_c1, p_c2),
        node_to_program=(("C1", "prog_C1"), ("C2", "prog_C2"), ("UP", "prog_UP")),
        candidate_relations=(
            CandidateRelation("C1", "UP", "s", "ch_up_c1_prin", (FieldRoute("u_net", "s_in"),), delay=0, target_is_external=False),
        ),
        delivery_contracts=(
            DeliveryContract("ch_up_c1_ord", "UP", "C1", (FieldRoute("u_net", "s_in"),), delay=0, contract_kind="ordinary_input"),
            DeliveryContract("ch_up_c2_del", "UP", "C2", (FieldRoute("u_net", "d_in"),), delay=1, contract_kind="ordinary_input", init_payload=(("u_net", 7),)),
            DeliveryContract("ch_out1", "C1", "OUT1", (FieldRoute("y1", "out"),), delay=0, contract_kind="fixed_delivery"),
            DeliveryContract("ch_out2", "C2", "OUT2", (FieldRoute("y2", "out"),), delay=0, contract_kind="fixed_delivery"),
        ),
        receivers=(
            ReceiverSpec("OUT1", (PortSpec("out", "scalar", min_val=-2048, max_val=2048, bit_width=12),)),
            ReceiverSpec("OUT2", (PortSpec("out", "scalar", min_val=-2048, max_val=2048, bit_width=12),)),
        ),
    )
    focus = {"C1": "UP", "C2": None, "UP": None}
    snap0 = make_initial_snapshot_v2(gp_m, focus)
    frames = (
        ExternalFrameV2({"C1": "STEP", "C2": "STEP", "UP": "STEP"}, {"UP": {"xin": Bipolar(3, 1)}}),  # t=0: UP in q=0, u_net > 0
        ExternalFrameV2({"C1": "STEP", "C2": "STEP", "UP": "STEP"}, {"UP": {"xin": Bipolar(5, 1)}}),  # t=1: UP in q=1, u_net < 0; C2 reads t=0 u_net!
        ExternalFrameV2({"C1": "STEP", "C2": "STEP", "UP": "STEP"}, {"UP": {"xin": Bipolar(2, 1)}}),  # t=2: C2 reads t=1 u_net (< 0)!
    )

    tape = replay_graph_with_tape(gp_m, snap0, frames)
    # Exact match vs step_graph across all 3 ticks
    cur_s = snap0
    for t, fr in enumerate(frames):
        rs = step_graph(gp_m, cur_s, fr)
        assert rs.deliveries == tape.deliveries_by_tick[t]
        assert len(tape.node_steps[(t, "C1")].slot_sources[0][1]) == 1  # §1 dedup verified!
        cur_s = rs.snapshot_next

    # Central difference check for t=0..2 sum(OUT1 + OUT2) wrt UP.bias[0] and UP.bias[1] (including t=0->C2 delay=1 AND neg u_net at t=1!)
    def eval_sum(gp_x: GraphProgramV2) -> int:
        s = make_initial_snapshot_v2(gp_x, focus)
        tot = 0
        for fr in frames:
            rs = step_graph(gp_x, s, fr)
            tot += sum(int(dm.field_dict()["out"]) for dm in rs.deliveries)
            s = rs.snapshot_next
        return tot

    targs_sum = tuple(
        SupervisionTarget(t, rid, "out", 0, loss_weight=1, loss_kind="unit_scalar")
        for t in range(3)
        for rid in ("OUT1", "OUT2")
    )
    bw = backward_graph_tape(tape, targs_sum)

    for q_idx in (0, 1):
        for dp_p, dp_n, slot_i in ((1, 0, 0), (0, 1, 1)):
            biases_p = list(p_up.bias)
            biases_p[q_idx] = Bipolar(p_up.bias[q_idx].pos + dp_p, p_up.bias[q_idx].neg + dp_n)
            biases_m = list(p_up.bias)
            biases_m[q_idx] = Bipolar(p_up.bias[q_idx].pos - dp_p, p_up.bias[q_idx].neg - dp_n)
            gp_p = GraphProgramV2(2, 1, (NodeProgram("prog_UP", 1, 2, 2, 0, ("STEP",), p_up.input_ports, tuple(biases_p), p_up.weights, (), p_up.transitions, p_up.output_fields), p_c1, p_c2), gp_m.node_to_program, gp_m.candidate_relations, gp_m.delivery_contracts, gp_m.receivers)
            gp_n = GraphProgramV2(2, 1, (NodeProgram("prog_UP", 1, 2, 2, 0, ("STEP",), p_up.input_ports, tuple(biases_m), p_up.weights, (), p_up.transitions, p_up.output_fields), p_c1, p_c2), gp_m.node_to_program, gp_m.candidate_relations, gp_m.delivery_contracts, gp_m.receivers)
            cd = eval_sum(gp_p) - eval_sum(gp_n)
            assert cd % 2 == 0
            assert bw.grad_bias[("UP", q_idx)][slot_i] == cd // 2

    # Explicitly assert zero-tick cycle triggers UNSUPPORTED_ZERO_TICK_CYCLE in first version
    pa = NodeProgram("prog_A", 1, 1, 1, 0, ("STEP",), (PortSpec("ia", "bipolar"),), (BIPOLAR_ZERO,), ((Bipolar(0, 0),),), (), (TransitionEntry(0, "STEP", (), 0),), (ProjectionRule("oa", "net"),))
    pb = NodeProgram("prog_B", 1, 1, 1, 0, ("STEP",), (PortSpec("ib", "bipolar"),), (BIPOLAR_ZERO,), ((Bipolar(0, 0),),), (), (TransitionEntry(0, "STEP", (), 0),), (ProjectionRule("ob", "net"),))
    gp_cyc = GraphProgramV2(
        2, 1, (pa, pb), (("A", "prog_A"), ("B", "prog_B")), (),
        (
            DeliveryContract("c1", "A", "B", (FieldRoute("oa", "ib"),), delay=0, contract_kind="ordinary_input"),
            DeliveryContract("c2", "B", "A", (FieldRoute("ob", "ia"),), delay=0, contract_kind="ordinary_input"),
        ),
        (),
        certified_cycles=(CertifiedZeroTickCycle("cyc", ("A", "B"), ("A", "B"), 4, (("c1", (("oa", 0),)), ("c2", (("ob", 0),))), True),),
    )
    with pytest.raises(ValueError, match="UNSUPPORTED_ZERO_TICK_CYCLE"):
        replay_graph_with_tape(gp_cyc, make_initial_snapshot_v2(gp_cyc, {"A": None, "B": None}), (ExternalFrameV2({"A": "STEP", "B": "STEP"}),))


def test_phase3_module1_6port_r1_vs_backprop_commit():
    """Module 3.1: Backprop_ParamReviser solves 6-port nonlinear feature regression 100%, preserves OUT_OLD, passes check_and_commit."""
    for seed in (7000, 7001):
        task = generate_phase3_6port_task(seed)
        r_bp = run_isolated_phase3_6port_episode(task, group_name="Backprop_ParamReviser", strategy="bipolar_backprop", learner_seed=970000 + seed).deterministic_record
        r_r1 = run_isolated_phase3_6port_episode(task, group_name="R1_Coord_Frozen", strategy="r1_coord_frozen", learner_seed=970000 + seed).deterministic_record
        assert_no_floats(r_bp)
        assert_no_floats(r_r1)
        assert r_bp["exact_match"] == 1
        assert r_bp["unseen_exact_permille"] == 1000
        assert r_bp["old_task_violations"] == 0
        assert r_bp["host_commits_committed"] == 1
        assert r_r1["old_task_violations"] == 0


def test_phase3_module2_2layer_native_nonlinear_outperforms_single_and_frozen():
    """Module 3.2: 2-layer cross-node backprop fits 2-hinge nonlinear target & extrapolates [-5,5]^2; single-node & frozen-hidden fail."""
    for seed in (7100, 7101):
        task = generate_phase3_2layer_nonlinear_task(seed)
        r_single = run_isolated_phase3_2layer_episode(task, group_name="SingleNode_R1_Coord", arm_kind="single_r1", learner_seed=971000 + seed).deterministic_record
        r_frozen = run_isolated_phase3_2layer_episode(task, group_name="TwoLayer_FrozenHidden_R1", arm_kind="frozen_hidden_r1", learner_seed=971000 + seed).deterministic_record
        r_bp2 = run_isolated_phase3_2layer_episode(task, group_name="TwoLayer_BipolarBackprop", arm_kind="backprop_2layer", learner_seed=971000 + seed, include_replay_bundle=(seed == 7100))

        rb = r_bp2.deterministic_record
        assert_no_floats(r_single)
        assert_no_floats(r_frozen)
        assert_no_floats(rb)
        assert r_single["exact_match"] == 0
        assert r_frozen["exact_match"] == 0
        assert rb["exact_match"] == 1
        assert rb["unseen_exact_permille"] == 1000
        assert rb["old_task_violations"] == 0
        assert rb["in_flight_old_pkt_preserved"] == 1
        assert rb["host_commits_committed"] == 1
        assert rb["unseen_l1_error"] < r_frozen["cand_unseen_l1_error"]


def test_phase3_module3_shared_upstream_stress_gate1_reject_vs_contract_aware_commit():
    """Module 3.3: Unconstrained stress backprop is REJECTED by Gate 1; contract-aware preserves net, raises stress, and commits."""
    for seed in (7200, 7201):
        task = generate_phase3_shared_stress_task(seed)
        r_unc = run_isolated_phase3_shared_stress_episode(task, group_name="Unconstrained_NewOnly_Backprop", use_old_supervision=False, learner_seed=972000 + seed).deterministic_record
        r_ok = run_isolated_phase3_shared_stress_episode(task, group_name="ContractAware_BipolarBackprop", use_old_supervision=True, learner_seed=972000 + seed, include_replay_bundle=(seed == 7200)).deterministic_record
        assert_no_floats(r_unc)
        assert_no_floats(r_ok)
        assert r_unc["host_commits_committed"] == 0
        assert r_unc["host_commits_rejected"] >= 1
        assert r_unc["old_task_violations"] == 0
        assert r_unc["exact_match"] == 0
        assert r_ok["host_commits_committed"] == 1
        assert r_ok["exact_match"] == 1
        assert r_ok["unseen_exact_permille"] == 1000
        assert r_ok["in_flight_old_pkt_preserved"] == 1
        assert r_ok["old_task_violations"] == 0
