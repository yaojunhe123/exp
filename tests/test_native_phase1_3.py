"""Phase 1.3 Soundness, Red-Team Omitted-Receipt & Stage 7 Equal-Net Stress Capability Tests."""

from __future__ import annotations

import ast
import pathlib

from clunity_ref_v2 import Bipolar, ExternalFrameV2, assert_no_floats
from native_clunity_v2.envs import (
    ALL_V2_STAGES,
    generate_online_drift_task_v2,
    generate_stress_capability_task_v2,
    run_isolated_stress_capability_episode,
    validate_and_commit_online_proposal,
    validate_and_commit_stress_proposal,
)
from native_clunity_v2.envs.online_drift_stage6 import _apply_deterministic_perturbation, _build_initial_online_live_graph
from native_clunity_v2.envs.stress_capability_stage7 import _build_initial_stress_live_graph
from native_clunity_v2.learner.worker import _update_node_n0_weights, _update_node_n_act_weights

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_phase1_3_ast_zero_leak_and_no_stage_names():
    """Verifies learner/ remains 100% blind to Stage 7 name and hidden env internals."""
    learner_dir = REPO_ROOT / "native_clunity_v2" / "learner"
    forbidden_tokens = ("blackbox_learner", "native_clunity.", "native_clunity_v2.envs", "clunity_ref_v1", "commit_engine", "compiler", "reviser")
    forbidden_stages = tuple(ALL_V2_STAGES) + (
        "stage6_online_principal_drift",
        "stage5b_decoupled_stress",
        "stage7_equal_net_stress_capability",
    )
    for pyf in sorted(learner_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert all(ft not in alias.name for ft in forbidden_tokens)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert all(ft not in node.module for ft in forbidden_tokens)
        for st_name in forbidden_stages:
            assert st_name not in src


def test_phase1_3_stage6_redteam_omitted_receipt_and_same_principal_patch():
    """GPT red-team regression: omitting a conflicting receipt OR sending a bad same-principal patch MUST be rejected."""
    task = generate_online_drift_task_v2(2001)
    gp0, lg, old_c = _build_initial_online_live_graph(task, init_buckets=1, max_buckets=1)
    x0 = task.x_ord_stream[0]
    env0 = task.env_stream[0]
    t_pr = task.true_pre_principal

    lg.step_live(ExternalFrameV2({"H_OLD": "STEP", "N0": "STEP"}, {"H_OLD": {"x_ord": x0}, "N0": {"x_ord": x0}}, env0))
    y_live0 = task.fn_pre(x0, env0[t_pr]["p_val"])
    rcpt_live = lg.oracle.issue_receipt(
        receipt_uid="live_t0", graph_version=lg.gp.graph_version, tick_idx=lg.snapshot.tick_idx,
        live_step_seq=lg.snapshot.live_step_seq, direction="delivery", task_scope="main",
        source_id="N0", target_id="OUT_MAIN", request_id="t0", request_payload=(),
        observed_value=y_live0, delivery_ok=False, actual_cost_ops=1,
    )
    lg.record_receipt(rcpt_live)

    env_pt = {k: dict(v) for k, v in env0.items()}
    env_pt[t_pr] = {"p_val": _apply_deterministic_perturbation(env_pt[t_pr]["p_val"], [2, 0])}
    y_pt = task.fn_pre(x0, env_pt[t_pr]["p_val"])
    assert y_pt != y_live0
    rcpt_pt = lg.oracle.issue_receipt(
        receipt_uid="probe_conflicting", graph_version=lg.gp.graph_version, tick_idx=lg.snapshot.tick_idx,
        live_step_seq=lg.snapshot.live_step_seq, direction="probe", task_scope="main",
        source_id="N0", target_id=t_pr, request_id="p_conf", request_payload=(),
        observed_value=y_pt, delivery_ok=True, actual_cost_ops=1,
    )
    lg.record_receipt(rcpt_pt)
    ev_map = {"live_t0": (x0, {k: dict(v) for k, v in env0.items()}, y_live0), "probe_conflicting": (x0, env_pt, y_pt)}

    # Bad candidate fits live_t0 constantly (= y_live0) and fails probe_conflicting (= y_pt)
    cand_bad = _update_node_n0_weights(gp0, y_live0, (0, 0))
    # Attack 1: Switch to t_pr while OMITTING probe_conflicting from evidence_receipt_uids -> MUST still reject!
    out_omit = validate_and_commit_online_proposal(
        live_graph=lg, gp0=gp0, old_contract=old_c, cand_gp=cand_bad,
        proposed_focus={"H_OLD": None, "N0": t_pr},
        evidence_receipt_uids=("live_t0",), receipt_evidence_map=ev_map,
        qualitative_transition_claim=None, draining_channel_policies=(),
        commit_token="omit_1", proposal_id="omit_1", max_buckets=1, pr_delay=task.pr_delay,
    )
    assert out_omit.status == "Rejected" and "GATE2_NEW_TASK_FAILED" in out_omit.reason

    # Commit valid parameters first so we can test same-principal patch
    cand_good = _update_node_n0_weights(gp0, task.b_pre, (task.w_ord_pre, task.w_pr_pre))
    out_ok = validate_and_commit_online_proposal(
        live_graph=lg, gp0=gp0, old_contract=old_c, cand_gp=cand_good,
        proposed_focus={"H_OLD": None, "N0": t_pr},
        evidence_receipt_uids=("live_t0", "probe_conflicting"), receipt_evidence_map=ev_map,
        qualitative_transition_claim=None, draining_channel_policies=(),
        commit_token="good_1", proposal_id="good_1", max_buckets=1, pr_delay=task.pr_delay,
    )
    assert out_ok.status == "Committed"

    # Advance 1 tick and test Attack 2: Same-principal patch with WRONG weights contradicting boundary receipt!
    x1 = task.x_ord_stream[1]
    env1 = task.env_stream[1]
    lg.step_live(ExternalFrameV2({"H_OLD": "STEP", "N0": "STEP"}, {"H_OLD": {"x_ord": x1}, "N0": {"x_ord": x1}}, env1))
    y_live1 = task.fn_pre(x1, env1[t_pr]["p_val"])
    rcpt_live1 = lg.oracle.issue_receipt(
        receipt_uid="live_t1", graph_version=lg.gp.graph_version, tick_idx=lg.snapshot.tick_idx,
        live_step_seq=lg.snapshot.live_step_seq, direction="delivery", task_scope="main",
        source_id="N0", target_id="OUT_MAIN", request_id="t1", request_payload=(),
        observed_value=y_live1, delivery_ok=True, actual_cost_ops=1,
    )
    lg.record_receipt(rcpt_live1)
    ev_map["live_t1"] = (x1, {k: dict(v) for k, v in env1.items()}, y_live1)

    cand_bad_patch = _update_node_n0_weights(lg.gp, y_live1 + 3, (0, 0))
    out_patch = validate_and_commit_online_proposal(
        live_graph=lg, gp0=gp0, old_contract=old_c, cand_gp=cand_bad_patch,
        proposed_focus={"H_OLD": None, "N0": t_pr},
        evidence_receipt_uids=("live_t1",), receipt_evidence_map=ev_map,
        qualitative_transition_claim=None, draining_channel_policies=(),
        commit_token="patch_bad", proposal_id="patch_bad", max_buckets=1, pr_delay=task.pr_delay,
    )
    assert out_patch.status == "Rejected" and "GATE2_NEW_TASK_FAILED" in out_patch.reason


def test_phase1_3_stage7_equal_net_stress_impossibility_and_capability():
    """Verifies ScalarNet baseline is mathematically 0/10 on equal-net pairs, while Bipolar_Stress solves 10/10 & 49/49."""
    for seed in (3000, 3001):
        task = generate_stress_capability_task_v2(seed)
        b_res = run_isolated_stress_capability_episode(
            task,
            group_name="ScalarNet_Baseline_K16",
            init_buckets=16,
            max_buckets=16,
            allow_stress_channel=False,
            learner_seed=810001 + seed,
            eval_seed=820001 + seed,
        )
        b_rec = b_res.deterministic_record
        assert_no_floats(b_rec)
        assert b_rec["old_task_violations"] == 0
        assert b_rec["stress_channel_active"] == 0
        assert b_rec["eq_net_pairs_ok"] == 0
        assert b_rec["eq_net_step_correct"] * 2 <= b_rec["eq_net_step_total"]

        s_res = run_isolated_stress_capability_episode(
            task,
            group_name="Bipolar_Stress_K1",
            init_buckets=1,
            max_buckets=1,
            allow_stress_channel=True,
            learner_seed=810001 + seed,
            eval_seed=820001 + seed,
            include_replay_bundle=True,
        )
        s_rec = s_res.deterministic_record
        assert_no_floats(s_rec)
        assert_no_floats(s_res.replay_bundle)
        assert s_rec["exact_match"] == 1
        assert s_rec["stress_channel_active"] == 1
        assert s_rec["old_task_violations"] == 0
        assert s_rec["in_flight_old_pkt_preserved"] == 1
        assert s_rec["eq_net_pairs_ok"] == s_rec["eq_net_pairs_total"] == 10
        assert s_rec["fix_stress_pairs_ok"] == s_rec["fix_stress_pairs_total"]
        assert s_rec["grid_act_correct"] == 49
        assert s_rec["grid_old_correct"] == 49


def test_phase1_3_stage7_insufficient_evidence_unknown_and_omitted_receipt_rejection():
    """Verifies max_probes=0 without equal-net conflict stays Unknown cleanly & commit gate rejects missing witness."""
    from dataclasses import replace

    task0 = generate_stress_capability_task_v2(3000, max_probes=0)
    # Construct zero-stress passive stream so ZERO equal-net/varying-stress pair occurs passively
    zero_stress_stream = tuple(Bipolar(2 + (i % 4), 0) for i in range(task0.total_ticks))
    task_no_witness = replace(task0, x_in_stream=zero_stress_stream)
    res0 = run_isolated_stress_capability_episode(
        task_no_witness,
        group_name="Bipolar_Stress_K1",
        init_buckets=1,
        max_buckets=1,
        allow_stress_channel=True,
        learner_seed=830001,
        eval_seed=830002,
    )
    r0 = res0.deterministic_record
    assert_no_floats(r0)
    assert r0["stress_channel_active"] == 0
    assert r0["learner_unknown_count"] >= 1
    assert r0["old_task_violations"] == 0

    # Adversarial checks against validate_and_commit_stress_proposal
    gp0, lg, old_c = _build_initial_stress_live_graph(task0, init_buckets=1, max_buckets=1)
    x_lo = Bipolar(2, 0)  # net=2, stress=0
    x_hi = Bipolar(5, 3)  # net=2, stress=3
    y_lo = task0.eval_action(x_lo)
    y_hi = task0.eval_action(x_hi)
    # Find a threshold guaranteeing flip if seed 3000 happened to have theta=4
    if y_lo == y_hi:
        x_hi = Bipolar(7, 5)  # net=2, stress=5
        y_hi = task0.eval_action(x_hi)
    assert y_lo != y_hi

    lg.step_live(ExternalFrameV2({"N0": "STEP", "N_ACT": "STEP"}, {"N0": {"x_in": x_lo}}))
    r_lo = lg.oracle.issue_receipt(
        receipt_uid="s7_r_lo", graph_version=lg.gp.graph_version, tick_idx=lg.snapshot.tick_idx,
        live_step_seq=lg.snapshot.live_step_seq, direction="delivery", task_scope="stress_ctrl",
        source_id="N_ACT", target_id="OUT_ACT", request_id="lo", request_payload=(),
        observed_value=y_lo, delivery_ok=False, actual_cost_ops=1,
    )
    lg.record_receipt(r_lo)
    ev_map = {"s7_r_lo": (x_lo, y_lo)}

    cand_good = _update_node_n_act_weights(gp0, -task0.theta if task0.pol == 0 else task0.theta - 1, (task0.w_net, task0.w_st))

    # Reject 1: No equal-net stress witness yet -> INSUFFICIENT_STRESS_CAUSAL_EVIDENCE
    out1 = validate_and_commit_stress_proposal(
        live_graph=lg, gp0=gp0, old_contract=old_c, cand_gp=cand_good,
        proposed_focus={"N0": None, "N_ACT": "N0"},
        evidence_receipt_uids=("s7_r_lo",), receipt_evidence_map=ev_map,
        qualitative_transition_claim=("N_ACT", "claim"), commit_token="s7a1",
        proposal_id="s7a1", max_buckets=1, allow_stress_channel=True,
    )
    assert out1.status == "Rejected" and out1.reason == "INSUFFICIENT_STRESS_CAUSAL_EVIDENCE"

    # Add conflicting equal-net high-stress receipt
    r_hi = lg.oracle.issue_receipt(
        receipt_uid="s7_r_hi", graph_version=lg.gp.graph_version, tick_idx=lg.snapshot.tick_idx,
        live_step_seq=lg.snapshot.live_step_seq, direction="probe", task_scope="stress_ctrl",
        source_id="N_ACT", target_id="N0", request_id="hi", request_payload=(),
        observed_value=y_hi, delivery_ok=True, actual_cost_ops=1,
    )
    lg.record_receipt(r_hi)
    ev_map["s7_r_hi"] = (x_hi, y_hi)

    # Reject 2: Baseline forbidding stress channel -> SCALAR_NET_BASELINE_FORBIDS_STRESS_CHANNEL
    out2 = validate_and_commit_stress_proposal(
        live_graph=lg, gp0=gp0, old_contract=old_c, cand_gp=cand_good,
        proposed_focus={"N0": None, "N_ACT": "N0"},
        evidence_receipt_uids=("s7_r_lo",), receipt_evidence_map=ev_map,
        qualitative_transition_claim=("N_ACT", "claim"), commit_token="s7a2",
        proposal_id="s7a2", max_buckets=1, allow_stress_channel=False,
    )
    assert out2.status == "Rejected" and out2.reason == "SCALAR_NET_BASELINE_FORBIDS_STRESS_CHANNEL"

    # Reject 3: Bad candidate matching ONLY s7_r_lo tries to OMIT s7_r_hi -> GATE2_NEW_TASK_FAILED
    cand_bad = _update_node_n_act_weights(gp0, 0 if y_lo == 1 else -1, (0, 0))
    out3 = validate_and_commit_stress_proposal(
        live_graph=lg, gp0=gp0, old_contract=old_c, cand_gp=cand_bad,
        proposed_focus={"N0": None, "N_ACT": None},
        evidence_receipt_uids=("s7_r_lo",), receipt_evidence_map=ev_map,
        qualitative_transition_claim=None, commit_token="s7a3",
        proposal_id="s7a3", max_buckets=1, allow_stress_channel=True,
    )
    assert out3.status == "Rejected" and "GATE2_NEW_TASK_FAILED" in out3.reason

    # Accept 4: Causal witness present + exact verified parameters -> Committed!
    out4 = validate_and_commit_stress_proposal(
        live_graph=lg, gp0=gp0, old_contract=old_c, cand_gp=cand_good,
        proposed_focus={"N0": None, "N_ACT": "N0"},
        evidence_receipt_uids=("s7_r_lo", "s7_r_hi"), receipt_evidence_map=ev_map,
        qualitative_transition_claim=("N_ACT", "equal_net_stress_witness"), commit_token="s7a4",
        proposal_id="s7a4", max_buckets=1, allow_stress_channel=True,
    )
    assert out4.status == "Committed"
    assert lg.snapshot.focus_map()["N_ACT"] == "N0"
