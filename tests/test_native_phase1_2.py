"""Mechanism & Counterfactual-Impossibility Tests for Native CLUnity Phase 1.2."""

from __future__ import annotations

import ast
import pathlib

from clunity_ref_v2 import ExternalFrameV2, GraphProgramV2, LiveSnapshotV2, assert_no_floats
from native_clunity_v2.envs import (
    ALL_V2_STAGES,
    generate_online_drift_task_v2,
    generate_stage5b_decoupled_v2,
    generate_stage_task_v2,
    run_isolated_online_drift_episode,
    run_isolated_phase1_1_learner,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_phase1_2_ast_zero_leak_and_stage_names_absent():
    """Verifies learner/worker.py contains zero hidden stage names, secrets, L*, or commit_engine imports."""
    learner_dir = REPO_ROOT / "native_clunity_v2" / "learner"
    forbidden_tokens = ("blackbox_learner", "native_clunity.", "native_clunity_v2.envs", "clunity_ref_v1", "commit_engine", "compiler", "reviser")
    forbidden_stages = tuple(ALL_V2_STAGES) + ("stage6_online_principal_drift", "stage5b_decoupled_stress")
    for pyf in sorted(learner_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert all(ft not in alias.name for ft in forbidden_tokens), f"Forbidden import {alias.name} in {pyf.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert all(ft not in node.module for ft in forbidden_tokens), f"Forbidden import {node.module} in {pyf.name}"
        for st_name in forbidden_stages:
            assert st_name not in src, f"Stage name {st_name!r} leaked into learner/{pyf.name}"


def test_phase1_2_per_tick_stress_counting_exact():
    """Verifies Stage 6 evaluate_compiled counts both s0 and s1 per-tick stresses (2/2, NOT 1/2!)."""
    task = generate_stage_task_v2("stage6_v2_principal_switch_stress", 1000)
    res = run_isolated_phase1_1_learner(
        task,
        group_name="A0_K1",
        scheduler="Uniform",
        max_buckets=1,
        allow_quotient_merge=False,
        allow_structural_growth=False,
        learner_seed=880001,
        eval_seed=880002,
        include_replay_bundle=True,
    )
    assert res.replay_bundle is not None
    gp = GraphProgramV2.from_json(res.replay_bundle["program_json"])
    snap = LiveSnapshotV2.from_json(res.replay_bundle["snapshot_json"])
    ev = task.evaluate_compiled(gp, snap, seen_query_points=set(), eval_seed=880002)
    assert ev["host_total_eval_steps"] == 2 * (ev["final_total"])
    # On seed=1000, both s0 and s1 have opposing poles on every eval point -> strictly > 50% (20/20 = 100%)
    assert ev["host_nonzero_stress_steps"] == ev["host_total_eval_steps"]


def test_phase1_2_stage6_online_drift_impossibility_decoy_commit_and_drain():
    """Verifies FixedPrincipal_Refit mathematically fails post_C_cf, while Switch_Stress finds C, commits, & preserves H_OLD."""
    # Test BOTH pr_delay=1 (seed=2000) and pr_delay=0 (seed=2001)
    for seed in (2000, 2001):
        task = generate_online_drift_task_v2(seed)
        fixed_res = run_isolated_online_drift_episode(
            task,
            group_name="FixedPrincipal_Refit_K16",
            scheduler="Uniform",
            init_buckets=16,
            max_buckets=16,
            allow_post_init_principal_switch=False,
            learner_seed=970001 + seed,
            eval_seed=980001 + seed,
        )
        f_rec = fixed_res.deterministic_record
        assert_no_floats(f_rec)
        # FixedPrincipal_Refit MUST fail counterfactual pairs when ONLY C varies (0/10 pairs, <= 50% step acc)
        assert f_rec["post_C_cf_pairs_ok"] == 0, f"Fixed principal unexpectedly passed C counterfactuals on seed={seed}"
        assert f_rec["post_C_cf_step_correct"] * 2 <= f_rec["post_C_cf_step_total"]
        assert f_rec["old_task_violations"] == 0

        sw_res = run_isolated_online_drift_episode(
            task,
            group_name="Switch_Stress_K16",
            scheduler="Stress",
            init_buckets=16,
            max_buckets=16,
            allow_post_init_principal_switch=True,
            learner_seed=970001 + seed,
            eval_seed=980001 + seed,
            include_replay_bundle=True,
        )
        s_rec = sw_res.deterministic_record
        assert_no_floats(s_rec)
        assert_no_floats(sw_res.replay_bundle)
        assert s_rec["old_task_violations"] == 0
        assert s_rec["in_flight_old_pkt_preserved"] == 1
        assert s_rec["pre_principal_exact"] == 1
        assert s_rec["post_principal_exact"] == 1
        assert s_rec["post_C_cf_pairs_ok"] == s_rec["post_C_cf_pairs_total"] == 10
        assert s_rec["post_D_cf_pairs_ok"] == s_rec["post_D_cf_pairs_total"] == 10
        assert s_rec["first_post_commit_old_ok"] == 1
        assert s_rec["first_post_commit_main_effective_ok"] == 1
        assert s_rec["live_commits_committed"] >= 2
        assert s_rec["host_nonzero_stress_steps"] > 0
        assert s_rec["learner_nonzero_stress_practice_steps"] > 0
        if task.pr_delay == 1:
            assert s_rec["in_flight_old_principal_drained"] == 1


def test_phase1_2_stage5b_identical_prefix_inputs_and_symbol_budget():
    """Verifies Stage 5B decoupled pure-ranking schedulers use identical inputs per action prefix & obey max_symbols."""
    task = generate_stage5b_decoupled_v2(2000, max_symbols=140, max_queries=120)
    assert task.public_spec()["max_symbols"] == 140
    rank_arms = (
        ("B_UniformRank_K16", "Uniform", False),
        ("B_ResidualRank_K16", "Residual", False),
        ("B_UncertaintyRank_K16", "Uncertainty", False),
        ("B_ConflictRank_K16", "Conflict", False),
        ("B_StressRank_K16", "Stress", False),
        ("B_StressProbe_K16", "Stress", True),
    )
    prefix_inputs_by_rank: dict[tuple[str, ...], list] = {}
    probe_inputs_diff_count = 0

    for gname, sched, active_probe in rank_arms:
        res = run_isolated_phase1_1_learner(
            task,
            group_name=gname,
            scheduler=sched,
            max_buckets=16,
            allow_quotient_merge=True,
            allow_structural_growth=True,
            learner_seed=990001,
            eval_seed=990002,
            active_stress_probe=active_probe,
            include_replay_bundle=True,
        )
        rec = res.deterministic_record
        assert_no_floats(rec)
        assert rec["host_gate4_ok"] == 1
        assert rec["host_symbols_queried"] <= 140
        assert res.replay_bundle is not None
        for tr in res.replay_bundle["practice_transcript"]:
            pref = tuple(st["action"] for st in tr["steps"][:-1])
            in_seq = [st["inputs"] for st in tr["steps"]]
            if not active_probe:
                if pref in prefix_inputs_by_rank:
                    assert prefix_inputs_by_rank[pref] == in_seq, f"Input mismatch for prefix {pref} in {gname}"
                else:
                    prefix_inputs_by_rank[pref] = in_seq
            else:
                if pref in prefix_inputs_by_rank and prefix_inputs_by_rank[pref] != in_seq:
                    probe_inputs_diff_count += 1
    assert probe_inputs_diff_count >= 1
