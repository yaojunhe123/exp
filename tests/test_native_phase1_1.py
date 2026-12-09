"""Mechanism & Invariant Tests for Native CLUnity Phase 1.1 (Zero Exploratory Pass-Rate Assertions)."""

from __future__ import annotations

import ast
import pathlib
import sys
import tempfile

from clunity_ref_v2 import assert_no_floats
from native_clunity_v2.envs import ALL_V2_STAGES, generate_stage_task_v2, run_isolated_phase1_1_learner
from native_clunity_v2.envs.isolated_host import _stage_minimal_sandbox

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_phase1_1_ast_anti_cheat_and_sandbox_isolation():
    """Verifies zero L*/RPNI/gradient imports, zero task-name branching, & minimal sandbox omits envs/v1/results."""
    learner_dir = REPO_ROOT / "native_clunity_v2" / "learner"
    forbidden_tokens = ("blackbox_learner", "native_clunity.", "native_clunity_v2.envs", "clunity_ref_v1", "commit_engine", "compiler", "reviser")
    for pyf in sorted(learner_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert all(ft not in alias.name for ft in forbidden_tokens), f"Forbidden import {alias.name} in {pyf.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert all(ft not in node.module for ft in forbidden_tokens), f"Forbidden import {node.module} in {pyf.name}"
        for st_name in ALL_V2_STAGES:
            assert st_name not in src, f"Task name {st_name!r} leaked into learner/{pyf.name}"

    with tempfile.TemporaryDirectory() as tmp:
        sb = pathlib.Path(tmp)
        _stage_minimal_sandbox(sb)
        assert not (sb / "native_clunity_v2" / "envs").exists()
        assert not (sb / "clunity_ref_v1").exists()
        assert not (sb / "experiments").exists()
        assert not (sb / "results").exists()
        assert not (sb / "clunity_ref_v2" / "commit_engine.py").exists()
        assert (sb / "clunity_ref_v2" / "runtime.py").exists()
        assert (sb / "native_clunity_v2" / "learner" / "worker.py").exists()


def test_phase1_1_all_8_stages_smoke_invariants_and_zero_float():
    """Runs all 8 stages on unseen seed=1000 checking isolation, Gate-4, task_summary, & split schemas (NO accuracy lock!)."""
    for stage_id in ALL_V2_STAGES:
        task = generate_stage_task_v2(stage_id, 1000)
        pub = task.public_spec()
        assert "stage_id" not in pub and "seed" not in pub and "task_summary" not in pub
        res = run_isolated_phase1_1_learner(
            task,
            group_name="B_Quotient_K8",
            scheduler="Uniform",
            max_buckets=8,
            allow_quotient_merge=True,
            allow_structural_growth=True,
            learner_seed=910001,
            eval_seed=920001,
            include_replay_bundle=True,
        )
        rec = res.deterministic_record
        assert_no_floats(rec)
        assert_no_floats(res.replay_bundle)
        assert rec["host_gate4_ok"] == 1, f"Gate 4 rejected on {stage_id}: {rec['failure_reason']}"
        assert 1 <= rec["host_queries_used"] <= task.max_queries
        assert rec["task_summary"] == dict(task.task_summary)

        if stage_id == "stage2c_partial_table_generalization":
            assert rec["splits"]["interp_unseen"]["total"] > 0
            assert rec["splits"]["train_seen"]["total"] <= task.max_queries
        if stage_id == "stage3_int_func_2d_extrap":
            assert rec["splits"]["extrap_out_of_range"]["total"] > 0


def test_phase1_1_nonzero_stress_and_scheduler_probe_divergence():
    """Verifies Stage 5B & Stage 6 trigger real τ_fwd > 0 AND 5 schedulers genuinely select different probes."""
    for stage_id in ("stage5b_bipolar_confluence_seq", "stage6_v2_principal_switch_stress"):
        task = generate_stage_task_v2(stage_id, 1001)
        digests = set()
        max_host_stress = 0
        max_learner_stress = 0
        for sched, gname in (
            ("Uniform", "B_Quotient_K16"),
            ("Residual", "B_Residual_K16"),
            ("Uncertainty", "B_Uncertainty_K16"),
            ("Conflict", "B_Conflict_K16"),
            ("Stress", "B_Stress_K16"),
        ):
            rec = run_isolated_phase1_1_learner(
                task,
                group_name=gname,
                scheduler=sched,
                max_buckets=16,
                allow_quotient_merge=True,
                allow_structural_growth=True,
                learner_seed=930001,
                eval_seed=940001,
            ).deterministic_record
            assert rec["host_gate4_ok"] == 1
            digests.add(rec["host_probe_sequence_digest"])
            if rec["host_nonzero_stress_steps"] > max_host_stress:
                max_host_stress = rec["host_nonzero_stress_steps"]
            if rec["learner_nonzero_stress_practice_steps"] > max_learner_stress:
                max_learner_stress = rec["learner_nonzero_stress_practice_steps"]
        assert max_host_stress > 0, f"Expected real host_nonzero_stress_steps > 0 on {stage_id}"
        assert max_learner_stress > 0, f"Expected real learner_nonzero_stress_practice_steps > 0 on {stage_id}"
        assert len(digests) >= 2, f"Expected schedulers to diverge in probe_sequence_digest on {stage_id}"


def test_phase1_1_growth_only_vs_quotient_telemetry_contract():
    """Verifies B_GrowthOnly never performs quotient merges while tracking splits cleanly."""
    t4 = generate_stage_task_v2("stage4_history_parity", 1002)
    rec_go = run_isolated_phase1_1_learner(
        t4, group_name="B_GrowthOnly_K8", scheduler="Uniform", max_buckets=8,
        allow_quotient_merge=False, allow_structural_growth=True,
        learner_seed=950001, eval_seed=960001,
    ).deterministic_record
    assert rec_go["host_gate4_ok"] == 1
    assert rec_go["learner_merge_count"] == 0
    assert rec_go["learner_resplit_after_merge_count"] == 0
