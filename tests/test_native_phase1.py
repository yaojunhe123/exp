"""Anti-Cheat, Stage 0 Expressivity, Isolation & Native Mechanism Tests for Native CLUnity Phase 1."""

from __future__ import annotations

import ast
import pathlib
import sys

sys.dont_write_bytecode = True

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clunity_ref_v1.types_and_algebra import ProjectionRule, assert_no_floats
from native_clunity.envs import generate_stage_task, run_isolated_episode_learner
from native_clunity.learner.evidence_ledger import ObservedEpisode, recompute_versioned_evidence
from native_clunity.learner.r1_local_fit import signed_to_bipolar
from native_clunity.stage0_expressivity import run_stage0_suite


def test_native_phase1_static_ast_anti_cheat_on_learner():
    """Learner code MUST NOT import external algorithms (L*, RPNI, compiler, torch) or env generators."""
    learner_dir = ROOT_DIR / "native_clunity" / "learner"
    forbidden_mod_substrings = (
        "blackbox_learner",
        "compiler",
        "reviser",
        "blind_diagnosis",
        "native_clunity.envs",
        "torch",
        "sklearn",
        "scipy",
    )
    forbidden_stage_names = (
        "stage1_logic_basic",
        "stage2a_xor2",
        "stage2b_xor3",
        "stage3_int_func",
        "stage4_history_parity",
        "stage5_hidden_mod",
    )
    py_files = sorted(learner_dir.glob("*.py"))
    assert len(py_files) >= 5
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(f in alias.name for f in forbidden_mod_substrings), f"Forbidden import {alias.name} in {pf.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not any(f in mod for f in forbidden_mod_substrings), f"Forbidden import-from {mod} in {pf.name}"
        for st in forbidden_stage_names:
            assert st not in src, f"Task name {st!r} leaked into {pf.name}"


def test_native_phase1_stage0_expressivity_and_fanout_stress():
    """Stage 0 verifies signed MAC, stress->ReLU/Abs, XOR_2 1-node, XOR_3 impossibility + 4-node, MLP fan-out."""
    s0 = run_stage0_suite()
    assert_no_floats(s0)
    assert s0["signed_bipolar_mac"]["exact"] == 1
    assert s0["relu_and_abs_from_stress"]["relu_exact"] == 1
    assert s0["relu_and_abs_from_stress"]["abs_exact"] == 1
    assert s0["xor2_single_node"] == {"buckets": 1, "correct": 4, "nodes": 1, "total": 4}
    assert s0["xor3_impossibility_and_multinode"]["single_node_impossible_over_r1_space"] == 1
    assert s0["xor3_impossibility_and_multinode"]["correct"] == 8
    assert s0["xor3_impossibility_and_multinode"]["nodes"] == 4
    assert s0["xor3_impossibility_and_multinode"]["external_input_injections"] == 9
    assert s0["fanout_mlp_stress"]["mlp_2layer_single_out"]["clunity_nodes"] == 3
    assert s0["fanout_mlp_stress"]["mlp_2layer_multi_out"]["clunity_nodes"] == 6
    assert s0["fanout_mlp_stress"]["mlp_3layer_shared_features"]["clunity_nodes"] == 14
    assert s0["finite_state_quotient_and_product"]["sequences_verified"] == 30


def test_native_phase1_parent_isolation_and_domain_guards():
    """Parent-enforced query bounds & hard max_queries cannot be bypassed by child."""
    t3 = generate_stage_task("stage3_int_func", 1)
    # Out-of-query-domain x0=5 MUST fail in `run_episode` even though `eval_bounds` is [-6, 6]
    raised = False
    try:
        t3.run_episode([{"action": "STEP", "inputs": {"x0": 5}}, {"action": "READ", "inputs": {"x0": 5}}])
    except ValueError:
        raised = True
    assert raised is True

    # Strictly forbidden readout ops rejected at ProjectionRule construction
    for bad_op in ("custom_xor_magic", "py_eval"):
        bad = False
        try:
            ProjectionRule("out", bad_op)
        except ValueError:
            bad = True
        assert bad is True


def test_native_phase1_stateless_ablation_xor2_vs_xor3_vs_extrapolation():
    """Isolated runs: A0 solves XOR_2 natively & fails XOR_3; A1_K8 / B learn XOR_3 & Stage-3 extrapolation."""
    for s in range(3):
        t1 = generate_stage_task("stage1_logic_basic", s)
        r_a0_1 = run_isolated_episode_learner(
            t1, group_name="A0", scheduler="Uniform", max_buckets=1,
            allow_quotient_merge=False, allow_structural_growth=False, learner_seed=100 + s, eval_seed=900 + s,
        ).deterministic_record
        assert r_a0_1["gate4_ok"] == 1 and r_a0_1["exact_match"] == 1, f"A0 failed Stage 1 seed={s}: {r_a0_1}"

        t2a = generate_stage_task("stage2a_xor2", s)
        r_a0_2a = run_isolated_episode_learner(
            t2a, group_name="A0", scheduler="Uniform", max_buckets=1,
            allow_quotient_merge=False, allow_structural_growth=False, learner_seed=200 + s, eval_seed=910 + s,
        ).deterministic_record
        assert r_a0_2a["gate4_ok"] == 1 and r_a0_2a["exact_match"] == 1, f"A0 failed Stage 2A XOR2 seed={s}: {r_a0_2a}"

        t2b = generate_stage_task("stage2b_xor3", s)
        r_a0_2b = run_isolated_episode_learner(
            t2b, group_name="A0", scheduler="Uniform", max_buckets=1,
            allow_quotient_merge=False, allow_structural_growth=False, learner_seed=300 + s, eval_seed=920 + s,
        ).deterministic_record
        assert r_a0_2b["exact_match"] == 0  # Honest impossibility on 1-bucket XOR_3!

        r_a1_2b = run_isolated_episode_learner(
            t2b, group_name="A1_K8", scheduler="Uniform", max_buckets=8,
            allow_quotient_merge=False, allow_structural_growth=False, learner_seed=300 + s, eval_seed=920 + s,
        ).deterministic_record
        assert r_a1_2b["gate4_ok"] == 1 and r_a1_2b["exact_match"] == 1, f"A1_K8 failed Stage 2B XOR3: {r_a1_2b}"

        t3 = generate_stage_task("stage3_int_func", s)
        r_b_3 = run_isolated_episode_learner(
            t3, group_name="B_Conflict", scheduler="Conflict", max_buckets=24,
            allow_quotient_merge=True, allow_structural_growth=True, learner_seed=400 + s, eval_seed=930 + s,
        ).deterministic_record
        assert r_b_3["gate4_ok"] == 1 and r_b_3["exact_match"] == 1, f"B failed Stage 3 seed={s}: {r_b_3}"
        assert r_b_3["splits"]["extrap_out_of_range"]["correct"] == r_b_3["splits"]["extrap_out_of_range"]["total"]


def test_native_phase1_sequential_mechanisms_and_honest_stage5_smoke():
    """Verifies version-bound evidence, Stage 4 native learning across A1/B, & honest zero-cheat Stage 5 run."""
    # Direct unit test: version-bound evidence recomputation changes residuals upon GP update
    from native_clunity.learner.worker import _build_initial_gp
    from clunity_ref_v1.types_and_algebra import PortSpec

    gp0 = _build_initial_gp(actions=("a", "b", "READ"), port_specs=(), out_min=0, out_max=1, num_buckets=1, capacity_limit=4)
    eps = [ObservedEpisode(steps=(("a", ()), ("READ", ())), outputs=(0, 1))]
    ev0 = recompute_versioned_evidence(gp0, eps, is_stateless=False)
    assert ev0.total_residuals == 1 and ev0.total_conflicts == 1

    # Stage 4 parity: both A1_K8 (idle-bucket activation) and B_Conflict solve without L*
    for s in range(3):
        t4 = generate_stage_task("stage4_history_parity", s)
        r_a1 = run_isolated_episode_learner(
            t4, group_name="A1_K8", scheduler="Uniform", max_buckets=8,
            allow_quotient_merge=False, allow_structural_growth=False, learner_seed=500 + s, eval_seed=940 + s,
        ).deterministic_record
        r_b = run_isolated_episode_learner(
            t4, group_name="B_Conflict", scheduler="Conflict", max_buckets=24,
            allow_quotient_merge=True, allow_structural_growth=True, learner_seed=500 + s, eval_seed=940 + s,
        ).deterministic_record
        assert r_a1["gate4_ok"] == 1 and r_a1["exact_match"] == 1, f"A1_K8 failed Stage 4 seed={s}: {r_a1}"
        assert r_b["gate4_ok"] == 1 and r_b["exact_match"] == 1, f"B_Conflict failed Stage 4 seed={s}: {r_b}"

    # Stage 5 hidden mod: smoke-verify clean isolation, zero budget overrun, Gate-4 validity (NO forced 100% assertion!)
    for s in range(2):
        t5 = generate_stage_task("stage5_hidden_mod", s)
        for gname, sched, max_b, am, ag in (
            ("B_Uniform", "Uniform", 24, True, True),
            ("B_Conflict", "Conflict", 24, True, True),
            ("B_Stress", "Stress", 24, True, True),
        ):
            rec = run_isolated_episode_learner(
                t5, group_name=gname, scheduler=sched, max_buckets=max_b,
                allow_quotient_merge=am, allow_structural_growth=ag, learner_seed=600 + s, eval_seed=950 + s,
            ).deterministic_record
            assert_no_floats(rec)
            assert rec["gate4_ok"] == 1
            assert 0 <= rec["queries_used"] <= t5.max_queries
