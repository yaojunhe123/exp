"""Hardened Zero-Cheat External Benchmark Suite 1 Tests for CLUnity Reference Implementation v1 (Rev-2)."""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.dont_write_bytecode = True

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clunity_ref_v1 import (
    ProbeBudgetExceeded,
    SuffixKGramBaseline,
    learn_clunity_from_blackbox,
    make_chomsky_regular_oracles,
    make_deeplock6_oracle,
    make_dot_protocol_oracle,
    make_parity_mod3_drift_oracles,
    make_tomita_oracle,
    parse_dot_mealy,
    referee_evaluate_predictor,
    run_blackbox_compositional_drift_experiment,
)
from clunity_ref_v1.benchmarks.suite1_envs import DOT_DIR


def test_suite1_anti_cheat_encapsulation_budget_and_deeplock6_negative_control():
    """Oracles expose zero internals; hard budget holds; DeepLock-6 fails at d=2 and passes balanced d=5."""
    o = make_tomita_oracle(3)
    public_attrs = {a for a in dir(o) if not a.startswith("_")}
    assert not (public_attrs & {"states", "trans", "state_out", "edge_out", "init_state", "true_minimal_states"})
    assert {"alphabet", "query_trace", "queries_used", "symbols_queried", "max_queries"}.issubset(public_attrs)

    o_mc, _ = make_parity_mod3_drift_oracles()
    mc_public = {a for a in dir(o_mc) if not a.startswith("_")}
    assert not (mc_public & {"states", "trans", "state_channels", "init_state", "true_minimal_states"})
    assert {"alphabet", "channel_names", "query_trace_channels", "queries_used", "symbols_queried"}.issubset(mc_public)

    # Hard query budget ceiling enforced with zero overrun
    capped = make_tomita_oracle(7, max_queries=15)
    res_capped = learn_clunity_from_blackbox(capped, d_conf=2, random_walks=120)
    assert res_capped.status == "UNKNOWN"
    assert "QUERY_BUDGET_EXHAUSTED" in res_capped.reason
    assert capped.queries_used <= 15

    capped2 = make_tomita_oracle(1, max_queries=2)
    capped2.query_trace(("1",))
    capped2.query_trace(("0",))
    with pytest.raises(ProbeBudgetExceeded):
        capped2.query_trace(("1", "1"))
    assert capped2.queries_used == 2

    # Honest negative control: DeepLock-6 MUST fail under tight d_conf=2, random_walks=0
    dl_tight = make_deeplock6_oracle()
    r2 = learn_clunity_from_blackbox(dl_tight, d_conf=2, random_walks=0)
    assert r2.status == "COMPILED" and r2.graph_program is not None
    ev2 = dl_tight.referee_evaluate(r2.graph_program)
    assert r2.num_buckets < 6
    assert ev2["splits"]["L_100_balanced"]["exact_match"] == 0
    assert ev2["splits"]["L_500_balanced"]["exact_match"] == 0

    # Balanced class histogram on L_100_balanced / L_500_balanced for DeepLock-6 (`d_conf=5`)
    dl_deep = make_deeplock6_oracle()
    r5 = learn_clunity_from_blackbox(dl_deep, d_conf=5, random_walks=0)
    assert r5.status == "COMPILED" and r5.graph_program is not None
    ev5 = dl_deep.referee_evaluate(r5.graph_program)
    assert r5.num_buckets == 6
    for split in ("L_le_20", "L_100_balanced", "L_500_balanced"):
        sp = ev5["splits"][split]
        assert sp["exact_match"] == 1 and sp["prefix_exact_match"] == 1
        assert len(sp["class_counts"]) == 2 and all(v > 0 for v in sp["class_counts"].values())


def test_suite1_tomita_1_to_7_balanced_prefix_exact_and_no_constant_collapse():
    """All 7 Tomita grammars have balanced non-trivial long splits (const-0 fails) & 100% prefix accuracy."""
    expected_min = {1: 2, 2: 3, 3: 5, 4: 4, 5: 4, 6: 3, 7: 5}
    for tid in range(1, 8):
        oracle = make_tomita_oracle(tid)
        res = learn_clunity_from_blackbox(oracle, capacity_limit=16, d_conf=2, random_walks=120)
        assert res.status == "COMPILED" and res.graph_program is not None
        assert res.num_buckets == expected_min[tid]
        ev = oracle.referee_evaluate(res.graph_program)
        for split in ("L_le_20", "L_100_balanced", "L_500_balanced"):
            sp = ev["splits"][split]
            assert sp["exact_match"] == 1, f"Tomita_{tid} failed final {split}: {sp}"
            assert sp["prefix_exact_match"] == 1, f"Tomita_{tid} failed prefix {split}: {sp}"
            if split in ("L_100_balanced", "L_500_balanced"):
                assert len(sp["class_counts"]) == 2 and all(v > 0 for v in sp["class_counts"].values())

        # Constant-0 dummy predictor MUST fail on ALL splits (eliminates negative-class collapse!)
        ev_dummy = referee_evaluate_predictor(make_tomita_oracle(tid), lambda _w: 0)
        for split in ("L_le_20", "L_100_balanced", "L_500_balanced"):
            assert ev_dummy["splits"][split]["exact_match"] == 0, f"Tomita_{tid} const-0 collapsed on {split}"

        if tid == 5:
            assert res.deployment_kind == "SINGLE_FACTORED"
            assert res.factorization is not None and res.factorization.coupling_kind == "INDEPENDENT"
            pa = res.graph_program.node_program("A")
            assert pa.transitions == () and pa.factored_transition is not None


def test_suite1_chomsky_regular4_exact_prefix_vs_matched_budget_4gram():
    """Chomsky Regular 4 hit 100% final+prefix accuracy at L=500 while matched-budget 4-gram fails."""
    for oracle in make_chomsky_regular_oracles():
        res = learn_clunity_from_blackbox(oracle, capacity_limit=16, d_conf=2, random_walks=120)
        assert res.status == "COMPILED" and res.graph_program is not None
        ev_cl = oracle.referee_evaluate(res.graph_program)
        for split in ("L_le_20", "L_100_balanced", "L_500_balanced"):
            assert ev_cl["splits"][split]["exact_match"] == 1
            assert ev_cl["splits"][split]["prefix_exact_match"] == 1

        o_base = next(c for c in make_chomsky_regular_oracles() if c.task_name == oracle.task_name)
        base = SuffixKGramBaseline(o_base.alphabet, k=4)
        base.fit_from_oracle(o_base, num_samples=max(500, res.queries_used), max_len=20)
        ev_base = referee_evaluate_predictor(o_base, base.predict)
        assert ev_base["splits"]["L_100_balanced"]["correct"] < ev_cl["splits"]["L_100_balanced"]["correct"]
        assert ev_base["splits"]["L_500_balanced"]["correct"] < ev_cl["splits"]["L_500_balanced"]["correct"]


def test_suite1_dot_protocols_hidden_state_and_cost_gated_factorization():
    """All 4 `.dot` protocol fixtures pass full-prefix checks; auth_handshake_hidden < 4 sigs; tcp_lite cost-gated."""
    parsed_auth = parse_dot_mealy(
        (DOT_DIR / "auth_handshake_hidden.dot").read_text(encoding="utf-8"),
        name="auth_handshake_hidden",
    )
    assert len(parsed_auth.states) == 8
    assert parsed_auth.distinct_1step_signature_count() == 4 < len(parsed_auth.states)

    for pname in ("coffee_machine", "door_controller", "tcp_lite", "auth_handshake_hidden"):
        oracle = make_dot_protocol_oracle(pname)
        res = learn_clunity_from_blackbox(oracle, capacity_limit=16, d_conf=2, random_walks=120)
        assert res.status == "COMPILED" and res.graph_program is not None
        ev = oracle.referee_evaluate(res.graph_program)
        for split in ("L_le_20", "L_100_balanced", "L_500_balanced"):
            sp = ev["splits"][split]
            assert sp["exact_match"] == 1, f"{pname} failed final {split}: {sp}"
            assert sp["prefix_exact_match"] == 1, f"{pname} failed prefix {split}: {sp}"
        if pname == "tcp_lite":
            # Cost gate rejects detrimental factoring (105 > 98) and preserves flat 98-entry table!
            assert res.deployment_kind == "SINGLE_FLAT"
            assert res.compiled_rule_entries == 98 == res.flat_rule_entries
        if pname == "auth_handshake_hidden":
            assert res.counterexamples_found >= 1


def test_suite1_zero_cheat_compositional_drift_live_handover_and_3prim_baseline():
    """Zero-hint drift: genuine Tick-2 `3!=5` mismatch, 9/9 live handover, V/F untouched, and ops comparison."""
    d_flat = run_blackbox_compositional_drift_experiment(capacity_limit=6, mode="flat_3prim", d_conf=2, random_walks=0)
    d6 = run_blackbox_compositional_drift_experiment(capacity_limit=6, mode="factored", d_conf=2, random_walks=0)
    d4 = run_blackbox_compositional_drift_experiment(capacity_limit=4, mode="factored", d_conf=2, random_walks=0)

    assert d_flat["deployment_kind"] == "SINGLE_FLAT" and d_flat["f_unchanged"] == 0
    assert d6["deployment_kind"] == "SINGLE_FACTORED" and d6["f_unchanged"] == 1
    assert "old_out:F" in d6["reused_proofs_verified"]
    assert d6["target_nodes"] == ["A"]

    assert d4["deployment_kind"] == "PEER_SPLIT" and d4["f_unchanged"] == 1
    assert d4["target_nodes"] == ["W"]

    # Honest symmetric conformance accounting + strict commit verification savings
    assert d6["phase2_queries"] <= d_flat["phase2_queries"]
    assert d4["phase2_queries"] <= d_flat["phase2_queries"]
    assert d6["commit_verification_ops"] < d_flat["commit_verification_ops"]

    for arm in (d_flat, d6, d4):
        assert arm["mismatch_emitted_joint"] == 3
        assert arm["mismatch_expected_joint"] == 5
        assert arm["first_tick_handoff_ok"] == 1
        assert arm["post_commit_live_ticks_ok"] == 9 == arm["post_commit_live_ticks_total"]
        for split in ("L_le_20", "L_100_balanced", "L_500_balanced"):
            assert arm["eval_joint"][split]["exact_match"] == 1
            assert arm["eval_joint"][split]["prefix_exact_match"] == 1
            assert arm["eval_new_joint_channel"][split]["exact_match"] == 1
            assert arm["eval_new_joint_channel"][split]["prefix_exact_match"] == 1
            assert arm["eval_old_out_channel"][split]["exact_match"] == 1
            assert arm["eval_old_out_channel"][split]["prefix_exact_match"] == 1
