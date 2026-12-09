"""Executable Runner for Benchmark Suite 1 (Hardened Zero-Cheat Black-Box External Benchmarks Rev-2).

Evaluates strictly encapsulated sequence oracles via `query_trace` / `query_trace_channels` ONLY:
  1. Tomita 1-7 Regular Grammars
  2. DeepMind Chomsky Hierarchy Regular Tasks (ParityCheck, EvenPairs, CycleNavigation5, ModArith5_Affine)
  3. Local LearnLib `.dot` Protocol Fixtures (`coffee_machine`, `door_controller`, `tcp_lite`, `auth_handshake_hidden`)
  4. Honest Negative Anti-Cheat Control (`DeepLock-6`: fails under d_conf=2, passes under d_conf=5)
  5. Compositional Drift (`Parity x Mod3` -> drifted `G`):
     - `flat_3prim_baseline` (`cap=6`, 3-primitive Flat-L* full re-learn baseline)
     - `cap6_in_node_factored` (`cap=6`, 5-primitive in-node local `G`-only repair, `F` reused)
     - `cap4_peer_two_node_split` (`cap=4`, 5-primitive `V -> W -> OUT` `W`-only repair, `V` untouched)
  6. Matched-budget deterministic `SuffixKGramBaseline` (`k=4`, `num_samples = max(500, clunity_queries)`)
  7. DP class-balanced `L_100_balanced` & `L_500_balanced` splits + full-prefix trajectory checks

Writes zero-float deterministic report `results/benchmark_suite1_report.json`.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any, Dict, List

sys.dont_write_bytecode = True

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clunity_ref_v1 import (
    BlackBoxSequenceOracle,
    SuffixKGramBaseline,
    assert_no_floats,
    canonical_json_dumps,
    canonical_sha256,
    learn_clunity_from_blackbox,
    make_chomsky_regular_oracles,
    make_deeplock6_oracle,
    make_dot_protocol_oracle,
    make_tomita_oracle,
    referee_evaluate_predictor,
    run_blackbox_compositional_drift_experiment,
)


def _fresh_oracle(task_name: str) -> BlackBoxSequenceOracle:
    if task_name.startswith("Tomita_"):
        return make_tomita_oracle(int(task_name.split("_")[1]))
    if task_name.startswith("DOT_"):
        return make_dot_protocol_oracle(task_name[len("DOT_") :])
    return next(c for c in make_chomsky_regular_oracles() if c.task_name == task_name)


def main() -> int:
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    task_names: List[str] = (
        [f"Tomita_{i}" for i in range(1, 8)]
        + [c.task_name for c in make_chomsky_regular_oracles()]
        + [f"DOT_{n}" for n in ("coffee_machine", "door_controller", "tcp_lite", "auth_handshake_hidden")]
    )

    benchmark_rows: List[Dict[str, Any]] = []
    for tname in task_names:
        o_cl = _fresh_oracle(tname)
        res_cl = learn_clunity_from_blackbox(
            o_cl, capacity_limit=16, d_conf=2, random_walks=120, enable_factorization=True
        )
        assert res_cl.status == "COMPILED" and res_cl.graph_program is not None
        ev_cl = o_cl.referee_evaluate(res_cl.graph_program)

        # Fair 3-primitive Flat-L* baseline on identical fresh oracle & conformance budget
        o_flat = _fresh_oracle(tname)
        res_flat = learn_clunity_from_blackbox(
            o_flat, capacity_limit=16, d_conf=2, random_walks=120, enable_factorization=False
        )
        assert res_flat.status == "COMPILED" and res_flat.graph_program is not None
        ev_flat = o_flat.referee_evaluate(res_flat.graph_program)

        # Matched-budget 4-gram baseline (`num_samples = max(500, res_cl.queries_used)`)
        base_budget = max(500, res_cl.queries_used)
        o_base = _fresh_oracle(tname)
        base = SuffixKGramBaseline(o_base.alphabet, k=4)
        base.fit_from_oracle(o_base, num_samples=base_budget, max_len=20)
        ev_base = referee_evaluate_predictor(o_base, base.predict)

        benchmark_rows.append(
            {
                "baseline_4gram_queries_used": o_base.queries_used,
                "baseline_4gram_splits": ev_base["splits"],
                "clunity_compiled_rule_entries": res_cl.compiled_rule_entries,
                "clunity_deployment_kind": res_cl.deployment_kind,
                "clunity_flat_rule_entries": res_cl.flat_rule_entries,
                "clunity_learned_buckets": res_cl.num_buckets,
                "clunity_splits": ev_cl["splits"],
                "counterexamples_found": res_cl.counterexamples_found,
                "flat_3prim_queries_used": res_flat.queries_used,
                "flat_3prim_rule_entries": res_flat.compiled_rule_entries,
                "flat_3prim_splits": ev_flat["splits"],
                "is_mealy": ev_cl["is_mealy"],
                "queries_used": res_cl.queries_used,
                "symbols_queried": res_cl.symbols_queried,
                "task_name": tname,
                "true_minimal_states": ev_cl["true_minimal_states"],
            }
        )

    # Anti-cheat negative control (`DeepLock-6`)
    dl_tight = make_deeplock6_oracle()
    res_dl2 = learn_clunity_from_blackbox(dl_tight, d_conf=2, random_walks=0)
    assert res_dl2.graph_program is not None
    ev_dl2 = dl_tight.referee_evaluate(res_dl2.graph_program)

    dl_deep = make_deeplock6_oracle()
    res_dl5 = learn_clunity_from_blackbox(dl_deep, d_conf=5, random_walks=0)
    assert res_dl5.graph_program is not None
    ev_dl5 = dl_deep.referee_evaluate(res_dl5.graph_program)

    anti_cheat_control = {
        "d_conf_2_no_walks": {
            "learned_buckets": res_dl2.num_buckets,
            "queries_used": res_dl2.queries_used,
            "splits": ev_dl2["splits"],
        },
        "d_conf_5_no_walks": {
            "learned_buckets": res_dl5.num_buckets,
            "queries_used": res_dl5.queries_used,
            "splits": ev_dl5["splits"],
        },
        "task_name": "DeepLock_6_Control",
    }

    # Compositional drift (`Parity x Mod3` -> drifted `G`) under identical `d_conf=2, random_walks=0`
    drift_flat = run_blackbox_compositional_drift_experiment(
        capacity_limit=6, mode="flat_3prim", d_conf=2, random_walks=0
    )
    drift_cap6 = run_blackbox_compositional_drift_experiment(
        capacity_limit=6, mode="factored", d_conf=2, random_walks=0
    )
    drift_cap4 = run_blackbox_compositional_drift_experiment(
        capacity_limit=4, mode="factored", d_conf=2, random_walks=0
    )

    report = {
        "anti_cheat_negative_control": anti_cheat_control,
        "benchmarks": benchmark_rows,
        "compositional_drift": {
            "cap4_peer_two_node_split": drift_cap4,
            "cap6_in_node_factored": drift_cap6,
            "flat_3prim_baseline": drift_flat,
        },
        "spec_version": "CLUnity_Ref_v1_Suite1_ZeroCheat_Rev2",
    }
    assert_no_floats(report)
    out_path = results_dir / "benchmark_suite1_report.json"
    out_path.write_text(canonical_json_dumps(report), encoding="utf-8")

    sha = canonical_sha256(report)
    print(f"SUITE1_REV2_OK=True | BENCHMARKS={len(benchmark_rows)} | SHA256={sha[:12]} | FLOATS=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
