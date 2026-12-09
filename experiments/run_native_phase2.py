"""Parallel Native CLUnity Phase 2 Benchmark Runner (Deep States m=4/5/8, 4x5 Product & Mitosis, Hidden Coupling)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clunity_ref_v2 import assert_no_floats, canonical_json_dumps, canonical_sha256
from native_clunity_v2.envs import (
    generate_deep_hidden_state_task_v2,
    generate_product_mitosis_4x5_task_v2,
    run_isolated_deep_state_episode,
    run_isolated_product_mitosis_episode,
)

DEEP_ARMS: Tuple[Tuple[str, str, int, Optional[int]], ...] = (
    ("Legacy_Phase1_K16", "legacy_phase1", 16, 4),
    ("ActiveSuffix_Cap4_K16", "deep_suffix_seq", 16, 4),
    ("ActiveSuffix_Adaptive_K16", "deep_suffix_seq", 16, None),
)

PRODUCT_ARMS: Tuple[Tuple[str, int, bool, bool], ...] = (
    ("Flat_K24", 24, False, False),
    ("Factored_InNode_K24", 24, True, False),
    ("Factored_Mitosis_K24", 24, True, True),
    ("Flat_K8", 8, False, False),
    ("Factored_InNode_K8", 8, True, False),
    ("Factored_Mitosis_K8", 8, True, True),
)

COUPLED_ARMS: Tuple[Tuple[str, int, bool, bool, int], ...] = (
    ("Factored_InNode_K24_Coupled", 24, True, False, 220),
    ("Factored_Mitosis_K8_Coupled", 8, True, True, 220),
    ("TightBudget_InNode_K24_Coupled", 24, True, False, 75),
    ("TightBudget_Mitosis_K8_Coupled", 8, True, True, 75),
)


def _median_int(vals: List[int]) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    return s[len(s) // 2]


def _run_job(job: Tuple[Any, ...]) -> Dict[str, Any]:
    kind = job[0]
    if kind == "deep":
        _, seed, arm_name, mode, max_b, max_suf, want_replay = job
        task = generate_deep_hidden_state_task_v2(seed)
        res = run_isolated_deep_state_episode(
            task,
            group_name=arm_name,
            mode=mode,
            max_buckets=max_b,
            max_suffix_len=max_suf,
            learner_seed=910000 + seed,
            eval_seed=920000 + seed,
            include_replay_bundle=want_replay,
        )
        return {
            "det": res.deterministic_record,
            "kind": kind,
            "replay": res.replay_bundle,
            "wall_time_us": res.wall_time_us,
        }

    _, seed, arm_name, max_b, allow_pf, allow_mit, max_q, coupled, want_replay = job
    task = generate_product_mitosis_4x5_task_v2(seed, coupled=coupled, max_queries=max_q)
    res = run_isolated_product_mitosis_episode(
        task,
        group_name=arm_name,
        max_buckets=max_b,
        allow_product_factor=allow_pf,
        allow_mitosis=allow_mit,
        learner_seed=(950000 if coupled else 930000) + seed,
        eval_seed=(960000 if coupled else 940000) + seed,
        include_replay_bundle=want_replay,
    )
    return {
        "det": res.deterministic_record,
        "kind": kind,
        "replay": res.replay_bundle,
        "wall_time_us": res.wall_time_us,
    }


def _build_deep_summary(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for arm_name, _mode, _mb, _ms in DEEP_ARMS:
        rs = [r for r in records if r["group_name"] == arm_name]
        by_m: Dict[str, Dict[str, int]] = {}
        for mv in (4, 5, 8):
            ms = [r for r in rs if int(r["task_summary"]["m"]) == mv]
            by_m[f"m_{mv}"] = {
                "max_depth_med": _median_int([int(r["learner_max_witness_suffix_depth"]) for r in ms]),
                "queries_med": _median_int([int(r["host_queries_used"]) for r in ms]),
                "solved": sum(int(r["exact_match"]) for r in ms),
                "total": len(ms),
            }
        tot_pref_c = sum(int(r["prefix_correct"]) for r in rs)
        tot_pref_t = max(1, sum(int(r["prefix_total"]) for r in rs))
        out[arm_name] = {
            "buckets_med": _median_int([int(r["num_buckets_final"]) for r in rs]),
            "by_modulus": by_m,
            "max_depth_med": _median_int([int(r["learner_max_witness_suffix_depth"]) for r in rs]),
            "prefix_permille": (1000 * tot_pref_c) // tot_pref_t,
            "queries_med": _median_int([int(r["host_queries_used"]) for r in rs]),
            "solved": sum(int(r["exact_match"]) for r in rs),
            "storage_med": _median_int([int(r["host_storage_bytes"]) for r in rs]),
            "symbols_med": _median_int([int(r["host_symbols_queried"]) for r in rs]),
            "total": len(rs),
        }
    return out


def _build_product_summary(records: List[Dict[str, Any]], arms: Tuple[Any, ...]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for item in arms:
        arm_name = item[0]
        rs = [r for r in records if r["group_name"] == arm_name]
        step_c = sum(int(r["referee_step_correct"]) for r in rs)
        step_t = max(1, sum(int(r["referee_step_total"]) for r in rs))
        out[arm_name] = {
            "capacity_wall_witnesses": sum(int(r["capacity_wall_witness_present"]) for r in rs),
            "committed": sum(int(r["host_commits_committed"]) for r in rs),
            "coupling_detected": sum(int(r["coupling_detected"]) for r in rs),
            "eval_cross_bits_med": _median_int([int(r["eval_cross_edge_bits_total"]) for r in rs]),
            "eval_ops_med": _median_int([int(r["eval_per_tick_ops_total"]) for r in rs]),
            "false_independence_commits": sum(int(r["false_independence_commit"]) for r in rs),
            "first_commit_tick_med": _median_int([int(r["first_commit_tick"]) for r in rs]),
            "first_post_commit_mix_ok": sum(int(r["first_post_commit_mix_ok"]) for r in rs),
            "first_post_commit_old_pipe_task_ok": sum(int(r["first_post_commit_old_pipe_task_ok"]) for r in rs),
            "handoff_wait_unknown_sum": sum(int(r["handoff_wait_unknown_count"]) for r in rs),
            "in_flight_old_pkt_delivered": sum(int(r["in_flight_old_pkt_delivered"]) for r in rs),
            "in_flight_old_pkt_preserved": sum(int(r["in_flight_old_pkt_preserved"]) for r in rs),
            "joint_states_explored_at_discovery_med": _median_int([int(r["joint_states_explored_at_factor_discovery"]) for r in rs]),
            "mitosis_triggered": sum(int(r["mitosis_triggered"]) for r in rs),
            "nodes_med": _median_int([int(r["num_nodes_final"]) for r in rs]),
            "post_commit_pipe_violations_sum": sum(int(r["post_commit_pipe_violations"]) for r in rs),
            "post_commit_steady_loss_sum": sum(int(r["post_commit_steady_loss"]) for r in rs),
            "queries_at_discovery_med": _median_int([int(r["queries_at_factor_discovery"]) for r in rs]),
            "queries_med": _median_int([int(r["host_queries_used"]) for r in rs]),
            "referee_step_permille": (1000 * step_c) // step_t,
            "rejected": sum(int(r["host_commits_rejected"]) for r in rs),
            "solved": sum(int(r["exact_match"]) for r in rs),
            "storage_med": _median_int([int(r["host_storage_bytes"]) for r in rs]),
            "symbols_med": _median_int([int(r["host_symbols_queried"]) for r in rs]),
            "total": len(rs),
            "unknown_count_sum": sum(int(r["learner_unknown_count"]) for r in rs),
            "uses_factored_transition": sum(int(r["uses_factored_transition"]) for r in rs),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Native CLUnity Phase 2 Benchmark")
    parser.add_argument("--seed-offset-deep", type=int, default=4000)
    parser.add_argument("--seed-offset-4x5", type=int, default=5000)
    parser.add_argument("--seed-offset-coupled", type=int, default=6000)
    parser.add_argument("--seeds-deep", type=int, default=24)
    parser.add_argument("--seeds-4x5", type=int, default=20)
    parser.add_argument("--seeds-coupled", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    t0_wall = time.perf_counter_ns()
    jobs: List[Tuple[Any, ...]] = []

    for i in range(args.seeds_deep):
        s = args.seed_offset_deep + i
        for arm_name, mode, max_b, max_suf in DEEP_ARMS:
            want_r = (i == 2 and arm_name == "ActiveSuffix_Adaptive_K16")
            jobs.append(("deep", s, arm_name, mode, max_b, max_suf, want_r))

    for i in range(args.seeds_4x5):
        s = args.seed_offset_4x5 + i
        for arm_name, max_b, allow_pf, allow_mit in PRODUCT_ARMS:
            want_r = (i == 0 and arm_name in ("Factored_Mitosis_K24", "Factored_Mitosis_K8"))
            jobs.append(("prod", s, arm_name, max_b, allow_pf, allow_mit, 220, False, want_r))

    for i in range(args.seeds_coupled):
        s = args.seed_offset_coupled + i
        for arm_name, max_b, allow_pf, allow_mit, mq in COUPLED_ARMS:
            want_r = (i == 0 and arm_name == "Factored_InNode_K24_Coupled")
            jobs.append(("coupled", s, arm_name, max_b, allow_pf, allow_mit, mq, True, want_r))

    results: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for jb in jobs:
            results.append(_run_job(jb))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for item in ex.map(_run_job, jobs):
                results.append(item)

    deep_recs = [r["det"] for r in results if r["kind"] == "deep"]
    prod_recs = [r["det"] for r in results if r["kind"] == "prod"]
    coupled_recs = [r["det"] for r in results if r["kind"] == "coupled"]

    deep_recs.sort(key=lambda r: (r["group_name"], r["seed"]))
    prod_recs.sort(key=lambda r: (r["group_name"], r["seed"]))
    coupled_recs.sort(key=lambda r: (r["group_name"], r["seed"]))

    abnormal = sum(
        1
        for r in deep_recs + prod_recs + coupled_recs
        if r["failure_reason"].startswith("WORKER_")
        or r["failure_reason"].startswith("HOST_")
        or r["failure_reason"].startswith("UNKNOWN_CMD")
    )

    det_payload = {
        "abnormal_failures": abnormal,
        "format_version": 2,
        "module_a_deep_hidden_state": {
            "runs": deep_recs,
            "summary": _build_deep_summary(deep_recs),
        },
        "module_b_product_mitosis_4x5": {
            "runs": prod_recs,
            "summary": _build_product_summary(prod_recs, PRODUCT_ARMS),
        },
        "module_c_hidden_coupling_negative_control": {
            "runs": coupled_recs,
            "summary": _build_product_summary(coupled_recs, COUPLED_ARMS),
        },
        "phase": "native_clunity_phase2",
        "total_runs": len(results),
    }
    assert_no_floats(det_payload)
    det_sha = canonical_sha256(det_payload)

    t1_wall = time.perf_counter_ns()
    runtime_profile = {
        "module_a_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "deep"),
        "module_b_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "prod"),
        "module_c_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "coupled"),
        "per_run_wall_us": [
            {"group_name": r["det"]["group_name"], "seed": r["det"]["seed"], "stage_id": r["det"]["stage_id"], "wall_time_us": int(r["wall_time_us"])}
            for r in results
        ],
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "default"),
        "total_wall_us": (t1_wall - t0_wall) // 1000,
    }
    assert_no_floats(runtime_profile)

    replays = [r["replay"] for r in results if r["replay"] is not None]
    replay_payload = {"samples": replays}
    assert_no_floats(replay_payload)

    if not args.no_save:
        out_dir = REPO_ROOT / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "native_phase2_deterministic_metrics.json").write_text(canonical_json_dumps(det_payload), encoding="utf-8")
        (out_dir / "native_phase2_runtime_profile.json").write_text(canonical_json_dumps(runtime_profile), encoding="utf-8")
        (out_dir / "native_phase2_replay_sample.json").write_text(canonical_json_dumps(replay_payload), encoding="utf-8")

    print(f"PHASE2_RUNS={len(results)} ABNORMAL_FAILURES={abnormal} FLOATS=0 DET_SHA256={det_sha}")
    print("\n--- Module A: Deep Hidden State (m in {4, 5, 8}) ---")
    for arm, st in det_payload["module_a_deep_hidden_state"]["summary"].items():
        bm = st["by_modulus"]
        print(
            f"{arm:26s} tot={st['solved']:2d}/{st['total']} "
            f"m4={bm['m_4']['solved']}/{bm['m_4']['total']} m5={bm['m_5']['solved']}/{bm['m_5']['total']} m8={bm['m_8']['solved']}/{bm['m_8']['total']} "
            f"d_med(m8)={bm['m_8']['max_depth_med']} q_med={st['queries_med']} B={st['storage_med']}"
        )

    print("\n--- Module B: 4x5 Mixed-Receipt Product (K=24 In-Node vs K=8 Mitosis) ---")
    for arm, st in det_payload["module_b_product_mitosis_4x5"]["summary"].items():
        print(
            f"{arm:22s} solved={st['solved']:2d}/{st['total']} nodes={st['nodes_med']} "
            f"fact={st['uses_factored_transition']:2d} mit={st['mitosis_triggered']:2d} "
            f"js_disc={st['joint_states_explored_at_discovery_med']:2d} q_disc={st['queries_at_discovery_med']:3d} "
            f"q_tot={st['queries_med']:3d} sym={st['symbols_med']:4d} "
            f"mix1={st['first_post_commit_mix_ok']:2d} pkt_del={st['in_flight_old_pkt_delivered']:2d} "
            f"pipe1_ok={st['first_post_commit_old_pipe_task_ok']:2d} "
            f"steady_loss={st['post_commit_steady_loss_sum']} pipe_viol={st['post_commit_pipe_violations_sum']} B={st['storage_med']}"
        )

    print("\n--- Module C: Hidden-Coupling Negative Control ---")
    for arm, st in det_payload["module_c_hidden_coupling_negative_control"]["summary"].items():
        print(
            f"{arm:32s} safe={st['solved']:2d}/{st['total']} coupled_det={st['coupling_detected']:2d} "
            f"false_indep={st['false_independence_commits']} unk={st['unknown_count_sum']} q_med={st['queries_med']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
