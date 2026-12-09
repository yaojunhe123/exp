"""Parallel Native CLUnity Phase 3 Bipolar Backprop Parameter Reviser Benchmark Runner (160 isolated runs)."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clunity_ref_v2 import assert_no_floats, canonical_json_dumps, canonical_sha256
from native_clunity_v2.envs import (
    generate_phase3_2layer_nonlinear_task,
    generate_phase3_6port_task,
    generate_phase3_shared_stress_task,
    run_isolated_phase3_2layer_episode,
    run_isolated_phase3_6port_episode,
    run_isolated_phase3_shared_stress_episode,
)

M1_ARMS: Tuple[Tuple[str, str], ...] = (
    ("R1_Coord_Frozen", "r1_coord_frozen"),
    ("R1_Coord_Expanded", "r1_coord_expanded"),
    ("Backprop_ParamReviser", "bipolar_backprop"),
)

M2_ARMS: Tuple[Tuple[str, str], ...] = (
    ("SingleNode_R1_Coord", "single_r1"),
    ("TwoLayer_FrozenHidden_R1", "frozen_hidden_r1"),
    ("TwoLayer_BipolarBackprop", "backprop_2layer"),
)

M3_ARMS: Tuple[Tuple[str, bool], ...] = (
    ("Unconstrained_NewOnly_Backprop", False),
    ("ContractAware_BipolarBackprop", True),
)


def _median_int(vals: List[int]) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    return s[len(s) // 2]


def _run_job(job: Tuple[Any, ...]) -> Dict[str, Any]:
    kind = job[0]
    if kind == "m1":
        _, seed, arm_name, strat, want_r = job
        task = generate_phase3_6port_task(seed)
        res = run_isolated_phase3_6port_episode(
            task,
            group_name=arm_name,
            strategy=strat,
            learner_seed=970000 + seed,
            include_replay_bundle=want_r,
        )
    elif kind == "m2":
        _, seed, arm_name, ak, want_r = job
        task2 = generate_phase3_2layer_nonlinear_task(seed)
        res = run_isolated_phase3_2layer_episode(
            task2,
            group_name=arm_name,
            arm_kind=ak,
            learner_seed=971000 + seed,
            include_replay_bundle=want_r,
        )
    else:
        _, seed, arm_name, use_old, want_r = job
        task3 = generate_phase3_shared_stress_task(seed)
        res = run_isolated_phase3_shared_stress_episode(
            task3,
            group_name=arm_name,
            use_old_supervision=use_old,
            learner_seed=972000 + seed,
            include_replay_bundle=want_r,
        )
    return {
        "det": res.deterministic_record,
        "kind": kind,
        "replay": res.replay_bundle,
        "wall_time_us": res.wall_time_us,
    }


def _build_module_summary(records: List[Dict[str, Any]], arms: Tuple[Tuple[str, Any], ...], *, has_m2_cand: bool = False) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for arm_name, _ in arms:
        rs = [r for r in records if r["group_name"] == arm_name]
        u_ok = sum(int(r["unseen_exact_count"]) for r in rs)
        u_tot = max(1, sum(int(r["unseen_total"]) for r in rs))
        entry: Dict[str, Any] = {
            "committed": sum(int(r["host_commits_committed"]) for r in rs),
            "old_task_violations_sum": sum(int(r["old_task_violations"]) for r in rs),
            "queries_med": _median_int([int(r["host_queries_used"]) for r in rs]),
            "rejected": sum(int(r["host_commits_rejected"]) for r in rs),
            "solved": sum(int(r["exact_match"]) for r in rs),
            "total": len(rs),
            "train_exact_errors_sum": sum(int(r["new_train_exact_errors"]) for r in rs),
            "training_ops_med": _median_int([int(r["training_ops"]) for r in rs]),
            "unseen_exact_permille": (1000 * u_ok) // u_tot,
            "unseen_l1_med": _median_int([int(r["unseen_l1_error"]) for r in rs]),
            "verification_ops_med": _median_int([int(r["host_verification_ops"]) for r in rs]),
        }
        if rs and "in_flight_old_pkt_preserved" in rs[0]:
            entry["in_flight_old_pkt_preserved"] = sum(int(r["in_flight_old_pkt_preserved"]) for r in rs)
        if has_m2_cand:
            entry["cand_unseen_l1_med"] = _median_int([int(r["cand_unseen_l1_error"]) for r in rs])
        out[arm_name] = entry
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Native CLUnity Phase 3 Backprop Benchmark")
    parser.add_argument("--seed-offset-m1", type=int, default=7000)
    parser.add_argument("--seed-offset-m2", type=int, default=7100)
    parser.add_argument("--seed-offset-m3", type=int, default=7200)
    parser.add_argument("--seeds-m1", type=int, default=20)
    parser.add_argument("--seeds-m2", type=int, default=20)
    parser.add_argument("--seeds-m3", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    t0_wall = time.perf_counter_ns()
    jobs: List[Tuple[Any, ...]] = []

    for i in range(args.seeds_m1):
        s = args.seed_offset_m1 + i
        for arm_name, strat in M1_ARMS:
            jobs.append(("m1", s, arm_name, strat, (i == 0 and arm_name == "Backprop_ParamReviser")))

    for i in range(args.seeds_m2):
        s = args.seed_offset_m2 + i
        for arm_name, ak in M2_ARMS:
            jobs.append(("m2", s, arm_name, ak, (i == 0 and arm_name == "TwoLayer_BipolarBackprop")))

    for i in range(args.seeds_m3):
        s = args.seed_offset_m3 + i
        for arm_name, u_old in M3_ARMS:
            jobs.append(("m3", s, arm_name, u_old, (i == 0 and arm_name == "ContractAware_BipolarBackprop")))

    results: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for jb in jobs:
            results.append(_run_job(jb))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for item in ex.map(_run_job, jobs):
                results.append(item)

    m1_recs = sorted((r["det"] for r in results if r["kind"] == "m1"), key=lambda r: (r["group_name"], r["seed"]))
    m2_recs = sorted((r["det"] for r in results if r["kind"] == "m2"), key=lambda r: (r["group_name"], r["seed"]))
    m3_recs = sorted((r["det"] for r in results if r["kind"] == "m3"), key=lambda r: (r["group_name"], r["seed"]))

    abnormal = sum(
        1
        for r in m1_recs + m2_recs + m3_recs
        if r["failure_reason"].startswith("WORKER_")
        or r["failure_reason"].startswith("HOST_")
        or r["failure_reason"].startswith("UNKNOWN_CMD")
    )

    det_payload = {
        "abnormal_failures": abnormal,
        "format_version": 2,
        "module_3_1_6port_features": {
            "runs": m1_recs,
            "summary": _build_module_summary(m1_recs, M1_ARMS, has_m2_cand=True),
        },
        "module_3_2_2layer_nonlinear": {
            "runs": m2_recs,
            "summary": _build_module_summary(m2_recs, M2_ARMS, has_m2_cand=True),
        },
        "module_3_3_shared_stress": {
            "runs": m3_recs,
            "summary": _build_module_summary(m3_recs, M3_ARMS),
        },
        "phase": "native_clunity_phase3_backprop",
        "total_runs": len(results),
    }
    assert_no_floats(det_payload)
    det_sha = canonical_sha256(det_payload)

    t1_wall = time.perf_counter_ns()
    runtime_profile = {
        "module_3_1_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "m1"),
        "module_3_2_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "m2"),
        "module_3_3_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "m3"),
        "per_run_wall_us": [
            {"group_name": r["det"]["group_name"], "seed": r["det"]["seed"], "stage_id": r["det"]["stage_id"], "wall_time_us": int(r["wall_time_us"])}
            for r in results
        ],
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "default"),
        "total_wall_us": (t1_wall - t0_wall) // 1000,
    }
    assert_no_floats(runtime_profile)

    replay_payload = {"samples": [r["replay"] for r in results if r["replay"] is not None]}
    assert_no_floats(replay_payload)

    if not args.no_save:
        out_dir = REPO_ROOT / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "native_phase3_backprop_deterministic_metrics.json").write_text(canonical_json_dumps(det_payload), encoding="utf-8")
        (out_dir / "native_phase3_backprop_runtime_profile.json").write_text(canonical_json_dumps(runtime_profile), encoding="utf-8")
        (out_dir / "native_phase3_backprop_replay_sample.json").write_text(canonical_json_dumps(replay_payload), encoding="utf-8")

    print(f"PHASE3_RUNS={len(results)} ABNORMAL_FAILURES={abnormal} FLOATS=0 DET_SHA256={det_sha}")
    print("\n--- Module 3.1: 6-Port Nonlinear Features (R1 Coord vs Bipolar Backprop) ---")
    for arm, st in det_payload["module_3_1_6port_features"]["summary"].items():
        print(
            f"{arm:24s} solved={st['solved']:2d}/{st['total']} com={st['committed']:2d} rej={st['rejected']:2d} "
            f"unseen={st['unseen_exact_permille']:4d}pm l1_med={st['unseen_l1_med']:4d} cand_l1_med={st['cand_unseen_l1_med']:4d} "
            f"ops_med={st['training_ops_med']:6d} q={st['queries_med']} old_viol={st['old_task_violations_sum']}"
        )

    print("\n--- Module 3.2: 2-Layer Native Nonlinear (Single vs FrozenHidden vs 2-Layer Backprop) ---")
    for arm, st in det_payload["module_3_2_2layer_nonlinear"]["summary"].items():
        print(
            f"{arm:26s} solved={st['solved']:2d}/{st['total']} com={st['committed']:2d} rej={st['rejected']:2d} "
            f"unseen={st['unseen_exact_permille']:4d}pm cand_l1_med={st['cand_unseen_l1_med']:4d} "
            f"ops_med={st['training_ops_med']:6d} q={st['queries_med']} pkt_pres={st.get('in_flight_old_pkt_preserved', 0):2d} "
            f"old_viol={st['old_task_violations_sum']}"
        )

    print("\n--- Module 3.3: Shared-Upstream Dual-Contract Stress (Gate 1 Reject vs Contract-Aware Commit) ---")
    for arm, st in det_payload["module_3_3_shared_stress"]["summary"].items():
        print(
            f"{arm:32s} solved={st['solved']:2d}/{st['total']} com={st['committed']:2d} rej={st['rejected']:2d} "
            f"unseen={st['unseen_exact_permille']:4d}pm l1_med={st['unseen_l1_med']:3d} "
            f"ops_med={st['training_ops_med']:6d} q={st['queries_med']} pkt_pres={st.get('in_flight_old_pkt_preserved', 0):2d} "
            f"old_viol={st['old_task_violations_sum']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
