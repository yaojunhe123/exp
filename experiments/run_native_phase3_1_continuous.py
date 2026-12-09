"""Parallel Native CLUnity Phase 3.1 Continuous Nonlinear Function Fitting & Float64 MLP Comparison Runner."""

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
    generate_phase3_smooth_continuous_task,
    run_isolated_phase3_2layer_episode,
    run_isolated_phase3_6port_episode,
    run_isolated_phase3_shared_stress_episode,
    run_isolated_phase3_smooth_continuous_episode,
)

M1_ARMS: Tuple[Tuple[str, str], ...] = (
    ("R1_Coord_Frozen", "r1_coord_frozen"),
    ("R1_Coord_Expanded", "r1_coord_expanded"),
    ("Backprop_ParamReviser", "bipolar_backprop"),
)

M2_ARMS: Tuple[Tuple[str, str], ...] = (
    ("SingleNode_R1_Coord", "single_r1"),
    ("TwoLayer_FrozenHidden_R1", "frozen_hidden_r1"),
    ("TwoLayer_Backprop_NoGaugePrune", "backprop_2layer_no_gauge_prune"),
    ("TwoLayer_BipolarBackprop", "backprop_2layer"),
)

M3_ARMS: Tuple[Tuple[str, bool], ...] = (
    ("Unconstrained_NewOnly_Backprop", False),
    ("ContractAware_BipolarBackprop", True),
)

M4_ARMS: Tuple[Tuple[str, str], ...] = (
    ("SingleNode_R1_Coord", "single_r1"),
    ("CLUnity_2Layer_H16_NoSTE", "clunity_no_ste"),
    ("CLUnity_2Layer_H16_IntBackprop", "clunity_int_backprop"),
    ("Float64_MLP_H16_Ref", "float64_mlp_ref"),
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
        task1 = generate_phase3_6port_task(seed)
        res = run_isolated_phase3_6port_episode(
            task1, group_name=arm_name, strategy=strat, learner_seed=980000 + seed, include_replay_bundle=want_r
        )
    elif kind == "m2":
        _, seed, arm_name, ak, want_r = job
        task2 = generate_phase3_2layer_nonlinear_task(seed)
        res = run_isolated_phase3_2layer_episode(
            task2, group_name=arm_name, arm_kind=ak, learner_seed=981000 + seed, include_replay_bundle=want_r
        )
    elif kind == "m3":
        _, seed, arm_name, use_old, want_r = job
        task3 = generate_phase3_shared_stress_task(seed)
        res = run_isolated_phase3_shared_stress_episode(
            task3, group_name=arm_name, use_old_supervision=use_old, learner_seed=982000 + seed, include_replay_bundle=want_r
        )
    elif kind == "m4":
        _, seed, arm_name, ak, want_r = job
        task4 = generate_phase3_smooth_continuous_task(seed)
        res = run_isolated_phase3_smooth_continuous_episode(
            task4, group_name=arm_name, arm_kind=ak, learner_seed=984000 + seed, include_replay_bundle=want_r
        )
    elif kind == "diag_m1":
        _, seed, arm_name, strat, want_r = job
        task1d = generate_phase3_6port_task(seed)
        res = run_isolated_phase3_6port_episode(
            task1d, group_name=arm_name, strategy=strat, learner_seed=970000 + seed, include_replay_bundle=want_r
        )
    else:  # "diag_m2"
        _, seed, arm_name, ak, want_r = job
        task2d = generate_phase3_2layer_nonlinear_task(seed)
        res = run_isolated_phase3_2layer_episode(
            task2d, group_name=arm_name, arm_kind=ak, learner_seed=971000 + seed, include_replay_bundle=want_r
        )
    return {
        "det": res.deterministic_record,
        "kind": kind,
        "replay": res.replay_bundle,
        "wall_time_us": res.wall_time_us,
    }


def _build_module_summary(records: List[Dict[str, Any]], arms: Tuple[Tuple[str, Any], ...], *, has_cand_l1: bool = False) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for arm_name, _ in arms:
        rs = [r for r in records if r["group_name"] == arm_name]
        u_ok = sum(int(r.get("unseen_exact_count", 0)) for r in rs)
        u_tot = max(1, sum(int(r.get("unseen_total", 1)) for r in rs))
        entry: Dict[str, Any] = {
            "committed": sum(int(r["host_commits_committed"]) for r in rs),
            "old_task_violations_sum": sum(int(r["old_task_violations"]) for r in rs),
            "queries_med": _median_int([int(r["host_queries_used"]) for r in rs]),
            "rejected": sum(int(r["host_commits_rejected"]) for r in rs),
            "solved": sum(int(r["exact_match"]) for r in rs),
            "total": len(rs),
            "train_exact_errors_sum": sum(int(r.get("new_train_exact_errors", 0)) for r in rs),
            "training_ops_med": _median_int([int(r["training_ops"]) for r in rs]),
            "unseen_exact_permille": (1000 * u_ok) // u_tot,
            "unseen_l1_med": _median_int([int(r["unseen_l1_error"]) for r in rs]),
            "verification_ops_med": _median_int([int(r["host_verification_ops"]) for r in rs]),
        }
        if rs and "in_flight_old_pkt_preserved" in rs[0]:
            entry["in_flight_old_pkt_preserved"] = sum(int(r["in_flight_old_pkt_preserved"]) for r in rs)
        if has_cand_l1 and rs and "cand_unseen_l1_error" in rs[0]:
            entry["cand_unseen_l1_med"] = _median_int([int(r["cand_unseen_l1_error"]) for r in rs])
        out[arm_name] = entry
    return out


def _build_m4_summary(records: List[Dict[str, Any]], arms: Tuple[Tuple[str, Any], ...]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for arm_name, _ in arms:
        rs = [r for r in records if r["group_name"] == arm_name]
        out[arm_name] = {
            "cand_unseen_mae_milli_med": _median_int([int(r["cand_unseen_mae_milli"]) for r in rs]),
            "cand_unseen_r2_permille_med": _median_int([int(r["cand_unseen_r2_permille"]) for r in rs]),
            "cand_unseen_rmse_milli_med": _median_int([int(r["cand_unseen_rmse_milli"]) for r in rs]),
            "committed": sum(int(r["host_commits_committed"]) for r in rs),
            "in_flight_old_pkt_preserved": sum(int(r["in_flight_old_pkt_preserved"]) for r in rs),
            "old_task_violations_sum": sum(int(r["old_task_violations"]) for r in rs),
            "queries_med": _median_int([int(r["host_queries_used"]) for r in rs]),
            "rejected": sum(int(r["host_commits_rejected"]) for r in rs),
            "solved": sum(int(r["exact_match"]) for r in rs),
            "total": len(rs),
            "train_max_err_milli_med": _median_int([int(r["train_max_err_milli"]) for r in rs]),
            "train_rmse_milli_med": _median_int([int(r["train_rmse_milli"]) for r in rs]),
            "training_ops_med": _median_int([int(r["training_ops"]) for r in rs]),
            "unseen_mae_milli_med": _median_int([int(r["unseen_mae_milli"]) for r in rs]),
            "unseen_max_err_milli_med": _median_int([int(r["unseen_max_err_milli"]) for r in rs]),
            "unseen_r2_permille_med": _median_int([int(r["unseen_r2_permille"]) for r in rs]),
            "unseen_rmse_milli_med": _median_int([int(r["unseen_rmse_milli"]) for r in rs]),
            "verification_ops_med": _median_int([int(r["host_verification_ops"]) for r in rs]),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Native CLUnity Phase 3.1 Continuous Nonlinear Function Fitting Benchmark")
    parser.add_argument("--seed-offset-m1", type=int, default=8000)
    parser.add_argument("--seed-offset-m2", type=int, default=8100)
    parser.add_argument("--seed-offset-m3", type=int, default=8200)
    parser.add_argument("--seed-offset-m4", type=int, default=8300)
    parser.add_argument("--seeds-m1", type=int, default=20)
    parser.add_argument("--seeds-m2", type=int, default=20)
    parser.add_argument("--seeds-m3", type=int, default=20)
    parser.add_argument("--seeds-m4", type=int, default=20)
    parser.add_argument("--skip-diagnostic", action="store_true")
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

    for i in range(args.seeds_m4):
        s = args.seed_offset_m4 + i
        for arm_name, ak in M4_ARMS:
            jobs.append(("m4", s, arm_name, ak, (i in (0, 3) and arm_name == "CLUnity_2Layer_H16_IntBackprop")))

    if not args.skip_diagnostic:
        for i in range(20):
            jobs.append(("diag_m1", 7000 + i, "Backprop_ParamReviser", "bipolar_backprop", False))
            jobs.append(("diag_m2", 7100 + i, "TwoLayer_BipolarBackprop", "backprop_2layer", False))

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
    m4_recs = sorted((r["det"] for r in results if r["kind"] == "m4"), key=lambda r: (r["group_name"], r["seed"]))
    dm1_recs = sorted((r["det"] for r in results if r["kind"] == "diag_m1"), key=lambda r: r["seed"])
    dm2_recs = sorted((r["det"] for r in results if r["kind"] == "diag_m2"), key=lambda r: r["seed"])

    all_recs = m1_recs + m2_recs + m3_recs + m4_recs + dm1_recs + dm2_recs
    abnormal = sum(
        1
        for r in all_recs
        if r["failure_reason"].startswith("WORKER_")
        or r["failure_reason"].startswith("HOST_")
        or r["failure_reason"].startswith("UNKNOWN_CMD")
    )

    det_payload: Dict[str, Any] = {
        "abnormal_failures": abnormal,
        "format_version": 2,
        "fresh_unseen_cohort": {
            "module_3_1_6port_features": {"runs": m1_recs, "summary": _build_module_summary(m1_recs, M1_ARMS, has_cand_l1=True)},
            "module_3_2_2layer_nonlinear": {"runs": m2_recs, "summary": _build_module_summary(m2_recs, M2_ARMS, has_cand_l1=True)},
            "module_3_3_shared_stress": {"runs": m3_recs, "summary": _build_module_summary(m3_recs, M3_ARMS)},
            "module_3_4_smooth_continuous": {"runs": m4_recs, "summary": _build_m4_summary(m4_recs, M4_ARMS)},
        },
        "diagnostic_phase3_cohort": {
            "module_3_1_diag_7000": {"runs": dm1_recs, "summary": _build_module_summary(dm1_recs, (("Backprop_ParamReviser", "bipolar_backprop"),), has_cand_l1=True)} if dm1_recs else {},
            "module_3_2_diag_7100": {"runs": dm2_recs, "summary": _build_module_summary(dm2_recs, (("TwoLayer_BipolarBackprop", "backprop_2layer"),), has_cand_l1=True)} if dm2_recs else {},
        },
        "phase": "native_clunity_phase3_1_continuous",
        "total_runs": len(results),
    }
    assert_no_floats(det_payload)
    det_sha = canonical_sha256(det_payload)

    t1_wall = time.perf_counter_ns()
    runtime_profile = {
        "module_3_1_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "m1"),
        "module_3_2_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "m2"),
        "module_3_3_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "m3"),
        "module_3_4_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"] == "m4"),
        "diagnostic_total_worker_us": sum(int(r["wall_time_us"]) for r in results if r["kind"].startswith("diag_")),
        "per_run_wall_us": [
            {"group_name": r["det"]["group_name"], "kind": r["kind"], "seed": r["det"]["seed"], "stage_id": r["det"]["stage_id"], "wall_time_us": int(r["wall_time_us"])}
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
        (out_dir / "native_phase3_1_continuous_deterministic_metrics.json").write_text(canonical_json_dumps(det_payload), encoding="utf-8")
        (out_dir / "native_phase3_1_continuous_runtime_profile.json").write_text(canonical_json_dumps(runtime_profile), encoding="utf-8")
        (out_dir / "native_phase3_1_continuous_replay_sample.json").write_text(canonical_json_dumps(replay_payload), encoding="utf-8")

    print(f"PHASE3_1_RUNS={len(results)} ABNORMAL_FAILURES={abnormal} FLOATS=0 DET_SHA256={det_sha}")
    fc = det_payload["fresh_unseen_cohort"]
    print("\n--- Fresh Unseen Module 3.1 (8000..8019): 6-Port Features ---")
    for arm, st in fc["module_3_1_6port_features"]["summary"].items():
        print(
            f"{arm:24s} solved={st['solved']:2d}/{st['total']} com={st['committed']:2d} rej={st['rejected']:2d} "
            f"unseen={st['unseen_exact_permille']:4d}pm l1_med={st['unseen_l1_med']:4d} cand_l1_med={st.get('cand_unseen_l1_med', 0):4d} "
            f"ops_med={st['training_ops_med']:6d} old_viol={st['old_task_violations_sum']}"
        )

    print("\n--- Fresh Unseen Module 3.2 (8100..8119): 2-Layer Native Nonlinear & Gauge/Prune Ablation ---")
    for arm, st in fc["module_3_2_2layer_nonlinear"]["summary"].items():
        print(
            f"{arm:30s} solved={st['solved']:2d}/{st['total']} com={st['committed']:2d} rej={st['rejected']:2d} "
            f"unseen={st['unseen_exact_permille']:4d}pm cand_l1_med={st.get('cand_unseen_l1_med', 0):4d} "
            f"ops_med={st['training_ops_med']:7d} pkt_pres={st.get('in_flight_old_pkt_preserved', 0):2d} old_viol={st['old_task_violations_sum']}"
        )

    print("\n--- Fresh Unseen Module 3.3 (8200..8219): Shared-Upstream Dual-Contract ---")
    for arm, st in fc["module_3_3_shared_stress"]["summary"].items():
        print(
            f"{arm:30s} solved={st['solved']:2d}/{st['total']} com={st['committed']:2d} rej={st['rejected']:2d} "
            f"unseen={st['unseen_exact_permille']:4d}pm pkt_pres={st.get('in_flight_old_pkt_preserved', 0):2d} old_viol={st['old_task_violations_sum']}"
        )

    print("\n--- Fresh Unseen Module 3.4 (8300..8319): Smooth 1D & 2D Continuous Functions vs Float64 MLP ---")
    for arm, st in fc["module_3_4_smooth_continuous"]["summary"].items():
        print(
            f"{arm:30s} solved={st['solved']:2d}/{st['total']} com={st['committed']:2d} rej={st['rejected']:2d} "
            f"rmse_med={st['unseen_rmse_milli_med']:3d} mae_med={st['unseen_mae_milli_med']:3d} max_med={st['unseen_max_err_milli_med']:3d} "
            f"r2_med={st['unseen_r2_permille_med']:4d}pm tr_rmse={st['train_rmse_milli_med']:3d} pkt_pres={st['in_flight_old_pkt_preserved']:2d} old_viol={st['old_task_violations_sum']}"
        )

    if dm1_recs or dm2_recs:
        print("\n--- Diagnostic Regression Cohort (7000..7019 & 7100..7119) ---")
        if dm1_recs:
            st1 = det_payload["diagnostic_phase3_cohort"]["module_3_1_diag_7000"]["summary"]["Backprop_ParamReviser"]
            print(f"Diag_M3.1 (7000..7019): solved={st1['solved']}/{st1['total']} unseen={st1['unseen_exact_permille']}pm cand_l1_med={st1.get('cand_unseen_l1_med', 0)}")
        if dm2_recs:
            st2 = det_payload["diagnostic_phase3_cohort"]["module_3_2_diag_7100"]["summary"]["TwoLayer_BipolarBackprop"]
            print(f"Diag_M3.2 (7100..7119): solved={st2['solved']}/{st2['total']} com={st2['committed']} unseen={st2['unseen_exact_permille']}pm cand_l1_med={st2.get('cand_unseen_l1_med', 0)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
