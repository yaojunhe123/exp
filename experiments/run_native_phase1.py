"""Executable Runner for Native CLUnity Benchmark Phase 1 (Zero L*/RPNI/Gradient, Process-Isolated).

Runs:
  1. Stage 0 mathematical representation & `deg^+ <= 1` fan-out stress tests.
  2. Stages 1, 2A, 2B, 3, 4, 5 x N random unknown seeds x 9 ablation/control arms:
     `A0`, `A1_K4`, `A1_K8`, `A1_K16`, `B_Uniform`, `B_Residual`, `B_Uncertainty`, `B_Conflict`, `B_Stress`.

Saves TWO cleanly separated JSON reports:
  - `results/native_phase1_deterministic_metrics.json` (zero floats, byte-identical across PYTHONHASHSEED!)
  - `results/native_phase1_runtime_profile.json` (wall-clock microsecond profiling)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import pathlib
import sys
from typing import Any, Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clunity_ref_v1.types_and_algebra import assert_no_floats, canonical_json_dumps, canonical_sha256
from native_clunity.envs import generate_stage_task, run_isolated_episode_learner
from native_clunity.stage0_expressivity import run_stage0_suite

STAGES: Tuple[str, ...] = (
    "stage1_logic_basic",
    "stage2a_xor2",
    "stage2b_xor3",
    "stage3_int_func",
    "stage4_history_parity",
    "stage5_hidden_mod",
)

# (group_name, scheduler, max_buckets, allow_quotient_merge, allow_structural_growth)
GROUPS: Tuple[Tuple[str, str, int, bool, bool], ...] = (
    ("A0", "Uniform", 1, False, False),
    ("A1_K4", "Uniform", 4, False, False),
    ("A1_K8", "Uniform", 8, False, False),
    ("A1_K16", "Uniform", 16, False, False),
    ("B_Uniform", "Uniform", 24, True, True),
    ("B_Residual", "Residual", 24, True, True),
    ("B_Uncertainty", "Uncertainty", 24, True, True),
    ("B_Conflict", "Conflict", 24, True, True),
    ("B_Stress", "Stress", 24, True, True),
)


def _int_percentile(sorted_vals: Sequence[int], num: int, den: int) -> int:
    if not sorted_vals:
        return 0
    idx = (num * (len(sorted_vals) - 1)) // den
    return int(sorted_vals[idx])


def _run_one_cell(args: Tuple[int, str, int, Tuple[str, str, int, bool, bool]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    st_idx, stage_id, seed, (gname, sched, max_b, allow_m, allow_g) = args
    task = generate_stage_task(stage_id, seed)
    res = run_isolated_episode_learner(
        task,
        group_name=gname,
        scheduler=sched,
        max_buckets=max_b,
        allow_quotient_merge=allow_m,
        allow_structural_growth=allow_g,
        learner_seed=700001 + st_idx * 1009 + seed * 17,
        eval_seed=800000 + st_idx * 1000 + seed,
    )
    time_rec = {
        "group_name": gname,
        "seed": seed,
        "stage_id": stage_id,
        "wall_time_us": res.wall_time_us,
    }
    return res.deterministic_record, time_rec


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Native CLUnity Benchmark Phase 1")
    parser.add_argument("--seeds", type=int, default=20, help="Number of random seeds per stage")
    parser.add_argument("--workers", type=int, default=4, help="Parallel subprocess worker pool size")
    args = parser.parse_args(argv)

    stage0 = run_stage0_suite()

    jobs: List[Tuple[int, str, int, Tuple[str, str, int, bool, bool]]] = []
    for st_idx, stage_id in enumerate(STAGES):
        for seed in range(args.seeds):
            for grp in GROUPS:
                jobs.append((st_idx, stage_id, seed, grp))

    det_records: List[Dict[str, Any]] = []
    time_records: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for j in jobs:
            d, t = _run_one_cell(j)
            det_records.append(d)
            time_records.append(t)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for d, t in pool.map(_run_one_cell, jobs):
                det_records.append(d)
                time_records.append(t)

    # Canonical deterministic ordering regardless of worker completion timing!
    det_records.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))
    time_records.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))

    # Aggregate summary per (stage_id, group_name)
    aggregates: List[Dict[str, Any]] = []
    for stage_id in STAGES:
        for gname, sched, max_b, allow_m, allow_g in GROUPS:
            cell = [r for r in det_records if r["stage_id"] == stage_id and r["group_name"] == gname]
            n_tot = len(cell)
            solved = sum(1 for r in cell if r["exact_match"] == 1)
            tot_fc = sum(r["final_correct"] for r in cell)
            tot_ft = sum(r["final_total"] for r in cell)
            tot_pc = sum(r["prefix_correct"] for r in cell)
            tot_pt = sum(r["prefix_total"] for r in cell)
            qs = sorted(r["queries_used"] for r in cell)
            syms = sorted(r["symbols_queried"] for r in cell)
            sops = sorted(r["internal_search_ops"] for r in cell)
            stors = sorted(r["storage_bytes"] for r in cell)
            bkts = sorted(r["num_buckets_final"] for r in cell)
            reasons: Dict[str, int] = {}
            for r in cell:
                reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
            aggregates.append(
                {
                    "allow_quotient_merge": 1 if allow_m else 0,
                    "allow_structural_growth": 1 if allow_g else 0,
                    "buckets_median": _int_percentile(bkts, 1, 2),
                    "failure_reasons": dict(sorted(reasons.items())),
                    "final_acc_permille": (1000 * tot_fc) // max(1, tot_ft),
                    "group_name": gname,
                    "max_buckets": max_b,
                    "n_instances": n_tot,
                    "prefix_acc_permille": (1000 * tot_pc) // max(1, tot_pt),
                    "queries_max": qs[-1] if qs else 0,
                    "queries_median": _int_percentile(qs, 1, 2),
                    "queries_p90": _int_percentile(qs, 9, 10),
                    "scheduler": sched,
                    "search_ops_median": _int_percentile(sops, 1, 2),
                    "solved_count": solved,
                    "solved_permille": (1000 * solved) // max(1, n_tot),
                    "stage_id": stage_id,
                    "storage_bytes_median": _int_percentile(stors, 1, 2),
                    "symbols_median": _int_percentile(syms, 1, 2),
                }
            )

    det_report = {
        "aggregates": aggregates,
        "groups": [
            {
                "allow_quotient_merge": 1 if am else 0,
                "allow_structural_growth": 1 if ag else 0,
                "group_name": gn,
                "max_buckets": mb,
                "scheduler": sc,
            }
            for gn, sc, mb, am, ag in GROUPS
        ],
        "instances": det_records,
        "num_seeds": int(args.seeds),
        "spec_version": "Native_CLUnity_Phase1_v1",
        "stage0_expressivity": stage0,
        "stages": list(STAGES),
    }
    assert_no_floats(det_report)

    time_aggs: List[Dict[str, Any]] = []
    for stage_id in STAGES:
        for gname, _s, _m, _am, _ag in GROUPS:
            ts = sorted(r["wall_time_us"] for r in time_records if r["stage_id"] == stage_id and r["group_name"] == gname)
            time_aggs.append(
                {
                    "group_name": gname,
                    "stage_id": stage_id,
                    "wall_us_max": ts[-1] if ts else 0,
                    "wall_us_median": _int_percentile(ts, 1, 2),
                    "wall_us_p90": _int_percentile(ts, 9, 10),
                }
            )
    runtime_report = {
        "aggregates": time_aggs,
        "instances": time_records,
        "num_seeds": int(args.seeds),
        "spec_version": "Native_CLUnity_Phase1_RuntimeProfile_v1",
        "workers": int(args.workers),
    }
    assert_no_floats(runtime_report)

    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    det_path = results_dir / "native_phase1_deterministic_metrics.json"
    prof_path = results_dir / "native_phase1_runtime_profile.json"
    det_path.write_text(canonical_json_dumps(det_report), encoding="utf-8")
    prof_path.write_text(canonical_json_dumps(runtime_report), encoding="utf-8")

    sha = canonical_sha256(det_report)
    print(f"NATIVE_PHASE1_OK=True | SEEDS={args.seeds} | RUNS={len(det_records)} | DET_SHA256={sha[:12]} | FLOATS=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
