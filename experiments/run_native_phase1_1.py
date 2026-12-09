"""Executable Runner for Native CLUnity Benchmark Phase 1.1 (Over CLUnity v2, Unseen Seed Range)."""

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

from clunity_ref_v2 import assert_no_floats, canonical_json_dumps, canonical_sha256
from native_clunity_v2.envs import ALL_V2_STAGES, generate_stage_task_v2, run_isolated_phase1_1_learner

# 11 Symmetric Ablation Arms:
# (group_name, scheduler, init_buckets, max_buckets, allow_quotient_merge, allow_structural_growth)
GROUPS_V2: Tuple[Tuple[str, str, int, int, bool, bool], ...] = (
    ("A0_K1", "Uniform", 1, 1, False, False),
    ("A1_Fixed_K8", "Uniform", 8, 8, False, False),
    ("B_GrowthOnly_K8", "Uniform", 1, 8, False, True),
    ("B_Quotient_K8", "Uniform", 1, 8, True, True),
    ("A1_Fixed_K16", "Uniform", 16, 16, False, False),
    ("B_GrowthOnly_K16", "Uniform", 1, 16, False, True),
    ("B_Quotient_K16", "Uniform", 1, 16, True, True),
    ("B_Residual_K16", "Residual", 1, 16, True, True),
    ("B_Uncertainty_K16", "Uncertainty", 1, 16, True, True),
    ("B_Conflict_K16", "Conflict", 1, 16, True, True),
    ("B_Stress_K16", "Stress", 1, 16, True, True),
)


def _int_percentile(sorted_vals: Sequence[int], num: int, den: int) -> int:
    if not sorted_vals:
        return 0
    return int(sorted_vals[(num * (len(sorted_vals) - 1)) // den])


def _run_cell(args: Tuple[int, str, int, int, Tuple[str, str, int, int, bool, bool]]) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    st_idx, stage_id, seed, first_seed, (gname, sched, init_b, max_b, allow_m, allow_g) = args
    task = generate_stage_task_v2(stage_id, seed)
    keep_replay = (seed == first_seed) and (gname in ("A0_K1", "A1_Fixed_K8", "B_GrowthOnly_K8", "B_Quotient_K16", "B_Stress_K16"))
    res = run_isolated_phase1_1_learner(
        task,
        group_name=gname,
        scheduler=sched,
        init_buckets=init_b,
        max_buckets=max_b,
        allow_quotient_merge=allow_m,
        allow_structural_growth=allow_g,
        learner_seed=810001 + st_idx * 1009 + seed * 31,
        eval_seed=910000 + st_idx * 1000 + seed,
        include_replay_bundle=keep_replay,
    )
    trec = {"group_name": gname, "seed": seed, "stage_id": stage_id, "wall_time_us": res.wall_time_us}
    return res.deterministic_record, trec, res.replay_bundle


def _aggregate_subset(cell: Sequence[Dict[str, Any]], label_extra: Dict[str, Any]) -> Dict[str, Any]:
    n_tot = len(cell)
    solved = sum(1 for r in cell if r["exact_match"] == 1)
    tot_fc = sum(r["final_correct"] for r in cell)
    tot_ft = sum(r["final_total"] for r in cell)
    tot_pc = sum(r["prefix_correct"] for r in cell)
    tot_pt = sum(r["prefix_total"] for r in cell)
    tot_nz = sum(r["host_nonzero_stress_steps"] for r in cell)
    tot_ev = sum(r["host_total_eval_steps"] for r in cell)
    tot_lnz = sum(r["learner_nonzero_stress_practice_steps"] for r in cell)
    qs = sorted(r["host_queries_used"] for r in cell)
    syms = sorted(r["host_symbols_queried"] for r in cell)
    sops = sorted(r["learner_reported_search_ops"] for r in cell)
    stors = sorted(r["host_storage_bytes"] for r in cell)
    bkts = sorted(r["num_buckets_final"] for r in cell)
    reasons: Dict[str, int] = {}
    for r in cell:
        reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1

    # Optional partial-table / extrapolation split summary
    unseen_c = sum(r["splits"].get("interp_unseen", {}).get("correct", 0) for r in cell)
    unseen_t = sum(r["splits"].get("interp_unseen", {}).get("total", 0) for r in cell)
    seen_c = sum(r["splits"].get("train_seen", {}).get("correct", 0) for r in cell)
    seen_t = sum(r["splits"].get("train_seen", {}).get("total", 0) for r in cell)
    extrap_c = sum(r["splits"].get("extrap_out_of_range", {}).get("correct", 0) for r in cell)
    extrap_t = sum(r["splits"].get("extrap_out_of_range", {}).get("total", 0) for r in cell)

    out = {
        "buckets_median": _int_percentile(bkts, 1, 2),
        "extrap_acc_permille": (1000 * extrap_c) // max(1, extrap_t) if extrap_t else -1,
        "failure_reasons": dict(sorted(reasons.items())),
        "final_acc_permille": (1000 * tot_fc) // max(1, tot_ft),
        "host_nonzero_stress_permille": (1000 * tot_nz) // max(1, tot_ev),
        "learner_merges_total": sum(r["learner_merge_count"] for r in cell),
        "learner_nonzero_stress_practice_total": tot_lnz,
        "learner_resplits_total": sum(r["learner_resplit_after_merge_count"] for r in cell),
        "learner_splits_total": sum(r["learner_split_count"] for r in cell),
        "learner_switch_total": sum(r["learner_principal_switch_count"] for r in cell),
        "n_instances": n_tot,
        "prefix_acc_permille": (1000 * tot_pc) // max(1, tot_pt),
        "queries_max": qs[-1] if qs else 0,
        "queries_median": _int_percentile(qs, 1, 2),
        "queries_p90": _int_percentile(qs, 9, 10),
        "search_ops_median": _int_percentile(sops, 1, 2),
        "solved_count": solved,
        "solved_permille": (1000 * solved) // max(1, n_tot),
        "storage_bytes_median": _int_percentile(stors, 1, 2),
        "symbols_median": _int_percentile(syms, 1, 2),
        "train_seen_acc_permille": (1000 * seen_c) // max(1, seen_t) if seen_t else -1,
        "unseen_heldout_acc_permille": (1000 * unseen_c) // max(1, unseen_t) if unseen_t else -1,
    }
    out.update(label_extra)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Native CLUnity Benchmark Phase 1.1")
    parser.add_argument("--seed-offset", type=int, default=1000, help="Starting unseen seed ID (default 1000)")
    parser.add_argument("--seeds", type=int, default=20, help="Number of unseen seeds per stage")
    parser.add_argument("--workers", type=int, default=16, help="Worker thread pool size")
    args = parser.parse_args(argv)

    seed_list = [args.seed_offset + i for i in range(args.seeds)]
    jobs = [
        (st_idx, stage_id, s, seed_list[0], grp)
        for st_idx, stage_id in enumerate(ALL_V2_STAGES)
        for s in seed_list
        for grp in GROUPS_V2
    ]

    det_records: List[Dict[str, Any]] = []
    time_records: List[Dict[str, Any]] = []
    replay_samples: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for j in jobs:
            d, t, rb = _run_cell(j)
            det_records.append(d)
            time_records.append(t)
            if rb is not None:
                replay_samples.append(rb)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for d, t, rb in pool.map(_run_cell, jobs):
                det_records.append(d)
                time_records.append(t)
                if rb is not None:
                    replay_samples.append(rb)

    det_records.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))
    time_records.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))
    replay_samples.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))

    aggregates: List[Dict[str, Any]] = []
    for stage_id in ALL_V2_STAGES:
        for gname, sched, init_b, max_b, allow_m, allow_g in GROUPS_V2:
            cell = [r for r in det_records if r["stage_id"] == stage_id and r["group_name"] == gname]
            aggregates.append(
                _aggregate_subset(
                    cell,
                    {
                        "allow_quotient_merge": 1 if allow_m else 0,
                        "allow_structural_growth": 1 if allow_g else 0,
                        "group_name": gname,
                        "init_buckets": init_b,
                        "max_buckets": max_b,
                        "scheduler": sched,
                        "stage_id": stage_id,
                    },
                )
            )

    # Stratify Stage 5 explicitly by true modulus m in {3, 4, 5}
    stage5_by_m: List[Dict[str, Any]] = []
    for m_val in (3, 4, 5):
        for gname, sched, *_ in GROUPS_V2:
            cell = [
                r
                for r in det_records
                if r["stage_id"] == "stage5_hidden_mod_m3_5"
                and r["group_name"] == gname
                and r["task_summary"].get("m") == m_val
            ]
            if cell:
                stage5_by_m.append(_aggregate_subset(cell, {"group_name": gname, "m": m_val, "scheduler": sched}))

    # Summarize scheduler probe digest uniqueness across active sampling & stress stages
    scheduler_probe_divergence: Dict[str, Any] = {}
    sched_arms = ("B_Quotient_K16", "B_Residual_K16", "B_Uncertainty_K16", "B_Conflict_K16", "B_Stress_K16")
    for st in ("stage2c_partial_table_generalization", "stage3_int_func_2d_extrap", "stage5b_bipolar_confluence_seq", "stage6_v2_principal_switch_stress"):
        distinct_across_seeds = 0
        for s in seed_list:
            digs = {
                r["host_probe_sequence_digest"]
                for r in det_records
                if r["stage_id"] == st and r["seed"] == s and r["group_name"] in sched_arms
            }
            if len(digs) >= 2:
                distinct_across_seeds += 1
        scheduler_probe_divergence[st] = {
            "seeds_with_divergent_probes": distinct_across_seeds,
            "total_seeds": len(seed_list),
        }

    det_report = {
        "aggregates": aggregates,
        "groups": [
            {
                "allow_quotient_merge": 1 if am else 0,
                "allow_structural_growth": 1 if ag else 0,
                "group_name": gn,
                "init_buckets": ib,
                "max_buckets": mb,
                "scheduler": sc,
            }
            for gn, sc, ib, mb, am, ag in GROUPS_V2
        ],
        "instances": det_records,
        "num_seeds": int(args.seeds),
        "scheduler_probe_divergence": scheduler_probe_divergence,
        "seed_offset": int(args.seed_offset),
        "spec_version": "Native_CLUnity_Phase1_1_v2",
        "stage5_stratified_by_m": stage5_by_m,
        "stages": list(ALL_V2_STAGES),
    }
    assert_no_floats(det_report)

    time_aggs: List[Dict[str, Any]] = []
    for stage_id in ALL_V2_STAGES:
        for gname, *_ in GROUPS_V2:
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
        "seed_offset": int(args.seed_offset),
        "spec_version": "Native_CLUnity_Phase1_1_RuntimeProfile_v2",
        "workers": int(args.workers),
    }
    assert_no_floats(runtime_report)

    replay_report = {
        "samples": replay_samples,
        "seed_offset": int(args.seed_offset),
        "spec_version": "Native_CLUnity_Phase1_1_ReplaySample_v2",
    }
    assert_no_floats(replay_report)

    res_dir = ROOT_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "native_phase1_1_deterministic_metrics.json").write_text(canonical_json_dumps(det_report), encoding="utf-8")
    (res_dir / "native_phase1_1_runtime_profile.json").write_text(canonical_json_dumps(runtime_report), encoding="utf-8")
    (res_dir / "native_phase1_1_replay_sample.json").write_text(canonical_json_dumps(replay_report), encoding="utf-8")

    sha = canonical_sha256(det_report)
    print(f"NATIVE_PHASE1_1_OK=True | SEED_OFFSET={args.seed_offset} | SEEDS={args.seeds} | RUNS={len(det_records)} | DET_SHA256={sha[:12]} | FLOATS=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
