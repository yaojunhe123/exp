"""Executable Runner for Native CLUnity Benchmark Phase 1.3 (Hardened Stage 6 + Stage 7 Equal-Net Stress Capability)."""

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
from native_clunity_v2.envs import (
    generate_online_drift_task_v2,
    generate_stress_capability_task_v2,
    run_isolated_online_drift_episode,
    run_isolated_stress_capability_episode,
)

STAGE6_ARMS: Tuple[Tuple[str, str, int, int, bool], ...] = (
    ("FixedPrincipal_Refit_K1", "Uniform", 1, 1, False),
    ("FixedPrincipal_Refit_K16", "Uniform", 16, 16, False),
    ("Switch_Uniform_K1", "Uniform", 1, 1, True),
    ("Switch_Residual_K16", "Residual", 16, 16, True),
    ("Switch_Uncertainty_K16", "Uncertainty", 16, 16, True),
    ("Switch_Conflict_K16", "Conflict", 16, 16, True),
    ("Switch_Stress_K16", "Stress", 16, 16, True),
)

# Stage 7 Arms: ScalarNet baseline (K1, K16) vs Bipolar Stress-Aware (K1, K16)
# (group_name, init_buckets, max_buckets, allow_stress_channel)
STAGE7_ARMS: Tuple[Tuple[str, int, int, bool], ...] = (
    ("ScalarNet_Baseline_K1", 1, 1, False),
    ("ScalarNet_Baseline_K16", 16, 16, False),
    ("Bipolar_Stress_K1", 1, 1, True),
    ("Bipolar_Stress_K16", 16, 16, True),
)


def _int_percentile(sorted_vals: Sequence[int], num: int, den: int) -> int:
    if not sorted_vals:
        return 0
    return int(sorted_vals[(num * (len(sorted_vals) - 1)) // den])


def _run_s6_cell(args: Tuple[int, int, Tuple[str, str, int, int, bool]]) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    seed, first_seed, (gname, sched, init_b, max_b, allow_sw) = args
    task = generate_online_drift_task_v2(seed)
    keep_replay = (seed in (first_seed, first_seed + 1)) and (gname in ("FixedPrincipal_Refit_K16", "Switch_Stress_K16"))
    res = run_isolated_online_drift_episode(
        task,
        group_name=gname,
        scheduler=sched,
        init_buckets=init_b,
        max_buckets=max_b,
        allow_post_init_principal_switch=allow_sw,
        learner_seed=710001 + seed * 37,
        eval_seed=720001 + seed * 41,
        include_replay_bundle=keep_replay,
    )
    trec = {"group_name": gname, "seed": seed, "stage_id": task.stage_id, "wall_time_us": res.wall_time_us}
    return res.deterministic_record, trec, res.replay_bundle


def _run_s7_cell(args: Tuple[int, int, Tuple[str, int, int, bool]]) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    seed, first_seed, (gname, init_b, max_b, allow_sc) = args
    task = generate_stress_capability_task_v2(seed)
    keep_replay = (seed in (first_seed, first_seed + 1)) and (gname in ("ScalarNet_Baseline_K16", "Bipolar_Stress_K1"))
    res = run_isolated_stress_capability_episode(
        task,
        group_name=gname,
        init_buckets=init_b,
        max_buckets=max_b,
        allow_stress_channel=allow_sc,
        learner_seed=750001 + seed * 53,
        eval_seed=760001 + seed * 59,
        include_replay_bundle=keep_replay,
    )
    trec = {"group_name": gname, "seed": seed, "stage_id": task.stage_id, "wall_time_us": res.wall_time_us}
    return res.deterministic_record, trec, res.replay_bundle


def _agg_stage6(cell: Sequence[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    n = len(cell)
    solved = sum(1 for r in cell if r["exact_match"] == 1)
    d2c = sorted(r["drift_to_commit_ticks"] for r in cell if r["drift_to_commit_ticks"] >= 0)
    prb = sorted(r["host_probes_used"] for r in cell)
    post_c_ok = sum(r["post_C_cf_pairs_ok"] for r in cell)
    post_c_tot = sum(r["post_C_cf_pairs_total"] for r in cell)
    post_d_ok = sum(r["post_D_cf_pairs_ok"] for r in cell)
    post_d_tot = sum(r["post_D_cf_pairs_total"] for r in cell)
    indep_c = sum(r["post_all_indep_correct"] for r in cell)
    indep_t = sum(r["post_all_indep_total"] for r in cell)
    reasons: Dict[str, int] = {}
    for r in cell:
        reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
    out = {
        "drift_to_commit_ticks_median": _int_percentile(d2c, 1, 2) if d2c else -1,
        "failure_reasons": dict(sorted(reasons.items())),
        "in_flight_old_pkt_preserved_count": sum(r["in_flight_old_pkt_preserved"] for r in cell),
        "in_flight_old_principal_drained_count": sum(r["in_flight_old_principal_drained"] for r in cell),
        "learner_unknown_total": sum(r.get("learner_unknown_count", 0) for r in cell),
        "live_commits_committed_total": sum(r["live_commits_committed"] for r in cell),
        "live_commits_rejected_total": sum(r["live_commits_rejected"] for r in cell),
        "n_instances": n,
        "old_task_violations_total": sum(r["old_task_violations"] for r in cell),
        "post_C_cf_pair_acc_permille": (1000 * post_c_ok) // max(1, post_c_tot),
        "post_D_cf_pair_acc_permille": (1000 * post_d_ok) // max(1, post_d_tot),
        "post_all_indep_acc_permille": (1000 * indep_c) // max(1, indep_t),
        "post_principal_exact_count": sum(r["post_principal_exact"] for r in cell),
        "post_steady_loss_total": sum(r["post_steady_loss"] for r in cell),
        "pre_principal_exact_count": sum(r["pre_principal_exact"] for r in cell),
        "probes_median": _int_percentile(prb, 1, 2),
        "probes_total": sum(r["host_probes_used"] for r in cell),
        "solved_count": solved,
        "solved_permille": (1000 * solved) // max(1, n),
    }
    out.update(meta)
    return out


def _agg_stage7(cell: Sequence[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    n = len(cell)
    solved = sum(1 for r in cell if r["exact_match"] == 1)
    prb = sorted(r["host_probes_used"] for r in cell)
    stor = sorted(r["host_storage_bytes"] for r in cell)
    eq_ok = sum(r["eq_net_pairs_ok"] for r in cell)
    eq_tot = sum(r["eq_net_pairs_total"] for r in cell)
    eq_sc = sum(r["eq_net_step_correct"] for r in cell)
    eq_st = sum(r["eq_net_step_total"] for r in cell)
    fs_ok = sum(r["fix_stress_pairs_ok"] for r in cell)
    fs_tot = sum(r["fix_stress_pairs_total"] for r in cell)
    g_ok = sum(r["grid_act_correct"] for r in cell)
    go_ok = sum(r["grid_old_correct"] for r in cell)
    g_tot = sum(r["grid_total"] for r in cell)
    nz = sum(r["host_nonzero_stress_steps"] for r in cell)
    tot_s = sum(r["host_total_live_steps"] for r in cell)
    reasons: Dict[str, int] = {}
    for r in cell:
        reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
    out = {
        "eq_net_cf_pair_acc_permille": (1000 * eq_ok) // max(1, eq_tot),
        "eq_net_cf_step_acc_permille": (1000 * eq_sc) // max(1, eq_st),
        "failure_reasons": dict(sorted(reasons.items())),
        "fix_stress_cf_pair_acc_permille": (1000 * fs_ok) // max(1, fs_tot),
        "grid_act_acc_permille": (1000 * g_ok) // max(1, g_tot),
        "grid_old_acc_permille": (1000 * go_ok) // max(1, g_tot),
        "host_nonzero_stress_permille": (1000 * nz) // max(1, tot_s),
        "in_flight_old_pkt_preserved_count": sum(r["in_flight_old_pkt_preserved"] for r in cell),
        "learner_nonzero_stress_practice_total": sum(r["learner_nonzero_stress_practice_steps"] for r in cell),
        "learner_unknown_total": sum(r["learner_unknown_count"] for r in cell),
        "live_commits_committed_total": sum(r["live_commits_committed"] for r in cell),
        "live_commits_rejected_total": sum(r["live_commits_rejected"] for r in cell),
        "n_instances": n,
        "old_task_violations_total": sum(r["old_task_violations"] for r in cell),
        "probes_median": _int_percentile(prb, 1, 2),
        "probes_total": sum(r["host_probes_used"] for r in cell),
        "solved_count": solved,
        "solved_permille": (1000 * solved) // max(1, n),
        "steady_act_loss_total": sum(r["steady_act_loss"] for r in cell),
        "storage_bytes_median": _int_percentile(stor, 1, 2),
        "stress_channel_active_count": sum(r["stress_channel_active"] for r in cell),
    }
    out.update(meta)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Native CLUnity Benchmark Phase 1.3")
    parser.add_argument("--seed-offset-s6", type=int, default=2000)
    parser.add_argument("--seed-offset-s7", type=int, default=3000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)

    s6_seeds = [args.seed_offset_s6 + i for i in range(args.seeds)]
    s7_seeds = [args.seed_offset_s7 + i for i in range(args.seeds)]
    jobs_s6 = [(s, s6_seeds[0], grp) for s in s6_seeds for grp in STAGE6_ARMS]
    jobs_s7 = [(s, s7_seeds[0], grp) for s in s7_seeds for grp in STAGE7_ARMS]

    s6_recs: List[Dict[str, Any]] = []
    s7_recs: List[Dict[str, Any]] = []
    time_recs: List[Dict[str, Any]] = []
    replays: List[Dict[str, Any]] = []

    if args.workers <= 1:
        for j in jobs_s6:
            d, t, rb = _run_s6_cell(j)
            s6_recs.append(d); time_recs.append(t)
            if rb is not None: replays.append(rb)
        for j in jobs_s7:
            d, t, rb = _run_s7_cell(j)
            s7_recs.append(d); time_recs.append(t)
            if rb is not None: replays.append(rb)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for d, t, rb in pool.map(_run_s6_cell, jobs_s6):
                s6_recs.append(d); time_recs.append(t)
                if rb is not None: replays.append(rb)
            for d, t, rb in pool.map(_run_s7_cell, jobs_s7):
                s7_recs.append(d); time_recs.append(t)
                if rb is not None: replays.append(rb)

    s6_recs.sort(key=lambda r: (r["group_name"], r["seed"]))
    s7_recs.sort(key=lambda r: (r["group_name"], r["seed"]))
    time_recs.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))
    replays.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))

    s6_aggs = [
        _agg_stage6([r for r in s6_recs if r["group_name"] == gn], {"group_name": gn, "scheduler": sc})
        for gn, sc, *_ in STAGE6_ARMS
    ]
    s7_aggs = [
        _agg_stage7(
            [r for r in s7_recs if r["group_name"] == gn],
            {"allow_stress_channel": 1 if asc else 0, "group_name": gn, "max_buckets": mb},
        )
        for gn, _ib, mb, asc in STAGE7_ARMS
    ]
    s7_by_mode = [
        _agg_stage7(
            [r for r in s7_recs if r["group_name"] == gn and r["task_summary"].get("mode") == md],
            {"group_name": gn, "mode": md},
        )
        for md in ("stress_threshold", "stress_net_joint")
        for gn, *_ in STAGE7_ARMS
    ]

    det_report = {
        "num_seeds": int(args.seeds),
        "seed_offset_s6": int(args.seed_offset_s6),
        "seed_offset_s7": int(args.seed_offset_s7),
        "spec_version": "Native_CLUnity_Phase1_3_v2",
        "stage6_aggregates": s6_aggs,
        "stage6_instances": s6_recs,
        "stage7_aggregates": s7_aggs,
        "stage7_by_mode": s7_by_mode,
        "stage7_instances": s7_recs,
    }
    assert_no_floats(det_report)

    time_aggs = []
    for st in ("stage6_online_principal_drift", "stage7_equal_net_stress_capability"):
        glist = [g[0] for g in (STAGE6_ARMS if st == "stage6_online_principal_drift" else STAGE7_ARMS)]
        for gn in glist:
            ts = sorted(r["wall_time_us"] for r in time_recs if r["stage_id"] == st and r["group_name"] == gn)
            time_aggs.append({"group_name": gn, "stage_id": st, "wall_us_max": ts[-1] if ts else 0, "wall_us_median": _int_percentile(ts, 1, 2)})
    runtime_report = {
        "aggregates": time_aggs,
        "instances": time_recs,
        "num_seeds": int(args.seeds),
        "spec_version": "Native_CLUnity_Phase1_3_RuntimeProfile_v2",
        "workers": int(args.workers),
    }
    assert_no_floats(runtime_report)

    replay_report = {
        "num_samples": len(replays),
        "samples": replays,
        "spec_version": "Native_CLUnity_Phase1_3_ReplaySample_v2",
    }
    assert_no_floats(replay_report)

    res_dir = ROOT_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "native_phase1_3_deterministic_metrics.json").write_text(canonical_json_dumps(det_report) + "\n", encoding="utf-8")
    (res_dir / "native_phase1_3_runtime_profile.json").write_text(canonical_json_dumps(runtime_report) + "\n", encoding="utf-8")
    (res_dir / "native_phase1_3_replay_sample.json").write_text(canonical_json_dumps(replay_report) + "\n", encoding="utf-8")

    print(
        f"NATIVE_PHASE1_3_OK=True | SEEDS={args.seeds} | S6_RUNS={len(s6_recs)} | S7_RUNS={len(s7_recs)} | "
        f"DET_SHA256={canonical_sha256(det_report)[:12]} | FLOATS=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
