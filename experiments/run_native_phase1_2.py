"""Executable Runner for Native CLUnity Benchmark Phase 1.2 (Online Drift Stage 6 & Decoupled Stage 5B)."""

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
    generate_stage5b_decoupled_v2,
    run_isolated_online_drift_episode,
    run_isolated_phase1_1_learner,
)

# Suite A: Stage 6 Online Causal Principal Drift (B -> C with adversarial decoy D & old-task continuity)
# (group_name, scheduler, init_buckets, max_buckets, allow_post_init_switch)
STAGE6_ARMS: Tuple[Tuple[str, str, int, int, bool], ...] = (
    ("FixedPrincipal_Refit_K1", "Uniform", 1, 1, False),
    ("FixedPrincipal_Refit_K16", "Uniform", 16, 16, False),
    ("Switch_Uniform_K1", "Uniform", 1, 1, True),
    ("Switch_Residual_K16", "Residual", 16, 16, True),
    ("Switch_Uncertainty_K16", "Uncertainty", 16, 16, True),
    ("Switch_Conflict_K16", "Conflict", 16, 16, True),
    ("Switch_Stress_K16", "Stress", 16, 16, True),
)

# Suite B: Stage 5B Decoupled Stress Ranking vs Active StressProbe at Matched max_symbols=140
# (group_name, scheduler, init_buckets, max_buckets, allow_quotient_merge, allow_growth, active_stress_probe)
STAGE5B_ARMS: Tuple[Tuple[str, str, int, int, bool, bool, bool], ...] = (
    ("A0_K1", "Uniform", 1, 1, False, False, False),
    ("B_UniformRank_K16", "Uniform", 1, 16, True, True, False),
    ("B_ResidualRank_K16", "Residual", 1, 16, True, True, False),
    ("B_UncertaintyRank_K16", "Uncertainty", 1, 16, True, True, False),
    ("B_ConflictRank_K16", "Conflict", 1, 16, True, True, False),
    ("B_StressRank_K16", "Stress", 1, 16, True, True, False),
    ("B_StressProbe_K16", "Stress", 1, 16, True, True, True),
)


def _int_percentile(sorted_vals: Sequence[int], num: int, den: int) -> int:
    if not sorted_vals:
        return 0
    return int(sorted_vals[(num * (len(sorted_vals) - 1)) // den])


def _run_stage6_cell(args: Tuple[int, int, Tuple[str, str, int, int, bool]]) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    seed, first_seed, (gname, sched, init_b, max_b, allow_sw) = args
    task = generate_online_drift_task_v2(seed)
    keep_replay = (seed in (first_seed, first_seed + 1)) and (gname in ("FixedPrincipal_Refit_K16", "Switch_Uniform_K1", "Switch_Stress_K16"))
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


def _run_stage5b_cell(args: Tuple[int, int, Tuple[str, str, int, int, bool, bool, bool]]) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    seed, first_seed, (gname, sched, init_b, max_b, allow_m, allow_g, act_probe) = args
    task = generate_stage5b_decoupled_v2(seed, max_symbols=140, max_queries=120)
    keep_replay = (seed == first_seed) and (gname in ("B_UniformRank_K16", "B_StressRank_K16", "B_StressProbe_K16"))
    res = run_isolated_phase1_1_learner(
        task,
        group_name=gname,
        scheduler=sched,
        init_buckets=init_b,
        max_buckets=max_b,
        allow_quotient_merge=allow_m,
        allow_structural_growth=allow_g,
        learner_seed=730001 + seed * 43,
        eval_seed=740001 + seed * 47,
        active_stress_probe=act_probe,
        include_replay_bundle=keep_replay,
    )
    trec = {"group_name": gname, "seed": seed, "stage_id": task.stage_id, "wall_time_us": res.wall_time_us}
    return res.deterministic_record, trec, res.replay_bundle


def _agg_stage6(cell: Sequence[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    n = len(cell)
    solved = sum(1 for r in cell if r["exact_match"] == 1)
    d2c = sorted(r["drift_to_commit_ticks"] for r in cell if r["drift_to_commit_ticks"] >= 0)
    prb = sorted(r["host_probes_used"] for r in cell)
    stor = sorted(r["host_storage_bytes"] for r in cell)
    pre_b_ok = sum(r["pre_B_cf_pairs_ok"] for r in cell)
    pre_b_tot = sum(r["pre_B_cf_pairs_total"] for r in cell)
    pre_d_ok = sum(r["pre_D_cf_pairs_ok"] for r in cell)
    pre_d_tot = sum(r["pre_D_cf_pairs_total"] for r in cell)
    post_c_ok = sum(r["post_C_cf_pairs_ok"] for r in cell)
    post_c_tot = sum(r["post_C_cf_pairs_total"] for r in cell)
    post_c_sc = sum(r["post_C_cf_step_correct"] for r in cell)
    post_c_st = sum(r["post_C_cf_step_total"] for r in cell)
    post_d_ok = sum(r["post_D_cf_pairs_ok"] for r in cell)
    post_d_tot = sum(r["post_D_cf_pairs_total"] for r in cell)
    indep_c = sum(r["post_all_indep_correct"] for r in cell)
    indep_t = sum(r["post_all_indep_total"] for r in cell)
    nz_s = sum(r["host_nonzero_stress_steps"] for r in cell)
    tot_s = sum(r["host_total_live_steps"] for r in cell)
    reasons: Dict[str, int] = {}
    for r in cell:
        reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1

    out = {
        "drift_repair_loss_total": sum(r["drift_repair_loss"] for r in cell),
        "drift_to_commit_ticks_max": d2c[-1] if d2c else -1,
        "drift_to_commit_ticks_median": _int_percentile(d2c, 1, 2) if d2c else -1,
        "failure_reasons": dict(sorted(reasons.items())),
        "first_post_commit_main_effective_ok_count": sum(1 for r in cell if r["first_post_commit_main_effective_ok"] == 1),
        "first_post_commit_old_ok_count": sum(1 for r in cell if r["first_post_commit_old_ok"] == 1),
        "host_nonzero_stress_permille": (1000 * nz_s) // max(1, tot_s),
        "in_flight_old_pkt_preserved_count": sum(r["in_flight_old_pkt_preserved"] for r in cell),
        "in_flight_old_principal_drained_count": sum(r["in_flight_old_principal_drained"] for r in cell),
        "learner_nonzero_stress_practice_total": sum(r["learner_nonzero_stress_practice_steps"] for r in cell),
        "learner_unknown_total": sum(r.get("learner_unknown_count", 0) for r in cell),
        "live_commits_committed_total": sum(r["live_commits_committed"] for r in cell),
        "live_commits_rejected_total": sum(r["live_commits_rejected"] for r in cell),
        "n_instances": n,
        "old_task_violations_total": sum(r["old_task_violations"] for r in cell),
        "post_C_cf_pair_acc_permille": (1000 * post_c_ok) // max(1, post_c_tot),
        "post_C_cf_step_acc_permille": (1000 * post_c_sc) // max(1, post_c_st),
        "post_D_cf_pair_acc_permille": (1000 * post_d_ok) // max(1, post_d_tot),
        "post_all_indep_acc_permille": (1000 * indep_c) // max(1, indep_t),
        "post_principal_exact_count": sum(r["post_principal_exact"] for r in cell),
        "post_steady_loss_total": sum(r["post_steady_loss"] for r in cell),
        "pre_B_cf_pair_acc_permille": (1000 * pre_b_ok) // max(1, pre_b_tot),
        "pre_D_cf_pair_acc_permille": (1000 * pre_d_ok) // max(1, pre_d_tot),
        "pre_principal_exact_count": sum(r["pre_principal_exact"] for r in cell),
        "probes_median": _int_percentile(prb, 1, 2),
        "solved_count": solved,
        "solved_permille": (1000 * solved) // max(1, n),
        "storage_bytes_median": _int_percentile(stor, 1, 2),
    }
    out.update(meta)
    return out


def _agg_stage5b(cell: Sequence[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    n = len(cell)
    solved = sum(1 for r in cell if r["exact_match"] == 1)
    syms = sorted(r["host_symbols_queried"] for r in cell)
    qs = sorted(r["host_queries_used"] for r in cell)
    stors = sorted(r["host_storage_bytes"] for r in cell)
    bkts = sorted(r["num_buckets_final"] for r in cell)
    tot_fc = sum(r["final_correct"] for r in cell)
    tot_ft = sum(r["final_total"] for r in cell)
    tot_pc = sum(r["prefix_correct"] for r in cell)
    tot_pt = sum(r["prefix_total"] for r in cell)
    tot_nz = sum(r["host_nonzero_stress_steps"] for r in cell)
    tot_ev = sum(r["host_total_eval_steps"] for r in cell)
    reasons: Dict[str, int] = {}
    for r in cell:
        reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
    out = {
        "buckets_median": _int_percentile(bkts, 1, 2),
        "failure_reasons": dict(sorted(reasons.items())),
        "final_acc_permille": (1000 * tot_fc) // max(1, tot_ft),
        "host_nonzero_stress_permille": (1000 * tot_nz) // max(1, tot_ev),
        "learner_merges_total": sum(r["learner_merge_count"] for r in cell),
        "learner_nonzero_stress_practice_total": sum(r["learner_nonzero_stress_practice_steps"] for r in cell),
        "learner_unknown_total": sum(r.get("learner_unknown_count", 0) for r in cell),
        "learner_splits_total": sum(r["learner_split_count"] for r in cell),
        "n_instances": n,
        "prefix_acc_permille": (1000 * tot_pc) // max(1, tot_pt),
        "queries_median": _int_percentile(qs, 1, 2),
        "solved_count": solved,
        "solved_permille": (1000 * solved) // max(1, n),
        "storage_bytes_median": _int_percentile(stors, 1, 2),
        "symbols_max": syms[-1] if syms else 0,
        "symbols_median": _int_percentile(syms, 1, 2),
    }
    out.update(meta)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Native CLUnity Benchmark Phase 1.2")
    parser.add_argument("--seed-offset", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)

    seed_list = [args.seed_offset + i for i in range(args.seeds)]
    jobs_s6 = [(s, seed_list[0], grp) for s in seed_list for grp in STAGE6_ARMS]
    jobs_s5b = [(s, seed_list[0], grp) for s in seed_list for grp in STAGE5B_ARMS]

    s6_recs: List[Dict[str, Any]] = []
    s5b_recs: List[Dict[str, Any]] = []
    time_recs: List[Dict[str, Any]] = []
    replays: List[Dict[str, Any]] = []

    if args.workers <= 1:
        for j in jobs_s6:
            d, t, rb = _run_stage6_cell(j)
            s6_recs.append(d)
            time_recs.append(t)
            if rb is not None:
                replays.append(rb)
        for j in jobs_s5b:
            d, t, rb = _run_stage5b_cell(j)
            s5b_recs.append(d)
            time_recs.append(t)
            if rb is not None:
                replays.append(rb)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for d, t, rb in pool.map(_run_stage6_cell, jobs_s6):
                s6_recs.append(d)
                time_recs.append(t)
                if rb is not None:
                    replays.append(rb)
            for d, t, rb in pool.map(_run_stage5b_cell, jobs_s5b):
                s5b_recs.append(d)
                time_recs.append(t)
                if rb is not None:
                    replays.append(rb)

    s6_recs.sort(key=lambda r: (r["group_name"], r["seed"]))
    s5b_recs.sort(key=lambda r: (r["group_name"], r["seed"]))
    time_recs.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))
    replays.sort(key=lambda r: (r["stage_id"], r["group_name"], r["seed"]))

    s6_aggs = [
        _agg_stage6(
            [r for r in s6_recs if r["group_name"] == gname],
            {"allow_post_init_switch": 1 if asw else 0, "group_name": gname, "init_buckets": ib, "max_buckets": mb, "scheduler": sc},
        )
        for gname, sc, ib, mb, asw in STAGE6_ARMS
    ]
    s5b_aggs = [
        _agg_stage5b(
            [r for r in s5b_recs if r["group_name"] == gname],
            {
                "active_stress_probe": 1 if ap else 0,
                "allow_growth": 1 if ag else 0,
                "allow_quotient_merge": 1 if am else 0,
                "group_name": gname,
                "max_buckets": mb,
                "scheduler": sc,
            },
        )
        for gname, sc, _ib, mb, am, ag, ap in STAGE5B_ARMS
    ]

    # Divergence stats across pure-ranking arms vs Switch schedulers
    rank_names = ("B_UniformRank_K16", "B_ResidualRank_K16", "B_UncertaintyRank_K16", "B_ConflictRank_K16", "B_StressRank_K16")
    s5b_div = sum(
        1
        for s in seed_list
        if len({r["host_probe_sequence_digest"] for r in s5b_recs if r["seed"] == s and r["group_name"] in rank_names}) >= 2
    )
    sw_names = ("Switch_Uniform_K1", "Switch_Residual_K16", "Switch_Uncertainty_K16", "Switch_Conflict_K16", "Switch_Stress_K16")
    s6_div = sum(
        1
        for s in seed_list
        if len({r["host_probe_sequence_digest"] for r in s6_recs if r["seed"] == s and r["group_name"] in sw_names}) >= 2
    )

    det_report = {
        "num_seeds": int(args.seeds),
        "scheduler_probe_divergence": {
            "stage5b_pure_ranking": {"seeds_with_divergent_probes": s5b_div, "total_seeds": len(seed_list)},
            "stage6_switch_arms": {"seeds_with_divergent_probes": s6_div, "total_seeds": len(seed_list)},
        },
        "seed_offset": int(args.seed_offset),
        "spec_version": "Native_CLUnity_Phase1_2_v2",
        "stage5b_aggregates": s5b_aggs,
        "stage5b_instances": s5b_recs,
        "stage6_aggregates": s6_aggs,
        "stage6_instances": s6_recs,
    }
    assert_no_floats(det_report)

    time_aggs: List[Dict[str, Any]] = []
    for st in ("stage6_online_principal_drift", "stage5b_decoupled_stress"):
        glist = [g[0] for g in (STAGE6_ARMS if st == "stage6_online_principal_drift" else STAGE5B_ARMS)]
        for gn in glist:
            ts = sorted(r["wall_time_us"] for r in time_recs if r["stage_id"] == st and r["group_name"] == gn)
            time_aggs.append({"group_name": gn, "stage_id": st, "wall_us_max": ts[-1] if ts else 0, "wall_us_median": _int_percentile(ts, 1, 2)})
    runtime_report = {
        "aggregates": time_aggs,
        "instances": time_recs,
        "num_seeds": int(args.seeds),
        "seed_offset": int(args.seed_offset),
        "spec_version": "Native_CLUnity_Phase1_2_RuntimeProfile_v2",
        "workers": int(args.workers),
    }
    assert_no_floats(runtime_report)

    replay_report = {
        "num_samples": len(replays),
        "samples": replays,
        "spec_version": "Native_CLUnity_Phase1_2_ReplaySample_v2",
    }
    assert_no_floats(replay_report)

    res_dir = ROOT_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    p_det = res_dir / "native_phase1_2_deterministic_metrics.json"
    p_rt = res_dir / "native_phase1_2_runtime_profile.json"
    p_rep = res_dir / "native_phase1_2_replay_sample.json"
    p_det.write_text(canonical_json_dumps(det_report) + "\n", encoding="utf-8")
    p_rt.write_text(canonical_json_dumps(runtime_report) + "\n", encoding="utf-8")
    p_rep.write_text(canonical_json_dumps(replay_report) + "\n", encoding="utf-8")

    print(
        f"NATIVE_PHASE1_2_OK=True | SEED_OFFSET={args.seed_offset} | SEEDS={args.seeds} | "
        f"S6_RUNS={len(s6_recs)} | S5B_RUNS={len(s5b_recs)} | "
        f"DET_SHA256={canonical_sha256(det_report)[:12]} | FLOATS=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
