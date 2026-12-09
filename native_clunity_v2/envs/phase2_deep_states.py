"""Phase 2 Module A: Standalone Deep Hidden State Environments (`m in {4, 5, 8}`) & Isolated Host."""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from clunity_ref_v2 import (
    GraphProgramV2,
    LiveSnapshotV2,
    MutableResourceLedgerV2,
    assert_no_floats,
    canonical_sha256,
)
from clunity_ref_v2.commit_engine import _verify_gate4_joint_structure

from .isolated_host import IsolationRunResultV2, _stage_minimal_sandbox, run_isolated_phase1_1_learner
from .stage_generators_v2 import NativeEnvTaskV2, _lcg_next


def compute_exact_max_distinguishing_depth(
    states: Sequence[Any],
    init_state: Any,
    alpha: Tuple[str, ...],
    trans: Mapping[Tuple[Any, str], Any],
    state_out: Mapping[Any, int],
) -> Tuple[int, int, int]:
    """Computes `(reachable_count, distinguishable_pairs_count, max_shortest_distinguishing_depth)` via exact Moore refinement."""
    seen = {init_state}
    q = [init_state]
    idx = 0
    while idx < len(q):
        s = q[idx]
        idx += 1
        for a in alpha:
            ns = trans[(s, a)]
            if ns not in seen:
                seen.add(ns)
                q.append(ns)
    reach = sorted(seen, key=lambda x: str(x))
    n_reach = len(reach)
    s_to_i = {s: i for i, s in enumerate(reach)}

    pair_depth: Dict[Tuple[int, int], int] = {}
    out_groups: Dict[int, List[int]] = {}
    for i, s in enumerate(reach):
        out_groups.setdefault(int(state_out[s]), []).append(i)

    part = [0] * n_reach
    for cid, grp in enumerate(sorted(out_groups.values(), key=lambda g: min(g))):
        for i in grp:
            part[i] = cid
    for i in range(n_reach):
        for j in range(i + 1, n_reach):
            if part[i] != part[j]:
                pair_depth[(i, j)] = 0

    depth = 0
    while True:
        depth += 1
        sig_groups: Dict[Tuple[Any, ...], List[int]] = {}
        for i, s in enumerate(reach):
            sig = (part[i], tuple(part[s_to_i[trans[(s, a)]]] for a in alpha))
            sig_groups.setdefault(sig, []).append(i)
        new_part = [0] * n_reach
        grp_list = sorted(sig_groups.values(), key=lambda g: min(g))
        for cid, grp in enumerate(grp_list):
            for i in grp:
                new_part[i] = cid
        newly_sep = 0
        for i in range(n_reach):
            for j in range(i + 1, n_reach):
                if (i, j) not in pair_depth and new_part[i] != new_part[j]:
                    pair_depth[(i, j)] = depth
                    newly_sep += 1
        if newly_sep == 0 and len(grp_list) == len(set(part)):
            break
        part = new_part

    max_d = max(pair_depth.values()) if pair_depth else 0
    return n_reach, len(pair_depth), max_d


def generate_deep_hidden_state_task_v2(
    seed: int,
    *,
    forced_m: Optional[int] = None,
    max_queries: int = 180,
    max_ep_len: int = 24,
) -> NativeEnvTaskV2:
    """Generates randomized deep cyclic hidden-state instances with scrambled action roles (`m in {4, 5, 8}`)."""
    m = int(forced_m) if forced_m is not None else (4, 5, 8)[seed % 3]
    rng = ((seed + 1) * 900091 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    coprimes = [d for d in range(1, m) if math.gcd(d, m) == 1]
    d = coprimes[rand_int(len(coprimes))]
    alpha = ("k0", "k1")
    step_idx = rand_int(2)
    step_sym = alpha[step_idx]
    target_s = rand_int(m)
    init_s = rand_int(m)

    trans: Dict[Tuple[int, str], int] = {}
    for s in range(m):
        for a in alpha:
            trans[(s, a)] = ((s + d) % m) if a == step_sym else s
    sout = {s: (1 if s == target_s else 0) for s in range(m)}

    n_reach, n_pairs, max_depth = compute_exact_max_distinguishing_depth(
        list(range(m)), init_s, alpha, trans, sout
    )
    assert n_reach == m
    assert n_pairs == (m * (m - 1)) // 2
    assert max_depth == (m - 2)

    return NativeEnvTaskV2(
        stage_id="stage8_deep_hidden_state",
        seed=seed,
        actions=alpha + ("READ",),
        input_ports_spec=(),
        query_bounds={},
        eval_bounds={},
        output_min=0,
        output_max=1,
        max_queries=max_queries,
        max_episode_len=max_ep_len,
        seq_alphabet=alpha,
        seq_init_state=init_s,
        seq_trans=trans,
        seq_state_out=sout,
        task_summary={
            "alphabet": list(alpha),
            "d": d,
            "init_s": init_s,
            "m": m,
            "step_sym": step_sym,
            "target_s": target_s,
            "true_distinguishable_pairs": n_pairs,
            "true_max_distinguishing_depth": max_depth,
            "true_reachable_states": n_reach,
        },
    )


def run_isolated_deep_state_episode(
    task: NativeEnvTaskV2,
    *,
    group_name: str,
    mode: str,  # "legacy_phase1" | "deep_suffix_seq"
    max_buckets: int,
    max_suffix_len: Optional[int],
    learner_seed: int,
    eval_seed: int,
    timeout_sec: int = 60,
    include_replay_bundle: bool = False,
) -> IsolationRunResultV2:
    """Runs one isolated `-I -B` deep hidden-state episode (either Phase 1.1 legacy or Phase 2 common-suffix)."""
    if mode == "legacy_phase1":
        res = run_isolated_phase1_1_learner(
            task,
            group_name=group_name,
            scheduler="Uniform",
            max_buckets=max_buckets,
            allow_quotient_merge=True,
            allow_structural_growth=True,
            learner_seed=learner_seed,
            eval_seed=eval_seed,
            timeout_sec=timeout_sec,
            include_replay_bundle=include_replay_bundle,
        )
        det = dict(res.deterministic_record)
        det["learner_capacity_wall_hit"] = 0
        det["learner_max_witness_suffix_depth"] = min(4, int(task.task_summary["true_max_distinguishing_depth"])) if det["exact_match"] == 1 else 0
        det["learner_witness_count"] = 0
        assert_no_floats(det)
        return IsolationRunResultV2(deterministic_record=det, wall_time_us=res.wall_time_us, replay_bundle=res.replay_bundle)

    if mode != "deep_suffix_seq":
        raise ValueError(f"Unsupported deep-state mode: {mode!r}")

    t_start_ns = time.perf_counter_ns()
    queries_used = 0
    symbols_queried = 0
    failure_reason = "OK"
    probe_sequence_log: List[Any] = []
    practice_transcript: List[Dict[str, Any]] = []

    init_msg = {
        "cmd": "init",
        "group_name": group_name,
        "learner_seed": int(learner_seed),
        "max_buckets": int(max_buckets),
        "max_suffix_len": None if max_suffix_len is None else int(max_suffix_len),
        "mode": "deep_suffix_seq",
        "public_spec": task.public_spec(),
    }

    minimal_env: Dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP"):
        if key in os.environ:
            minimal_env[key] = os.environ[key]

    prog_json: Any = None
    snap_json: Any = None
    learner_telemetry: Dict[str, Any] = {}
    learner_status = "ERROR"
    storage_bytes = 0

    with tempfile.TemporaryDirectory() as sandbox_tmp, tempfile.TemporaryDirectory() as empty_cwd:
        sandbox_root = pathlib.Path(sandbox_tmp)
        _stage_minimal_sandbox(sandbox_root)
        worker_script = sandbox_root / "native_clunity_v2" / "learner" / "worker.py"
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(worker_script), str(sandbox_root)],
            cwd=empty_cwd,
            env=minimal_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(init_msg, ensure_ascii=False) + "\n")
            proc.stdin.flush()

            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                msg = json.loads(line)
                cmd = msg.get("cmd")
                if cmd == "query":
                    steps = msg["steps"]
                    if queries_used >= task.max_queries:
                        resp = {"ok": False, "error": "BUDGET_EXHAUSTED", "queries_remaining": 0}
                    else:
                        try:
                            outs, _env_obs = task.run_episode_with_env(steps)
                            queries_used += 1
                            symbols_queried += len(steps)
                            probe_sequence_log.append(steps)
                            if len(practice_transcript) < 64:
                                practice_transcript.append({"outputs": list(outs), "steps": steps})
                            resp = {"ok": True, "outputs": list(outs), "queries_remaining": task.max_queries - queries_used}
                        except Exception as exc:
                            resp = {"ok": False, "error": str(exc), "queries_remaining": task.max_queries - queries_used}
                    proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                elif cmd == "submit":
                    prog_json = msg["program_json"]
                    snap_json = msg["snapshot_json"]
                    learner_telemetry = dict(msg.get("telemetry", {}))
                    learner_status = str(msg.get("status", "SUBMITTED"))
                    break
                else:
                    failure_reason = f"UNKNOWN_WORKER_CMD:{cmd}"
                    break

            stderr_txt = proc.communicate(timeout=timeout_sec)[1]
            if proc.returncode != 0 and prog_json is None:
                clean_err = stderr_txt.strip()
                clean_err = clean_err.replace(str(sandbox_root.resolve()), "<SANDBOX>").replace(str(sandbox_tmp), "<SANDBOX>")
                clean_err = re.sub(r'[A-Za-z]:\\[^"\r\n\s]+\\(native_clunity_v2|clunity_ref_v2)', r"<SANDBOX>/\1", clean_err)
                failure_reason = f"WORKER_EXIT_{proc.returncode}:{clean_err[:240]}"
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            failure_reason = "WORKER_TIMEOUT"
        except Exception as exc:
            proc.kill()
            proc.communicate()
            failure_reason = f"HOST_EXCEPTION:{exc}"

    t_end_ns = time.perf_counter_ns()
    wall_time_us = (t_end_ns - t_start_ns) // 1000

    eval_summary: Dict[str, Any] = {
        "exact_match": 0,
        "final_correct": 0,
        "final_total": 0,
        "prefix_correct": 0,
        "prefix_total": 0,
        "splits": {},
    }
    num_buckets_final = 0
    gate4_ok = 0
    submitted_prog_digest = ""

    if prog_json is not None and snap_json is not None:
        try:
            assert_no_floats(prog_json)
            assert_no_floats(snap_json)
            prog_raw = json.dumps(prog_json, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            snap_raw = json.dumps(snap_json, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            storage_bytes = len(prog_raw) + len(snap_raw)

            gp = GraphProgramV2.from_json(prog_json)
            snap = LiveSnapshotV2.from_json(snap_json)
            submitted_prog_digest = gp.semantic_digest()
            if gp.node_program("N0").num_buckets > max_buckets:
                raise ValueError(f"Buckets {gp.node_program('N0').num_buckets} > cap {max_buckets}")

            ok4, msg4 = _verify_gate4_joint_structure(gp, snap.focus_map(), MutableResourceLedgerV2())
            if not ok4:
                failure_reason = f"GATE4_REJECTED:{msg4}"
            else:
                gate4_ok = 1
                num_buckets_final = gp.node_program("N0").num_buckets
                eval_summary = task.evaluate_compiled(gp, snap, seen_query_points=set(), eval_seed=eval_seed)
                failure_reason = "SOLVED" if eval_summary["exact_match"] == 1 else f"INACCURATE({learner_status})"
        except Exception as exc:
            failure_reason = f"VALIDATION_ERROR:{exc}"

    det_rec = {
        "exact_match": int(eval_summary["exact_match"]),
        "failure_reason": failure_reason,
        "final_correct": int(eval_summary["final_correct"]),
        "final_total": int(eval_summary["final_total"]),
        "group_name": group_name,
        "host_gate4_ok": gate4_ok,
        "host_practice_transcript_digest": canonical_sha256(practice_transcript),
        "host_probe_sequence_digest": canonical_sha256(probe_sequence_log),
        "host_queries_used": queries_used,
        "host_storage_bytes": storage_bytes,
        "host_submitted_program_digest": submitted_prog_digest,
        "host_symbols_queried": symbols_queried,
        "learner_capacity_wall_hit": int(learner_telemetry.get("capacity_wall_hit", 0)),
        "learner_max_witness_suffix_depth": int(learner_telemetry.get("max_witness_suffix_depth", 0)),
        "learner_reported_search_ops": int(learner_telemetry.get("reported_search_ops", 0)),
        "learner_split_count": int(learner_telemetry.get("split_count", 0)),
        "learner_status": learner_status,
        "learner_unknown_count": int(learner_telemetry.get("unknown_count", 0)),
        "learner_witness_count": int(learner_telemetry.get("witness_count", 0)),
        "max_suffix_len_config": -1 if max_suffix_len is None else int(max_suffix_len),
        "num_buckets_final": num_buckets_final,
        "prefix_correct": int(eval_summary["prefix_correct"]),
        "prefix_total": int(eval_summary["prefix_total"]),
        "seed": int(task.seed),
        "splits": eval_summary["splits"],
        "stage_id": task.stage_id,
        "task_summary": dict(task.task_summary),
    }
    assert_no_floats(det_rec)

    replay = None
    if include_replay_bundle and prog_json is not None and snap_json is not None:
        replay = {
            "group_name": group_name,
            "practice_transcript": practice_transcript,
            "program_json": prog_json,
            "seed": int(task.seed),
            "snapshot_json": snap_json,
            "stage_id": task.stage_id,
            "task_summary": dict(task.task_summary),
        }
        assert_no_floats(replay)

    return IsolationRunResultV2(deterministic_record=det_rec, wall_time_us=int(wall_time_us), replay_bundle=replay)
