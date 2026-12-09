"""Process-Isolated Host Harness for Native CLUnity Benchmark (Zero-Cheat Execution Barrier).

Spawns an isolated child worker subprocess (`worker.py`) in an empty temporary cwd with scrubbed
environment variables. The parent process owns the hidden ground-truth `NativeEnvTask`, meters every
episode query/symbol, enforces `max_queries` & `max_episode_len` strictly, receives back ONLY the
compiled `program_json + snapshot_json`, validates runtime-only load + Gate 4, generates held-out test
cases ONLY AFTER child termination, and evaluates accuracy.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List

from clunity_ref_v1.commit_engine import _verify_gate4_joint_structure_and_envelopes
from clunity_ref_v1.types_and_algebra import GraphProgram, LiveSnapshot, ResourceLedger, assert_no_floats

from .stage_generators import NativeEnvTask


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER_SCRIPT = REPO_ROOT / "native_clunity" / "learner" / "worker.py"


@dataclass(frozen=True)
class IsolationRunResult:
    deterministic_record: Dict[str, Any]
    wall_time_us: int


def run_isolated_episode_learner(
    task: NativeEnvTask,
    *,
    group_name: str,
    scheduler: str,
    max_buckets: int,
    allow_quotient_merge: bool,
    allow_structural_growth: bool,
    learner_seed: int,
    eval_seed: int,
    timeout_sec: int = 30,
) -> IsolationRunResult:
    """Runs one isolated subprocess learner session on `task` and evaluates submitted `GraphProgram`."""
    t_start_ns = time.perf_counter_ns()
    queries_used = 0
    symbols_queried = 0
    failure_reason = "OK"

    init_msg = {
        "cmd": "init",
        "allow_quotient_merge": 1 if allow_quotient_merge else 0,
        "allow_structural_growth": 1 if allow_structural_growth else 0,
        "group_name": group_name,
        "learner_seed": int(learner_seed),
        "max_buckets": int(max_buckets),
        "public_spec": task.public_spec(),
        "scheduler": scheduler,
    }

    minimal_env: Dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP"):
        if key in os.environ:
            minimal_env[key] = os.environ[key]

    prog_json: Any = None
    snap_json: Any = None
    revision_trace: List[Dict[str, Any]] = []
    internal_search_ops = 0
    learner_status = "ERROR"
    storage_bytes = 0

    with tempfile.TemporaryDirectory() as empty_cwd:
        proc = subprocess.Popen(
            [sys.executable, "-B", str(WORKER_SCRIPT), str(REPO_ROOT)],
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
                    failure_reason = "WORKER_EOF_WITHOUT_SUBMIT"
                    break
                msg = json.loads(line)
                cmd = msg.get("cmd")
                if cmd == "query_episode":
                    steps = msg.get("steps", [])
                    if queries_used >= task.max_queries:
                        resp = {
                            "cmd": "query_result",
                            "error": f"BUDGET_EXHAUSTED:{queries_used}/{task.max_queries}",
                            "ok": 0,
                        }
                        proc.stdin.write(json.dumps(resp) + "\n")
                        proc.stdin.flush()
                        continue
                    try:
                        outs = task.run_episode(steps)
                    except Exception as exc:
                        resp = {"cmd": "query_result", "error": str(exc), "ok": 0}
                        proc.stdin.write(json.dumps(resp) + "\n")
                        proc.stdin.flush()
                        continue
                    queries_used += 1
                    symbols_queried += len(steps)
                    resp = {
                        "cmd": "query_result",
                        "ok": 1,
                        "outputs": list(outs),
                        "queries_used": queries_used,
                        "queries_remaining": task.max_queries - queries_used,
                    }
                    proc.stdin.write(json.dumps(resp) + "\n")
                    proc.stdin.flush()
                elif cmd == "submit":
                    prog_json = msg["program_json"]
                    snap_json = msg["snapshot_json"]
                    revision_trace = list(msg.get("revision_trace", []))
                    internal_search_ops = int(msg.get("internal_search_ops", 0))
                    learner_status = str(msg.get("status", "SUBMITTED"))
                    break
                else:
                    failure_reason = f"UNKNOWN_WORKER_CMD:{cmd}"
                    break

            stderr_txt = proc.communicate(timeout=timeout_sec)[1]
            if proc.returncode != 0 and prog_json is None:
                failure_reason = f"WORKER_EXIT_{proc.returncode}:{stderr_txt.strip()[:240]}"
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
    num_nodes_final = 0
    gate4_ok = 0

    if prog_json is not None and snap_json is not None:
        try:
            assert_no_floats(prog_json)
            assert_no_floats(snap_json)
            prog_raw = json.dumps(prog_json, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            snap_raw = json.dumps(snap_json, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            storage_bytes = len(prog_raw) + len(snap_raw)

            gp = GraphProgram.from_json(prog_json)
            snap = LiveSnapshot.from_json(snap_json)
            if set(snap.bucket_map().keys()) != set(gp.node_ids()):
                raise ValueError("Snapshot keys mismatch GraphProgram node_ids")
            if max_buckets > 0 and len(gp.node_ids()) == 1:
                for nid in gp.node_ids():
                    if gp.node_program(nid).num_buckets > max_buckets:
                        raise ValueError(
                            f"Submitted buckets {gp.node_program(nid).num_buckets} exceed cap {max_buckets}"
                        )
            g4_ok, g4_msg = _verify_gate4_joint_structure_and_envelopes(gp, ResourceLedger())
            if not g4_ok:
                failure_reason = f"GATE4_REJECTED:{g4_msg}"
            else:
                gate4_ok = 1
                num_nodes_final = len(gp.node_ids())
                num_buckets_final = sum(gp.node_program(nid).num_buckets for nid in gp.node_ids())
                # Generate held-out test set AFTER child exit and run independent referee!
                eval_summary = task.evaluate_compiled(gp, snap, eval_seed=eval_seed)
                if eval_summary["exact_match"] == 1:
                    failure_reason = "SOLVED"
                else:
                    failure_reason = f"INACCURATE({learner_status})"
        except Exception as exc:
            failure_reason = f"VALIDATION_ERROR:{exc}"

    det_rec = {
        "exact_match": int(eval_summary["exact_match"]),
        "failure_reason": failure_reason,
        "final_correct": int(eval_summary["final_correct"]),
        "final_total": int(eval_summary["final_total"]),
        "gate4_ok": gate4_ok,
        "group_name": group_name,
        "internal_search_ops": int(internal_search_ops),
        "learner_status": learner_status,
        "num_buckets_final": num_buckets_final,
        "num_nodes_final": num_nodes_final,
        "prefix_correct": int(eval_summary["prefix_correct"]),
        "prefix_total": int(eval_summary["prefix_total"]),
        "queries_used": queries_used,
        "revision_count": len(revision_trace),
        "scheduler": scheduler,
        "seed": int(task.seed),
        "splits": eval_summary["splits"],
        "stage_id": task.stage_id,
        "storage_bytes": storage_bytes,
        "symbols_queried": symbols_queried,
    }
    return IsolationRunResult(deterministic_record=det_rec, wall_time_us=int(wall_time_us))
