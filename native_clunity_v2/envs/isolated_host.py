"""Minimal-Package Sandbox Isolation Host & Verifiable Audit Logger for Phase 1.1."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from clunity_ref_v2 import (
    Bipolar,
    ExternalFrameV2,
    GraphProgramV2,
    LiveSnapshotV2,
    MutableResourceLedgerV2,
    assert_no_floats,
    canonical_sha256,
)
from clunity_ref_v2.commit_engine import _verify_gate4_joint_structure

from .stage_generators_v2 import NativeEnvTaskV2

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class IsolationRunResultV2:
    deterministic_record: Dict[str, Any]
    wall_time_us: int
    replay_bundle: Optional[Dict[str, Any]] = None


def _stage_minimal_sandbox(sandbox_root: pathlib.Path) -> None:
    """Stages ONLY `clunity_ref_v2/{types_and_algebra,runtime}.py` & `native_clunity_v2/learner/`.

    `REPO_ROOT`, `envs/`, `experiments/`, `results/`, and `clunity_ref_v1/` do NOT exist in `sandbox_root`.
    """
    v2_dst = sandbox_root / "clunity_ref_v2"
    v2_dst.mkdir(parents=True, exist_ok=True)
    # Minimal __init__.py that does NOT import commit_engine/compiler/reviser or anything outside runtime/types
    (v2_dst / "__init__.py").write_text(
        '"""Sandboxed minimal runtime exports."""\n'
        "from .types_and_algebra import *  # noqa: F403\n"
        "from .runtime import *  # noqa: F403\n",
        encoding="utf-8",
    )
    v2_src = REPO_ROOT / "clunity_ref_v2"
    shutil.copy2(v2_src / "types_and_algebra.py", v2_dst / "types_and_algebra.py")
    shutil.copy2(v2_src / "runtime.py", v2_dst / "runtime.py")

    nc_dst = sandbox_root / "native_clunity_v2"
    nc_dst.mkdir(parents=True, exist_ok=True)
    (nc_dst / "__init__.py").write_text("", encoding="utf-8")

    lrn_dst = nc_dst / "learner"
    lrn_src = REPO_ROOT / "native_clunity_v2" / "learner"
    lrn_dst.mkdir(parents=True, exist_ok=True)
    for py_f in lrn_src.glob("*.py"):
        shutil.copy2(py_f, lrn_dst / py_f.name)


def run_isolated_phase1_1_learner(
    task: NativeEnvTaskV2,
    *,
    group_name: str,
    scheduler: str,
    max_buckets: int,
    allow_quotient_merge: bool,
    allow_structural_growth: bool,
    learner_seed: int,
    eval_seed: int,
    init_buckets: int = 1,
    active_stress_probe: bool = False,
    timeout_sec: int = 60,
    include_replay_bundle: bool = False,
) -> IsolationRunResultV2:
    """Spawns isolated `-I -B` worker inside minimal sandbox; host enforces domains & audits all metrics."""
    t_start_ns = time.perf_counter_ns()
    queries_used = 0
    symbols_queried = 0
    failure_reason = "OK"
    seen_query_points: Set[Any] = set()
    probe_sequence_log: List[Any] = []
    practice_transcript: List[Dict[str, Any]] = []

    init_msg = {
        "active_stress_probe": 1 if active_stress_probe else 0,
        "allow_quotient_merge": 1 if allow_quotient_merge else 0,
        "allow_structural_growth": 1 if allow_structural_growth else 0,
        "cmd": "init",
        "group_name": group_name,
        "init_buckets": int(init_buckets),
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
                        resp = {
                            "ok": False,
                            "error": "BUDGET_EXHAUSTED",
                            "queries_remaining": 0,
                            "symbols_remaining": (task.max_symbols - symbols_queried) if task.max_symbols is not None else None,
                        }
                    elif task.max_symbols is not None and (symbols_queried + len(steps) > task.max_symbols):
                        resp = {
                            "ok": False,
                            "error": "SYMBOL_BUDGET_EXHAUSTED",
                            "queries_remaining": task.max_queries - queries_used,
                            "symbols_remaining": task.max_symbols - symbols_queried,
                        }
                    else:
                        try:
                            outs, env_obs = task.run_episode_with_env(steps)
                            queries_used += 1
                            symbols_queried += len(steps)
                            probe_sequence_log.append(steps)
                            if len(practice_transcript) < 64:
                                practice_transcript.append({"outputs": list(outs), "steps": steps})
                            # Track queried input tuples for partial-table seen vs unseen split
                            if task.stateless_fn is not None and steps:
                                in_d = steps[-1].get("inputs", {})
                                ext_pnames = sorted(p.port_id for p in task.input_ports_spec if p.accepts_external)
                                qk = tuple(
                                    (pid, tuple(in_d[pid]) if isinstance(in_d[pid], (list, tuple)) else in_d[pid])
                                    for pid in ext_pnames
                                    if pid in in_d
                                )
                                seen_query_points.add(qk)
                            resp = {
                                "env_readings": list(env_obs),
                                "ok": True,
                                "outputs": list(outs),
                                "queries_remaining": task.max_queries - queries_used,
                                "symbols_remaining": (task.max_symbols - symbols_queried) if task.max_symbols is not None else None,
                            }
                        except Exception as exc:
                            resp = {
                                "ok": False,
                                "error": str(exc),
                                "queries_remaining": task.max_queries - queries_used,
                                "symbols_remaining": (task.max_symbols - symbols_queried) if task.max_symbols is not None else None,
                            }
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
        "host_nonzero_stress_steps": 0,
        "host_total_eval_steps": 0,
        "prefix_correct": 0,
        "prefix_total": 0,
        "splits": {},
    }
    num_buckets_final = 0
    gate4_ok = 0
    submitted_prog_digest = ""
    chosen_principal: Optional[str] = None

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
            chosen_principal = snap.focus_map().get("N0")
            if set(snap.bucket_map().keys()) != set(gp.node_ids()):
                raise ValueError("Snapshot node_buckets keys mismatch")
            if gp.node_program("N0").num_buckets > max_buckets:
                raise ValueError(f"Buckets {gp.node_program('N0').num_buckets} > cap {max_buckets}")

            ok4, msg4 = _verify_gate4_joint_structure(gp, snap.focus_map(), MutableResourceLedgerV2())
            if not ok4:
                failure_reason = f"GATE4_REJECTED:{msg4}"
            else:
                gate4_ok = 1
                num_buckets_final = gp.node_program("N0").num_buckets
                eval_summary = task.evaluate_compiled(
                    gp, snap, seen_query_points=seen_query_points, eval_seed=eval_seed
                )
                failure_reason = "SOLVED" if eval_summary["exact_match"] == 1 else f"INACCURATE({learner_status})"
        except Exception as exc:
            failure_reason = f"VALIDATION_ERROR:{exc}"

    probe_digest = canonical_sha256(probe_sequence_log)
    transcript_digest = canonical_sha256(practice_transcript)

    det_rec = {
        "chosen_principal": chosen_principal,
        "exact_match": int(eval_summary["exact_match"]),
        "failure_reason": failure_reason,
        "final_correct": int(eval_summary["final_correct"]),
        "final_total": int(eval_summary["final_total"]),
        "group_name": group_name,
        "host_gate4_ok": gate4_ok,
        "host_nonzero_stress_steps": int(eval_summary.get("host_nonzero_stress_steps", 0)),
        "host_practice_transcript_digest": transcript_digest,
        "host_probe_sequence_digest": probe_digest,
        "host_queries_used": queries_used,
        "host_storage_bytes": storage_bytes,
        "host_submitted_program_digest": submitted_prog_digest,
        "host_symbols_queried": symbols_queried,
        "host_total_eval_steps": int(eval_summary.get("host_total_eval_steps", 0)),
        "learner_edge_reassign_count": int(learner_telemetry.get("edge_reassign_count", 0)),
        "learner_merge_count": int(learner_telemetry.get("merge_count", 0)),
        "learner_nonzero_stress_practice_steps": int(learner_telemetry.get("nonzero_stress_practice_steps", 0)),
        "learner_principal_switch_count": int(learner_telemetry.get("principal_switch_count", 0)),
        "learner_reported_search_ops": int(learner_telemetry.get("reported_search_ops", 0)),
        "learner_resplit_after_merge_count": int(learner_telemetry.get("resplit_after_merge_count", 0)),
        "learner_split_count": int(learner_telemetry.get("split_count", 0)),
        "learner_status": learner_status,
        "learner_unknown_count": int(learner_telemetry.get("unknown_count", 0)),
        "num_buckets_final": num_buckets_final,
        "prefix_correct": int(eval_summary["prefix_correct"]),
        "prefix_total": int(eval_summary["prefix_total"]),
        "scheduler": scheduler,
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
