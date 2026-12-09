"""Isolated Native CLUnity Child Worker Subprocess (Zero External Learning Algorithms, Zero Task Hints)."""

from __future__ import annotations

import json
import pathlib
import sys
import types as _py_types
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Ensure ONLY repo_root CLUnity core runtime (`types_and_algebra`, `runtime`) & `native_clunity.learner`
# are loaded by pre-registering namespace stubs instead of running package `__init__.py` side-effects!
if len(sys.argv) > 1:
    _repo_path = pathlib.Path(sys.argv[1]).resolve()
    _repo_root = str(_repo_path)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    if "clunity_ref_v1" not in sys.modules:
        _cl_pkg = _py_types.ModuleType("clunity_ref_v1")
        _cl_pkg.__path__ = [str(_repo_path / "clunity_ref_v1")]
        sys.modules["clunity_ref_v1"] = _cl_pkg
    if "native_clunity" not in sys.modules:
        _nc_pkg = _py_types.ModuleType("native_clunity")
        _nc_pkg.__path__ = [str(_repo_path / "native_clunity")]
        sys.modules["native_clunity"] = _nc_pkg

from clunity_ref_v1.types_and_algebra import (
    Binding,
    FieldRoute,
    GraphProgram,
    LiveSnapshot,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    TransitionEntry,
    make_initial_snapshot,
)
from native_clunity.learner.evidence_ledger import ObservedEpisode, VersionedEvidenceSnapshot, recompute_versioned_evidence
from native_clunity.learner.frozen_spec import lcg_next
from native_clunity.learner.r1_local_fit import signed_to_bipolar
from native_clunity.learner.r2_causal_revision import (
    apply_r1_to_active_buckets,
    try_r2_input_condition_split,
    try_r2_sequential_revision,
)


def _assert_zero_leak_imports() -> None:
    forbidden = (
        "native_clunity.envs",
        "clunity_ref_v1.blackbox_learner",
        "clunity_ref_v1.compiler",
        "clunity_ref_v1.reviser",
        "clunity_ref_v1.blind_diagnosis",
        "torch",
        "sklearn",
        "scipy",
    )
    for mod in forbidden:
        if mod in sys.modules:
            raise RuntimeError(f"FORBIDDEN_LEAK_IMPORT:{mod}")


def _build_initial_gp(
    *,
    actions: Tuple[str, ...],
    port_specs: Tuple[PortSpec, ...],
    out_min: int,
    out_max: int,
    num_buckets: int,
    capacity_limit: int,
) -> GraphProgram:
    t_entries = tuple(TransitionEntry(q, a, (), q) for q in range(num_buckets) for a in actions)
    d = len(port_specs)
    prog = NodeProgram(
        program_id="prog_native_N0",
        version=1,
        num_buckets=num_buckets,
        capacity_limit=capacity_limit,
        init_bucket=0,
        actions=actions,
        input_ports=port_specs,
        bias=tuple(signed_to_bipolar(0) for _ in range(num_buckets)),
        weights=tuple(tuple(signed_to_bipolar(0) for _ in range(d)) for _ in range(num_buckets)),
        input_conds=(),
        transitions=t_entries,
        output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=16),),
    )
    return GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(prog,),
        node_to_program=(("N0", "prog_native_N0"),),
        bindings=(("N0", Binding("N0", "OUT", "main", (FieldRoute("out", "out"),), delay=0)),),
        receivers=(ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=out_min, max_val=out_max, bit_width=16),)),),
    )


def _rank_buckets_by_scheduler(
    scheduler: str,
    ev: VersionedEvidenceSnapshot,
    active_buckets: Sequence[int],
    rng_state: int,
    tick_counter: int,
) -> Tuple[List[int], int]:
    """Single switch selecting bucket priority across 5 schedulers (with 20% low-priority exploration floor)."""
    if not active_buckets:
        return [0], rng_state
    # 20% exploration floor every 5th round so high-stress/conflict never starves low-stress buckets!
    effective = "Uniform" if (tick_counter % 5 == 4) else scheduler

    if effective == "Uniform":
        ordered = sorted(active_buckets, key=lambda q: (ev.visit_count.get(q, 0), q))
        return ordered, rng_state
    if effective == "Residual":
        ordered = sorted(active_buckets, key=lambda q: (-ev.residual_count.get(q, 0), ev.visit_count.get(q, 0), q))
        return ordered, rng_state
    if effective == "Uncertainty":
        ordered = sorted(active_buckets, key=lambda q: (ev.visit_count.get(q, 0), -ev.residual_count.get(q, 0), q))
        return ordered, rng_state
    if effective == "Conflict":
        ordered = sorted(
            active_buckets,
            key=lambda q: (-ev.conflict_count.get(q, 0), -ev.residual_count.get(q, 0), ev.visit_count.get(q, 0), q),
        )
        return ordered, rng_state
    if effective == "Stress":
        ordered = sorted(
            active_buckets,
            key=lambda q: (-ev.max_fwd_stress.get(q, 0), -ev.sum_fwd_stress.get(q, 0), ev.visit_count.get(q, 0), q),
        )
        return ordered, rng_state
    raise ValueError(f"Unknown scheduler: {scheduler!r}")


def _rank_edges_by_scheduler(
    scheduler: str,
    ev: VersionedEvidenceSnapshot,
    active_buckets: Sequence[int],
    alpha: Tuple[str, ...],
    tick_counter: int,
) -> List[Tuple[int, str]]:
    effective = "Uniform" if (tick_counter % 5 == 4) else scheduler
    edges = [(q, a) for q in active_buckets for a in alpha]
    if effective == "Uniform":
        return sorted(edges, key=lambda qa: (ev.edge_visit_count.get(qa, 0), qa[0], qa[1]))
    if effective == "Uncertainty":
        return sorted(edges, key=lambda qa: (ev.edge_visit_count.get(qa, 0), -ev.residual_count.get(qa[0], 0), qa[0], qa[1]))
    if effective == "Residual":
        return sorted(edges, key=lambda qa: (-ev.residual_count.get(qa[0], 0), ev.edge_visit_count.get(qa, 0), qa[0], qa[1]))
    if effective == "Conflict":
        return sorted(edges, key=lambda qa: (-ev.conflict_count.get(qa[0], 0), ev.edge_visit_count.get(qa, 0), qa[0], qa[1]))
    if effective == "Stress":
        return sorted(edges, key=lambda qa: (-ev.max_fwd_stress.get(qa[0], 0), ev.edge_visit_count.get(qa, 0), qa[0], qa[1]))
    raise ValueError(f"Unknown scheduler: {scheduler!r}")


def main() -> int:
    _assert_zero_leak_imports()
    init_line = sys.stdin.readline()
    if not init_line:
        return 1
    cfg = json.loads(init_line)
    assert cfg["cmd"] == "init"

    group_name: str = str(cfg["group_name"])
    scheduler: str = str(cfg["scheduler"])
    max_buckets: int = int(cfg["max_buckets"])
    allow_quotient_merge: bool = int(cfg["allow_quotient_merge"]) != 0
    allow_structural_growth: bool = int(cfg["allow_structural_growth"]) != 0
    rng = (int(cfg["learner_seed"]) * 6364136223846793005 + 1) & ((1 << 64) - 1)

    pspec = cfg["public_spec"]
    actions = tuple(str(a) for a in pspec["actions"])
    alpha = tuple(a for a in actions if a != "READ")
    in_ports = tuple(PortSpec.from_json(p) for p in pspec["input_ports"])
    port_names = tuple(p.port_id for p in in_ports)
    q_bounds: Dict[str, Tuple[int, int]] = {
        str(k): (int(v[0]), int(v[1])) for k, v in pspec["query_bounds"].items()
    }
    out_min = int(pspec["output_domain"]["min_val"])
    out_max = int(pspec["output_domain"]["max_val"])
    max_queries = int(pspec["max_queries"])
    max_ep_len = int(pspec["max_episode_len"])
    is_stateless = len(port_names) > 0

    init_num_b = 1 if allow_structural_growth else max_buckets
    gp = _build_initial_gp(
        actions=actions,
        port_specs=in_ports,
        out_min=out_min,
        out_max=out_max,
        num_buckets=init_num_b,
        capacity_limit=max_buckets,
    )
    active_buckets: List[int] = [0]
    episodes: List[ObservedEpisode] = []
    seen_ep_keys: Set[Tuple[Tuple[str, Tuple[Tuple[str, int], ...]], ...]] = set()
    revision_trace: List[Dict[str, Any]] = []
    internal_search_ops = 0
    proven_distinct: Set[Tuple[int, int]] = set()
    queries_remaining = max_queries
    ep_cache: Dict[Tuple[Tuple[str, Tuple[Tuple[str, int], ...]], ...], Tuple[int, ...]] = {}

    def query_env(steps: Sequence[Tuple[str, Tuple[Tuple[str, int], ...]]]) -> Optional[Tuple[int, ...]]:
        nonlocal queries_remaining
        key = tuple(steps)
        if key in ep_cache:
            return ep_cache[key]
        if queries_remaining <= 0 or len(steps) > max_ep_len:
            return None
        payload = {
            "cmd": "query_episode",
            "steps": [{"action": a, "inputs": dict(inp)} for a, inp in steps],
        }
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        resp_line = sys.stdin.readline()
        if not resp_line:
            queries_remaining = 0
            return None
        resp = json.loads(resp_line)
        if int(resp.get("ok", 0)) != 1:
            queries_remaining = 0
            return None
        queries_remaining = int(resp["queries_remaining"])
        outs = tuple(int(x) for x in resp["outputs"])
        ep_cache[key] = outs
        if key not in seen_ep_keys:
            seen_ep_keys.add(key)
            episodes.append(ObservedEpisode(steps=key, outputs=outs))
        return outs

    def query_seq_probe(prefix: Tuple[str, ...]) -> Optional[Tuple[int, ...]]:
        # Includes final READ so we get output AFTER executing `prefix`!
        steps = tuple((sym, ()) for sym in prefix) + (("READ", ()),)
        if len(steps) > max_ep_len:
            return None
        return query_env(steps)

    status = "CONVERGED"
    if is_stateless:
        # ---- Stateless Native Loop: sample query points in domain -> R1 -> R2 input split if residuals ----
        def sample_x_dict() -> Dict[str, int]:
            nonlocal rng
            d_x: Dict[str, int] = {}
            for pid in port_names:
                lo, hi = q_bounds[pid]
                rng = lcg_next(rng)
                d_x[pid] = lo + ((rng >> 16) % (hi - lo + 1))
            return d_x

        # Systematic initial corner/axis grid sample up to budget (max 32 initial queries)
        grid_sizes = [q_bounds[p][1] - q_bounds[p][0] + 1 for p in port_names]
        total_grid = 1
        for gs in grid_sizes:
            total_grid *= gs
        init_points: List[Tuple[Tuple[str, int], ...]] = []
        if total_grid <= max_queries:
            import itertools

            for vals in itertools.product(*(range(q_bounds[p][0], q_bounds[p][1] + 1) for p in port_names)):
                init_points.append(tuple(zip(port_names, vals)))
        else:
            for _ in range(min(24, max_queries)):
                d_x = sample_x_dict()
                init_points.append(tuple(sorted(d_x.items())))

        for xp in init_points:
            if queries_remaining <= 0:
                break
            query_env((("STEP", xp), ("READ", xp)))

        # Fit & revise loop
        gp, ev, sops = apply_r1_to_active_buckets(
            gp, episodes, is_stateless=True, port_names=port_names, out_min=out_min, out_max=out_max
        )
        internal_search_ops += sops
        revision_trace.append({"op": "R1_FIT", "ver": gp.graph_version, "residuals": ev.total_residuals})

        if ev.total_residuals > 0 and max_buckets >= 3 and (allow_structural_growth or max_buckets >= 3):
            cand_gp, desc, sops_r2 = try_r2_input_condition_split(
                gp,
                episodes,
                active_limit=max_buckets,
                allow_growth=allow_structural_growth,
                port_names=port_names,
                out_min=out_min,
                out_max=out_max,
            )
            internal_search_ops += sops_r2
            if cand_gp is not None:
                gp = cand_gp
                ev = recompute_versioned_evidence(gp, episodes, is_stateless=True)
                revision_trace.append({"op": "R2_INPUT_SPLIT", "desc": desc, "ver": gp.graph_version, "residuals": ev.total_residuals})
        status = "CONVERGED" if ev.total_residuals == 0 else "RESIDUAL_REMAINS"
    else:
        # ---- Sequential Native Loop: Practice Episodes (scheduler-guided) <-> R1 & R2 Revisions ----
        # First query root + 1-step extensions so initial evidence exists
        query_seq_probe(())
        for a in alpha:
            if queries_remaining > 0:
                query_seq_probe((a,))
        gp, ev, sops0 = apply_r1_to_active_buckets(
            gp, episodes, is_stateless=False, port_names=(), out_min=out_min, out_max=out_max
        )
        internal_search_ops += sops0

        tick_counter = 0
        stalled_rounds = 0
        max_rounds = 240
        last_round_revised = True
        while queries_remaining > 0 and tick_counter < max_rounds:
            tick_counter += 1
            before_eps = len(episodes)
            # Pick batch of 4 practice episodes guided strictly by scheduler (with 20% uniform floor!)
            ranked_edges = _rank_edges_by_scheduler(scheduler, ev, active_buckets, alpha, tick_counter)
            batch_probed = 0
            for q_src, a_edge in ranked_edges:
                if batch_probed >= 4 or queries_remaining <= 0:
                    break
                if q_src not in ev.access_prefix_by_bucket:
                    continue
                base_pref = ev.access_prefix_by_bucket[q_src]
                # Try direct edge `base_pref + (a_edge,)` AND one uncached short suffix probe `1..3` steps
                cand1 = base_pref + (a_edge,)
                steps1 = tuple((s, ()) for s in cand1) + (("READ", ()),)
                if steps1 not in ep_cache and len(cand1) + 1 <= max_ep_len:
                    before_call = len(episodes)
                    query_seq_probe(cand1)
                    if len(episodes) > before_call:
                        batch_probed += 1
                else:
                    for _ in range(3):
                        rng = lcg_next(rng)
                        suf_len = 1 + ((rng >> 16) % 3)
                        suf = []
                        for _ in range(suf_len):
                            rng = lcg_next(rng)
                            suf.append(alpha[(rng >> 16) % len(alpha)])
                        cand2 = base_pref + (a_edge,) + tuple(suf)
                        steps2 = tuple((s, ()) for s in cand2) + (("READ", ()),)
                        if steps2 not in ep_cache and len(cand2) + 1 <= max_ep_len:
                            before_call = len(episodes)
                            res_q = query_seq_probe(cand2)
                            if res_q is None:
                                break
                            if len(episodes) > before_call:
                                batch_probed += 1
                            break
            if batch_probed == 0 and queries_remaining > 0:
                # Try up to 16 LCG draws to find up to 4 genuinely uncached walks (wlen 1..min(14, max_ep_len-1))
                max_w = max(1, min(14, max_ep_len - 1))
                for _ in range(16):
                    if batch_probed >= 4 or queries_remaining <= 0:
                        break
                    rng = lcg_next(rng)
                    wlen = 1 + ((rng >> 16) % max_w)
                    rw_list = []
                    for _ in range(wlen):
                        rng = lcg_next(rng)
                        rw_list.append(alpha[(rng >> 16) % len(alpha)])
                    rw = tuple(rw_list)
                    steps_rw = tuple((s, ()) for s in rw) + (("READ", ()),)
                    if steps_rw in ep_cache:
                        continue
                    before_call = len(episodes)
                    if query_seq_probe(rw) is None:
                        break
                    if len(episodes) > before_call:
                        batch_probed += 1

            if len(episodes) == before_eps and not last_round_revised:
                stalled_rounds += 1
                if stalled_rounds >= 4:
                    break
                continue

            # Re-evaluate all episodes & fit/revise!
            gp, ev, sops_r1 = apply_r1_to_active_buckets(
                gp, episodes, is_stateless=False, port_names=(), out_min=out_min, out_max=out_max
            )
            internal_search_ops += sops_r1

            revised = False
            while ev.total_conflicts > 0 or ev.total_residuals > 0:
                pri_buckets, rng = _rank_buckets_by_scheduler(scheduler, ev, active_buckets, rng, tick_counter)
                cand_gp, desc, sops_r2, new_dist = try_r2_sequential_revision(
                    gp,
                    episodes,
                    active_buckets=active_buckets,
                    max_buckets=max_buckets,
                    allow_growth=allow_structural_growth,
                    allow_quotient_merge=allow_quotient_merge,
                    proven_distinct=proven_distinct,
                    query_probe_fn=query_seq_probe,
                    priority_bucket_order=pri_buckets,
                    out_min=out_min,
                    out_max=out_max,
                )
                internal_search_ops += sops_r2
                proven_distinct = new_dist
                if cand_gp is None:
                    if not revision_trace or revision_trace[-1].get("op") != "UNKNOWN" or revision_trace[-1].get("ver") != gp.graph_version:
                        revision_trace.append({"op": "UNKNOWN", "reason": desc, "ver": gp.graph_version})
                    break
                gp = cand_gp
                revised = True
                ev = recompute_versioned_evidence(gp, episodes, is_stateless=False)
                revision_trace.append(
                    {
                        "op": "R2_SEQ",
                        "desc": desc,
                        "ver": gp.graph_version,
                        "conflicts": ev.total_conflicts,
                        "residuals": ev.total_residuals,
                    }
                )
                if len(revision_trace) >= 80:
                    break

            # Try tentative quotient merge ONLY in B when clean & >= 3 active buckets
            if allow_quotient_merge and ev.total_conflicts == 0 and ev.total_residuals == 0 and len(active_buckets) >= 3:
                pri_buckets, rng = _rank_buckets_by_scheduler(scheduler, ev, active_buckets, rng, tick_counter)
                cand_gp_m, desc_m, sops_m, new_dist = try_r2_sequential_revision(
                    gp,
                    episodes,
                    active_buckets=active_buckets,
                    max_buckets=max_buckets,
                    allow_growth=allow_structural_growth,
                    allow_quotient_merge=True,
                    proven_distinct=proven_distinct,
                    query_probe_fn=query_seq_probe,
                    priority_bucket_order=pri_buckets,
                    out_min=out_min,
                    out_max=out_max,
                )
                internal_search_ops += sops_m
                proven_distinct = new_dist
                if cand_gp_m is not None:
                    gp = cand_gp_m
                    revised = True
                    ev = recompute_versioned_evidence(gp, episodes, is_stateless=False)
                    revision_trace.append({"op": "R2_MERGE", "desc": desc_m, "ver": gp.graph_version})

            last_round_revised = revised
            if not revised and ev.total_conflicts == 0 and ev.total_residuals == 0:
                stalled_rounds += 1
                # Conformance sanity: probe deeper random walks up to len 14 for up to 8 quiet rounds
                if stalled_rounds >= 8:
                    break
            else:
                stalled_rounds = 0

        status = "CONVERGED" if (ev.total_residuals == 0 and ev.total_conflicts == 0) else "BUDGET_OR_CAP_LIMITED"

    snap0 = make_initial_snapshot(gp)
    submit_msg = {
        "cmd": "submit",
        "internal_search_ops": internal_search_ops,
        "program_json": gp.to_json(),
        "revision_trace": revision_trace[:100],
        "snapshot_json": snap0.to_json(),
        "status": f"{group_name}:{scheduler}:{status}",
    }
    sys.stdout.write(json.dumps(submit_msg, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
