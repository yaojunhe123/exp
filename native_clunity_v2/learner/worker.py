"""Isolated Native CLUnity Phase 1.1 Child Worker Subprocess (Minimal-Sandbox, CLUnity v2)."""

from __future__ import annotations

import itertools
import json
import pathlib
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

# Ensure ONLY the staged read-only sandbox directory (sys.argv[1]) is on sys.path!
if len(sys.argv) > 1:
    _sandbox_root = str(pathlib.Path(sys.argv[1]).resolve())
    if _sandbox_root not in sys.path:
        sys.path.insert(0, _sandbox_root)

from clunity_ref_v2.runtime import step_graph
from clunity_ref_v2.types_and_algebra import (
    BIPOLAR_ZERO,
    Bipolar,
    CandidateRelation,
    DeliveryContract,
    ExternalFrameV2,
    FieldRoute,
    GraphProgramV2,
    LiveSnapshotV2,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    TransitionEntry,
    make_initial_snapshot_v2,
)
from native_clunity_v2.learner.evidence_ledger import (
    ObservedEpisodeV2,
    VersionedEvidenceSnapshotV2,
    recompute_versioned_evidence_v2,
)
from native_clunity_v2.learner.frozen_spec import lcg_next
from native_clunity_v2.learner.r1_local_fit import fit_r1_bucket, signed_to_bipolar
from native_clunity_v2.learner.r2_causal_revision import (
    apply_r1_to_active_buckets_v2,
    try_r2_input_condition_split_v2,
    try_r2_sequential_revision_v2,
)


def _assert_zero_leak_imports() -> None:
    forbidden = (
        "native_clunity",
        "native_clunity_v2.envs",
        "clunity_ref_v1",
        "clunity_ref_v2.commit_engine",
        "clunity_ref_v2.compiler",
        "clunity_ref_v2.reviser",
        "torch",
        "sklearn",
        "scipy",
    )
    for mod in forbidden:
        if mod in sys.modules:
            raise RuntimeError(f"FORBIDDEN_LEAK_IMPORT:{mod}")


def _build_initial_gp_v2(
    *,
    actions: Tuple[str, ...],
    port_specs: Tuple[PortSpec, ...],
    cand_rels: Tuple[CandidateRelation, ...],
    reg_recs: Tuple[ReceiverSpec, ...],
    out_min: int,
    out_max: int,
    num_buckets: int,
    capacity_limit: int,
) -> GraphProgramV2:
    t_entries = tuple(TransitionEntry(q, a, (), q) for q in range(num_buckets) for a in actions)
    d = len(port_specs)
    prog = NodeProgram(
        program_id="prog_native_v2_N0",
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
    recs = (ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=out_min, max_val=out_max, bit_width=16),)),) + reg_recs
    return GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(prog,),
        node_to_program=(("N0", "prog_native_v2_N0"),),
        candidate_relations=cand_rels,
        delivery_contracts=(DeliveryContract("out_main", "N0", "OUT", (FieldRoute("out", "out"),), delay=0),),
        receivers=recs,
    )


def _rank_buckets_by_scheduler(
    scheduler: str,
    ev: VersionedEvidenceSnapshotV2,
    active_buckets: Sequence[int],
    rng_state: int,
    tick_counter: int,
) -> Tuple[List[int], int]:
    if not active_buckets:
        return [0], rng_state
    effective = "Uniform" if (tick_counter % 5 == 4) else scheduler
    if effective == "Uniform":
        return sorted(active_buckets, key=lambda q: (ev.visit_count.get(q, 0), q)), rng_state
    if effective == "Residual":
        return sorted(active_buckets, key=lambda q: (-ev.residual_count.get(q, 0), ev.visit_count.get(q, 0), q)), rng_state
    if effective == "Uncertainty":
        return sorted(active_buckets, key=lambda q: (ev.visit_count.get(q, 0), -ev.residual_count.get(q, 0), q)), rng_state
    if effective == "Conflict":
        return sorted(
            active_buckets,
            key=lambda q: (-ev.conflict_count.get(q, 0), -ev.residual_count.get(q, 0), ev.visit_count.get(q, 0), q),
        ), rng_state
    if effective == "Stress":
        return sorted(
            active_buckets,
            key=lambda q: (-ev.max_fwd_stress.get(q, 0), -ev.sum_fwd_stress.get(q, 0), ev.visit_count.get(q, 0), q),
        ), rng_state
    raise ValueError(f"Unknown scheduler: {scheduler!r}")


def _rank_edges_by_scheduler(
    scheduler: str,
    ev: VersionedEvidenceSnapshotV2,
    active_buckets: Sequence[int],
    alpha: Tuple[str, ...],
    tick_counter: int,
) -> List[Tuple[int, str]]:
    edges = [(q, a) for q in active_buckets for a in alpha]
    effective = "Uniform" if (tick_counter % 5 == 4) else scheduler
    if effective == "Uniform":
        return sorted(edges, key=lambda e: (ev.edge_visit_count.get(e, 0), e[0], e[1]))
    if effective == "Residual":
        return sorted(edges, key=lambda e: (-ev.residual_count.get(e[0], 0), ev.edge_visit_count.get(e, 0), e[0], e[1]))
    if effective == "Uncertainty":
        return sorted(edges, key=lambda e: (ev.edge_visit_count.get(e, 0), -ev.residual_count.get(e[0], 0), e[0], e[1]))
    if effective == "Conflict":
        return sorted(edges, key=lambda e: (-ev.conflict_count.get(e[0], 0), -ev.residual_count.get(e[0], 0), ev.edge_visit_count.get(e, 0), e[0], e[1]))
    if effective == "Stress":
        return sorted(edges, key=lambda e: (-ev.max_fwd_stress.get(e[0], 0), -ev.sum_fwd_stress.get(e[0], 0), ev.edge_visit_count.get(e, 0), e[0], e[1]))
    raise ValueError(f"Unknown scheduler: {scheduler!r}")


def _bipolar_pool_for_port(lo: int, hi: int) -> List[Bipolar]:
    pts: List[Bipolar] = []
    for a in range(lo, min(hi, 3) + 1):
        for b in range(lo, min(hi, 3) + 1):
            if a == 0 and b == 0:
                continue
            pts.append(Bipolar(a, b))
    if not pts:
        pts.append(BIPOLAR_ZERO)
    return pts


def _predict_stress_and_err_for_x(gp: GraphProgramV2, x_dict: Mapping[str, Any], pr_tgt: Optional[str]) -> Tuple[int, int]:
    prog = gp.node_program("N0")
    z = prog.bias[0]
    w_row = prog.weights[0]
    for p, w in zip(prog.input_ports, w_row):
        if p.port_id in x_dict:
            rv = x_dict[p.port_id]
            bv = rv if isinstance(rv, Bipolar) else (Bipolar(rv, 0) if rv >= 0 else Bipolar(0, -rv))
            z = z.add(w.mul(bv))
    return z.stress, z.net


def _solve_relational_principal_task(
    *,
    gp: GraphProgramV2,
    actions: Tuple[str, ...],
    port_specs: Tuple[PortSpec, ...],
    cand_rels: Tuple[CandidateRelation, ...],
    q_bounds: Mapping[str, Tuple[int, int]],
    out_min: int,
    out_max: int,
    scheduler: str,
    max_queries: int,
    rng_init: int,
    query_env_fn: Any,
    episodes: List[ObservedEpisodeV2],
) -> Tuple[GraphProgramV2, LiveSnapshotV2, Dict[str, int], str]:
    """Unified relational learner using 5-scheduler probing + exact R1 fit across candidate principals."""
    rng = rng_init
    all_port_names = tuple(p.port_id for p in port_specs)
    ext_ports = [p for p in port_specs if p.accepts_external]
    cand_targets = tuple(cr.target_id for cr in cand_rels)
    pr_slot = cand_rels[0].permitted_routes[0].target_slot if cand_rels[0].permitted_routes else "p_in"

    # Build pool of external inputs respecting query_bounds
    x_pools: List[List[Any]] = []
    for p in ext_ports:
        lo, hi = q_bounds[p.port_id]
        if p.kind == "scalar":
            x_pools.append(list(range(lo, hi + 1)))
        else:
            x_pools.append(_bipolar_pool_for_port(lo, hi))
    cand_x_list: List[Dict[str, Any]] = [
        {ext_ports[i].port_id: combo[i] for i in range(len(ext_ports))}
        for combo in itertools.product(*x_pools)
    ]

    # Store observed t=0 & t=1 target outputs and discovered candidate readings
    obs_env_pair: Dict[str, Tuple[Bipolar, Bipolar]] = {}
    target_rows: List[Tuple[Dict[str, Any], int, int]] = []  # (ext_in, tick_phase 0|1, target_y)
    cand_visits: Dict[str, int] = {t: 0 for t in cand_targets}
    x_visits: Dict[int, int] = {i: 0 for i in range(len(cand_x_list))}
    queried_pairs: Set[Tuple[Optional[str], int]] = set()
    probe_round = 0
    nonzero_stress_practice = 0
    principal_switch_count = 0
    search_ops = 0

    def record_obs(x_idx: int, pr: Optional[str]) -> bool:
        nonlocal nonzero_stress_practice
        xd = cand_x_list[x_idx]
        step_in = tuple((k, v.to_json() if isinstance(v, Bipolar) else v) for k, v in sorted(xd.items()))
        steps = [
            {"action": "STEP", "inputs": dict(step_in), "principal": pr},
            {"action": "READ", "inputs": dict(step_in), "principal": pr},
        ]
        res = query_env_fn(steps)
        if res is None:
            return False
        outs, env_obs = res
        target_rows.append((xd, 0, outs[0]))
        target_rows.append((xd, 1, outs[1]))
        queried_pairs.add((pr, x_idx))
        x_visits[x_idx] += 1
        if pr is not None:
            cand_visits[pr] += 1
            if len(env_obs) >= 2 and pr in env_obs[0] and pr in env_obs[1]:
                v0 = Bipolar.from_json(env_obs[0][pr]["p_val"])
                v1 = Bipolar.from_json(env_obs[1][pr]["p_val"])
                obs_env_pair[pr] = (v0, v1)
                # Count stress encountered against xd with unit weights
                for xv in xd.values():
                    if isinstance(xv, Bipolar):
                        if xv.add(v0).stress > 0 or xv.add(v1).stress > 0:
                            nonzero_stress_practice += 1
        return True

    # Seed query 0 to obtain baseline (x, t=0/1) targets
    first_x = 0 if not cand_x_list else 0
    record_obs(first_x, None)

    best_gp = gp
    best_chosen: Optional[str] = None
    best_err = 10**9

    # Interactive probing loop driven by scheduler
    while probe_round < max_queries:
        probe_round += 1
        effective = "Uniform" if (probe_round % 5 == 4) else scheduler

        # Evaluate each discovered candidate across ALL target_rows via pure-int R1
        cand_scores: Dict[str, Tuple[int, GraphProgramV2]] = {}
        for pr_t, (v0, v1) in obs_env_pair.items():
            samples_t = []
            for xd, ph, ty in target_rows:
                d_s = dict(xd)
                d_s[pr_slot] = v0 if ph == 0 else v1
                samples_t.append((d_s, ty))
            bq, wq, _op, _th, err_cnt, sops = fit_r1_bucket(samples_t, all_port_names, allowed_ops=("net",))
            search_ops += sops
            prog = gp.node_program("N0")
            c_gp = GraphProgramV2(
                format_version=2,
                graph_version=probe_round + 1,
                programs=(
                    NodeProgram(
                        prog.program_id,
                        probe_round + 1,
                        prog.num_buckets,
                        prog.capacity_limit,
                        0,
                        prog.actions,
                        prog.input_ports,
                        (signed_to_bipolar(bq),) + prog.bias[1:],
                        (tuple(signed_to_bipolar(wv) for wv in wq),) + prog.weights[1:],
                        (),
                        prog.transitions,
                        prog.output_fields,
                    ),
                ),
                node_to_program=gp.node_to_program,
                candidate_relations=gp.candidate_relations,
                delivery_contracts=gp.delivery_contracts,
                receivers=gp.receivers,
            )
            cand_scores[pr_t] = (err_cnt, c_gp)
            # Track practice forward stress on fitted candidate!
            for d_s, _ in samples_t[:4]:
                st_v, _ = _predict_stress_and_err_for_x(c_gp, d_s, pr_t)
                if st_v > 0:
                    nonzero_stress_practice += 1

        # Pick best current principal candidate (lowest residual, smallest cost=1 tiebreak)
        zero_err_cands = [t for t, (ec, _) in cand_scores.items() if ec == 0]
        if cand_scores:
            top_t = min(cand_scores.keys(), key=lambda t: (cand_scores[t][0], t))
            if top_t != best_chosen:
                principal_switch_count += 1
            best_err, best_gp = cand_scores[top_t]
            best_chosen = top_t

        # Early clean convergence check: unique 0-residual candidate after >= 4 distinct target rows & all others eliminated or verified
        if len(zero_err_cands) == 1 and len(target_rows) >= 8 and len(obs_env_pair) >= 2:
            # Verify whether other unprobed candidates remain strictly unvisited; if <=3 queries left or all visited, stop!
            if len(obs_env_pair) == len(cand_targets):
                break

        # Scheduler chooses next (candidate_principal, x_idx) probe
        avail_cands = [t for t in cand_targets for xi in range(len(cand_x_list)) if (t, xi) not in queried_pairs]
        if not avail_cands:
            break
        # Deduplicate options by candidate target & score by scheduler
        unseen_targets = [t for t in cand_targets if t not in obs_env_pair]
        if effective == "Uniform":
            rng = lcg_next(rng)
            pick_t = (unseen_targets if unseen_targets else list(cand_targets))[((rng >> 16) % len(unseen_targets if unseen_targets else cand_targets))]
            rng = lcg_next(rng)
            xi_list = [xi for xi in range(len(cand_x_list)) if (pick_t, xi) not in queried_pairs]
            pick_x = xi_list[(rng >> 16) % len(xi_list)]
        elif effective == "Uncertainty":
            pick_t = min(cand_targets, key=lambda t: (cand_visits[t], t))
            xi_list = [xi for xi in range(len(cand_x_list)) if (pick_t, xi) not in queried_pairs]
            pick_x = min(xi_list, key=lambda xi: (x_visits[xi], xi))
        elif effective == "Residual":
            if unseen_targets and len(target_rows) < 6:
                pick_t = unseen_targets[0]
            else:
                pick_t = min(
                    cand_targets,
                    key=lambda t: (-cand_scores[t][0] if t in cand_scores else -999, cand_visits[t], t),
                )
            xi_list = [xi for xi in range(len(cand_x_list)) if (pick_t, xi) not in queried_pairs]
            pick_x = max(xi_list, key=lambda xi: (-x_visits[xi], sum(abs(v.net) for v in cand_x_list[xi].values())))
        elif effective == "Conflict":
            # Prefer candidates that disagree with majority / unseen candidates, on contrasting polarity x
            pick_t = max(
                cand_targets,
                key=lambda t: (1 if t not in obs_env_pair else 0, cand_scores[t][0] if t in cand_scores else 0, -cand_visits[t], t),
            )
            xi_list = [xi for xi in range(len(cand_x_list)) if (pick_t, xi) not in queried_pairs]
            pick_x = max(xi_list, key=lambda xi: (-x_visits[xi], min(v.pos for v in cand_x_list[xi].values()), max(v.pos + v.neg for v in cand_x_list[xi].values())))
        elif effective == "Stress":
            # Pick (t, x) predicted to yield highest forward confluence stress `τ_fwd = min(P, N)`!
            best_st_key = None
            pick_t = cand_targets[0]
            pick_x = 0
            for t in cand_targets:
                for xi in range(len(cand_x_list)):
                    if (t, xi) in queried_pairs:
                        continue
                    xd = cand_x_list[xi]
                    if t in cand_scores:
                        st0, _ = _predict_stress_and_err_for_x(cand_scores[t][1], dict(xd, **{pr_slot: obs_env_pair[t][0]}), t)
                        k_st = (st0, -cand_visits[t], -x_visits[xi])
                    else:
                        # Unseen candidate + mixed-pole x_ord gives highest expected opposing-pole confluence!
                        xv = next(iter(xd.values()))
                        mix_score = (xv.pos + xv.neg) + (10 if (xv.pos > 0 and xv.neg > 0) else 0)
                        k_st = (mix_score, -cand_visits[t], -x_visits[xi])
                    if best_st_key is None or k_st > best_st_key:
                        best_st_key = k_st
                        pick_t, pick_x = t, xi
        else:
            raise ValueError(f"Unknown scheduler: {scheduler!r}")

        if not record_obs(pick_x, pick_t):
            break

    # Final R1 fit across ALL collected target_rows using best discovered principal
    if obs_env_pair:
        cand_scores_fin: Dict[str, Tuple[int, GraphProgramV2]] = {}
        for pr_t, (v0, v1) in obs_env_pair.items():
            samples_t = []
            for xd, ph, ty in target_rows:
                d_s = dict(xd)
                d_s[pr_slot] = v0 if ph == 0 else v1
                samples_t.append((d_s, ty))
            bq, wq, _op, _th, err_cnt, sops = fit_r1_bucket(samples_t, all_port_names, allowed_ops=("net",))
            search_ops += sops
            prog = gp.node_program("N0")
            c_gp = GraphProgramV2(
                format_version=2,
                graph_version=gp.graph_version + 2,
                programs=(
                    NodeProgram(
                        prog.program_id,
                        gp.graph_version + 2,
                        prog.num_buckets,
                        prog.capacity_limit,
                        0,
                        prog.actions,
                        prog.input_ports,
                        (signed_to_bipolar(bq),) + prog.bias[1:],
                        (tuple(signed_to_bipolar(wv) for wv in wq),) + prog.weights[1:],
                        (),
                        prog.transitions,
                        prog.output_fields,
                    ),
                ),
                node_to_program=gp.node_to_program,
                candidate_relations=gp.candidate_relations,
                delivery_contracts=gp.delivery_contracts,
                receivers=gp.receivers,
            )
            cand_scores_fin[pr_t] = (err_cnt, c_gp)
        fin_t = min(cand_scores_fin.keys(), key=lambda t: (cand_scores_fin[t][0], t))
        if fin_t != best_chosen:
            principal_switch_count += 1
        best_err, best_gp = cand_scores_fin[fin_t]
        best_chosen = fin_t

    snap_fin = make_initial_snapshot_v2(best_gp, {"N0": best_chosen})
    tel = {
        "edge_reassign_count": 0,
        "merge_count": 0,
        "nonzero_stress_practice_steps": nonzero_stress_practice,
        "principal_switch_count": principal_switch_count,
        "reported_search_ops": search_ops,
        "resplit_after_merge_count": 0,
        "split_count": 0,
        "unknown_count": 0,
    }
    return best_gp, snap_fin, tel, ("CONVERGED" if best_err == 0 else "RESIDUAL_REMAINS")


def main() -> int:
    _assert_zero_leak_imports()
    init_line = sys.stdin.readline()
    if not init_line:
        return 1
    init = json.loads(init_line)
    if init.get("cmd") != "init":
        return 1

    pub = init["public_spec"]
    scheduler = str(init["scheduler"])
    max_buckets = int(init["max_buckets"])
    init_buckets = int(init.get("init_buckets", 1))
    allow_quotient_merge = int(init["allow_quotient_merge"]) != 0
    allow_structural_growth = int(init["allow_structural_growth"]) != 0
    rng = int(init["learner_seed"]) & ((1 << 64) - 1)

    actions = tuple(str(a) for a in pub["actions"])
    port_specs = tuple(PortSpec.from_json(p) for p in pub["input_ports"])
    cand_rels = tuple(CandidateRelation.from_json(c) for c in pub.get("candidate_relations", ()))
    reg_recs = tuple(ReceiverSpec.from_json(r) for r in pub.get("registered_env_receivers", ()))
    q_bounds: Dict[str, Tuple[int, int]] = {k: (int(v[0]), int(v[1])) for k, v in pub["query_bounds"].items()}
    out_min = int(pub["output_min"])
    out_max = int(pub["output_max"])
    max_queries = int(pub["max_queries"])
    max_ep_len = int(pub["max_episode_len"])
    is_stateless = int(pub["has_sequence_actions"]) == 0

    ext_port_names = tuple(p.port_id for p in port_specs if p.accepts_external)
    all_port_names = tuple(p.port_id for p in port_specs)

    queries_remaining = max_queries
    ep_cache: Dict[Any, Tuple[Tuple[int, ...], Tuple[Any, ...]]] = {}
    episodes: List[ObservedEpisodeV2] = []
    seen_ep_keys: Set[Any] = set()

    def query_env(steps_dicts: Sequence[Mapping[str, Any]]) -> Optional[Tuple[Tuple[int, ...], Tuple[Any, ...]]]:
        nonlocal queries_remaining
        key = tuple(
            (
                str(s["action"]),
                tuple(
                    (k, tuple(v) if isinstance(v, (list, tuple)) else v)
                    for k, v in sorted(s.get("inputs", {}).items())
                ),
                s.get("principal", None),
            )
            for s in steps_dicts
        )
        if key in ep_cache:
            return ep_cache[key]
        if queries_remaining <= 0:
            return None
        msg = {"cmd": "query", "steps": list(steps_dicts)}
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        resp = json.loads(sys.stdin.readline())
        queries_remaining = int(resp.get("queries_remaining", queries_remaining - 1))
        if not resp.get("ok"):
            return None
        outs = tuple(int(v) for v in resp["outputs"])
        env_obs = tuple(resp.get("env_readings", [{} for _ in outs]))
        ep_cache[key] = (outs, env_obs)

        if key not in seen_ep_keys:
            seen_ep_keys.add(key)
            ep_steps = []
            pmap = {p.port_id: p for p in port_specs}
            for s_raw, e_raw in zip(steps_dicts, env_obs):
                in_t = tuple(
                    (k, Bipolar.from_json(v) if (k in pmap and pmap[k].kind == "bipolar") else int(v))
                    for k, v in sorted(s_raw.get("inputs", {}).items())
                )
                env_t = tuple(
                    (eid, tuple((fk, Bipolar.from_json(fv) if isinstance(fv, list) else fv) for fk, fv in sorted(fmap.items())))
                    for eid, fmap in sorted(e_raw.items())
                )
                ep_steps.append((str(s_raw["action"]), in_t, env_t))
            episodes.append(ObservedEpisodeV2(steps=tuple(ep_steps), outputs=outs))
        return outs, env_obs

    init_b_cnt = max(1, min(init_buckets, max_buckets))
    gp = _build_initial_gp_v2(
        actions=actions,
        port_specs=port_specs,
        cand_rels=cand_rels,
        reg_recs=reg_recs,
        out_min=out_min,
        out_max=out_max,
        num_buckets=init_b_cnt,
        capacity_limit=max_buckets,
    )
    active_buckets: List[int] = [0]
    proven_distinct: Set[Tuple[int, int]] = set()
    telemetry = {
        "edge_reassign_count": 0,
        "merge_count": 0,
        "nonzero_stress_practice_steps": 0,
        "principal_switch_count": 0,
        "reported_search_ops": 0,
        "resplit_after_merge_count": 0,
        "split_count": 0,
        "unknown_count": 0,
    }

    if cand_rels:
        gp, snap_fin, telemetry, status = _solve_relational_principal_task(
            gp=gp, actions=actions, port_specs=port_specs, cand_rels=cand_rels, q_bounds=q_bounds,
            out_min=out_min, out_max=out_max, scheduler=scheduler, max_queries=max_queries,
            rng_init=rng, query_env_fn=query_env, episodes=episodes,
        )
    elif is_stateless:
        # ---- Stateless Native Loop: Full Grid when small, Scheduler-Guided Active Sampling when partial! ----
        total_grid = 1
        for p in ext_port_names:
            lo, hi = q_bounds[p]
            total_grid *= (hi - lo + 1)

        if total_grid <= max_queries:
            for vals in itertools.product(*(range(q_bounds[p][0], q_bounds[p][1] + 1) for p in ext_port_names)):
                if queries_remaining <= 0:
                    break
                xd = dict(zip(ext_port_names, vals))
                query_env([{"action": "STEP", "inputs": xd}, {"action": "READ", "inputs": xd}])
        else:
            # Build candidate pool in query_bounds and probe via scheduler!
            pool_vals = [list(range(q_bounds[p][0], q_bounds[p][1] + 1)) for p in ext_port_names]
            all_cands = [dict(zip(ext_port_names, v)) for v in itertools.product(*pool_vals)]
            probed_idxs: Set[int] = set()
            # Initial 4 spread probes (corners/origin) to bootstrap R1
            seed_probes = min(4, max_queries, len(all_cands))
            for idx_s in range(seed_probes):
                rng = lcg_next(rng)
                pick = 0 if idx_s == 0 else ((idx_s * len(all_cands)) // max(1, seed_probes))
                while pick in probed_idxs and len(probed_idxs) < len(all_cands):
                    pick = (pick + 1) % len(all_cands)
                probed_idxs.add(pick)
                xd = all_cands[pick]
                query_env([{"action": "STEP", "inputs": xd}, {"action": "READ", "inputs": xd}])

            gp, ev, sops0 = apply_r1_to_active_buckets_v2(
                gp, episodes, is_stateless=True, port_names=all_port_names, out_min=out_min, out_max=out_max
            )
            telemetry["reported_search_ops"] += sops0
            round_s = 0
            while queries_remaining > 0 and len(probed_idxs) < len(all_cands):
                round_s += 1
                effective = "Uniform" if (round_s % 5 == 4) else scheduler
                unseen = [i for i in range(len(all_cands)) if i not in probed_idxs]
                if not unseen:
                    break
                if effective == "Uniform":
                    rng = lcg_next(rng)
                    pick = unseen[(rng >> 16) % len(unseen)]
                elif effective == "Uncertainty":
                    # Max minimum L1 distance to already probed points
                    seen_pts = [all_cands[j] for j in sorted(probed_idxs)]
                    pick = max(
                        unseen,
                        key=lambda i: (min(sum(abs(all_cands[i][p] - sp[p]) for p in ext_port_names) for sp in seen_pts), -i),
                    )
                elif effective == "Stress":
                    pick = max(
                        unseen,
                        key=lambda i: (_predict_stress_and_err_for_x(gp, all_cands[i], None)[0], -i),
                    )
                else:
                    # Residual / Conflict: pick points near high-error samples or differing in active coords
                    seen_pts = [all_cands[j] for j in sorted(probed_idxs)]
                    pick = max(
                        unseen,
                        key=lambda i: (
                            sum(1 for p in ext_port_names if all_cands[i][p] != 0),
                            min(sum(abs(all_cands[i][p] - sp[p]) for p in ext_port_names) for sp in seen_pts),
                            -i,
                        ),
                    )
                probed_idxs.add(pick)
                xd = all_cands[pick]
                query_env([{"action": "STEP", "inputs": xd}, {"action": "READ", "inputs": xd}])
                gp, ev, sops_i = apply_r1_to_active_buckets_v2(
                    gp, episodes, is_stateless=True, port_names=all_port_names, out_min=out_min, out_max=out_max
                )
                telemetry["reported_search_ops"] += sops_i

        gp, ev, sops = apply_r1_to_active_buckets_v2(
            gp, episodes, is_stateless=True, port_names=all_port_names, out_min=out_min, out_max=out_max
        )
        telemetry["reported_search_ops"] += sops
        telemetry["nonzero_stress_practice_steps"] += ev.nonzero_stress_steps

        if ev.total_residuals > 0 and max_buckets >= 3:
            cand_gp, _desc, sops_r2 = try_r2_input_condition_split_v2(
                gp, episodes, allow_growth=allow_structural_growth, port_names=all_port_names, out_min=out_min, out_max=out_max
            )
            telemetry["reported_search_ops"] += sops_r2
            if cand_gp is not None:
                gp = cand_gp
                telemetry["split_count"] += 1
                ev = recompute_versioned_evidence_v2(gp, episodes, is_stateless=True)
            else:
                telemetry["unknown_count"] += 1
        snap_fin = make_initial_snapshot_v2(gp, {"N0": None})
        status = "CONVERGED" if ev.total_residuals == 0 else "RESIDUAL_REMAINS"
    else:
        # ---- Sequential Native Loop (Stages 4, 5, and 5B bipolar confluence seq) ----
        alpha = tuple(a for a in actions if a != "READ")
        pmap = {p.port_id: p for p in port_specs if p.accepts_external}
        has_bip_ext = len(pmap) > 0
        bp_cands = []
        if has_bip_ext:
            p0 = next(iter(pmap.values()))
            lo, hi = q_bounds[p0.port_id]
            bp_cands = _bipolar_pool_for_port(lo, hi)

        def make_step_list(pref: Tuple[str, ...], rng_loc: int, bias_hint: int = 0, use_stress: bool = False) -> Tuple[List[Dict[str, Any]], int]:
            out_s: List[Dict[str, Any]] = []
            for sym in list(pref) + ["READ"]:
                in_d: Dict[str, Any] = {}
                if has_bip_ext:
                    pid = next(iter(pmap))
                    if use_stress and bias_hint != 0:
                        # Prefer opposing-pole Bipolar inputs to maximize expected confluence stress!
                        cand_b = max(bp_cands, key=lambda b: (b.pos + b.neg, 1 if (b.pos > 0 and b.neg > 0) else 0))
                        in_d[pid] = cand_b.to_json()
                    else:
                        rng_loc = lcg_next(rng_loc)
                        in_d[pid] = bp_cands[(rng_loc >> 16) % len(bp_cands)].to_json()
                out_s.append({"action": sym, "inputs": in_d, "principal": None})
            return out_s, rng_loc

        def query_seq_probe(pref: Tuple[str, ...], use_stress: bool = False, bias_h: int = 0) -> Optional[Tuple[int, ...]]:
            nonlocal rng
            if len(pref) + 1 > max_ep_len:
                return None
            st_list, rng = make_step_list(pref, rng, bias_h, use_stress)
            res = query_env(st_list)
            return None if res is None else res[0]

        query_seq_probe(())
        for a in alpha:
            if queries_remaining > 0:
                query_seq_probe((a,))
        gp, ev, sops0 = apply_r1_to_active_buckets_v2(
            gp, episodes, is_stateless=False, port_names=all_port_names, out_min=out_min, out_max=out_max
        )
        telemetry["reported_search_ops"] += sops0

        tick_counter = 0
        stalled_rounds = 0
        last_round_revised = True
        while queries_remaining > 0 and tick_counter < 240:
            tick_counter += 1
            before_eps = len(episodes)
            ranked_edges = _rank_edges_by_scheduler(scheduler, ev, active_buckets, alpha, tick_counter)
            batch_probed = 0
            eff_sched = "Uniform" if (tick_counter % 5 == 4) else scheduler
            for q_src, a_edge in ranked_edges:
                if batch_probed >= 4 or queries_remaining <= 0:
                    break
                if q_src not in ev.access_prefix_by_bucket:
                    continue
                base_pref = ev.access_prefix_by_bucket[q_src]
                bias_h = gp.node_program("N0").bias[q_src].net
                cand1 = base_pref + (a_edge,)
                if len(cand1) + 1 <= max_ep_len:
                    before_c = len(episodes)
                    r_q = query_seq_probe(cand1, use_stress=(eff_sched == "Stress"), bias_h=bias_h)
                    if r_q is not None and len(episodes) > before_c:
                        batch_probed += 1
                        continue
                for _ in range(3):
                    rng = lcg_next(rng)
                    suf_len = 1 + ((rng >> 16) % 3)
                    suf = []
                    for _ in range(suf_len):
                        rng = lcg_next(rng)
                        suf.append(alpha[(rng >> 16) % len(alpha)])
                    cand2 = base_pref + (a_edge,) + tuple(suf)
                    if len(cand2) + 1 <= max_ep_len:
                        before_c = len(episodes)
                        r_q2 = query_seq_probe(cand2, use_stress=(eff_sched == "Stress"), bias_h=bias_h)
                        if r_q2 is None:
                            break
                        if len(episodes) > before_c:
                            batch_probed += 1
                            break

            if batch_probed == 0 and queries_remaining > 0:
                max_w = max(1, min(14, max_ep_len - 1))
                for _ in range(16):
                    if batch_probed >= 4 or queries_remaining <= 0:
                        break
                    rng = lcg_next(rng)
                    wlen = 1 + ((rng >> 16) % max_w)
                    rw = tuple(alpha[(lcg_next(rng + i) >> 16) % len(alpha)] for i in range(wlen))
                    rng = lcg_next(rng)
                    before_c = len(episodes)
                    if query_seq_probe(rw, use_stress=(eff_sched == "Stress")) is None:
                        break
                    if len(episodes) > before_c:
                        batch_probed += 1

            if len(episodes) == before_eps and not last_round_revised:
                stalled_rounds += 1
                if stalled_rounds >= 4:
                    break
                continue

            gp, ev, sops_r1 = apply_r1_to_active_buckets_v2(
                gp, episodes, is_stateless=False, port_names=all_port_names, out_min=out_min, out_max=out_max
            )
            telemetry["reported_search_ops"] += sops_r1
            telemetry["nonzero_stress_practice_steps"] = max(telemetry["nonzero_stress_practice_steps"], ev.nonzero_stress_steps)

            revised = False
            rev_iters = 0
            while (ev.total_conflicts > 0 or ev.total_residuals > 0) and rev_iters < 24:
                rev_iters += 1
                pri_buckets, rng = _rank_buckets_by_scheduler(scheduler, ev, active_buckets, rng, tick_counter)
                cand_gp, _desc, sops_r2, new_dist, op_kind = try_r2_sequential_revision_v2(
                    gp,
                    episodes,
                    active_buckets=active_buckets,
                    max_buckets=max_buckets,
                    allow_growth=allow_structural_growth,
                    allow_quotient_merge=allow_quotient_merge,
                    proven_distinct=proven_distinct,
                    query_probe_fn=query_seq_probe if not has_bip_ext else None,
                    priority_bucket_order=pri_buckets,
                    out_min=out_min,
                    out_max=out_max,
                )
                telemetry["reported_search_ops"] += sops_r2
                proven_distinct = new_dist
                if cand_gp is None:
                    telemetry["unknown_count"] += 1
                    break
                gp = cand_gp
                revised = True
                if op_kind == "EDGE_REASSIGN":
                    telemetry["edge_reassign_count"] += 1
                elif op_kind == "SPLIT":
                    telemetry["split_count"] += 1
                    if telemetry["merge_count"] > 0:
                        telemetry["resplit_after_merge_count"] += 1
                ev = recompute_versioned_evidence_v2(gp, episodes, is_stateless=False)

            if allow_quotient_merge and ev.total_conflicts == 0 and ev.total_residuals == 0 and len(active_buckets) >= 3:
                pri_buckets, rng = _rank_buckets_by_scheduler(scheduler, ev, active_buckets, rng, tick_counter)
                cand_gp_m, _desc_m, sops_m, new_dist, op_m = try_r2_sequential_revision_v2(
                    gp,
                    episodes,
                    active_buckets=active_buckets,
                    max_buckets=max_buckets,
                    allow_growth=allow_structural_growth,
                    allow_quotient_merge=True,
                    proven_distinct=proven_distinct,
                    query_probe_fn=query_seq_probe if not has_bip_ext else None,
                    priority_bucket_order=pri_buckets,
                    out_min=out_min,
                    out_max=out_max,
                )
                telemetry["reported_search_ops"] += sops_m
                proven_distinct = new_dist
                if cand_gp_m is not None and op_m == "MERGE":
                    gp = cand_gp_m
                    revised = True
                    telemetry["merge_count"] += 1
                    ev = recompute_versioned_evidence_v2(gp, episodes, is_stateless=False)

            last_round_revised = revised
            if not revised and ev.total_conflicts == 0 and ev.total_residuals == 0:
                stalled_rounds += 1
                if stalled_rounds >= 8:
                    break
            else:
                stalled_rounds = 0

        snap_fin = make_initial_snapshot_v2(gp, {"N0": None})
        status = "CONVERGED" if (ev.total_residuals == 0 and ev.total_conflicts == 0) else "BUDGET_OR_CAP_LIMITED"

    submit_msg = {
        "cmd": "submit",
        "program_json": gp.to_json(),
        "snapshot_json": snap_fin.to_json(),
        "status": status,
        "telemetry": telemetry,
    }
    sys.stdout.write(json.dumps(submit_msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
