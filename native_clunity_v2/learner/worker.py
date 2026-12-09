"""Isolated Native CLUnity Phase 1.1 Child Worker Subprocess (Minimal-Sandbox, CLUnity v2)."""

from __future__ import annotations

import hashlib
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
from native_clunity_v2.learner.bipolar_backprop import (
    SupervisionTarget,
    _eval_discrete_gp,
    deserialize_external_frame,
    fit_single_node_coord_expanded,
    replay_graph_with_tape,
    revise_parameters_backprop,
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
from native_clunity_v2.learner.r2_deep_suffix import (
    compile_flat_gp_from_discovery,
    discover_automaton_common_suffix,
)
from native_clunity_v2.learner.r3_online_factor import (
    discover_and_certify_product_factors,
    recover_compatible_live_states,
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


def _det_hash_idx(tag: str, salt: int, bound: int) -> int:
    digest = hashlib.sha256(f"{salt}|{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % max(1, bound)


def _det_bipolar_for_prefix_step(
    learner_seed: int,
    pref: Tuple[str, ...],
    step_idx: int,
    bp_cands: Sequence[Bipolar],
) -> Bipolar:
    tag = ",".join(pref) + f"#{step_idx}"
    return bp_cands[_det_hash_idx(tag, learner_seed, len(bp_cands))]


def _det_suffix_for_edge(
    learner_seed: int,
    base_pref: Tuple[str, ...],
    a_edge: str,
    attempt_idx: int,
    alpha: Tuple[str, ...],
) -> Tuple[str, ...]:
    prefix_tag = ",".join(base_pref) + f"|{a_edge}|{attempt_idx}"
    slen = 1 + _det_hash_idx(prefix_tag + "|len", learner_seed, 3)
    return tuple(alpha[_det_hash_idx(prefix_tag + f"|s{j}", learner_seed, len(alpha))] for j in range(slen))


def _run_online_drift_worker(init: Mapping[str, Any]) -> int:
    """Online interactive learner receiving live tick receipts, probing candidates, & proposing `check_and_commit`."""
    gp = GraphProgramV2.from_json(init["initial_program_json"])
    snap = LiveSnapshotV2.from_json(init["initial_snapshot_json"])
    scheduler = str(init["scheduler"])
    allow_post_init_switch = int(init.get("allow_post_init_principal_switch", 1)) != 0
    pr_delay = int(init.get("pr_delay", 0))
    probes_remaining = int(init.get("max_probes", 36))
    rng = int(init["learner_seed"]) & ((1 << 64) - 1)

    prog0 = gp.node_program("N0")
    all_port_names = tuple(p.port_id for p in prog0.input_ports)
    cand_targets = tuple(cr.target_id for cr in gp.candidate_relations)
    pr_slot = gp.candidate_relations[0].permitted_routes[0].target_slot if gp.candidate_relations else "p_in"

    cur_pr: Optional[str] = snap.focus_map().get("N0")
    committed_once = False
    switched_last_commit = False
    ticks_since_commit = 0
    prev_env_map: Optional[Dict[str, Bipolar]] = None

    # Active episode hypothesis rows after last anomaly/mismatch: (x_ord, env_map, target_y, receipt_uid)
    active_rows: List[Tuple[Bipolar, Dict[str, Bipolar], int, str]] = []
    # Historical rows across all ticks for Residual scoring
    hist_rows: List[Tuple[Bipolar, Dict[str, Bipolar], int]] = []
    perturbed_targets: Set[str] = set()
    cand_probe_cnt: Dict[str, int] = {t: 0 for t in cand_targets}
    search_ops = 0
    nonzero_stress_practice = 0
    unknown_count = 0

    def _has_local_causal_witness(
        cand_t: str,
        rows: Sequence[Tuple[Bipolar, Dict[str, Bipolar], int, str]],
    ) -> bool:
        if cand_t not in perturbed_targets:
            return False
        for i in range(len(rows)):
            x1, env1, y1, _ = rows[i]
            for j in range(i + 1, len(rows)):
                x2, env2, y2, _ = rows[j]
                if x1 != x2:
                    continue
                if any(env1[eid] != env2[eid] for eid in cand_targets if eid != cand_t):
                    continue
                if env1[cand_t].net == env2[cand_t].net:
                    continue
                if y1 != y2:
                    return True
        return False

    def _fit_all_candidates(
        rows: Sequence[Tuple[Bipolar, Dict[str, Bipolar], int, str]],
    ) -> Dict[str, Tuple[int, int, Tuple[int, ...]]]:
        nonlocal search_ops
        out_scores: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {}
        for t in cand_targets:
            samples_t = [({"x_ord": xr, pr_slot: env_r[t]}, yr) for xr, env_r, yr, _ in rows]
            bq, wq, _op, _th, err_cnt, sops = fit_r1_bucket(samples_t, all_port_names, allowed_ops=("net",))
            search_ops += sops
            out_scores[t] = (err_cnt, bq, wq)
        return out_scores

    def _pick_probe_target(
        zero_err: Sequence[str],
        scores: Mapping[str, Tuple[int, int, Tuple[int, ...]]],
        eff_env: Mapping[str, Bipolar],
        x_t: Bipolar,
    ) -> Optional[str]:
        nonlocal rng
        pool = [t for t in zero_err if t not in perturbed_targets]
        if not pool:
            pool = [t for t in cand_targets if t not in perturbed_targets]
        if not pool:
            return None
        if scheduler == "Uniform":
            rng = lcg_next(rng)
            return pool[(rng >> 16) % len(pool)]
        if scheduler == "Uncertainty":
            return min(pool, key=lambda t: (cand_probe_cnt[t], t))
        if scheduler == "Residual":
            hist_err: Dict[str, int] = {}
            for t in pool:
                _, bq, wq = scores[t]
                err_h = 0
                for hx, henv, hy in hist_rows[-16:]:
                    pred_h = bq + wq[0] * hx.net + wq[1] * henv[t].net
                    if pred_h != hy:
                        err_h += 1
                hist_err[t] = err_h
            return min(pool, key=lambda t: (-hist_err[t], cand_probe_cnt[t], t))
        if scheduler == "Conflict":
            return min(pool, key=lambda t: (-eff_env[t].stress, -(eff_env[t].pos + eff_env[t].neg), t))
        # Stress: highest predicted confluence stress `τ_fwd = min(P, N)` against current x_t
        def _pred_stress(t: str) -> Tuple[int, int]:
            _, bq, wq = scores[t]
            bz = signed_to_bipolar(bq)
            wx = signed_to_bipolar(wq[0])
            wp = signed_to_bipolar(wq[1])
            tot = bz.add(wx.mul(x_t)).add(wp.mul(eff_env[t]))
            opp = x_t.pos * eff_env[t].neg + x_t.neg * eff_env[t].pos
            return (tot.stress, opp)

        return max(pool, key=lambda t: (_pred_stress(t)[0], _pred_stress(t)[1], t))

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        msg = json.loads(line)
        if msg.get("cmd") == "done":
            break
        if msg.get("cmd") != "live_tick":
            continue

        tick_idx = int(msg["tick_idx"])
        x_t = Bipolar.from_json(msg["x_ord"])
        raw_env_t = msg["env_readings"]
        env_t: Dict[str, Bipolar] = {eid: Bipolar.from_json(fmap["p_val"]) for eid, fmap in raw_env_t.items()}
        obs_y = int(msg["observed_main"])
        deliv_ok = int(msg["delivery_ok"]) != 0
        rcpt_uid = str(msg["receipt_uid"])
        probes_remaining = int(msg["probes_remaining"])

        if pr_delay == 0:
            eff_env = env_t
            has_live_sample = True
        else:
            eff_env = prev_env_map if prev_env_map is not None else {eid: BIPOLAR_ZERO for eid in cand_targets}
            has_live_sample = prev_env_map is not None
        prev_env_map = env_t

        if committed_once:
            ticks_since_commit += 1

        # Record live practice forward stress
        prog_cur = gp.node_program("N0")
        b_cur = prog_cur.bias[0]
        w_cur = prog_cur.weights[0]
        p_cur = eff_env[cur_pr] if (cur_pr is not None and cur_pr in eff_env) else BIPOLAR_ZERO
        if b_cur.add(w_cur[0].mul(x_t)).add(w_cur[1].mul(p_cur)).stress > 0:
            nonzero_stress_practice += 1

        hist_rows.append((x_t, eff_env, obs_y))

        # Ignore only the single channel-drain warmup tick immediately following a delayed principal switch
        if committed_once and deliv_ok:
            sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
            sys.stdout.flush()
            continue

        if committed_once and switched_last_commit and pr_delay > 0 and ticks_since_commit <= pr_delay:
            sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
            sys.stdout.flush()
            continue

        if pr_delay > 0 and not has_live_sample:
            sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
            sys.stdout.flush()
            continue

        # Reset hypothesis rows on any uninitialized tick or post-commit mismatch!
        if (not committed_once) or (not deliv_ok):
            active_rows = [(x_t, eff_env, obs_y, rcpt_uid)]
            perturbed_targets.clear()

        can_switch = (not committed_once) or allow_post_init_switch
        if can_switch:
            scores = _fit_all_candidates(active_rows)
            while probes_remaining > 0:
                zero_err = [t for t in cand_targets if scores[t][0] == 0]
                if len(zero_err) == 1 and _has_local_causal_witness(zero_err[0], active_rows):
                    break
                pick_t = _pick_probe_target(zero_err, scores, eff_env, x_t)
                if pick_t is None:
                    break
                pmsg = {"cmd": "probe_perturb", "delta": [2, 0], "target_id": pick_t, "x_ord": x_t.to_json()}
                sys.stdout.write(json.dumps(pmsg, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                presp = json.loads(sys.stdin.readline())
                probes_remaining = int(presp.get("probes_remaining", probes_remaining))
                if not presp.get("ok"):
                    break
                cand_probe_cnt[pick_t] += 1
                perturbed_targets.add(pick_t)
                p_env = {eid: Bipolar.from_json(fm["p_val"]) for eid, fm in presp["env_readings"].items()}
                p_y = int(presp["observed_y"])
                p_uid = str(presp["receipt_uid"])
                active_rows.append((x_t, p_env, p_y, p_uid))
                scores = _fit_all_candidates(active_rows)

            zero_err = [t for t in cand_targets if scores[t][0] == 0]
            if not (len(zero_err) == 1 and _has_local_causal_witness(zero_err[0], active_rows)):
                # Strict Unknown discipline: refuse to commit when principal identity lacks causal disambiguation!
                unknown_count += 1
                sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
                sys.stdout.flush()
                continue

            best_t = zero_err[0]
            # Ensure >= 2 distinct x_ord.net values so (b, w_ord, w_pr) is uniquely pinned!
            uniq_x_nets = {xr.net for xr, _, _, _ in active_rows}
            if len(uniq_x_nets) < 2 and probes_remaining > 0:
                x2 = Bipolar(4, 0) if x_t.net <= 0 else Bipolar(0, 4)
                pmsg2 = {"cmd": "probe_perturb", "delta": [2, 0], "target_id": best_t, "x_ord": x2.to_json()}
                sys.stdout.write(json.dumps(pmsg2, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                presp2 = json.loads(sys.stdin.readline())
                probes_remaining = int(presp2.get("probes_remaining", probes_remaining))
                if presp2.get("ok"):
                    cand_probe_cnt[best_t] += 1
                    perturbed_targets.add(best_t)
                    p_env2 = {eid: Bipolar.from_json(fm["p_val"]) for eid, fm in presp2["env_readings"].items()}
                    p_y2 = int(presp2["observed_y"])
                    p_uid2 = str(presp2["receipt_uid"])
                    active_rows.append((x2, p_env2, p_y2, p_uid2))
                    scores = _fit_all_candidates(active_rows)
                    zero_err = [t for t in cand_targets if scores[t][0] == 0]
                    if zero_err:
                        best_t = zero_err[0]

            if len(zero_err) != 1 or not _has_local_causal_witness(best_t, active_rows):
                unknown_count += 1
                sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
                sys.stdout.flush()
                continue

            _err_b, bq, wq = scores[best_t]
            cand_gp = _update_node_n0_weights(gp, bq, wq)
            q_claim = ["N0", f"causal_verified_{cur_pr}_to_{best_t}"] if (cur_pr is not None and cur_pr != best_t) else None
            drain_pol = {f"ch_{cur_pr}_to_N0": "drain_discard"} if (cur_pr is not None and cur_pr != best_t) else {}
            cmsg = {
                "candidate_program_json": cand_gp.to_json(),
                "cmd": "propose_commit",
                "draining_channel_policies": drain_pol,
                "evidence_receipt_uids": [uid for _, _, _, uid in active_rows],
                "proposed_principal_focus": {"H_OLD": None, "N0": best_t},
                "qualitative_transition_claim": q_claim,
            }
            sys.stdout.write(json.dumps(cmsg, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            cresp = json.loads(sys.stdin.readline())
            if cresp.get("ok"):
                switched_last_commit = (best_t != cur_pr)
                gp = cand_gp
                cur_pr = best_t
                committed_once = True
                ticks_since_commit = 0
        elif cur_pr is not None:
            # Fixed-Principal Refit Baseline: principal cannot leave cur_pr, refit weights on recent mismatches
            samples_fix = [({"x_ord": hx, pr_slot: henv[cur_pr]}, hy) for hx, henv, hy in hist_rows[-8:]]
            bq, wq, _op, _th, _err, sops = fit_r1_bucket(samples_fix, all_port_names, allowed_ops=("net",))
            search_ops += sops
            cand_gp = _update_node_n0_weights(gp, bq, wq)
            cmsg = {
                "candidate_program_json": cand_gp.to_json(),
                "cmd": "propose_commit",
                "draining_channel_policies": {},
                "evidence_receipt_uids": [rcpt_uid],
                "proposed_principal_focus": {"H_OLD": None, "N0": cur_pr},
                "qualitative_transition_claim": None,
            }
            sys.stdout.write(json.dumps(cmsg, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            cresp = json.loads(sys.stdin.readline())
            if cresp.get("ok"):
                switched_last_commit = False
                gp = cand_gp
                ticks_since_commit = 0

        sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
        sys.stdout.flush()

    sys.stdout.write(
        json.dumps(
            {
                "cmd": "submit_online",
                "telemetry": {
                    "nonzero_stress_practice_steps": nonzero_stress_practice,
                    "reported_search_ops": search_ops,
                    "unknown_count": unknown_count,
                },
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    sys.stdout.flush()
    return 0


def _update_node_n0_weights(gp: GraphProgramV2, bq: int, wq: Tuple[int, ...]) -> GraphProgramV2:
    p_n0 = gp.node_program("N0")
    new_n0 = NodeProgram(
        p_n0.program_id,
        gp.graph_version + 1,
        p_n0.num_buckets,
        p_n0.capacity_limit,
        0,
        p_n0.actions,
        p_n0.input_ports,
        (signed_to_bipolar(bq),) + p_n0.bias[1:],
        (tuple(signed_to_bipolar(wv) for wv in wq),) + p_n0.weights[1:],
        p_n0.input_conds,
        p_n0.transitions,
        p_n0.output_fields,
    )
    new_progs = tuple(new_n0 if p.program_id == p_n0.program_id else p for p in gp.programs)
    return GraphProgramV2(
        format_version=2,
        graph_version=gp.graph_version + 1,
        programs=new_progs,
        node_to_program=gp.node_to_program,
        candidate_relations=gp.candidate_relations,
        delivery_contracts=gp.delivery_contracts,
        receivers=gp.receivers,
        certified_cycles=gp.certified_cycles,
    )


def _update_node_n_act_weights(gp: GraphProgramV2, bq: int, wq: Tuple[int, ...]) -> GraphProgramV2:
    p_act = gp.node_program("N_ACT")
    new_act = NodeProgram(
        p_act.program_id,
        gp.graph_version + 1,
        p_act.num_buckets,
        p_act.capacity_limit,
        0,
        p_act.actions,
        p_act.input_ports,
        (signed_to_bipolar(bq),) + p_act.bias[1:],
        (tuple(signed_to_bipolar(wv) for wv in wq),) + p_act.weights[1:],
        p_act.input_conds,
        p_act.transitions,
        p_act.output_fields,
    )
    new_progs = tuple(new_act if p.program_id == p_act.program_id else p for p in gp.programs)
    return GraphProgramV2(
        format_version=2,
        graph_version=gp.graph_version + 1,
        programs=new_progs,
        node_to_program=gp.node_to_program,
        candidate_relations=gp.candidate_relations,
        delivery_contracts=gp.delivery_contracts,
        receivers=gp.receivers,
        certified_cycles=gp.certified_cycles,
    )


def _run_stress_capability_worker(init: Mapping[str, Any]) -> int:
    """Interactive equal-net/varying-stress learner: discovers stress necessity via causal probes & proposes `N_ACT -> N0`."""
    gp = GraphProgramV2.from_json(init["initial_program_json"])
    snap = LiveSnapshotV2.from_json(init["initial_snapshot_json"])
    allow_stress_channel = int(init.get("allow_stress_channel", 1)) != 0
    probes_remaining = int(init.get("max_probes", 32))

    cur_focus: Dict[str, Optional[str]] = snap.focus_map()
    epoch_rows: List[Tuple[Bipolar, int, str]] = []
    seen_pts: Set[Tuple[int, int]] = set()
    committed_once = False
    grid_probed = False
    search_ops = 0
    nonzero_stress_practice = 0
    unknown_count = 0

    def _has_eq_net_witness(rows: Sequence[Tuple[Bipolar, int, str]]) -> bool:
        for i in range(len(rows)):
            x1, y1, _ = rows[i]
            for j in range(i + 1, len(rows)):
                x2, y2, _ = rows[j]
                if x1.net == x2.net and x1.stress != x2.stress and y1 != y2:
                    return True
        return False

    def _issue_probe_shift(xb: Bipolar, dc: int) -> None:
        nonlocal probes_remaining
        if probes_remaining <= 0:
            return
        sys.stdout.write(json.dumps({"cmd": "probe_stress_shift", "delta_c": dc, "x_base": xb.to_json()}) + "\n")
        sys.stdout.flush()
        presp = json.loads(sys.stdin.readline())
        probes_remaining = int(presp.get("probes_remaining", probes_remaining))
        if presp.get("ok"):
            xp = Bipolar.from_json(presp["x_in"])
            yp = int(presp["observed_y"])
            uid_p = str(presp["receipt_uid"])
            epoch_rows.append((xp, yp, uid_p))
            seen_pts.add((xp.pos, xp.neg))

    def _issue_probe_point(xp: Bipolar) -> None:
        nonlocal probes_remaining
        if probes_remaining <= 0 or (xp.pos, xp.neg) in seen_pts:
            return
        sys.stdout.write(json.dumps({"cmd": "probe_point", "x_in": xp.to_json()}) + "\n")
        sys.stdout.flush()
        presp = json.loads(sys.stdin.readline())
        probes_remaining = int(presp.get("probes_remaining", probes_remaining))
        if presp.get("ok"):
            xp_r = Bipolar.from_json(presp["x_in"])
            yp_r = int(presp["observed_y"])
            uid_r = str(presp["receipt_uid"])
            epoch_rows.append((xp_r, yp_r, uid_r))
            seen_pts.add((xp_r.pos, xp_r.neg))

    anchor_bases = (
        Bipolar(2, 0),
        Bipolar(0, 2),
        Bipolar(1, 0),
        Bipolar(0, 0),
    )
    span_grid = (
        Bipolar(0, 0), Bipolar(1, 0), Bipolar(0, 1), Bipolar(2, 0), Bipolar(0, 2),
        Bipolar(2, 2), Bipolar(3, 1), Bipolar(1, 3), Bipolar(3, 3), Bipolar(4, 1),
        Bipolar(1, 4), Bipolar(4, 2), Bipolar(2, 4), Bipolar(4, 4), Bipolar(5, 2),
        Bipolar(2, 5), Bipolar(5, 4), Bipolar(4, 5), Bipolar(6, 2), Bipolar(2, 6),
        Bipolar(6, 5), Bipolar(5, 6),
    )

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        msg = json.loads(line)
        if msg.get("cmd") == "done":
            break
        if msg.get("cmd") != "live_tick":
            continue

        x_t = Bipolar.from_json(msg["x_in"])
        obs_act = int(msg["observed_act"])
        deliv_ok = int(msg["delivery_ok"]) != 0
        rcpt_uid = str(msg["receipt_uid"])
        probes_remaining = int(msg["probes_remaining"])

        if x_t.stress > 0:
            nonzero_stress_practice += 1
        epoch_rows.append((x_t, obs_act, rcpt_uid))
        seen_pts.add((x_t.pos, x_t.neg))

        if committed_once and deliv_ok:
            sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
            sys.stdout.flush()
            continue

        if allow_stress_channel:
            if not _has_eq_net_witness(epoch_rows) and probes_remaining > 0:
                _issue_probe_shift(x_t, 3 if x_t.stress <= 2 else -3)
                for xb in anchor_bases:
                    if _has_eq_net_witness(epoch_rows) or probes_remaining <= 0:
                        break
                    _issue_probe_point(xb)
                    if probes_remaining <= 0:
                        break
                    _issue_probe_shift(xb, 3)

            if cur_focus.get("N_ACT") is None and not _has_eq_net_witness(epoch_rows):
                unknown_count += 1
                sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
                sys.stdout.flush()
                continue

            if not grid_probed and probes_remaining > 0:
                grid_probed = True
                for gp_pt in span_grid:
                    if probes_remaining <= 0:
                        break
                    _issue_probe_point(gp_pt)

            samples_act = [({"in_net": xr.net, "in_stress": xr.stress}, yr) for xr, yr, _ in epoch_rows]
            bq, wq, _op, th, err_cnt, sops = fit_r1_bucket(
                samples_act, ("in_net", "in_stress"), allowed_ops=("net_ge",)
            )
            search_ops += sops
            if err_cnt == 0:
                cand_gp = _update_node_n_act_weights(gp, bq - th, wq)
                q_claim = ["N_ACT", "equal_net_stress_witness"] if cur_focus.get("N_ACT") is None else None
                cmsg = {
                    "candidate_program_json": cand_gp.to_json(),
                    "cmd": "propose_commit",
                    "evidence_receipt_uids": [rcpt_uid],
                    "proposed_principal_focus": {"N0": None, "N_ACT": "N0"},
                    "qualitative_transition_claim": q_claim,
                }
                sys.stdout.write(json.dumps(cmsg, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                cresp = json.loads(sys.stdin.readline())
                if cresp.get("ok"):
                    gp = cand_gp
                    cur_focus["N_ACT"] = "N0"
                    committed_once = True
            else:
                unknown_count += 1
        else:
            # ScalarNet baseline: sees ONLY in_net = x.net (w_stress forced to 0, principal stays None)
            samples_net = [({"in_net": xr.net}, yr) for xr, yr, _ in epoch_rows]
            bq, wq_net, _op, th, err_cnt, sops = fit_r1_bucket(
                samples_net, ("in_net",), allowed_ops=("net_ge",)
            )
            search_ops += sops
            if err_cnt == 0:
                cand_gp = _update_node_n_act_weights(gp, bq - th, (wq_net[0], 0))
                cmsg = {
                    "candidate_program_json": cand_gp.to_json(),
                    "cmd": "propose_commit",
                    "evidence_receipt_uids": [rcpt_uid],
                    "proposed_principal_focus": {"N0": None, "N_ACT": None},
                    "qualitative_transition_claim": None,
                }
                sys.stdout.write(json.dumps(cmsg, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                cresp = json.loads(sys.stdin.readline())
                if cresp.get("ok"):
                    gp = cand_gp
                    committed_once = True
            else:
                unknown_count += 1

        sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
        sys.stdout.flush()

    sys.stdout.write(
        json.dumps(
            {
                "cmd": "submit_stress",
                "telemetry": {
                    "nonzero_stress_practice_steps": nonzero_stress_practice,
                    "reported_search_ops": search_ops,
                    "unknown_count": unknown_count,
                },
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    sys.stdout.flush()
    return 0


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


def _run_deep_suffix_seq_worker(init: Mapping[str, Any]) -> int:
    """Generic adaptive common-suffix sequential learner (Zero L*/RPNI)."""
    pub = init["public_spec"]
    actions = tuple(str(a) for a in pub["actions"])
    alpha = tuple(a for a in actions if a != "READ")
    out_min = int(pub["output_min"])
    out_max = int(pub["output_max"])
    max_queries = int(pub["max_queries"])
    max_ep_len = int(pub["max_episode_len"])
    max_buckets = int(init["max_buckets"])
    raw_msl = init.get("max_suffix_len")
    max_suffix_len = None if raw_msl is None else int(raw_msl)
    learner_seed = int(init.get("learner_seed", 1))

    ep_cache: Dict[Tuple[str, ...], Tuple[int, ...]] = {}
    queries_remaining = max_queries

    def query_seq(seq: Tuple[str, ...]) -> Optional[Tuple[int, ...]]:
        nonlocal queries_remaining
        if seq in ep_cache:
            return ep_cache[seq]
        if queries_remaining <= 0 or len(seq) + 1 > max_ep_len:
            return None
        steps = [{"action": sym, "inputs": {}, "principal": None} for sym in list(seq) + ["READ"]]
        sys.stdout.write(json.dumps({"cmd": "query", "steps": steps}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        resp = json.loads(sys.stdin.readline())
        queries_remaining = int(resp.get("queries_remaining", queries_remaining - 1))
        if not resp.get("ok"):
            return None
        outs = tuple(int(v) for v in resp["outputs"])
        ep_cache[seq] = outs
        return outs

    base_gp = _build_initial_gp_v2(
        actions=actions,
        port_specs=(),
        cand_rels=(),
        reg_recs=(),
        out_min=out_min,
        out_max=out_max,
        num_buckets=1,
        capacity_limit=max_buckets,
    )
    disc = discover_automaton_common_suffix(
        alpha,
        query_seq,
        max_states=max_buckets,
        max_ep_len=max_ep_len,
        max_suffix_len=max_suffix_len,
        rng_seed=learner_seed,
    )
    gp = compile_flat_gp_from_discovery(
        disc,
        base_gp=base_gp,
        capacity_limit=max_buckets,
        out_min=out_min,
        out_max=out_max,
        include_read_action=("READ" in actions),
    )
    snap_fin = make_initial_snapshot_v2(gp, {"N0": None})
    status = "CONVERGED" if (not disc.exhausted_budget and not disc.capacity_wall_hit) else "BUDGET_OR_CAP_LIMITED"
    submit_msg = {
        "cmd": "submit",
        "program_json": gp.to_json(),
        "snapshot_json": snap_fin.to_json(),
        "status": status,
        "telemetry": {
            "capacity_wall_hit": 1 if disc.capacity_wall_hit else 0,
            "edge_reassign_count": 0,
            "max_witness_suffix_depth": disc.max_witness_suffix_depth,
            "merge_count": 0,
            "nonzero_stress_practice_steps": 0,
            "principal_switch_count": 0,
            "reported_search_ops": disc.search_ops,
            "resplit_after_merge_count": 0,
            "split_count": max(0, disc.num_states - 1),
            "unknown_count": disc.unknown_count,
            "witness_count": len(disc.witness_suffixes),
        },
    }
    sys.stdout.write(json.dumps(submit_msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


def _run_online_product_mitosis_worker(init: Mapping[str, Any]) -> int:
    """Interactive online sequential product factorization (x), cross-intervention & mitosis hot-handoff worker."""
    gp = GraphProgramV2.from_json(init["initial_program_json"])
    snap = LiveSnapshotV2.from_json(init["initial_snapshot_json"])
    max_buckets = int(init["max_buckets"])
    allow_product_factor = int(init.get("allow_product_factor", 1)) != 0
    allow_mitosis = int(init.get("allow_mitosis", 1)) != 0
    max_queries = int(init.get("max_queries", 220))
    max_ep_len = int(init.get("max_ep_len", 24))
    learner_seed = int(init.get("learner_seed", 1))

    prog0 = gp.node_program("N0")
    alpha = tuple(a for a in prog0.actions if a != "READ")
    queries_used = 0
    symbols_used = 0
    ep_cache: Dict[Tuple[str, ...], Tuple[int, ...]] = {}
    probe_receipt_uids: List[str] = []

    def query_seq(seq: Tuple[str, ...]) -> Optional[Tuple[int, ...]]:
        nonlocal queries_used, symbols_used
        if seq in ep_cache:
            return ep_cache[seq]
        if queries_used >= max_queries or len(seq) + 1 > max_ep_len:
            return None
        req = {"cmd": "probe_seq", "seq": list(seq)}
        sys.stdout.write(json.dumps(req, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        resp = json.loads(sys.stdin.readline())
        queries_used = max(queries_used, int(resp.get("queries_used", queries_used)))
        symbols_used = max(symbols_used, int(resp.get("symbols_used", symbols_used)))
        if not resp.get("ok"):
            return None
        outs = tuple(int(v) for v in resp["outputs"])
        ep_cache[seq] = outs
        if resp.get("receipt_uid"):
            probe_receipt_uids.append(str(resp["receipt_uid"]))
        return outs

    def query_counts() -> Tuple[int, int]:
        return queries_used, symbols_used

    live_history: List[Tuple[str, int]] = []
    live_receipt_uids: List[str] = []

    discovery_ran = False
    cand_gp: Optional[GraphProgramV2] = None
    cand_focus: Dict[str, Optional[str]] = {"N0": None}
    factor_cert_meta: Dict[str, Any] = {}
    capacity_wall_witness: Dict[str, Any] = {}
    coupling_witness: Dict[str, Any] = {}
    outcome_status = "PENDING"
    committed = False
    coupling_detected = 0
    mitosis_triggered = 0
    uses_factored = 0
    queries_at_disc = 0
    symbols_at_disc = 0
    joint_states_at_disc = 0
    ci_passed = 0
    ci_total = 0
    search_ops = 0
    unknown_count = 0
    handoff_wait_unknown = 0
    max_witness_depth = 0
    last_reason = "NOT_READY"

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        msg = json.loads(line)
        if msg.get("cmd") == "done":
            break
        if msg.get("cmd") != "live_tick":
            continue

        act_t = str(msg["action"])
        obs_y = int(msg["observed_out"])
        rcpt_uid = str(msg["receipt_uid"])
        live_history.append((act_t, obs_y))
        live_receipt_uids.append(rcpt_uid)

        if not discovery_ran:
            discovery_ran = True
            if allow_product_factor:
                out_f = discover_and_certify_product_factors(
                    alpha,
                    query_seq,
                    base_gp=gp,
                    node_capacity=max_buckets,
                    max_ep_len=max_ep_len,
                    allow_mitosis=allow_mitosis,
                    query_counter_fn=query_counts,
                    rng_seed=learner_seed,
                )
                search_ops += out_f.search_ops
                outcome_status = out_f.status
                factor_cert_meta = out_f.factor_cert_meta
                capacity_wall_witness = out_f.capacity_wall_witness
                coupling_witness = out_f.coupling_witness
                queries_at_disc = out_f.queries_at_factor_discovery
                symbols_at_disc = out_f.symbols_at_factor_discovery
                joint_states_at_disc = out_f.joint_states_explored_at_factor_discovery
                ci_passed = out_f.cross_intervention_checks_passed
                ci_total = out_f.cross_intervention_checks_total
                if out_f.status == "COUPLING_DETECTED":
                    coupling_detected = 1
                    unknown_count += 1
                    last_reason = "COUPLING_DETECTED"
                elif out_f.status in ("UNKNOWN_INCOMPLETE_CROSS_INTERVENTION", "NO_BIPARTITION", "CAPACITY_WALL_NO_MITOSIS"):
                    unknown_count += 1
                    last_reason = out_f.status
                elif out_f.candidate_gp is not None:
                    cand_gp = out_f.candidate_gp
                    cand_focus = dict(out_f.proposed_focus)
                    uses_factored = 1 if out_f.uses_factored_transition else 0
                    last_reason = "CANDIDATE_READY"
            else:
                disc = discover_automaton_common_suffix(
                    alpha,
                    query_seq,
                    max_states=max_buckets,
                    max_ep_len=max_ep_len,
                    max_suffix_len=None,
                    rng_seed=learner_seed,
                )
                search_ops += disc.search_ops
                max_witness_depth = disc.max_witness_suffix_depth
                queries_at_disc = queries_used
                symbols_at_disc = symbols_used
                joint_states_at_disc = disc.num_states
                if disc.capacity_wall_hit:
                    outcome_status = "CAPACITY_WALL_FLAT"
                    capacity_wall_witness = {
                        "node_capacity": max_buckets,
                        "prefixes": [list(p) for p in disc.capacity_wall_prefixes],
                        "witnesses": [[ia, ib, list(w), ya, yb] for ia, ib, w, ya, yb in disc.capacity_wall_witnesses],
                    }
                    unknown_count += 1
                    last_reason = "CAPACITY_WALL_FLAT"
                elif disc.exhausted_budget:
                    outcome_status = "UNKNOWN_BUDGET_LIMITED"
                    unknown_count += 1
                    last_reason = "UNKNOWN_BUDGET_LIMITED"
                else:
                    outcome_status = "FLAT_READY"
                    cand_gp = compile_flat_gp_from_discovery(
                        disc,
                        base_gp=gp,
                        capacity_limit=max_buckets,
                        out_min=0,
                        out_max=4,
                        include_read_action=("READ" in prog0.actions),
                        graph_version=gp.graph_version + 1,
                    )
                    cand_focus = {"N0": None}
                    last_reason = "CANDIDATE_READY"

        if (not committed) and cand_gp is not None:
            compat_states, unique_moore = recover_compatible_live_states(cand_gp, cand_focus, live_history)
            if (not compat_states) or (not unique_moore):
                handoff_wait_unknown += 1
                unknown_count += 1
                last_reason = "UNKNOWN_AMBIGUOUS_HANDOFF"
            else:
                s_cur = compat_states[0]
                nids = sorted(cand_gp.node_ids())
                proposed_buckets = {nid: int(s_cur[i]) for i, nid in enumerate(nids)}
                cmsg = {
                    "candidate_program_json": cand_gp.to_json(),
                    "capacity_wall_witness": capacity_wall_witness,
                    "cmd": "propose_commit",
                    "evidence_receipt_uids": probe_receipt_uids + live_receipt_uids,
                    "factor_cert_meta": factor_cert_meta,
                    "proposed_live_buckets": proposed_buckets,
                    "proposed_principal_focus": cand_focus,
                }
                sys.stdout.write(json.dumps(cmsg, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                cresp = json.loads(sys.stdin.readline())
                if cresp.get("ok"):
                    committed = True
                    gp = cand_gp
                    mitosis_triggered = 1 if len(cand_gp.node_ids()) > 1 else 0
                    last_reason = "COMMITTED"
                else:
                    last_reason = str(cresp.get("reason", "REJECTED"))
                    unknown_count += 1

        sys.stdout.write(json.dumps({"cmd": "advance"}) + "\n")
        sys.stdout.flush()

    sys.stdout.write(
        json.dumps(
            {
                "cmd": "submit_phase2",
                "status": outcome_status,
                "telemetry": {
                    "capacity_wall_witness_present": 1 if capacity_wall_witness else 0,
                    "committed": 1 if committed else 0,
                    "coupling_detected": coupling_detected,
                    "coupling_witness": coupling_witness,
                    "cross_intervention_checks_passed": ci_passed,
                    "cross_intervention_checks_total": ci_total,
                    "handoff_wait_unknown_count": handoff_wait_unknown,
                    "joint_states_explored_at_factor_discovery": joint_states_at_disc,
                    "last_reason": last_reason,
                    "max_witness_suffix_depth": max_witness_depth,
                    "mitosis_triggered": mitosis_triggered,
                    "outcome_status": outcome_status,
                    "queries_at_factor_discovery": queries_at_disc,
                    "reported_search_ops": search_ops,
                    "symbols_at_factor_discovery": symbols_at_disc,
                    "unknown_count": unknown_count,
                    "uses_factored_transition": uses_factored,
                },
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    sys.stdout.flush()
    return 0


def _run_param_backprop_patch_worker(init: Mapping[str, Any]) -> int:
    """Generic fixed-graph parameter revision worker (R1 coordinate comparators or bipolar backprop)."""
    gp0 = GraphProgramV2.from_json(init["program_json"])
    trainable_nodes = tuple(str(x) for x in init["trainable_nodes"])
    strategy = str(init["strategy"])
    use_old_sup = int(init.get("use_old_supervision", 1)) != 0
    max_param = int(init.get("max_param", 8))
    n_epochs = int(init.get("n_epochs", 120))
    n_restarts = int(init.get("n_restarts", 4))
    learner_seed = int(init.get("learner_seed", 1))
    allow_readout_fit = int(init.get("allow_readout_op_fit", 0)) != 0
    raw_wc = init.get("weight_caps")
    weight_caps = {str(k): int(v) for k, v in raw_wc.items()} if isinstance(raw_wc, Mapping) else None
    raw_bc = init.get("bias_caps")
    bias_caps = {str(k): int(v) for k, v in raw_bc.items()} if isinstance(raw_bc, Mapping) else None
    enable_gauge_align = int(init.get("enable_gauge_align", 1)) != 0
    enable_dead_prune = int(init.get("enable_dead_prune", 1)) != 0
    enable_ste_qat = int(init.get("enable_ste_qat", 1)) != 0
    use_anchor_init = int(init.get("use_anchor_init", 0)) != 0
    lr_permille = int(init["lr_permille"]) if init.get("lr_permille") is not None else None

    def _parse_targ(raw_t: Mapping[str, Any]) -> SupervisionTarget:
        tv = raw_t["target_value"]
        if isinstance(tv, dict) and "__bipolar__" in tv:
            tv = Bipolar.from_json(tv["__bipolar__"])
        elif isinstance(tv, list):
            tv = Bipolar(int(tv[0]), int(tv[1]))
        else:
            tv = int(tv)
        return SupervisionTarget(
            tick_idx=int(raw_t["tick_idx"]),
            receiver_id=str(raw_t["receiver_id"]),
            field_name=str(raw_t["field_name"]),
            target_value=tv,
            loss_weight=int(raw_t.get("loss_weight", 1)),
            loss_kind=str(raw_t.get("loss_kind", "sq")),
        )

    episodes = []
    for raw_ep in init["episodes"]:
        ep_snap = LiveSnapshotV2.from_json(raw_ep["snapshot_json"])
        ep_frames = tuple(deserialize_external_frame(fr) for fr in raw_ep["frames"])
        ep_new = tuple(_parse_targ(t) for t in raw_ep["new_targets"])
        ep_old = tuple(_parse_targ(t) for t in raw_ep.get("old_targets", ()))
        episodes.append((ep_snap, ep_frames, ep_new, ep_old))

    if strategy in ("r1_coord_frozen", "r1_coord_expanded"):
        # Fit the designated output/target node (last in trainable_nodes) against assembled forward inputs
        target_nid = trainable_nodes[-1]
        prog_t = gp0.node_program(target_nid)
        port_names = tuple(p.port_id for p in prog_t.input_ports)
        samples: List[Tuple[Mapping[str, Any], int]] = []
        search_ops = 0
        for ep_snap, ep_frames, ep_new, _ep_old in episodes:
            tape = replay_graph_with_tape(gp0, ep_snap, ep_frames)
            search_ops += tape.num_ticks * len(tape.schedule)
            for nt in ep_new:
                step_t = tape.node_steps[(nt.tick_idx, target_nid)]
                s_in = {k: v for k, v in step_t.slot_raw_inputs}
                samples.append((s_in, int(nt.target_value)))

        if strategy == "r1_coord_frozen":
            from native_clunity_v2.learner.frozen_spec import FROZEN_NATIVE_READOUT_OPS

            ops_allowed = FROZEN_NATIVE_READOUT_OPS if allow_readout_fit else ("net",)
            b_val, w_vec, op_sel, th_sel, _err_c, s_ops = fit_r1_bucket(
                samples,
                port_names,
                allowed_ops=ops_allowed,
            )
            search_ops += s_ops
        else:
            wc_t = weight_caps.get(target_nid, max_param) if weight_caps is not None else max_param
            bc_t = bias_caps.get(target_nid, max_param) if bias_caps is not None else max_param
            b_val, w_vec, op_sel, th_sel, _err_c, s_ops = fit_single_node_coord_expanded(
                samples,
                port_names,
                allowed_ops=("net",),
                w_min=-wc_t,
                w_max=wc_t,
                b_min=-bc_t,
                b_max=bc_t,
                max_iters=20,
            )
            search_ops += s_ops

        new_ver = gp0.graph_version + 1
        new_progs: Dict[str, NodeProgram] = {}
        new_ntp: List[Tuple[str, str]] = []
        for nid in gp0.node_ids():
            p_orig = gp0.node_program(nid)
            if nid != target_nid:
                new_progs[p_orig.program_id] = p_orig
                new_ntp.append((nid, p_orig.program_id))
            else:
                out_rules = p_orig.output_fields
                if allow_readout_fit and len(out_rules) >= 1:
                    r0 = out_rules[0]
                    out_rules = (
                        ProjectionRule(
                            r0.field_name,
                            op_sel,
                            param_a=(th_sel if op_sel == "net_ge" else 1),
                            param_b=0,
                            result_kind=r0.result_kind,
                            bit_width=r0.bit_width,
                            readout_cost=r0.readout_cost,
                        ),
                    ) + out_rules[1:]
                new_progs[p_orig.program_id] = NodeProgram(
                    program_id=p_orig.program_id,
                    version=new_ver,
                    num_buckets=p_orig.num_buckets,
                    capacity_limit=p_orig.capacity_limit,
                    init_bucket=p_orig.init_bucket,
                    actions=p_orig.actions,
                    input_ports=p_orig.input_ports,
                    bias=(signed_to_bipolar(b_val),) + p_orig.bias[1:],
                    weights=(tuple(signed_to_bipolar(wv) for wv in w_vec),) + p_orig.weights[1:],
                    input_conds=p_orig.input_conds,
                    transitions=p_orig.transitions,
                    output_fields=out_rules,
                    factored_transition=p_orig.factored_transition,
                    fixed_point_certs=(),
                )
                new_ntp.append((nid, p_orig.program_id))
        cand_gp = GraphProgramV2(
            format_version=gp0.format_version,
            graph_version=new_ver,
            programs=tuple(new_progs.values()),
            node_to_program=tuple(new_ntp),
            candidate_relations=gp0.candidate_relations,
            delivery_contracts=gp0.delivery_contracts,
            receivers=gp0.receivers,
        )
        old_v, new_e, new_l1, _n1, eval_ops = _eval_discrete_gp(cand_gp, episodes, use_old_supervision=True)
        search_ops += eval_ops
        # Compute raw old_train_violations directly
        from native_clunity_v2.learner.bipolar_backprop import backward_graph_tape

        old_viol_raw = 0
        for ep_snap, ep_frames, _nt, ep_old in episodes:
            if ep_old:
                sv = LiveSnapshotV2(
                    cand_gp.graph_version,
                    ep_snap.tick_idx,
                    ep_snap.live_step_seq,
                    ep_snap.node_buckets,
                    ep_snap.principal_focus,
                    ep_snap.channel_buffers,
                    ep_snap.draining_packets,
                )
                old_viol_raw += backward_graph_tape(replay_graph_with_tape(cand_gp, sv, ep_frames), ep_old).exact_errors
        tel = {
            "epochs_run": 0,
            "new_train_exact_errors": int(new_e),
            "new_train_l1_loss": int(new_l1),
            "old_train_violations": int(old_viol_raw),
            "restarts_run": 1,
            "training_ops": int(search_ops),
        }
    elif strategy == "bipolar_backprop":
        res_bp = revise_parameters_backprop(
            gp0,
            episodes,
            trainable_nodes=trainable_nodes,
            use_old_supervision=use_old_sup,
            max_param=max_param,
            n_epochs=n_epochs,
            n_restarts=n_restarts,
            learner_seed=learner_seed,
            weight_caps=weight_caps,
            bias_caps=bias_caps,
            enable_gauge_align=enable_gauge_align,
            enable_dead_prune=enable_dead_prune,
            enable_ste_qat=enable_ste_qat,
            use_anchor_init=use_anchor_init,
            lr_permille=lr_permille,
        )
        cand_gp = res_bp.candidate_gp
        tel = {
            "epochs_run": int(res_bp.epochs_run),
            "new_train_exact_errors": int(res_bp.new_train_exact_errors),
            "new_train_l1_loss": int(res_bp.new_train_l1_loss),
            "old_train_violations": int(res_bp.old_train_violations),
            "restarts_run": int(res_bp.restarts_run),
            "training_ops": int(res_bp.training_ops),
        }
    else:
        raise ValueError(f"Unknown parameter revision strategy: {strategy!r}")

    sys.stdout.write(
        json.dumps(
            {
                "cmd": "submit_param_patch",
                "candidate_program_json": cand_gp.to_json(),
                "telemetry": tel,
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    sys.stdout.flush()
    return 0


def main() -> int:
    _assert_zero_leak_imports()
    init_line = sys.stdin.readline()
    if not init_line:
        return 1
    init = json.loads(init_line)
    if init.get("cmd") != "init":
        return 1

    if init.get("mode") == "online_drift":
        return _run_online_drift_worker(init)
    if init.get("mode") == "stress_capability":
        return _run_stress_capability_worker(init)
    if init.get("mode") == "deep_suffix_seq":
        return _run_deep_suffix_seq_worker(init)
    if init.get("mode") == "online_product_mitosis":
        return _run_online_product_mitosis_worker(init)
    if init.get("mode") == "param_backprop_patch":
        return _run_param_backprop_patch_worker(init)

    pub = init["public_spec"]
    scheduler = str(init["scheduler"])
    active_stress_probe = int(init.get("active_stress_probe", 0)) != 0
    max_buckets = int(init["max_buckets"])
    init_buckets = int(init.get("init_buckets", 1))
    allow_quotient_merge = int(init["allow_quotient_merge"]) != 0
    allow_structural_growth = int(init["allow_structural_growth"]) != 0
    learner_seed_const = int(init["learner_seed"]) & ((1 << 64) - 1)
    rng = learner_seed_const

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
    symbols_remaining: Optional[int] = None if pub.get("max_symbols") is None else int(pub["max_symbols"])

    ext_port_names = tuple(p.port_id for p in port_specs if p.accepts_external)
    all_port_names = tuple(p.port_id for p in port_specs)

    queries_remaining = max_queries
    ep_cache: Dict[Any, Tuple[Tuple[int, ...], Tuple[Any, ...]]] = {}
    episodes: List[ObservedEpisodeV2] = []
    seen_ep_keys: Set[Any] = set()

    def query_env(steps_dicts: Sequence[Mapping[str, Any]]) -> Optional[Tuple[Tuple[int, ...], Tuple[Any, ...]]]:
        nonlocal queries_remaining, symbols_remaining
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
        if symbols_remaining is not None and len(steps_dicts) > symbols_remaining:
            return None
        msg = {"cmd": "query", "steps": list(steps_dicts)}
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        resp = json.loads(sys.stdin.readline())
        queries_remaining = int(resp.get("queries_remaining", queries_remaining - 1))
        if resp.get("symbols_remaining") is not None:
            symbols_remaining = int(resp["symbols_remaining"])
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

        def make_step_list(
            pref: Tuple[str, ...], rng_loc: int, q_hint: int = 0, use_stress: bool = False
        ) -> Tuple[List[Dict[str, Any]], int]:
            out_s: List[Dict[str, Any]] = []
            prog_cur = gp.node_program("N0")
            b_hint = prog_cur.bias[q_hint] if q_hint < len(prog_cur.bias) else BIPOLAR_ZERO
            w_hint = prog_cur.weights[q_hint][0] if (q_hint < len(prog_cur.weights) and prog_cur.weights[q_hint]) else BIPOLAR_ZERO
            for s_i, sym in enumerate(list(pref) + ["READ"]):
                in_d: Dict[str, Any] = {}
                if has_bip_ext:
                    pid = next(iter(pmap))
                    if use_stress and active_stress_probe:
                        # Only enabled in dedicated StressProbe arm: maximize predicted confluence stress!
                        cand_b = max(
                            bp_cands,
                            key=lambda b: (
                                b_hint.add(w_hint.mul(b)).stress,
                                b.pos + b.neg,
                                1 if (b.pos > 0 and b.neg > 0) else 0,
                                b.pos,
                            ),
                        )
                        in_d[pid] = cand_b.to_json()
                    elif symbols_remaining is not None:
                        # Phase 1.2 decoupled mode: exact deterministic prefix-step-keyed external input
                        in_d[pid] = _det_bipolar_for_prefix_step(learner_seed_const, pref, s_i, bp_cands).to_json()
                    else:
                        rng_loc = lcg_next(rng_loc)
                        in_d[pid] = bp_cands[(rng_loc >> 16) % len(bp_cands)].to_json()
                out_s.append({"action": sym, "inputs": in_d, "principal": None})
            return out_s, rng_loc

        def query_seq_probe(pref: Tuple[str, ...], use_stress: bool = False, q_h: int = 0) -> Optional[Tuple[int, ...]]:
            nonlocal rng
            if len(pref) + 1 > max_ep_len:
                return None
            st_list, rng = make_step_list(pref, rng, q_h, use_stress)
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
        while queries_remaining > 0 and (symbols_remaining is None or symbols_remaining >= 2) and tick_counter < 240:
            tick_counter += 1
            before_eps = len(episodes)
            ranked_edges = _rank_edges_by_scheduler(scheduler, ev, active_buckets, alpha, tick_counter)
            batch_probed = 0
            eff_sched = "Uniform" if (tick_counter % 5 == 4) else scheduler
            for q_src, a_edge in ranked_edges:
                if batch_probed >= 4 or queries_remaining <= 0 or (symbols_remaining is not None and symbols_remaining < 2):
                    break
                if q_src not in ev.access_prefix_by_bucket:
                    continue
                base_pref = ev.access_prefix_by_bucket[q_src]
                cand1 = base_pref + (a_edge,)
                if len(cand1) + 1 <= max_ep_len:
                    before_c = len(episodes)
                    r_q = query_seq_probe(cand1, use_stress=(eff_sched == "Stress" and active_stress_probe), q_h=q_src)
                    if r_q is not None and len(episodes) > before_c:
                        batch_probed += 1
                        continue
                for att_i in range(3):
                    suf = _det_suffix_for_edge(learner_seed_const, base_pref, a_edge, att_i, alpha)
                    cand2 = base_pref + (a_edge,) + suf
                    if len(cand2) + 1 <= max_ep_len:
                        before_c = len(episodes)
                        r_q2 = query_seq_probe(cand2, use_stress=(eff_sched == "Stress" and active_stress_probe), q_h=q_src)
                        if r_q2 is None:
                            break
                        if len(episodes) > before_c:
                            batch_probed += 1
                            break

            if batch_probed == 0 and queries_remaining > 0 and (symbols_remaining is None or symbols_remaining >= 2):
                max_w = max(1, min(14, max_ep_len - 1))
                for fw_i in range(16):
                    if batch_probed >= 4 or queries_remaining <= 0 or (symbols_remaining is not None and symbols_remaining < 2):
                        break
                    wlen = 1 + _det_hash_idx(f"fw|{tick_counter}|{fw_i}|len", learner_seed_const, max_w)
                    rw = tuple(alpha[_det_hash_idx(f"fw|{tick_counter}|{fw_i}|s{j}", learner_seed_const, len(alpha))] for j in range(wlen))
                    before_c = len(episodes)
                    if query_seq_probe(rw, use_stress=(eff_sched == "Stress" and active_stress_probe), q_h=0) is None:
                        continue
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
