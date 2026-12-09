"""Native CLUnity v2 Active Common-Suffix & Causal-Trace Deep-State Discovery (Zero L*/RPNI)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from clunity_ref_v2.types_and_algebra import (
    BIPOLAR_ZERO,
    Bipolar,
    DeliveryContract,
    FieldRoute,
    GraphProgramV2,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    TransitionEntry,
)

from .r1_local_fit import signed_to_bipolar


@dataclass(frozen=True)
class DeepAutomatonDiscoveryResult:
    num_states: int
    init_state: int
    actions: Tuple[str, ...]
    state_outputs: Tuple[int, ...]
    transitions: Dict[Tuple[int, str], int]
    access_prefixes: Tuple[Tuple[str, ...], ...]
    witness_suffixes: Tuple[Tuple[str, ...], ...]
    pair_witnesses: Dict[Tuple[int, int], Tuple[Tuple[str, ...], int, int]]
    max_witness_suffix_depth: int
    capacity_wall_hit: bool
    capacity_wall_prefixes: Tuple[Tuple[str, ...], ...]
    capacity_wall_witnesses: Tuple[Tuple[int, int, Tuple[str, ...], int, int], ...]
    search_ops: int
    unknown_count: int
    exhausted_budget: bool
    explored_trace_prefixes: Tuple[Tuple[str, ...], ...]


def _det_action_walk(alpha: Tuple[str, ...], length: int, salt: int, seed: int) -> Tuple[str, ...]:
    out: List[str] = []
    for idx in range(length):
        h = hashlib.sha256(f"{seed}|{salt}|{length}|{idx}".encode("utf-8")).digest()
        out.append(alpha[int.from_bytes(h[:8], "big") % len(alpha)])
    return tuple(out)


def discover_automaton_common_suffix(
    alpha: Tuple[str, ...],
    query_fn: Callable[[Tuple[str, ...]], Optional[Tuple[int, ...]]],
    *,
    max_states: int,
    max_ep_len: int,
    max_suffix_len: Optional[int] = None,
    rng_seed: int = 1,
    initial_cache: Optional[Dict[Tuple[str, ...], int]] = None,
    initial_episodes: Optional[Sequence[Tuple[Tuple[str, ...], Tuple[int, ...]]]] = None,
) -> DeepAutomatonDiscoveryResult:
    """Discovers finite-state dynamics strictly from common-suffix separation & causal trace discrepancies.

    `query_fn(seq)` returns tuple `[y(seq[:0]), y(seq[:1]), ..., y(seq)]` of length `len(seq) + 1`,
    or `None` when query/symbol budget is exhausted.
    """
    eff_cap = (max_ep_len - 1) if (max_suffix_len is None or max_suffix_len <= 0) else min(max_suffix_len, max_ep_len - 1)
    max_prefix_cap = max(1, max_ep_len - 1)

    out_cache: Dict[Tuple[str, ...], int] = dict(initial_cache) if initial_cache is not None else {}
    episodes_raw: List[Tuple[Tuple[str, ...], Tuple[int, ...]]] = (
        list(initial_episodes) if initial_episodes is not None else []
    )
    explored_prefixes_order: List[Tuple[str, ...]] = list(out_cache.keys())
    explored_prefixes_set: Set[Tuple[str, ...]] = set(explored_prefixes_order)
    exhausted_budget = False
    search_ops = 0
    unknown_count = 0

    def _record_episode(seq: Tuple[str, ...], outs: Tuple[int, ...]) -> None:
        episodes_raw.append((seq, outs))
        for k in range(min(len(seq) + 1, len(outs))):
            pk = seq[:k]
            if pk not in out_cache:
                out_cache[pk] = int(outs[k])
            if pk not in explored_prefixes_set:
                explored_prefixes_set.add(pk)
                explored_prefixes_order.append(pk)

    def eval_prefix(seq: Tuple[str, ...]) -> Optional[int]:
        nonlocal exhausted_budget, search_ops
        if seq in out_cache:
            return out_cache[seq]
        if len(seq) > max_prefix_cap:
            return None
        res = query_fn(seq)
        search_ops += 1
        if res is None:
            exhausted_budget = True
            return None
        _record_episode(seq, res)
        return out_cache.get(seq)

    # ---- Phase 1: Adaptive-Depth Signal Discovery ----
    y0 = eval_prefix(())
    if y0 is None:
        return DeepAutomatonDiscoveryResult(
            num_states=1,
            init_state=0,
            actions=alpha,
            state_outputs=(0,),
            transitions={(0, a): 0 for a in alpha},
            access_prefixes=((),),
            witness_suffixes=((),),
            pair_witnesses={},
            max_witness_suffix_depth=0,
            capacity_wall_hit=False,
            capacity_wall_prefixes=(),
            capacity_wall_witnesses=(),
            search_ops=search_ops,
            unknown_count=1,
            exhausted_budget=True,
            explored_trace_prefixes=tuple(explored_prefixes_order),
        )

    # Probe depth ladder to discover non-constant output without guessing state counts
    for a in alpha:
        eval_prefix((a,))
    if len(set(out_cache.values())) < 2:
        for depth in (4, 8, 12, 16, 22):
            d_eff = min(depth, max_prefix_cap)
            if d_eff < 2:
                continue
            for a in alpha:
                eval_prefix((a,) * d_eff)
                if len(set(out_cache.values())) >= 2 or exhausted_budget:
                    break
            if len(set(out_cache.values())) >= 2 or exhausted_budget:
                break
            for salt in range(3):
                walk = _det_action_walk(alpha, d_eff, salt, rng_seed)
                eval_prefix(walk)
                if len(set(out_cache.values())) >= 2 or exhausted_budget:
                    break
            if len(set(out_cache.values())) >= 2 or exhausted_budget:
                break

    reps: List[Tuple[str, ...]] = [()]
    witness_list: List[Tuple[str, ...]] = [()]
    witness_set: Set[Tuple[str, ...]] = {()}
    pair_witnesses: Dict[Tuple[int, int], Tuple[Tuple[str, ...], int, int]] = {}
    max_witness_depth = 0

    def add_witness(w: Tuple[str, ...]) -> bool:
        nonlocal max_witness_depth
        if len(w) > eff_cap:
            return False
        if w in witness_set:
            return False
        witness_set.add(w)
        witness_list.append(w)
        witness_list.sort(key=lambda x: (len(x), x))
        if len(w) > max_witness_depth:
            max_witness_depth = len(w)
        return True

    def try_pair_separate(u1: Tuple[str, ...], u2: Tuple[str, ...]) -> Optional[Tuple[Tuple[str, ...], int, int]]:
        nonlocal max_witness_depth
        for w in witness_list:
            if len(w) > eff_cap:
                continue
            if len(u1) + len(w) > max_prefix_cap or len(u2) + len(w) > max_prefix_cap:
                continue
            v1 = eval_prefix(u1 + w)
            v2 = eval_prefix(u2 + w)
            if v1 is None or v2 is None:
                continue
            if v1 != v2:
                if len(w) > max_witness_depth:
                    max_witness_depth = len(w)
                return w, v1, v2
        return None

    transitions: Dict[Tuple[int, str], int] = {(0, a): 0 for a in alpha}
    capacity_wall_hit = False
    capacity_wall_prefixes: Tuple[Tuple[str, ...], ...] = ()
    capacity_wall_witnesses: Tuple[Tuple[int, int, Tuple[str, ...], int, int], ...] = ()

    def run_sim(seq: Tuple[str, ...]) -> List[int]:
        qs = [0]
        q = 0
        for a in seq:
            q = transitions.get((q, a), 0)
            qs.append(q)
        return qs

    def rebuild_transitions_and_split() -> bool:
        """Assigns every `(q, a)` transition using current witness set, splitting only on verified conflict."""
        nonlocal capacity_wall_hit, capacity_wall_prefixes, capacity_wall_witnesses
        split_occurred = False
        q = 0
        while q < len(reps):
            for a in alpha:
                h = reps[q] + (a,)
                y_h0 = eval_prefix(h)
                if y_h0 is None:
                    transitions[(q, a)] = 0
                    continue
                # Fast bucket pre-filter on output class ()
                cands = [q2 for q2 in range(len(reps)) if eval_prefix(reps[q2]) == y_h0]
                if not cands:
                    # Strictly new bucket separated by w = ()
                    if len(reps) < max_states:
                        new_q = len(reps)
                        for q2 in range(len(reps)):
                            yv = eval_prefix(reps[q2])
                            if yv is not None:
                                pair_witnesses[(q2, new_q)] = ((), yv, y_h0)
                        reps.append(h)
                        transitions[(q, a)] = new_q
                        split_occurred = True
                        return True
                    else:
                        # Capacity wall witness check across ALL pairs
                        all_p = tuple(reps) + (h,)
                        w_records: List[Tuple[int, int, Tuple[str, ...], int, int]] = []
                        ok_wall = True
                        for ia in range(len(all_p)):
                            for ib in range(ia + 1, len(all_p)):
                                sep = try_pair_separate(all_p[ia], all_p[ib])
                                if sep is None:
                                    ok_wall = False
                                    break
                                w_s, va, vb = sep
                                w_records.append((ia, ib, w_s, va, vb))
                            if not ok_wall:
                                break
                        if ok_wall:
                            capacity_wall_hit = True
                            capacity_wall_prefixes = all_p
                            capacity_wall_witnesses = tuple(w_records)
                            transitions[(q, a)] = 0
                            return False
                        transitions[(q, a)] = 0
                        continue

                # Narrow remaining candidates using concrete pair witnesses + current witnesses
                matched: List[int] = list(cands)
                while len(matched) >= 2 and not exhausted_budget:
                    qa, qb = matched[0], matched[1]
                    pw = pair_witnesses.get((min(qa, qb), max(qa, qb)))
                    w_use = pw[0] if pw is not None else None
                    if w_use is None or len(h) + len(w_use) > max_prefix_cap:
                        sep_ab = try_pair_separate(reps[qa], reps[qb])
                        if sep_ab is None:
                            matched.pop(1)
                            continue
                        w_use = sep_ab[0]
                    yh_w = eval_prefix(h + w_use)
                    if yh_w is None:
                        break
                    next_m = []
                    for qm in matched:
                        ym_w = eval_prefix(reps[qm] + w_use)
                        if ym_w is not None and ym_w == yh_w:
                            next_m.append(qm)
                    matched = next_m

                # Double check surviving single candidate against ALL known witness suffixes
                surviving: List[int] = []
                for qm in matched:
                    sep = try_pair_separate(h, reps[qm])
                    if sep is None:
                        surviving.append(qm)

                if not surviving:
                    if len(reps) < max_states:
                        new_q = len(reps)
                        all_sep_ok = True
                        new_pws: Dict[int, Tuple[Tuple[str, ...], int, int]] = {}
                        for q2 in range(len(reps)):
                            sep2 = try_pair_separate(reps[q2], h)
                            if sep2 is None:
                                all_sep_ok = False
                                break
                            new_pws[q2] = sep2
                        if all_sep_ok:
                            for q2, pw_info in new_pws.items():
                                pair_witnesses[(q2, new_q)] = pw_info
                            reps.append(h)
                            transitions[(q, a)] = new_q
                            split_occurred = True
                            return True
                    else:
                        all_p = tuple(reps) + (h,)
                        w_records = []
                        ok_wall = True
                        for ia in range(len(all_p)):
                            for ib in range(ia + 1, len(all_p)):
                                sep = try_pair_separate(all_p[ia], all_p[ib])
                                if sep is None:
                                    ok_wall = False
                                    break
                                w_s, va, vb = sep
                                w_records.append((ia, ib, w_s, va, vb))
                            if not ok_wall:
                                break
                        if ok_wall:
                            capacity_wall_hit = True
                            capacity_wall_prefixes = all_p
                            capacity_wall_witnesses = tuple(w_records)
                            transitions[(q, a)] = 0
                            return False
                        transitions[(q, a)] = 0
                else:
                    transitions[(q, a)] = surviving[0]
            q += 1
        return split_occurred

    # ---- Phase 2: Iterated Refinement + Causal Trace Witness Extraction ----
    checked_ext: Set[Tuple[int, str, int, Tuple[str, ...]]] = set()
    deep_probe_rounds = 0
    max_outer_iters = 64
    for outer_i in range(max_outer_iters):
        if exhausted_budget or capacity_wall_hit:
            break
        did_split = rebuild_transitions_and_split()
        if capacity_wall_hit:
            break
        if did_split:
            continue

        # 1. Check ALL recorded episodes for any causal discrepancy against current model
        found_new_witness = False
        state_out_cur = [eval_prefix(r) or 0 for r in reps]
        for seq, outs in sorted(episodes_raw, key=lambda item: (len(item[0]), item[0])):
            sim_qs = run_sim(seq)
            t_miss = None
            for t in range(min(len(seq) + 1, len(outs))):
                if state_out_cur[sim_qs[t]] != outs[t]:
                    t_miss = t
                    break
            if t_miss is not None and t_miss >= 1:
                # Causal walk backwards along ep from k = t_miss-1 down to 0 to find shortest causal suffix w
                for k in range(t_miss - 1, -1, -1):
                    w_cand = seq[k + 1 : t_miss]
                    if len(w_cand) > eff_cap:
                        break
                    u_prev = reps[sim_qs[k]] + (seq[k],)
                    u_dst = reps[sim_qs[k + 1]]
                    if len(u_prev) + len(w_cand) > max_prefix_cap or len(u_dst) + len(w_cand) > max_prefix_cap:
                        continue
                    v_p = eval_prefix(u_prev + w_cand)
                    v_d = eval_prefix(u_dst + w_cand)
                    if v_p is not None and v_d is not None and v_p != v_d:
                        if add_witness(w_cand):
                            found_new_witness = True
                        break
                if found_new_witness or exhausted_budget:
                    break

        if found_new_witness:
            continue
        if exhausted_budget or capacity_wall_hit:
            break

        # 2. Check suffix consistency along every transition (q, a) -> q_dst with 1-step witness extension
        for q in range(len(reps)):
            for a in alpha:
                q_dst = transitions[(q, a)]
                h = reps[q] + (a,)
                for w in list(witness_list):
                    if len(w) + 1 > eff_cap:
                        continue
                    for b in alpha:
                        wb = (b,) + w
                        if wb in witness_set or (q, a, q_dst, wb) in checked_ext:
                            continue
                        if len(h) + len(wb) > max_prefix_cap or len(reps[q_dst]) + len(wb) > max_prefix_cap:
                            continue
                        vh = eval_prefix(h + wb)
                        vd = eval_prefix(reps[q_dst] + wb)
                        if vh is None or vd is None:
                            break
                        checked_ext.add((q, a, q_dst, wb))
                        if vh != vd:
                            if add_witness(wb):
                                found_new_witness = True
                            elif len(w) <= eff_cap and add_witness(w):
                                found_new_witness = True
                            break
                    if found_new_witness or exhausted_budget:
                        break
                if found_new_witness or exhausted_budget:
                    break
            if found_new_witness or exhausted_budget:
                break

        if found_new_witness:
            continue

        # 3. If model predicts ALL existing data cleanly & budget remains, probe deep pure-action powers
        # and deterministic mixed-action walks to reveal hidden/product states beyond current buckets.
        if deep_probe_rounds < 4 and len(reps) <= max_states:
            deep_probe_rounds += 1
            probed_deeper = False
            if len(reps) < max_states:
                d10 = min(max_prefix_cap, 10)
                deep_depths = (d10, min(max_prefix_cap, 16)) if len(alpha) <= 2 else (d10,)
                for d_w in deep_depths:
                    if d_w <= 1:
                        continue
                    for a in alpha:
                        cand_walk = (a,) * d_w
                        if cand_walk not in out_cache:
                            if eval_prefix(cand_walk) is not None:
                                probed_deeper = True
            if len(alpha) > 2 or deep_probe_rounds <= 2:
                base_salt = deep_probe_rounds - 1
                for salt in (base_salt * 2, base_salt * 2 + 1):
                    cand_walk = _det_action_walk(alpha, min(max_prefix_cap, 16), salt, rng_seed)
                    if cand_walk not in out_cache:
                        if eval_prefix(cand_walk) is not None:
                            probed_deeper = True
            if probed_deeper:
                # Re-check episodes for discrepancy before concluding convergence
                state_out_cur = [eval_prefix(r) or 0 for r in reps]
                any_disc = False
                for seq, outs in episodes_raw:
                    sim_qs = run_sim(seq)
                    for t in range(min(len(seq) + 1, len(outs))):
                        if state_out_cur[sim_qs[t]] != outs[t]:
                            any_disc = True
                            break
                    if any_disc:
                        break
                if any_disc:
                    continue

        break

    final_outs = tuple(eval_prefix(r) or 0 for r in reps)
    n_fin = len(reps)
    fin_trans = {(q, a): int(transitions.get((q, a), 0)) % n_fin for q in range(n_fin) for a in alpha}
    if exhausted_budget and (capacity_wall_hit or len(episodes_raw) == 0):
        unknown_count += 1

    return DeepAutomatonDiscoveryResult(
        num_states=n_fin,
        init_state=0,
        actions=alpha,
        state_outputs=final_outs,
        transitions=fin_trans,
        access_prefixes=tuple(reps),
        witness_suffixes=tuple(witness_list),
        pair_witnesses=dict(pair_witnesses),
        max_witness_suffix_depth=max_witness_depth,
        capacity_wall_hit=capacity_wall_hit,
        capacity_wall_prefixes=capacity_wall_prefixes,
        capacity_wall_witnesses=capacity_wall_witnesses,
        search_ops=search_ops,
        unknown_count=unknown_count,
        exhausted_budget=exhausted_budget,
        explored_trace_prefixes=tuple(explored_prefixes_order),
    )


def compile_flat_gp_from_discovery(
    disc: DeepAutomatonDiscoveryResult,
    *,
    base_gp: Optional[GraphProgramV2] = None,
    capacity_limit: int,
    out_min: int,
    out_max: int,
    include_read_action: bool = True,
    nid: str = "N0",
    graph_version: int = 2,
) -> GraphProgramV2:
    """Compiles discovered flat automaton into a CLUnity v2 single-node `GraphProgramV2`."""
    acts = disc.actions + (("READ",) if (include_read_action and "READ" not in disc.actions) else ())
    trans: List[TransitionEntry] = []
    for q in range(disc.num_states):
        for a in acts:
            nq = q if a == "READ" else disc.transitions[(q, a)]
            trans.append(TransitionEntry(q, a, (), nq))
    prog = NodeProgram(
        program_id=f"prog_native_v2_{nid}",
        version=graph_version,
        num_buckets=disc.num_states,
        capacity_limit=max(capacity_limit, disc.num_states),
        init_bucket=disc.init_state,
        actions=acts,
        input_ports=(),
        bias=tuple(signed_to_bipolar(v) for v in disc.state_outputs),
        weights=tuple(() for _ in range(disc.num_states)),
        input_conds=(),
        transitions=tuple(trans),
        output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=16),),
    )
    if base_gp is not None:
        return GraphProgramV2(
            format_version=2,
            graph_version=graph_version,
            programs=(prog,),
            node_to_program=((nid, prog.program_id),),
            candidate_relations=(),
            delivery_contracts=base_gp.delivery_contracts,
            receivers=base_gp.receivers,
        )
    return GraphProgramV2(
        format_version=2,
        graph_version=graph_version,
        programs=(prog,),
        node_to_program=((nid, prog.program_id),),
        candidate_relations=(),
        delivery_contracts=(
            DeliveryContract("out_main", nid, "OUT", (FieldRoute("out", "out"),), delay=0),
        ),
        receivers=(
            ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=out_min, max_val=out_max, bit_width=16),)),
        ),
    )
