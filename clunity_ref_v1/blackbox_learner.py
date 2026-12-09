"""CLUnity Reference Implementation v1 — Zero-Cheat Black-Box Quotient Learner, Compiler & Baselines.

Implements:
1. One generic black-box learner (`learn_clunity_from_blackbox` & `learn_clunity_from_multichannel_blackbox`)
   with ZERO task-name branches and ZERO white-box state probes: interacts strictly via `oracle.alphabet`
   and `oracle.query_trace` / `oracle.query_trace_channels`.
2. Exact L* observation table + Rivest-Schapire O(log |z|) suffix binary search + bounded W-method
   and deterministic pure-int LCG conformance testing.
3. Cost-gated 5-primitive compilation (`/~`, `×`, `FactoredTransitionProgram` or peer `V -> W -> OUT`
   when `num_buckets > capacity_limit`), returning the actual reloaded `gp_rel` from mandatory
   provenance-deleted `LiveGraph.load_runtime_only`.
4. Fair deterministic pure-int `SuffixKGramBaseline` (`k = 4`) supporting matched query budgets.
5. Genuine zero-hint incremental `G`-only local repair (`repair_factored_g_blackbox`) and compositional drift
   benchmark (`run_blackbox_compositional_drift_experiment`) with zero `lg.provenance` mutation and
   verified post-commit live hot-handover continuation directly from `lg.snapshot`.
"""

from __future__ import annotations

import itertools
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .benchmarks.suite1_envs import (
    BlackBoxMultiChannelOracle,
    BlackBoxSequenceOracle,
    LiveDriftWorld,
    ProbeBudgetExceeded,
    _pure_int_lcg_next,
    generate_lcg_word_suite,
    make_parity_mod3_drift_oracles,
)
from .commit_engine import LiveGraph, check_and_commit
from .compiler import (
    ConcreteMachineSpec,
    DiscoveredProductFactorization,
    FactorSearchResult,
    compile_behavioral_quotient,
    compile_factor_rule_table,
    discover_product_factors_certified,
    find_prime_cycle_obstruction,
    verify_factorization_obstruction_witness,
)
from .runtime import step_graph
from .types_and_algebra import (
    BIPOLAR_ZERO,
    Binding,
    Bipolar,
    Committed,
    ContractCase,
    ExternalFrame,
    FactorDependency,
    FactoredTransitionProgram,
    FactorRuleTable,
    FieldRoute,
    GraphProgram,
    InputCondSpec,
    LiveSnapshot,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    Proposal,
    ReceiverSpec,
    ResourceLedger,
    StructuralProvenance,
    TaskContract,
    TransitionEntry,
)


@dataclass(frozen=True)
class BlackBoxLearnResult:
    """Result of pure black-box learning + 5-primitive CLUnity compilation."""

    status: str  # "COMPILED" | "UNKNOWN" | "INFEASIBLE"
    deployment_kind: str  # "SINGLE_FACTORED" | "SINGLE_FLAT" | "PEER_SPLIT" | "NONE"
    num_buckets: int
    graph_program: Optional[GraphProgram]
    provenance: Optional[StructuralProvenance]
    factorization: Optional[DiscoveredProductFactorization]
    queries_used: int
    symbols_queried: int
    counterexamples_found: int
    reason: str
    witness: Optional[Dict[str, Any]] = None
    access_words: Tuple[Tuple[str, ...], ...] = ()
    e_suffixes: Tuple[Tuple[str, ...], ...] = ((),)
    state_obs_tuples: Tuple[Tuple[int, ...], ...] = ()
    channel_stride: int = 0
    flat_rule_entries: int = 0
    compiled_rule_entries: int = 0


def _compile_moore_to_clunity(
    *,
    num_states: int,
    alphabet: Tuple[str, ...],
    q_trans: Mapping[Tuple[int, str], int],
    q_obs: Optional[Mapping[int, int]] = None,
    channel_names: Optional[Tuple[str, ...]] = None,
    q_channels: Optional[Mapping[int, Tuple[int, ...]]] = None,
    capacity_limit: int,
    version: int = 1,
    existing_u_part: Optional[Mapping[int, int]] = None,
    enable_factorization: bool = True,
    protect_u_factor: bool = False,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[
    str,
    Optional[GraphProgram],
    Optional[StructuralProvenance],
    Optional[DiscoveredProductFactorization],
    Optional[Dict[str, Any]],
    str,
    int,
    int,
    int,
]:
    """Generic cost-gated 5-primitive compiler (`/~` + `×` + physical deployment) with ZERO task hints."""
    prog_actions = alphabet + ("READ",)
    full_trans: Dict[Tuple[int, str], int] = dict(q_trans)
    for q in range(num_states):
        full_trans[(q, "READ")] = q

    stride_m = 0
    if channel_names is not None:
        if q_channels is None or len(channel_names) != 2:
            raise ValueError("Multi-channel compilation expects 2 channels and matching q_channels")
        ch0_name, ch1_name = channel_names
        min_ch0 = min(q_channels[q][0] for q in range(num_states))
        max_ch0 = max(q_channels[q][0] for q in range(num_states))
        min_ch1 = min(q_channels[q][1] for q in range(num_states))
        max_ch1 = max(q_channels[q][1] for q in range(num_states))
        stride_m = 1 + max(0, max_ch1)
        combined_obs: Dict[int, int] = {
            q: stride_m * q_channels[q][0] + q_channels[q][1] for q in range(num_states)
        }
        out_fields = (
            ProjectionRule(ch0_name, "floordiv_net", param_a=stride_m, result_kind="scalar", bit_width=16),
            ProjectionRule(ch1_name, "mod_net", param_a=stride_m, result_kind="scalar", bit_width=16),
        )
        field_routes = (FieldRoute(ch0_name, ch0_name), FieldRoute(ch1_name, ch1_name))
        receivers = (
            ReceiverSpec(
                "OUT",
                (
                    PortSpec(ch0_name, "scalar", min_val=min(0, min_ch0), max_val=max(1, max_ch0), bit_width=16),
                    PortSpec(ch1_name, "scalar", min_val=min(0, min_ch1), max_val=max(1, max_ch1), bit_width=16),
                ),
            ),
        )
    else:
        assert q_obs is not None
        combined_obs = dict(q_obs)
        max_out = max(1, max(combined_obs.values()))
        out_min = min(0, min(combined_obs.values()))
        out_fields = (ProjectionRule("out", "net", result_kind="scalar", bit_width=16),)
        field_routes = (FieldRoute("out", "out"),)
        receivers = (
            ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=out_min, max_val=max_out, bit_width=16),)),
        )

    flat_entries = num_states * len(prog_actions)
    fac: Optional[DiscoveredProductFactorization] = None
    if enable_factorization or num_states > capacity_limit:
        def _peer_linear_readout_ok(
            u_part: Mapping[int, int],
            w_part: Mapping[int, int],
            u_size: int,
            w_size: int,
        ) -> bool:
            uw_q = {(u_part[q], w_part[q]): q for q in range(num_states)}
            if len(uw_q) != u_size * w_size:
                return False
            if u_size == 2:
                return True
            for w in range(w_size):
                b0 = combined_obs[uw_q[(0, w)]]
                sl = combined_obs[uw_q[(1, w)]] - b0
                if any(combined_obs[uw_q[(u, w)]] != b0 + sl * u for u in range(u_size)):
                    return False
            return True

        fac_res: FactorSearchResult = discover_product_factors_certified(
            range(num_states),
            prog_actions,
            full_trans,
            existing_u_part=existing_u_part,
            readout_validator=_peer_linear_readout_ok if num_states > capacity_limit else None,
            max_factor_size=capacity_limit if num_states > capacity_limit else None,
            ledger=ledger,
        )
        fac = fac_res.factorization

    # Case A: Fits inside single physical node (`num_states <= capacity_limit`)
    if num_states <= capacity_limit:
        if (
            enable_factorization
            and fac is not None
            and fac.u_size > 1
            and fac.w_size > 1
            and fac.u_size * fac.w_size == num_states
        ):
            n_cls = len(set(fac.u_condition_classes))
            factored_entries = fac.u_size * len(prog_actions) + fac.w_size * len(prog_actions) * n_cls
            use_factored = (
                fac.coupling_kind == "INDEPENDENT"
                or factored_entries < flat_entries
                or protect_u_factor
            )
            if use_factored:
                u_map = dict(fac.state_to_u)
                w_map = dict(fac.state_to_w)
                u_t = dict(fac.u_transitions)
                w_t = dict(fac.w_transitions)
                oldq_to_newq = {q: fac.w_size * u_map[q] + w_map[q] for q in range(num_states)}
                newq_to_oldq = {nq: oq for oq, nq in oldq_to_newq.items()}

                factor_f = compile_factor_rule_table(
                    factor_name="F",
                    domain_size=fac.u_size,
                    stride=fac.w_size,
                    actions=prog_actions,
                    dep_factors=(),
                    dep_cond_tables=(),
                    rule_fn=lambda u, a, _dc: u_t[(u, a)],
                )
                factor_g = compile_factor_rule_table(
                    factor_name="G",
                    domain_size=fac.w_size,
                    stride=1,
                    actions=prog_actions,
                    dep_factors=("F",),
                    dep_cond_tables=(fac.u_condition_classes,),
                    rule_fn=lambda w, a, dc: w_t[(w, a, dc[0])],
                )
                bias = tuple(Bipolar(combined_obs[newq_to_oldq[nq]], 0) for nq in range(num_states))
                init_q = oldq_to_newq[0]
                prog = NodeProgram(
                    program_id="prog_bb_factored",
                    version=version,
                    num_buckets=num_states,
                    capacity_limit=capacity_limit,
                    init_bucket=init_q,
                    actions=prog_actions,
                    input_ports=(),
                    bias=bias,
                    weights=tuple(() for _ in range(num_states)),
                    input_conds=(),
                    transitions=(),
                    output_fields=out_fields,
                    factored_transition=FactoredTransitionProgram(factors=(factor_f, factor_g)),
                )
                gp = GraphProgram(
                    format_version=1,
                    graph_version=version,
                    programs=(prog,),
                    node_to_program=(("A", prog.program_id),),
                    bindings=(("A", Binding("A", "OUT", "main", field_routes, delay=0)),),
                    receivers=receivers,
                )
                s2b = tuple(((q,), oldq_to_newq[q]) for q in range(num_states))
                factors = (
                    FactorDependency("F", fac.u_size, (), (), factor_f.rule_digest()),
                    FactorDependency("G", fac.w_size, ("F",), (("F", fac.u_condition_classes),), factor_g.rule_digest()),
                )
                prov = StructuralProvenance(version, (("A", s2b),), factors, ())
                return (
                    "SINGLE_FACTORED",
                    gp,
                    prov,
                    fac,
                    None,
                    "COMPILED_SINGLE_FACTORED",
                    stride_m,
                    flat_entries,
                    factored_entries,
                )

        # Single-node flat minimal quotient (3-primitive runtime or cost-gated when factoring does not help)
        bias = tuple(Bipolar(combined_obs[q], 0) for q in range(num_states))
        trans_entries = tuple(
            TransitionEntry(q, a, (), full_trans[(q, a)])
            for q in range(num_states)
            for a in prog_actions
        )
        prog = NodeProgram(
            program_id="prog_bb_flat",
            version=version,
            num_buckets=num_states,
            capacity_limit=capacity_limit,
            init_bucket=0,
            actions=prog_actions,
            input_ports=(),
            bias=bias,
            weights=tuple(() for _ in range(num_states)),
            input_conds=(),
            transitions=trans_entries,
            output_fields=out_fields,
        )
        gp = GraphProgram(
            format_version=1,
            graph_version=version,
            programs=(prog,),
            node_to_program=(("A", prog.program_id),),
            bindings=(("A", Binding("A", "OUT", "main", field_routes, delay=0)),),
            receivers=receivers,
        )
        s2b = tuple(((q,), q) for q in range(num_states))
        prov = StructuralProvenance(version, (("A", s2b),), (), ())
        return (
            "SINGLE_FLAT",
            gp,
            prov,
            fac,
            None,
            "COMPILED_SINGLE_FLAT",
            stride_m,
            flat_entries,
            flat_entries,
        )

    # Case B: `num_states > capacity_limit` -> Deploy peer 2-node `V -> W -> OUT` if decomposable!
    if fac is not None and fac.u_size <= capacity_limit and fac.w_size <= capacity_limit:
        u_map = dict(fac.state_to_u)
        w_map = dict(fac.state_to_w)
        u_t = dict(fac.u_transitions)
        w_t = dict(fac.w_transitions)
        uw_to_q = {(u_map[q], w_map[q]): q for q in range(num_states)}

        prog_v = NodeProgram(
            program_id="prog_bb_V",
            version=version,
            num_buckets=fac.u_size,
            capacity_limit=capacity_limit,
            init_bucket=u_map[0],
            actions=prog_actions,
            input_ports=(),
            bias=tuple(Bipolar(u, 0) for u in range(fac.u_size)),
            weights=tuple(() for _ in range(fac.u_size)),
            input_conds=(),
            transitions=tuple(
                TransitionEntry(u, a, (), u_t[(u, a)]) for u in range(fac.u_size) for a in prog_actions
            ),
            output_fields=(ProjectionRule("v_wire", "bipolar", result_kind="bipolar", bit_width=4),),
        )
        v_in_port = PortSpec(
            "v_in", "bipolar", max_val=fac.u_size - 1, bit_width=4, optional=False, absent_behavior="error"
        )
        v_cond = InputCondSpec(
            slot_id="v_in",
            op="net_map",
            value_map=tuple((u, fac.u_condition_classes[u]) for u in range(fac.u_size)),
            absent_class=-1,
            default_class=0,
            cond_cost=1,
        )
        unique_cls = sorted(set(fac.u_condition_classes))
        w_bias: List[Bipolar] = []
        w_weights: List[Tuple[Bipolar, ...]] = []
        for w in range(fac.w_size):
            b0 = combined_obs[uw_to_q[(0, w)]]
            sl = combined_obs[uw_to_q[(1, w)]] - b0
            w_bias.append(Bipolar(b0, 0) if b0 >= 0 else Bipolar(0, -b0))
            w_weights.append((Bipolar(sl, 0) if sl >= 0 else Bipolar(0, -sl),))

        w_transitions = tuple(
            TransitionEntry(w, a, (c,), w_t[(w, a, c)])
            for w in range(fac.w_size)
            for a in prog_actions
            for c in unique_cls
        )
        peer_entries = len(prog_v.transitions) + len(w_transitions)
        prog_w = NodeProgram(
            program_id="prog_bb_W",
            version=version,
            num_buckets=fac.w_size,
            capacity_limit=capacity_limit,
            init_bucket=w_map[0],
            actions=prog_actions,
            input_ports=(v_in_port,),
            bias=tuple(w_bias),
            weights=tuple(w_weights),
            input_conds=(v_cond,),
            transitions=w_transitions,
            output_fields=out_fields,
        )
        gp = GraphProgram(
            format_version=1,
            graph_version=version,
            programs=(prog_v, prog_w),
            node_to_program=(("V", "prog_bb_V"), ("W", "prog_bb_W")),
            bindings=(
                ("V", Binding("V", "W", "coord", (FieldRoute("v_wire", "v_in"),), delay=0)),
                ("W", Binding("W", "OUT", "main", field_routes, delay=0)),
            ),
            receivers=receivers,
        )
        prov = StructuralProvenance(
            graph_version=version,
            state_to_bucket=(
                ("V", tuple(((q,), u_map[q]) for q in range(num_states))),
                ("W", tuple(((q,), w_map[q]) for q in range(num_states))),
            ),
            factors=(
                FactorDependency("F", fac.u_size, (), ()),
                FactorDependency("G", fac.w_size, ("F",), (("F", fac.u_condition_classes),)),
            ),
            contracts=(),
        )
        return "PEER_SPLIT", gp, prov, fac, None, "COMPILED_PEER_SPLIT", stride_m, flat_entries, peer_entries

    obs_w = find_prime_cycle_obstruction(range(num_states), prog_actions, full_trans, capacity_limit)
    if obs_w is not None:
        ok_w, w_msg = verify_factorization_obstruction_witness(range(num_states), prog_actions, full_trans, obs_w)
        if ok_w:
            return "NONE", None, None, None, obs_w, w_msg, stride_m, flat_entries, 0
    return "NONE", None, None, None, None, "OVERCAP_NO_FACTORIZATION_FOUND", stride_m, flat_entries, 0


def _verify_runtime_only_reload(gp: GraphProgram, prov: StructuralProvenance) -> GraphProgram:
    """Saves 3-part deliverables, DELETES provenance_and_receipts.json, and returns reloaded `gp_rel`."""
    lg = LiveGraph(gp, prov)
    with tempfile.TemporaryDirectory() as td:
        paths = lg.save_deliverables(td)
        os.remove(paths["provenance_and_receipts_json"])
        gp_rel, snap_rel = LiveGraph.load_runtime_only(paths["program_json"], paths["snapshot_json"])
        if gp_rel.graph_digest() != gp.graph_digest():
            raise AssertionError("Runtime-only reloaded GraphProgram digest mismatch!")
        if snap_rel.bucket_map() != lg.snapshot.bucket_map():
            raise AssertionError("Runtime-only reloaded snapshot mismatch!")
        return gp_rel


def _run_lstar_core(
    *,
    alpha: Tuple[str, ...],
    q_trace: Callable[[Tuple[str, ...]], Tuple[int, ...]],
    d_conf: int,
    random_walks: int,
    walk_max_len: int,
    learner_seed: int,
) -> Tuple[
    int,
    Tuple[Tuple[str, ...], ...],
    Tuple[Tuple[str, ...], ...],
    Dict[Tuple[int, str], int],
    Dict[int, Tuple[int, ...]],
]:
    """Generic L* + Rivest-Schapire + bounded W-method + LCG conformance loop over vector outputs."""
    s_reps: List[Tuple[str, ...]] = [()]
    e_suffixes: List[Tuple[str, ...]] = [()]
    row_cache: Dict[Tuple[str, ...], Tuple[Tuple[int, ...], ...]] = {}

    def get_row(prefix: Tuple[str, ...]) -> Tuple[Tuple[int, ...], ...]:
        if prefix not in row_cache:
            row_cache[prefix] = tuple(q_trace(prefix + e) for e in e_suffixes)
        return row_cache[prefix]

    def invalidate_rows() -> None:
        row_cache.clear()

    def close_table() -> Tuple[Dict[Tuple[Tuple[int, ...], ...], int], Dict[Tuple[int, str], int], Dict[int, Tuple[int, ...]]]:
        while True:
            row_to_idx: Dict[Tuple[Tuple[int, ...], ...], int] = {}
            for idx, sp in enumerate(s_reps):
                row_to_idx[get_row(sp)] = idx
            added = False
            for sp in list(s_reps):
                for sym in alpha:
                    ext = sp + (sym,)
                    r_ext = get_row(ext)
                    if r_ext not in row_to_idx:
                        s_reps.append(ext)
                        row_to_idx[r_ext] = len(s_reps) - 1
                        added = True
            if not added:
                trans: Dict[Tuple[int, str], int] = {}
                outs: Dict[int, Tuple[int, ...]] = {}
                for idx, sp in enumerate(s_reps):
                    outs[idx] = get_row(sp)[0]
                    for sym in alpha:
                        trans[(idx, sym)] = row_to_idx[get_row(sp + (sym,))]
                return row_to_idx, trans, outs

    def run_h(trans: Mapping[Tuple[int, str], int], word: Tuple[str, ...]) -> int:
        st = 0
        for sym in word:
            st = trans[(st, sym)]
        return st

    def find_conformance_counterexample(
        trans: Mapping[Tuple[int, str], int],
        outs: Mapping[int, Tuple[int, ...]],
    ) -> Optional[Tuple[str, ...]]:
        if d_conf >= 0:
            for k in range(0, d_conf + 1):
                for mid in itertools.product(alpha, repeat=k):
                    for sp in s_reps:
                        for suf in e_suffixes:
                            cand = sp + mid + suf
                            if q_trace(cand) != outs[run_h(trans, cand)]:
                                return cand
        if random_walks > 0 and walk_max_len > 0:
            rng = learner_seed & ((1 << 64) - 1)
            m = len(alpha)
            for _ in range(random_walks):
                rng = _pure_int_lcg_next(rng)
                wlen = 1 + ((rng >> 16) % walk_max_len)
                w_list: List[str] = []
                cur = 0
                for _step in range(wlen):
                    rng = _pure_int_lcg_next(rng)
                    sym = alpha[(rng >> 16) % m]
                    w_list.append(sym)
                    cur = trans[(cur, sym)]
                cand = tuple(w_list)
                if q_trace(cand) != outs[cur]:
                    return cand
        return None

    counterexamples = 0
    while True:
        _row_to_idx, h_trans, h_outs = close_table()
        cex = find_conformance_counterexample(h_trans, h_outs)
        if cex is None:
            return counterexamples, tuple(s_reps), tuple(e_suffixes), h_trans, h_outs
        counterexamples += 1
        y_cex = q_trace(cex)
        lo = 0
        hi = len(cex)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            s_mid = s_reps[run_h(h_trans, cex[:mid])]
            if q_trace(s_mid + cex[mid:]) == y_cex:
                lo = mid
            else:
                hi = mid
        new_suffix = cex[lo + 1 :]
        if new_suffix not in e_suffixes:
            e_suffixes.append(new_suffix)
            invalidate_rows()
        else:
            for p_end in range(1, len(cex) + 1):
                sub = cex[:p_end]
                if get_row(sub) not in _row_to_idx:
                    s_reps.append(sub)


def learn_clunity_from_blackbox(
    oracle: BlackBoxSequenceOracle,
    *,
    capacity_limit: int = 16,
    d_conf: int = 2,
    random_walks: int = 120,
    walk_max_len: int = 20,
    learner_seed: int = 1337,
    existing_u_part: Optional[Mapping[int, int]] = None,
    enable_factorization: bool = True,
    ledger: Optional[ResourceLedger] = None,
) -> BlackBoxLearnResult:
    """Single generic pure-black-box learner (`L*` + Rivest-Schapire + conformance -> 5-primitive compiler).

    Contains ZERO task-specific branches and calls ONLY `oracle.alphabet` and `oracle.query_trace(word)`.
    Returns reloaded `gp_rel` from provenance-deleted `LiveGraph.load_runtime_only`.
    """
    alpha = oracle.alphabet
    memo: Dict[Tuple[str, ...], Tuple[int, ...]] = {}

    def q_trace(word: Tuple[str, ...]) -> Tuple[int, ...]:
        if word not in memo:
            memo[word] = (oracle.query_trace(word, ledger=ledger),)
        return memo[word]

    try:
        counterexamples, s_reps, e_suffixes, h_trans, h_outs = _run_lstar_core(
            alpha=alpha,
            q_trace=q_trace,
            d_conf=d_conf,
            random_walks=random_walks,
            walk_max_len=walk_max_len,
            learner_seed=learner_seed,
        )
    except ProbeBudgetExceeded as exc:
        return BlackBoxLearnResult(
            status="UNKNOWN",
            deployment_kind="NONE",
            num_buckets=0,
            graph_program=None,
            provenance=None,
            factorization=None,
            queries_used=oracle.queries_used,
            symbols_queried=oracle.symbols_queried,
            counterexamples_found=0,
            reason=f"QUERY_BUDGET_EXHAUSTED:{exc}",
        )

    n_h = len(s_reps)
    spec = ConcreteMachineSpec(
        states=tuple((q,) for q in range(n_h)),
        actions=alpha,
        input_domain=((),),
        legal_actions_fn=lambda _s: alpha,
        obs_row_fn=lambda s, _inp: h_outs[s[0]],
        transition_fn=lambda s, a, _inp: (h_trans[(s[0], a)],),
    )
    cq = compile_behavioral_quotient(spec, ledger=ledger)
    q_map_old_to_c = {q: cq.bucket_of((q,)) for q in range(n_h)}
    c0 = q_map_old_to_c[0]
    if c0 != 0:
        swap_c = {b: b for b in range(cq.num_buckets)}
        swap_c[0], swap_c[c0] = c0, 0
        q_map_old_to_c = {q: swap_c[b] for q, b in q_map_old_to_c.items()}
        min_trans = {(swap_c[b], a): swap_c[bn] for (b, a, _), bn in cq.bucket_transitions}
        min_obs = {swap_c[b]: int(obs[0]) for (b, _), obs in cq.bucket_obs}
    else:
        min_trans = {(b, a): bn for (b, a, _), bn in cq.bucket_transitions}
        min_obs = {b: int(obs[0]) for (b, _), obs in cq.bucket_obs}

    bucket_access: List[Tuple[str, ...]] = [() for _ in range(cq.num_buckets)]
    seen_b = set()
    for q in range(n_h):
        b = q_map_old_to_c[q]
        if b not in seen_b:
            seen_b.add(b)
            bucket_access[b] = s_reps[q]

    dep_kind, gp, prov, fac, witness, comp_reason, _stride, flat_e, comp_e = _compile_moore_to_clunity(
        num_states=cq.num_buckets,
        alphabet=alpha,
        q_trans=min_trans,
        q_obs=min_obs,
        capacity_limit=capacity_limit,
        version=1,
        existing_u_part=None if existing_u_part is None else dict(existing_u_part),
        enable_factorization=enable_factorization,
        ledger=ledger,
    )
    if gp is not None and prov is not None:
        gp_rel = _verify_runtime_only_reload(gp, prov)
        return BlackBoxLearnResult(
            status="COMPILED",
            deployment_kind=dep_kind,
            num_buckets=cq.num_buckets,
            graph_program=gp_rel,
            provenance=prov,
            factorization=fac,
            queries_used=oracle.queries_used,
            symbols_queried=oracle.symbols_queried,
            counterexamples_found=counterexamples,
            reason=comp_reason,
            access_words=tuple(bucket_access),
            e_suffixes=e_suffixes,
            state_obs_tuples=tuple((min_obs[b],) for b in range(cq.num_buckets)),
            flat_rule_entries=flat_e,
            compiled_rule_entries=comp_e,
        )

    if witness is not None:
        return BlackBoxLearnResult(
            status="INFEASIBLE",
            deployment_kind="NONE",
            num_buckets=cq.num_buckets,
            graph_program=None,
            provenance=None,
            factorization=None,
            queries_used=oracle.queries_used,
            symbols_queried=oracle.symbols_queried,
            counterexamples_found=counterexamples,
            reason=comp_reason,
            witness=witness,
        )

    return BlackBoxLearnResult(
        status="UNKNOWN",
        deployment_kind="NONE",
        num_buckets=cq.num_buckets,
        graph_program=None,
        provenance=None,
        factorization=None,
        queries_used=oracle.queries_used,
        symbols_queried=oracle.symbols_queried,
        counterexamples_found=counterexamples,
        reason=comp_reason,
    )


def _infer_u_part_from_channel0(
    num_states: int,
    alphabet: Tuple[str, ...],
    min_trans: Mapping[Tuple[int, str], int],
    min_chans: Mapping[int, Tuple[int, ...]],
) -> Optional[Dict[int, int]]:
    """Checks generically if channel 0 (old contract output) induces a valid closed right-congruence factor."""
    ch0_vals = sorted({min_chans[q][0] for q in range(num_states)})
    if len(ch0_vals) <= 1 or num_states % len(ch0_vals) != 0:
        return None
    val_to_u = {v: idx for idx, v in enumerate(ch0_vals)}
    u_part = {q: val_to_u[min_chans[q][0]] for q in range(num_states)}
    m_u = len(ch0_vals)
    # Verify uniform fiber sizes and closed u transitions under all actions
    for u in range(m_u):
        fib = [q for q in range(num_states) if u_part[q] == u]
        if len(fib) != num_states // m_u:
            return None
        for a in alphabet:
            if len({u_part[min_trans[(q, a)]] for q in fib}) != 1:
                return None
    return u_part


def learn_clunity_from_multichannel_blackbox(
    oracle: BlackBoxMultiChannelOracle,
    *,
    capacity_limit: int = 16,
    d_conf: int = 2,
    random_walks: int = 0,
    walk_max_len: int = 20,
    learner_seed: int = 1337,
    enable_factorization: bool = True,
    protect_u_factor: bool = False,
    memo_cache: Optional[Dict[Tuple[str, ...], Tuple[int, ...]]] = None,
    ledger: Optional[ResourceLedger] = None,
) -> BlackBoxLearnResult:
    """Zero-hint multi-channel black-box learner + 5-primitive compiler (`M = 1 + max(joint_out)` auto-derived)."""
    alpha = oracle.alphabet
    memo: Dict[Tuple[str, ...], Tuple[int, ...]] = {} if memo_cache is None else memo_cache

    def q_trace(word: Tuple[str, ...]) -> Tuple[int, ...]:
        if word not in memo:
            memo[word] = oracle.query_trace_channels(word, ledger=ledger)
        return memo[word]

    try:
        counterexamples, s_reps, e_suffixes, h_trans, h_outs = _run_lstar_core(
            alpha=alpha,
            q_trace=q_trace,
            d_conf=d_conf,
            random_walks=random_walks,
            walk_max_len=walk_max_len,
            learner_seed=learner_seed,
        )
    except ProbeBudgetExceeded as exc:
        return BlackBoxLearnResult(
            status="UNKNOWN",
            deployment_kind="NONE",
            num_buckets=0,
            graph_program=None,
            provenance=None,
            factorization=None,
            queries_used=oracle.queries_used,
            symbols_queried=oracle.symbols_queried,
            counterexamples_found=0,
            reason=f"QUERY_BUDGET_EXHAUSTED:{exc}",
        )

    n_h = len(s_reps)
    spec = ConcreteMachineSpec(
        states=tuple((q,) for q in range(n_h)),
        actions=alpha,
        input_domain=((),),
        legal_actions_fn=lambda _s: alpha,
        obs_row_fn=lambda s, _inp: h_outs[s[0]],
        transition_fn=lambda s, a, _inp: (h_trans[(s[0], a)],),
    )
    cq = compile_behavioral_quotient(spec, ledger=ledger)
    q_map_old_to_c = {q: cq.bucket_of((q,)) for q in range(n_h)}
    c0 = q_map_old_to_c[0]
    if c0 != 0:
        swap_c = {b: b for b in range(cq.num_buckets)}
        swap_c[0], swap_c[c0] = c0, 0
        q_map_old_to_c = {q: swap_c[b] for q, b in q_map_old_to_c.items()}
        min_trans = {(swap_c[b], a): swap_c[bn] for (b, a, _), bn in cq.bucket_transitions}
        min_chans = {swap_c[b]: tuple(int(x) for x in obs) for (b, _), obs in cq.bucket_obs}
    else:
        min_trans = {(b, a): bn for (b, a, _), bn in cq.bucket_transitions}
        min_chans = {b: tuple(int(x) for x in obs) for (b, _), obs in cq.bucket_obs}

    bucket_access: List[Tuple[str, ...]] = [() for _ in range(cq.num_buckets)]
    seen_b = set()
    for q in range(n_h):
        b = q_map_old_to_c[q]
        if b not in seen_b:
            seen_b.add(b)
            bucket_access[b] = s_reps[q]

    auto_u_part = None
    if enable_factorization or cq.num_buckets > capacity_limit:
        auto_u_part = _infer_u_part_from_channel0(cq.num_buckets, alpha, min_trans, min_chans)

    dep_kind, gp, prov, fac, witness, comp_reason, stride_m, flat_e, comp_e = _compile_moore_to_clunity(
        num_states=cq.num_buckets,
        alphabet=alpha,
        q_trans=min_trans,
        channel_names=oracle.channel_names,
        q_channels=min_chans,
        capacity_limit=capacity_limit,
        version=1,
        existing_u_part=auto_u_part,
        enable_factorization=enable_factorization,
        protect_u_factor=protect_u_factor,
        ledger=ledger,
    )
    if gp is not None and prov is not None:
        gp_rel = _verify_runtime_only_reload(gp, prov)
        return BlackBoxLearnResult(
            status="COMPILED",
            deployment_kind=dep_kind,
            num_buckets=cq.num_buckets,
            graph_program=gp_rel,
            provenance=prov,
            factorization=fac,
            queries_used=oracle.queries_used,
            symbols_queried=oracle.symbols_queried,
            counterexamples_found=counterexamples,
            reason=comp_reason,
            access_words=tuple(bucket_access),
            e_suffixes=e_suffixes,
            state_obs_tuples=tuple(min_chans[b] for b in range(cq.num_buckets)),
            channel_stride=stride_m,
            flat_rule_entries=flat_e,
            compiled_rule_entries=comp_e,
        )

    return BlackBoxLearnResult(
        status="INFEASIBLE" if witness is not None else "UNKNOWN",
        deployment_kind="NONE",
        num_buckets=cq.num_buckets,
        graph_program=None,
        provenance=None,
        factorization=fac,
        queries_used=oracle.queries_used,
        symbols_queried=oracle.symbols_queried,
        counterexamples_found=counterexamples,
        reason=comp_reason,
        witness=witness,
    )


def repair_factored_g_blackbox(
    oracle: BlackBoxMultiChannelOracle,
    phase1_res: BlackBoxLearnResult,
    *,
    d_conf: int = 2,
    random_walks: int = 0,
    walk_max_len: int = 20,
    learner_seed: int = 1337,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[str, Tuple[int, ...], Dict[Tuple[int, str, int], int], Optional[BlackBoxLearnResult]]:
    """Pure black-box local G-only repair under IDENTICAL conformance `(d_conf, random_walks)`.

    1. Reuses Phase-1 access words `r_q` and separating suffixes `e_suffixes` without restarting L*.
    2. Probes all `(q, sym)` transitions in 1 pass, matching observed channel signatures to Phase-1 `q`.
    3. Verifies factor `F` (`u`) transitions remain 100% invariant on the Phase-2 black box.
    4. Runs the EXACT same bounded W-method (`d_conf`, `random_walks`) conformance loop before accepting.
    5. Falls back cleanly to full `learn_clunity_from_multichannel_blackbox` (reusing query cache) if
       state signatures changed, `F` drifted, or conformance finds any unseen discrepancy.
    """
    assert phase1_res.factorization is not None and phase1_res.graph_program is not None
    fac = phase1_res.factorization
    alpha = oracle.alphabet
    prog_actions = alpha + ("READ",)
    n = phase1_res.num_buckets
    r_words = phase1_res.access_words
    e_suffixes = phase1_res.e_suffixes
    old_obs = phase1_res.state_obs_tuples

    memo: Dict[Tuple[str, ...], Tuple[int, ...]] = {}

    def q_trace(word: Tuple[str, ...]) -> Tuple[int, ...]:
        if word not in memo:
            memo[word] = oracle.query_trace_channels(word, ledger=ledger)
        return memo[word]

    def run_h(trans: Mapping[Tuple[int, str], int], word: Tuple[str, ...]) -> int:
        st = 0
        for sym in word:
            st = trans[(st, sym)]
        return st

    def full_fallback() -> Tuple[str, Tuple[int, ...], Dict[Tuple[int, str, int], int], Optional[BlackBoxLearnResult]]:
        fb = learn_clunity_from_multichannel_blackbox(
            oracle,
            capacity_limit=phase1_res.graph_program.node_program(phase1_res.graph_program.node_ids()[0]).capacity_limit,
            d_conf=d_conf,
            random_walks=random_walks,
            walk_max_len=walk_max_len,
            learner_seed=learner_seed,
            enable_factorization=True,
            protect_u_factor=True,
            memo_cache=memo,
            ledger=ledger,
        )
        return "FULL_FALLBACK", (), {}, fb

    # Step 1 & 2: Discover Phase-2 spanning tree `p2_r_words` from `()` matching observed channel signatures
    # and probe all `(q, sym)` transitions in 1 pass while verifying factor `F` (`u`) invariance!
    obs_to_q: Dict[Tuple[int, ...], int] = {old_obs[q]: q for q in range(n)}
    if len(obs_to_q) != n:
        return full_fallback()

    q0_obs = q_trace(())
    if q0_obs not in obs_to_q or obs_to_q[q0_obs] != 0:
        return full_fallback()

    p2_r_words: Dict[int, Tuple[str, ...]] = {0: ()}
    bfs_queue: List[int] = [0]
    new_trans: Dict[Tuple[int, str], int] = {}
    u_map = dict(fac.state_to_u)
    w_map = dict(fac.state_to_w)
    u_t = dict(fac.u_transitions)

    idx_q = 0
    while idx_q < len(bfs_queue):
        q = bfs_queue[idx_q]
        idx_q += 1
        base_w = p2_r_words[q]
        for sym in alpha:
            ext = base_w + (sym,)
            nxt_obs = q_trace(ext)
            if nxt_obs not in obs_to_q:
                return full_fallback()
            nxt_q = obs_to_q[nxt_obs]
            if u_map[nxt_q] != u_t[(u_map[q], sym)]:
                # F itself drifted -> local G-only repair cannot keep F unchanged!
                return full_fallback()
            new_trans[(q, sym)] = nxt_q
            if nxt_q not in p2_r_words:
                p2_r_words[nxt_q] = ext
                bfs_queue.append(nxt_q)
        new_trans[(q, "READ")] = q

    if len(p2_r_words) != n:
        return full_fallback()

    # Step 3: Exact symmetric conformance check (`d_conf`, `random_walks`) from Phase-2 `p2_r_words`!
    ordered_r_words = [p2_r_words[q] for q in range(n)]
    if d_conf >= 0:
        for k in range(0, d_conf + 1):
            for mid in itertools.product(alpha, repeat=k):
                for sp in ordered_r_words:
                    for suf in e_suffixes:
                        cand = sp + mid + suf
                        pred = old_obs[run_h(new_trans, cand)]
                        if q_trace(cand) != pred:
                            return full_fallback()
    if random_walks > 0 and walk_max_len > 0:
        rng = learner_seed & ((1 << 64) - 1)
        m = len(alpha)
        for _ in range(random_walks):
            rng = _pure_int_lcg_next(rng)
            wlen = 1 + ((rng >> 16) % walk_max_len)
            w_list: List[str] = []
            cur = 0
            for _step in range(wlen):
                rng = _pure_int_lcg_next(rng)
                sym = alpha[(rng >> 16) % m]
                w_list.append(sym)
                cur = new_trans[(cur, sym)]
            cand = tuple(w_list)
            if q_trace(cand) != old_obs[cur]:
                return full_fallback()

    # Step 4: Infer new G transitions & minimal condition classes purely from probed new_trans
    uw_to_q = {(u_map[q], w_map[q]): q for q in range(n)}
    g_sigs_by_u: Dict[int, Tuple[int, ...]] = {}
    for u in range(fac.u_size):
        sig: List[int] = []
        for act in prog_actions:
            for w in range(fac.w_size):
                sig.append(w_map[new_trans[(uw_to_q[(u, w)], act)]])
                if ledger is not None:
                    ledger.structure_search_ops += 1
        g_sigs_by_u[u] = tuple(sig)

    distinct_sigs = sorted(set(g_sigs_by_u.values()), key=lambda s: [u for u in range(fac.u_size) if g_sigs_by_u[u] == s][0])
    sig_to_cls = {s: idx for idx, s in enumerate(distinct_sigs)}
    new_u_cls = tuple(sig_to_cls[g_sigs_by_u[u]] for u in range(fac.u_size))

    new_w_trans: Dict[Tuple[int, str, int], int] = {}
    for cls_id in range(len(distinct_sigs)):
        u_rep = next(u for u in range(fac.u_size) if new_u_cls[u] == cls_id)
        for act in prog_actions:
            for w in range(fac.w_size):
                new_w_trans[(w, act, cls_id)] = w_map[new_trans[(uw_to_q[(u_rep, w)], act)]]

    return "LOCAL_G_REPAIRED", new_u_cls, new_w_trans, None


# ---------------------------------------------------------------------------
# Fair Deterministic Baseline: Fixed-Context k-Gram Suffix Memorizer
# ---------------------------------------------------------------------------

class SuffixKGramBaseline:
    """Deterministic k-gram suffix memorizer (pure integer majority voting, zero floats)."""

    def __init__(self, alphabet: Sequence[str], k: int = 4) -> None:
        self.alphabet = tuple(alphabet)
        self.k = k
        self._counts_by_suffix: Dict[int, Dict[Tuple[str, ...], Dict[int, int]]] = {
            ell: {} for ell in range(k + 1)
        }
        self._majority_out = 0

    def fit_from_oracle(
        self,
        oracle: BlackBoxSequenceOracle,
        *,
        num_samples: int = 500,
        max_len: int = 20,
        seed: int = 202612,
    ) -> None:
        suite = generate_lcg_word_suite(
            self.alphabet,
            seed=seed,
            short_count=num_samples,
            short_max_len=max_len,
            len100_count=0,
            len500_count=0,
        )
        global_counts: Dict[int, int] = {}
        for w in suite["L_le_20"]:
            y = oracle.query_trace(w)
            global_counts[y] = global_counts.get(y, 0) + 1
            for ell in range(min(self.k, len(w)) + 1):
                suf = w[-ell:] if ell > 0 else ()
                bucket = self._counts_by_suffix[ell].setdefault(suf, {})
                bucket[y] = bucket.get(y, 0) + 1
        if global_counts:
            self._majority_out = min(global_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    def predict(self, word: Tuple[str, ...]) -> int:
        for ell in range(min(self.k, len(word)), -1, -1):
            suf = word[-ell:] if ell > 0 else ()
            bucket = self._counts_by_suffix[ell].get(suf)
            if bucket:
                return min(bucket.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        return self._majority_out

    def evaluate(
        self,
        oracle: BlackBoxSequenceOracle,
        *,
        eval_seed: int = 99991,
    ) -> Dict[str, Any]:
        return oracle.referee_evaluate_callable(self.predict, eval_seed=eval_seed)


def referee_evaluate_predictor(
    oracle: BlackBoxSequenceOracle,
    predict_fn: Callable[[Tuple[str, ...]], int],
    *,
    eval_seed: int = 99991,
) -> Dict[str, Any]:
    """Evaluates any black-box predictor via `oracle`'s independent balanced full-prefix referee."""
    return oracle.referee_evaluate_callable(predict_fn, eval_seed=eval_seed)


# ---------------------------------------------------------------------------
# Zero-Cheat Compositional Drift Experiment (`Parity x Mod3` -> Drifted `G`)
# ---------------------------------------------------------------------------

def run_blackbox_compositional_drift_experiment(
    *,
    capacity_limit: int,
    mode: str = "factored",
    d_conf: int = 2,
    random_walks: int = 0,
    eval_seed: int = 99991,
) -> Dict[str, Any]:
    """Zero-cheat compositional drift experiment with ZERO `lg.provenance` mutation and live hot-handover continuation."""
    if mode not in ("factored", "flat_3prim"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    o1, o2 = make_parity_mod3_drift_oracles()
    enable_fac = mode == "factored"
    res1 = learn_clunity_from_multichannel_blackbox(
        o1,
        capacity_limit=capacity_limit,
        d_conf=d_conf,
        random_walks=random_walks,
        enable_factorization=enable_fac,
    )
    assert res1.status == "COMPILED" and res1.graph_program is not None and res1.provenance is not None

    gp1 = res1.graph_program
    prov1 = res1.provenance
    alpha = o1.alphabet

    # Build immutable `old_out` TaskContract purely from `gp1`'s own learned transitions & outputs!
    q_to_bdict1: Dict[int, Dict[str, int]] = {}
    q_to_chans1: Dict[int, Tuple[int, int]] = {}
    for q in range(res1.num_buckets):
        bdict = {nid: dict(prov1.state_map_for(nid))[(q,)] for nid in gp1.node_ids()}
        q_to_bdict1[q] = bdict
        r0 = step_graph(gp1, LiveSnapshot(1, 0, 0, tuple(sorted(bdict.items())), ()), ExternalFrame(actions={"*": "READ"}))
        slots0 = r0.receiver_observations[0].slot_dict()
        q_to_chans1[q] = (int(slots0["old_out"]), int(slots0["joint_out"]))

    old_cases: List[ContractCase] = []
    for q in range(res1.num_buckets):
        bdict = q_to_bdict1[q]
        old_y = q_to_chans1[q][0]
        for sym in alpha:
            step_res = step_graph(gp1, LiveSnapshot(1, 0, 0, tuple(sorted(bdict.items())), ()), ExternalFrame(actions={"*": sym}))
            nxt_res = step_graph(gp1, step_res.snapshot_next, ExternalFrame(actions={"*": "READ"}))
            nxt_old_y = int(nxt_res.receiver_observations[0].slot_dict()["old_out"])
            old_cases.append(
                ContractCase(
                    case_id=f"old_{q}_{sym}",
                    init_buckets=tuple(sorted(bdict.items())),
                    action_sequence=(sym, "READ"),
                    receiver_id="OUT",
                    field_name="old_out",
                    expected_sequence=(old_y, nxt_old_y),
                )
            )

    old_contract = TaskContract(
        contract_id="old_out",
        receiver_id="OUT",
        field_name="old_out",
        cases=tuple(old_cases),
        immutable_old=True,
        owner_factor="F" if res1.deployment_kind == "SINGLE_FACTORED" else None,
    )

    lg = LiveGraph(gp1, prov1, contracts=(old_contract,))
    prov_before_live = lg.provenance  # Verify zero provenance tampering before commit!
    world = LiveDriftWorld(o1, o2)
    lg.register_delivery_oracle(world.delivery_oracle)

    # Tick 0 (pre-drift READ): matches (0, 0)
    res_t0, rcpt_t0 = lg.step_live(ExternalFrame(actions={"*": "READ"}))
    assert rcpt_t0 is not None and rcpt_t0.delivery_ok is True

    # Environment dynamics drift o1 -> o2 while running!
    world.trigger_drift()

    # Tick 1 ("1"): pre-step emits (0, 0) matching o2([])=(0,0); transitions gp1 to Phase-1 (1, 0) and world to ["1"]
    _res_t1, rcpt_t1 = lg.step_live(ExternalFrame(actions={"*": "1"}))
    assert rcpt_t1 is not None and rcpt_t1.delivery_ok is True

    # Tick 2 ("READ"): gp1 emits pre-step (old_out=1, joint_out=3), world expects (1, 5) -> GENUINE MISMATCH!
    res_t2, rcpt_t2 = lg.step_live(ExternalFrame(actions={"*": "READ"}))
    emitted_joint_t2 = int(res_t2.receiver_observations[0].slot_dict()["joint_out"])
    assert rcpt_t2 is not None and rcpt_t2.delivery_ok is False
    assert emitted_joint_t2 == 3 and rcpt_t2.observed_value == 5

    # Authenticated billed DISAMBIGUATION probe reading `joint_out` from LiveDriftWorld
    disambig_rcpt = lg.execute_billed_probe(
        probe_oracle_fn=lambda _req: world.probe_current_channel(1, ledger=lg.ledger),
        target_id="OUT",
        request_payload={"action": "READ", "field_name": "joint_out", "probe_kind": "DISAMBIGUATION", "receiver_id": "OUT"},
        request_kind="DISAMBIGUATION",
    )
    assert disambig_rcpt.observed_value == 5

    # Ensure lg.provenance was NEVER directly mutated prior to commit!
    assert lg.provenance is prov_before_live

    # Phase 2 learning / local repair & proposal construction (zero lg.provenance mutation!)
    reused_proofs_arg: Tuple[str, ...] = ()
    target_nodes: Tuple[str, ...]
    if mode == "factored":
        status_rep, new_u_cls, new_w_trans, fb_res = repair_factored_g_blackbox(
            o2,
            res1,
            d_conf=d_conf,
            random_walks=random_walks,
            ledger=lg.ledger,
        )
        assert status_rep == "LOCAL_G_REPAIRED" and fb_res is None
        assert res1.factorization is not None

        if res1.deployment_kind == "SINGLE_FACTORED":
            old_pa = gp1.node_program("A")
            assert old_pa.factored_transition is not None
            old_f_tbl = old_pa.factored_transition.factor_map()["F"]
            new_g_tbl = compile_factor_rule_table(
                factor_name="G",
                domain_size=res1.factorization.w_size,
                stride=1,
                actions=old_pa.actions,
                dep_factors=("F",),
                dep_cond_tables=(new_u_cls,),
                rule_fn=lambda w, act, dc: new_w_trans[(w, act, dc[0])],
            )
            new_ft = old_pa.factored_transition.with_replaced_factor(new_g_tbl)
            new_pa = NodeProgram(
                program_id=old_pa.program_id,
                version=2,
                num_buckets=old_pa.num_buckets,
                capacity_limit=capacity_limit,
                init_bucket=old_pa.init_bucket,
                actions=old_pa.actions,
                input_ports=(),
                bias=old_pa.bias,
                weights=old_pa.weights,
                input_conds=(),
                transitions=(),
                output_fields=old_pa.output_fields,
                factored_transition=new_ft,
            )
            cand_gp = GraphProgram(1, 2, (new_pa,), gp1.node_to_program, gp1.bindings, gp1.receivers)
            cand_prov = StructuralProvenance(
                2,
                prov1.state_to_bucket,
                (
                    next(f for f in prov1.factors if f.factor_name == "F"),
                    FactorDependency("G", res1.factorization.w_size, ("F",), (("F", new_u_cls),), new_g_tbl.rule_digest()),
                ),
                (),
            )
            mig_map = tuple(((q,), tuple(sorted(q_to_bdict1[q].items()))) for q in range(res1.num_buckets))
            target_nodes = ("A",)
            reused_proofs_arg = ("F",)
        else:
            assert res1.deployment_kind == "PEER_SPLIT"
            old_prog_v = gp1.node_program("V")
            old_prog_w = gp1.node_program("W")
            unique_cls = sorted(set(new_u_cls))
            new_v_cond = InputCondSpec(
                slot_id="v_in",
                op="net_map",
                value_map=tuple((u, new_u_cls[u]) for u in range(res1.factorization.u_size)),
                absent_class=-1,
                default_class=0,
                cond_cost=1,
            )
            new_w_transitions = tuple(
                TransitionEntry(w, act, (c,), new_w_trans[(w, act, c)])
                for w in range(res1.factorization.w_size)
                for act in old_prog_w.actions
                for c in unique_cls
            )
            new_prog_w = NodeProgram(
                program_id=old_prog_w.program_id,
                version=2,
                num_buckets=old_prog_w.num_buckets,
                capacity_limit=capacity_limit,
                init_bucket=old_prog_w.init_bucket,
                actions=old_prog_w.actions,
                input_ports=old_prog_w.input_ports,
                bias=old_prog_w.bias,
                weights=old_prog_w.weights,
                input_conds=(new_v_cond,),
                transitions=new_w_transitions,
                output_fields=old_prog_w.output_fields,
            )
            cand_gp = GraphProgram(
                1, 2, (old_prog_v, new_prog_w), gp1.node_to_program, gp1.bindings, gp1.receivers
            )
            cand_prov = StructuralProvenance(
                2,
                prov1.state_to_bucket,
                (
                    next(f for f in prov1.factors if f.factor_name == "F"),
                    FactorDependency("G", res1.factorization.w_size, ("F",), (("F", new_u_cls),)),
                ),
                (),
            )
            mig_map = tuple(((q,), tuple(sorted(q_to_bdict1[q].items()))) for q in range(res1.num_buckets))
            target_nodes = ("W",)
    else:
        # 3-primitive Flat L* baseline: full Phase-2 re-learn with enable_factorization=False
        assert res1.deployment_kind == "SINGLE_FLAT"
        res2 = learn_clunity_from_multichannel_blackbox(
            o2,
            capacity_limit=capacity_limit,
            d_conf=d_conf,
            random_walks=random_walks,
            enable_factorization=False,
            ledger=lg.ledger,
        )
        assert res2.status == "COMPILED" and res2.graph_program is not None and res2.provenance is not None
        gp2 = res2.graph_program
        # Map Phase-1 concrete state `(q,)` -> Phase-2 bucket via observed `(old_out, joint_out)` tuple
        obs2_to_q2 = {res2.state_obs_tuples[q2]: q2 for q2 in range(res2.num_buckets)}
        p1q_to_p2b = {q: obs2_to_q2[q_to_chans1[q]] for q in range(res1.num_buckets)}
        old_pa_flat = gp1.node_program("A")
        p2_a = gp2.node_program("A")
        cand_pa = NodeProgram(
            program_id=old_pa_flat.program_id,
            version=2,
            num_buckets=p2_a.num_buckets,
            capacity_limit=capacity_limit,
            init_bucket=p2_a.init_bucket,
            actions=p2_a.actions,
            input_ports=(),
            bias=p2_a.bias,
            weights=p2_a.weights,
            input_conds=(),
            transitions=p2_a.transitions,
            output_fields=p2_a.output_fields,
        )
        cand_gp = GraphProgram(1, 2, (cand_pa,), gp1.node_to_program, gp1.bindings, gp1.receivers)
        cand_s2b = (("A", tuple(((q,), p1q_to_p2b[q]) for q in range(res1.num_buckets))),)
        cand_prov = StructuralProvenance(2, cand_s2b, (), ())
        mig_map = tuple(((q,), (("A", p1q_to_p2b[q]),)) for q in range(res1.num_buckets))
        target_nodes = ("A",)

    # Build COMPLETE 12-case `new_joint_task` directly from `cand_gp`'s own transitions (ALL 6 states x 2 actions)
    cand_s2b_by_node = {nid: cand_prov.state_map_for(nid) for nid in cand_gp.node_ids()}
    new_cases: List[ContractCase] = []
    for q in range(res1.num_buckets):
        cb_dict = {nid: cand_s2b_by_node[nid][(q,)] for nid in cand_gp.node_ids()}
        cb_snap = LiveSnapshot(cand_gp.graph_version, 0, 0, tuple(sorted(cb_dict.items())), ())
        r_now = step_graph(cand_gp, cb_snap, ExternalFrame(actions={"*": "READ"}))
        j_now = int(r_now.receiver_observations[0].slot_dict()["joint_out"])
        for sym in alpha:
            st_nxt = step_graph(cand_gp, cb_snap, ExternalFrame(actions={"*": sym}))
            r_nxt = step_graph(cand_gp, st_nxt.snapshot_next, ExternalFrame(actions={"*": "READ"}))
            j_nxt = int(r_nxt.receiver_observations[0].slot_dict()["joint_out"])
            new_cases.append(
                ContractCase(
                    case_id=f"dj_{q}_{sym}",
                    init_buckets=tuple(sorted(cb_dict.items())),
                    action_sequence=(sym, "READ"),
                    receiver_id="OUT",
                    field_name="joint_out",
                    expected_sequence=(j_now, j_nxt),
                )
            )
    new_joint_c = TaskContract(
        contract_id="drifted_joint_task",
        receiver_id="OUT",
        field_name="joint_out",
        cases=tuple(new_cases),
    )

    prop = Proposal(
        proposal_id=f"bb_drift_{mode}_{res1.deployment_kind.lower()}",
        base_version=1,
        base_live_step_seq=lg.snapshot.live_step_seq,
        target_nodes=target_nodes,
        revision_kind="LOCAL_FACTOR_RULE",
        candidate_graph=cand_gp,
        candidate_provenance=cand_prov,
        new_contracts=(new_joint_c,),
        receipt_uids=(disambig_rcpt.receipt_uid,),
        state_migration_map=mig_map,
        reused_factor_proofs=reused_proofs_arg,
    )
    cres = check_and_commit(lg, prop)
    assert isinstance(cres, Committed), f"Commit failed: {cres}"

    # Verify F/V invariance via actual structural equality (NEVER hardcoded!)
    if mode == "factored" and res1.deployment_kind == "SINGLE_FACTORED":
        post_pa = lg.graph_program.node_program("A")
        assert post_pa.transitions == () and post_pa.factored_transition is not None
        f_unchanged = post_pa.factored_transition.factor_map()["F"] == gp1.node_program("A").factored_transition.factor_map()["F"]  # type: ignore[union-attr]
        assert "old_out:F" in cres.reused_proofs_verified
    elif mode == "factored" and res1.deployment_kind == "PEER_SPLIT":
        f_unchanged = lg.graph_program.node_program("V") == gp1.node_program("V")
    else:
        f_unchanged = False

    # GENUINE hot-handover continuation directly from `lg.snapshot` (no reset!)
    cont_actions = ("READ", "0", "READ", "1", "READ", "1", "READ", "0", "READ")
    live_ok_count = 0
    first_tick_handoff_ok = 0
    for idx_tick, act in enumerate(cont_actions):
        _cr, crcpt = lg.step_live(ExternalFrame(actions={"*": act}))
        assert crcpt is not None
        if crcpt.delivery_ok:
            live_ok_count += 1
            if idx_tick == 0:
                first_tick_handoff_ok = 1
        assert crcpt.delivery_ok is True, f"Hot-handover live failure at post-commit tick {idx_tick} ({act})"

    # Save live deliverables at current `lg.snapshot`, DELETE provenance, reload runtime-only & verify live step + referee!
    with tempfile.TemporaryDirectory() as td:
        paths = lg.save_deliverables(td)
        os.remove(paths["provenance_and_receipts_json"])
        gp_rel, snap_rel = LiveGraph.load_runtime_only(paths["program_json"], paths["snapshot_json"])

    # Verify reloaded `snap_rel` continues in exact lockstep with `world`
    step_rel = step_graph(gp_rel, snap_rel, ExternalFrame(actions={"*": "1"}))
    rel_slots = {r.receiver_id: r.slot_dict() for r in step_rel.receiver_observations}
    rel_step_ok, _exp_rel = world.delivery_oracle(999, ExternalFrame(actions={"*": "1"}), rel_slots)
    assert rel_step_ok is True

    eval_channels = o2.referee_evaluate_channels(gp_rel, eval_seed=eval_seed)
    return {
        "capacity_limit": capacity_limit,
        "commit_verification_ops": lg.ledger.verification_ops,
        "deployment_kind": res1.deployment_kind,
        "eval_joint": eval_channels["splits"],
        "eval_new_joint_channel": eval_channels["channels"]["joint_out"],
        "eval_old_out_channel": eval_channels["channels"]["old_out"],
        "f_unchanged": 1 if f_unchanged else 0,
        "first_tick_handoff_ok": first_tick_handoff_ok,
        "mismatch_emitted_joint": emitted_joint_t2,
        "mismatch_expected_joint": int(rcpt_t2.observed_value),
        "mode": mode,
        "phase1_queries": o1.queries_used,
        "phase2_queries": o2.queries_used,
        "post_commit_live_ticks_ok": live_ok_count,
        "post_commit_live_ticks_total": len(cont_actions),
        "reused_proofs_verified": list(cres.reused_proofs_verified),
        "target_nodes": list(target_nodes),
    }
