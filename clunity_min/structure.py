"""Unified Minimal Structural Reviser: Causal Rewiring, Adaptive `/~` Quotient, `×` Product/Mitosis & Expressivity Growth."""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from .kernel import SupervisionTarget, _resolve_pkg_input, expand_frame, is_package_zero_tick_closed, resolve_schedule_and_channels, run_pullback_revision
from .model import ABSENT, BIPOLAR_ZERO, Bipolar, Channel, FactoredTransition, Frame, Graph, InputPort, Node, Obstruction, Package, PackageInput, PackageOutput, PortReadout, Receiver, Snapshot, lcg_next, make_snapshot
@dataclass(frozen=True)
class RewireOutcome:
    ok: bool
    chosen_principal: Optional[str]
    witness: Any
    probes_used: int
    obstruction: Optional[Obstruction] = None
@dataclass(frozen=True)
class QuotientOutcome:
    ok: bool
    candidate_graph: Optional[Graph]
    num_states: int
    probes_used: int
    max_depth_used: int
    transitions: Mapping[Tuple[int, str], int]
    state_outputs: Mapping[int, int]
    state_prefixes: Tuple[Tuple[str, ...], ...]
    obstruction: Optional[Obstruction] = None
@dataclass(frozen=True)
class ProductMitosisOutcome:
    ok: bool
    candidate_graph: Optional[Graph]
    edit_kind: str  # "factor_in_node" | "mitosis_split" | "coupled" | "unknown"
    factor_sizes: Tuple[int, ...]
    probes_used: int
    mitosis_triggered: int
    state_migration: Tuple[Tuple[str, Tuple[Tuple[int, int], ...]], ...]
    obstruction: Optional[Obstruction] = None
def diagnose_and_rewire_principal(
    candidates: Sequence[str],
    probe_source_fn: Callable[[str, int, int], Tuple[int, int]],
    *,
    noise_floor: int = 0,
    max_probes: int = 36,
) -> RewireOutcome:
    """Causal intervention test: perturbs each candidate external source independently above `noise_floor`."""
    probes = 0
    found: List[Tuple[str, Tuple[int, int]]] = []
    for src in candidates:
        if probes + 2 > max_probes:
            return RewireOutcome(False, None, None, probes, Obstruction("UNKNOWN", "rewire_budget_exhausted"))
        y1, y2 = probe_source_fn(src, 1, 5)
        probes += 2
        if abs(y1 - y2) > noise_floor:
            found.append((src, (y1, y2)))
    if not found:
        return RewireOutcome(False, None, None, probes, Obstruction("UNKNOWN", "no_above_noise_causal_source" if noise_floor > 0 else "no_causal_source_found"))
    if len(found) > 1:
        return RewireOutcome(False, None, found, probes, Obstruction("UNKNOWN", "ambiguous_multiple_causal_sources"))
    return RewireOutcome(True, found[0][0], found[0][1], probes, None)
@dataclass(frozen=True)
class SwitchMitosisOutcome:
    ok: bool; candidate_graph: Optional[Graph]; judge_node_id: Optional[str]; static_principal: Optional[str]
    switching_stress: Bipolar; impossibility_witness: Tuple[Tuple[str, Tuple[int, ...]], ...]
    probes_used: int; training_ops: int; obstruction: Optional[Obstruction] = None
def discover_switch_mitosis(
    graph: Graph, snapshot: Snapshot, target_entity: str, episodes: Sequence[Tuple[Snapshot, Sequence[Frame], Sequence[Any]]],
    candidate_principals: Sequence[str], probe_regime_fn: Callable[[Tuple[int, ...], str, int, int], Tuple[int, int]],
    regime_ports: Sequence[str], *, prior_switching_stress: Bipolar = BIPOLAR_ZERO, noise_floor: int = 0, max_probes: int = 64, learner_seed: int = 1,
) -> SwitchMitosisOutcome:
    """Fissions a homogeneous judge node (`{target}_SW`) wired to `__FOCUS__` when switching stress proves fixed-principal impossibility."""
    node_map, pkg_map, rkeys_s = {n.node_id: n for n in graph.nodes}, graph.package_map(), set()
    def _val_i(v: Any) -> int:
        return v.net if isinstance(v, Bipolar) else (0 if v is ABSENT else int(v))
    for _s, frames, _ts in episodes:
        if not frames: continue
        fr_raw, fr = frames[0], expand_frame(graph, frames[0])
        if target_entity in pkg_map:
            raw_p = fr_raw.external_inputs.get(target_entity, {})
            rk = tuple(_val_i(raw_p[pid] if pid in raw_p else fr.external_inputs.get(_resolve_pkg_input(graph, target_entity, pid)[0][0], {}).get(_resolve_pkg_input(graph, target_entity, pid)[0][1], ABSENT)) for pid in regime_ports)
        else:
            slots = fr.external_inputs.get(target_entity, {})
            rk = tuple(_val_i(slots.get(pid, ABSENT)) for pid in regime_ports)
        rkeys_s.add(rk)
    if not rkeys_s:
        return SwitchMitosisOutcome(False, None, None, None, prior_switching_stress, (), 0, 0, Obstruction("UNKNOWN", target_entity, "no_observable_regimes"))
    rkeys, probes, regime_map = sorted(rkeys_s), 0, {}
    for rk in rkeys:
        active: List[str] = []
        for src in candidate_principals:
            if probes + 2 > max_probes:
                return SwitchMitosisOutcome(False, None, None, None, prior_switching_stress, (), probes, 0, Obstruction("UNKNOWN", target_entity, "sw_mitosis_budget_exhausted"))
            y1, y2 = probe_regime_fn(rk, src, 1, 5); probes += 2
            if abs(y1 - y2) > noise_floor: active.append(src)
        if len(active) != 1:
            return SwitchMitosisOutcome(False, None, None, None, prior_switching_stress, (), probes, 0, Obstruction("UNKNOWN", target_entity, f"ambiguous_or_noisy_regime:{rk}"))
        regime_map[rk] = active[0]
    counts: Dict[str, int] = {}
    for s in regime_map.values(): counts[s] = counts.get(s, 0) + 1
    cnts = sorted(counts.values(), reverse=True)
    sw_stress = Bipolar(cnts[0] + prior_switching_stress.pos, sum(cnts[1:]) + prior_switching_stress.neg)
    uniq = sorted(counts)
    if len(uniq) == 1 and prior_switching_stress.stress == 0:
        return SwitchMitosisOutcome(False, None, None, uniq[0], sw_stress, (), probes, 0, None)
    imp_w = tuple((c, next(rk for rk in rkeys if regime_map[rk] != c)) for c in candidate_principals)
    orig_cands = pkg_map[target_entity].candidate_principals if target_entity in pkg_map else node_map[target_entity].candidate_principals
    cands = orig_cands if set(candidate_principals).issubset(set(orig_cands)) else tuple(candidate_principals)
    sw_ports: List[InputPort] = []
    for pid in regime_ports:
        if target_entity in pkg_map:
            lid, lport = _resolve_pkg_input(graph, target_entity, pid)[0]
            ip = next((p for p in node_map[lid].input_ports if p.port_id == lport), InputPort(lport, 0, 16))
        else:
            ip = next((p for p in node_map[target_entity].input_ports if p.port_id == pid), InputPort(pid, 0, 16))
        sw_ports.append(InputPort(pid, ip.min_val, ip.max_val, ip.optional, ip.default_bipolar, True, ip.max_pole_cap))
    sw_id = f"{target_entity}_SW"
    sw_init = Node(sw_id, 1, 4, 0, ("STEP",), tuple(sw_ports), (Bipolar(0, 0),), (tuple(Bipolar(0, 0) for _ in sw_ports),), (PortReadout("sel", "scalar", 1, -1, 0, learnable=True),), (), ((0, "STEP", (), 0),), None, (), target_entity if target_entity in node_map else None)
    g_sw = Graph(1, (sw_init,), (Channel("ch_sw_rx", sw_id, "sel", "__SW_RX__", "sel", 0, dest_is_external=True),), (Receiver("__SW_RX__", {"sel": (-32, 32)}),))
    s_sw0 = make_snapshot(g_sw)
    sw_eps = tuple((s_sw0, (Frame(external_inputs={sw_id: dict(zip(regime_ports, rk))}),), (SupervisionTarget(0, "__SW_RX__", "sel", cands.index(regime_map[rk])),)) for rk in rkeys)
    pb_sw = run_pullback_revision(g_sw, sw_eps, trainable_nodes=(sw_id,), max_param=4, n_epochs=120, n_restarts=12, learner_seed=learner_seed)
    if pb_sw.obstruction.kind != "NONE" or pb_sw.train_exact_errors > 0:
        return SwitchMitosisOutcome(False, None, None, None, sw_stress, imp_w, probes, pb_sw.training_ops, Obstruction("UNKNOWN", target_entity, "judge_node_fit_failed"))
    trained_sw = pb_sw.candidate_graph.node(sw_id)
    ch_ctrl = Channel(f"ch_{sw_id}_focus_{target_entity}", sw_id, "sel", target_entity, "__FOCUS__", delay=0)
    if target_entity in pkg_map:
        new_nodes = graph.nodes + (trained_sw,)
        new_pkgs = tuple(Package(p.package_id, tuple(sorted(set(p.members) | {sw_id})), p.input_bindings + tuple(PackageInput(pid, sw_id, pid, False) for pid in regime_ports), p.output_bindings, tuple(sorted(set(p.action_targets) | {sw_id})), cands, p.contract_ids) if p.package_id == target_entity else p for p in graph.packages)
    else:
        new_nodes = tuple(Node(n.node_id, n.num_buckets, n.capacity_limit, n.init_bucket, n.actions, n.input_ports, n.bias, n.weights, n.outputs, n.input_conds, n.transitions, n.factored_transition, cands, n.action_source) if n.node_id == target_entity else n for n in graph.nodes) + (trained_sw,)
        new_pkgs = graph.add_members_to_parent(target_entity, (sw_id,))
    cand_g = Graph(graph.version + 1, new_nodes, graph.channels + (ch_ctrl,), graph.receivers, new_pkgs)
    return SwitchMitosisOutcome(True, cand_g, sw_id, None, sw_stress, imp_w, probes, pb_sw.training_ops, None)
def _discover_orbit(
    sub_acts: Sequence[str],
    query: Callable[[Tuple[str, ...]], int],
    max_states: int,
    max_depth: int = 8,
) -> Tuple[List[Tuple[str, ...]], Dict[Tuple[int, str], int], List[Tuple[str, ...]], int]:
    """L*-free adaptive common-suffix orbit & closed transition discovery."""
    reps: List[Tuple[str, ...]] = [()]
    suffixes: List[Tuple[str, ...]] = [()]
    best_depth = 0
    def sig(p: Tuple[str, ...]) -> Tuple[int, ...]:
        return tuple(query(p + sf) for sf in suffixes)
    def find_dist(p1: Tuple[str, ...], p2: Tuple[str, ...]) -> Optional[Tuple[str, ...]]:
        nonlocal best_depth
        frontier: List[Tuple[str, ...]] = [()]
        seen_s: Set[Tuple[str, ...]] = {()}
        lim = max(max_depth, max_states - 1) if len(sub_acts) <= 1 else min(max_depth, 3)
        for a in sub_acts:
            for sf in suffixes:
                if sf:
                    cand = (a,) + sf
                    if cand not in seen_s:
                        seen_s.add(cand)
                        if query(p1 + cand) != query(p2 + cand):
                            best_depth = max(best_depth, len(cand))
                            return cand
        for depth in range(1, lim + 1):
            nxt_fr: List[Tuple[str, ...]] = []
            for sf in frontier:
                for a in sub_acts:
                    cand = sf + (a,)
                    if cand in seen_s:
                        continue
                    seen_s.add(cand)
                    if query(p1 + cand) != query(p2 + cand):
                        best_depth = max(best_depth, depth)
                        return cand
                    nxt_fr.append(cand)
            frontier = nxt_fr[:6]
            if not frontier:
                break
        return None
    trans: Dict[Tuple[int, str], int] = {}
    while True:
        sig_id: Dict[Tuple[int, ...], int] = {sig(rp): i for i, rp in enumerate(reps)}
        trans.clear()
        restarted = False
        qi = 0
        while qi < len(reps):
            p_cur = reps[qi]
            for a in sub_acts:
                nxt_p = p_cur + (a,)
                sg = sig(nxt_p)
                if sg not in sig_id:
                    if len(reps) >= max_states:
                        return reps, trans, suffixes, best_depth
                    new_i = len(reps)
                    reps.append(nxt_p)
                    sig_id[sg] = new_i
                    trans[(qi, a)] = new_i
                else:
                    cand_q = sig_id[sg]
                    ds = find_dist(nxt_p, reps[cand_q])
                    if ds is not None and ds not in suffixes:
                        suffixes.append(ds)
                        restarted = True
                        break
                    trans[(qi, a)] = cand_q
            if restarted:
                break
            qi += 1
        if not restarted:
            return reps, trans, suffixes, best_depth
def refine_quotient_suffix(
    graph: Graph,
    target_node: str,
    alphabet: Sequence[str],
    probe_seq_fn: Callable[[Tuple[str, ...]], int],
    *,
    max_buckets: int,
    max_queries: int = 240,
    seed: int = 1,
) -> QuotientOutcome:
    """Adaptive common-suffix `/~` state discovery (with closed transition & consistency refinement up to depth 8)."""
    queries = 0
    cache: Dict[Tuple[str, ...], int] = {}
    def query(pref: Tuple[str, ...]) -> int:
        nonlocal queries
        if pref in cache:
            return cache[pref]
        if queries >= max_queries:
            raise TimeoutError("BUDGET")
        queries += 1
        y = int(probe_seq_fn(pref))
        cache[pref] = y
        return y
    try:
        reps, trans, _sfs, max_depth = _discover_orbit(alphabet, query, max_buckets + 1, max_depth=8)
        if len(reps) > max_buckets:
            out_m = {i: query(rp) for i, rp in enumerate(reps[:max_buckets])}
            return QuotientOutcome(False, None, len(reps), queries, max_depth, trans, out_m, tuple(reps[:max_buckets]), Obstruction("CAPACITY_WALL", target_node, (len(reps), max_buckets)), )
        n_q = len(reps)
        out_of = {q: query(reps[q]) for q in range(n_q)}
        nd = graph.node(target_node)
        new_nd = Node(
            nd.node_id, n_q, nd.capacity_limit, 0, tuple(alphabet), nd.input_ports,
            tuple(Bipolar.signed(out_of[q]) for q in range(n_q)),
            tuple(tuple(BIPOLAR_ZERO for _ in nd.input_ports) for _ in range(n_q)),
            nd.outputs, nd.input_conds,
            tuple((q, a, (), trans[(q, a)]) for q in range(n_q) for a in alphabet),
            None, nd.candidate_principals, nd.action_source,
        )
        return QuotientOutcome(True, graph.replace_node(new_nd), n_q, queries, max_depth, trans, out_of, tuple(reps), None)
    except TimeoutError:
        return QuotientOutcome(False, None, 0, queries, 0, {}, {}, (), Obstruction("UNKNOWN", target_node, "query_budget_exhausted"))
def discover_product_and_mitosis(
    graph: Graph,
    target_node: str,
    alphabet: Sequence[str],
    probe_seq_fn: Callable[[Tuple[str, ...]], int],
    *,
    capacity_limit: int,
    max_queries: int = 320,
    live_prefix: Tuple[str, ...] = (),
) -> ProductMitosisOutcome:
    """Cross-intervention `×` factor discovery: compiles in-node if `nL*nR <= capacity_limit`, mitosis split if `> capacity_limit`."""
    queries = 0
    cache: Dict[Tuple[str, ...], int] = {}
    def query(pref: Tuple[str, ...]) -> int:
        nonlocal queries
        if pref in cache:
            return cache[pref]
        if queries >= max_queries:
            raise TimeoutError("BUDGET")
        queries += 1
        y = int(probe_seq_fn(pref))
        cache[pref] = y
        return y
    try:
        n_a = len(alphabet)
        if n_a < 2:
            return ProductMitosisOutcome(False, None, "unknown", (), queries, 0, (), Obstruction("UNKNOWN", target_node))
        canon_alpha = tuple(sorted(alphabet))
        bipartitions: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
        seen_bp: Set[Tuple[Tuple[str, ...], Tuple[str, ...]]] = set()
        for k in range(1, n_a // 2 + 1):
            for mask in itertools.combinations(range(n_a), k):
                al = tuple(canon_alpha[i] for i in mask)
                ar = tuple(canon_alpha[i] for i in range(n_a) if i not in mask)
                key_bp = (al, ar) if al <= ar else (ar, al)
                if key_bp not in seen_bp:
                    seen_bp.add(key_bp)
                    bipartitions.append((al, ar))
        def _step_model(st: Tuple[int, int], sf: Tuple[str, ...], t_l: Mapping[Tuple[int, str], int], t_r: Mapping[Tuple[int, str], int], al: Tuple[str, ...]) -> Tuple[int, int]:
            li, ri = st
            for act in sf:
                if act in al:
                    li = t_l[(li, act)]
                else:
                    ri = t_r[(ri, act)]
            return li, ri
        saw_coupled = False
        coupled_dims: Tuple[int, ...] = ()
        for al, ar in bipartitions:
            u_prefs, t_l, l_sfs, _dl = _discover_orbit(al, query, max(capacity_limit + 2, 16), max_depth=6)
            v_prefs, t_r, r_sfs, _dr = _discover_orbit(ar, query, max(capacity_limit + 2, 16), max_depth=6)
            nl, nr = len(u_prefs), len(v_prefs)
            if nl < 2 or nr < 2 or len(t_l) < nl * len(al) or len(t_r) < nr * len(ar):
                continue
            cell_outs = {(i, j): query(u_prefs[i] + v_prefs[j]) for i in range(nl) for j in range(nr)}
            check_sfs = tuple(dict.fromkeys([()] + [s for s in l_sfs + r_sfs if s]))
            sfs_al = tuple(dict.fromkeys([()] + [s for s in r_sfs if s] + [s for s in l_sfs if s]))
            sfs_ar = tuple(dict.fromkeys([()] + [s for s in l_sfs if s] + [s for s in r_sfs if s]))
            coupled = False
            for i in range(nl):
                for j in range(nr):
                    bp = u_prefs[i] + v_prefs[j]
                    for acts_s, sfs_o in ((al, sfs_al), (ar, sfs_ar)):
                        for a in acts_s:
                            ni, nj = (t_l[(i, a)], j) if acts_s is al else (i, t_r[(j, a)])
                            for sf in sfs_o:
                                if query(bp + (a,) + sf) != cell_outs[_step_model((ni, nj), sf, t_l, t_r, al)]:
                                    coupled = True; break
                            if coupled:
                                break
                        if coupled:
                            break
                    if coupled:
                        break
                if coupled:
                    break
            if coupled:
                saw_coupled = True
                if not coupled_dims:
                    coupled_dims = (nl, nr)
                continue
            cell_sigs = {(i, j): tuple(cell_outs[_step_model((i, j), sf, t_l, t_r, al)] for sf in check_sfs) for i in range(nl) for j in range(nr)}
            if len(set(cell_sigs.values())) != nl * nr:
                continue
            live_sig = tuple(query(live_prefix + sf) for sf in check_sfs)
            matches = [(i, j) for (i, j), sg in cell_sigs.items() if sg == live_sig]
            if len(matches) != 1:
                return ProductMitosisOutcome(False, None, "unknown", (nl, nr), queries, 0, (), Obstruction("UNKNOWN", target_node, f"live_prefix_unmatched:{len(matches)}"))
            live_ij = matches[0]
            live_q = live_ij[0] * nr + live_ij[1]
            nd = graph.node(target_node)
            total_states = nl * nr
            if total_states <= capacity_limit:
                l_rules = tuple((i, a, (), t_l[(i, a)]) for i in range(nl) for a in al) + tuple((i, a, (), i) for i in range(nl) for a in ar)
                r_rules = tuple((j, a, (), t_r[(j, a)]) for j in range(nr) for a in ar) + tuple((j, a, (), j) for j in range(nr) for a in al)
                ft = FactoredTransition((nl, nr), (l_rules, r_rules))
                biases = tuple(Bipolar.signed(cell_outs[(i, j)]) for i in range(nl) for j in range(nr))
                flat_trans = tuple((i * nr + j, a, (), (t_l[(i, a)] * nr + j) if a in al else (i * nr + t_r[(j, a)])) for i in range(nl) for j in range(nr) for a in alphabet )
                new_nd = Node(nd.node_id, total_states, nd.capacity_limit, 0, tuple(alphabet), nd.input_ports, biases,
                              tuple(tuple(BIPOLAR_ZERO for _ in nd.input_ports) for _ in range(total_states)), nd.outputs, nd.input_conds, flat_trans, ft, nd.candidate_principals, nd.action_source)
                return ProductMitosisOutcome(True, graph.replace_node(new_nd), "factor_in_node", (nl, nr), queries, 0, ((target_node, ((0, live_q),)),), None)
            if nl > capacity_limit or nr > capacity_limit:
                return ProductMitosisOutcome(False, None, "unknown", (nl, nr), queries, 0, (), Obstruction("CAPACITY_WALL", target_node, (nl, nr, capacity_limit)))
            l_vals = [cell_outs[(i, 0)] - cell_outs[(0, 0)] for i in range(nl)]
            r_vals = [cell_outs[(0, j)] for j in range(nr)]
            if all(cell_outs[(i, j)] == l_vals[i] + r_vals[j] for i in range(nl) for j in range(nr)):
                hl_id = f"{target_node}_L"
                hl_nd = Node(hl_id, nl, capacity_limit, 0, tuple(alphabet), (), tuple(Bipolar.signed(v) for v in l_vals),
                             tuple(() for _ in range(nl)), (PortReadout("l_out", "scalar", 1, -1, 0),), (),
                             tuple((i, a, (), t_l[(i, a)] if a in al else i) for i in range(nl) for a in alphabet), None, (), target_node)
                r_nd = Node(target_node, nr, capacity_limit, 0, tuple(alphabet),
                            (InputPort("in_l", min_val=-64, max_val=64, accepts_external=False),) + nd.input_ports,
                            tuple(Bipolar.signed(v) for v in r_vals),
                            tuple((Bipolar(1, 0),) + tuple(BIPOLAR_ZERO for _ in nd.input_ports) for _ in range(nr)),
                            nd.outputs, nd.input_conds,
                            tuple((j, a, (), t_r[(j, a)] if a in ar else j) for j in range(nr) for a in alphabet), None, nd.candidate_principals, nd.action_source)
                ch_lr = Channel(f"ch_{hl_id}_to_{target_node}", hl_id, "l_out", target_node, "in_l", delay=0)
                cand_g = Graph(graph.version + 1, tuple(r_nd if n.node_id == target_node else n for n in graph.nodes) + (hl_nd,), graph.channels + (ch_lr,), graph.receivers, graph.add_members_to_parent(target_node, (hl_id,)))
                mig = ((target_node, ((0, live_ij[1]),)), (hl_id, ((0, live_ij[0]),)))
                return ProductMitosisOutcome(True, cand_g, "mitosis_split", (nl, nr), queries, 1, mig, None)
        if saw_coupled:
            return ProductMitosisOutcome(False, None, "coupled", coupled_dims, queries, 0, (), Obstruction("COUPLED_INFEASIBLE", target_node, coupled_dims))
        return ProductMitosisOutcome(False, None, "unknown", (), queries, 0, (), Obstruction("UNKNOWN", target_node))
    except TimeoutError:
        return ProductMitosisOutcome(False, None, "unknown", (), queries, 0, (), Obstruction("UNKNOWN", target_node, "query_budget_exhausted"))
def grow_expressivity_branches(
    graph: Graph,
    target_node: str,
    *,
    num_branches: int = 3,
    default_divisor: Optional[int] = None,
    learnable_branches: bool = True,
    seed: int = 1,
) -> Graph:
    """Spawns homogeneous internal branches (`Node` with identical formula) feeding `target_node`, breaking symmetry via initial weights."""
    tgt = graph.node(target_node)
    incoming = [ch for ch in graph.channels if ch.dest_id == target_node]
    kept_chs = [ch for ch in graph.channels if ch.dest_id != target_node]
    new_chs: List[Channel] = []
    rng = ((seed + 1) * 6364136223846793005 + 17) & ((1 << 64) - 1)
    branch_nodes: List[Node] = []
    in_ports_tgt: List[InputPort] = []
    init_w_tgt: List[Bipolar] = []
    out_t = tgt.outputs[0]
    for bi in range(num_branches):
        bid = f"{target_node}_H{bi + 1}"
        w_init: List[Bipolar] = []
        for j in range(len(tgt.input_ports)):
            rng = lcg_next(rng)
            w_init.append(Bipolar.signed((-2, -1, 1, 2)[((rng >> 16) + bi + j) % 4]))
        rng = lcg_next(rng)
        b_init = Bipolar.signed(((rng >> 16) % 3) - 1)
        ro_h = PortReadout("h_out", "scalar", 1, 0, 0, 1, learnable=learnable_branches)
        branch_nodes.append(Node(bid, 1, tgt.capacity_limit, 0, tgt.actions, tgt.input_ports, (b_init,), (tuple(w_init),), (ro_h,), (), tuple((0, act, (), 0) for act in tgt.actions)) )
        for ch in incoming:
            new_chs.append(Channel(f"{ch.channel_id}_to_{bid}", ch.source_id, ch.source_field, bid, ch.dest_slot, ch.delay, ch.principal_bound, False, ch.source_is_external, ch.init_value, ch.immutable_old))
        sname = f"in_h{bi + 1}"
        in_ports_tgt.append(InputPort(sname, min_val=0, max_val=16384, accepts_external=False))
        init_w_tgt.append(Bipolar(1, 0) if bi % 2 == 0 else Bipolar(0, 1))
        new_chs.append(Channel(f"ch_{bid}_to_{target_node}", bid, "h_out", target_node, sname, delay=0))
    div = default_divisor if default_divisor is not None else out_t.divisor
    new_outs = tuple(
        PortReadout(r.field_name, r.kind, 1 if not r.immutable_old else r.alpha_pos, -1 if not r.immutable_old else r.alpha_neg, 0 if not r.immutable_old else r.alpha_tau,
                    div if r.field_name == out_t.field_name else r.divisor, r.threshold, r.learnable, r.immutable_old)
        for r in tgt.outputs
    )
    new_tgt = Node(tgt.node_id, tgt.num_buckets, tgt.capacity_limit, tgt.init_bucket, tgt.actions, tuple(in_ports_tgt), tgt.bias, (tuple(init_w_tgt),), new_outs, tgt.input_conds, tgt.transitions, tgt.factored_transition, tgt.candidate_principals, tgt.action_source)
    return Graph(graph.version + 1, tuple(new_tgt if n.node_id == target_node else n for n in graph.nodes) + tuple(branch_nodes), tuple(kept_chs) + tuple(new_chs), graph.receivers, graph.add_members_to_parent(target_node, tuple(n.node_id for n in branch_nodes)))
@dataclass(frozen=True)
class PackageOutcome:
    ok: bool; candidate_graph: Optional[Graph]; package: Optional[Package]; proposed_focus: Tuple[Tuple[str, Optional[str]], ...]
    zero_tick_closed: bool; boundary_loop_witness: Optional[Tuple[str, ...]]; obstruction: Optional[Obstruction] = None
def plan_package(
    graph: Graph, snapshot: Snapshot, member_ids: Sequence[str], package_id: str, *,
    principal_port: Optional[str] = None, principal_field: str = "val", principal_target: Optional[Tuple[str, str]] = None,
    candidate_principals: Sequence[str] = (), contract_ids: Sequence[str] = (),
) -> PackageOutcome:
    """Builds a recursive `Package` boundary over `focus` and `Channel` separation without flattening child state tables."""
    if (not package_id) or ("/" in package_id): return PackageOutcome(False, None, None, snapshot.focus, False, None, Obstruction("UNKNOWN", package_id, "invalid_package_id"))
    node_map, pkg_map, rec_set = {n.node_id: n for n in graph.nodes}, graph.package_map(), set(graph.receiver_map().keys())
    if package_id in node_map or package_id in pkg_map or package_id in rec_set: return PackageOutcome(False, None, None, snapshot.focus, False, None, Obstruction("UNKNOWN", package_id, "duplicate_entity_id"))
    m_sorted, pmap = tuple(sorted(set(member_ids))), graph.parent_map()
    if not m_sorted: return PackageOutcome(False, None, None, snapshot.focus, False, None, Obstruction("UNKNOWN", package_id, "empty_members"))
    for mid in m_sorted:
        if (mid not in node_map and mid not in pkg_map) or (mid in pmap): return PackageOutcome(False, None, None, snapshot.focus, False, None, Obstruction("UNKNOWN", package_id, f"invalid_or_owned_member:{mid}"))
    mset, internally_driven, p_driven = set(m_sorted), set(), set()
    in_chs, out_chs, keep_chs = [], [], []
    for ch in sorted(graph.channels, key=lambda c: c.channel_id):
        src_in, dst_in = (not ch.source_is_external) and (ch.source_id in mset), (not ch.dest_is_external) and (ch.dest_id in mset)
        if src_in and dst_in: internally_driven.add((ch.dest_id, ch.dest_slot)); keep_chs.append(ch)
        elif (not src_in) and dst_in:
            if ch.principal_bound: p_driven.add((ch.dest_id, ch.dest_slot)); keep_chs.append(ch)
            else: in_chs.append(ch)
        elif src_in and (not dst_in): out_chs.append(ch)
        else: keep_chs.append(ch)
    if principal_target is not None:
        if principal_target[0] not in mset: return PackageOutcome(False, None, None, snapshot.focus, False, None, Obstruction("UNKNOWN", package_id, f"bad_principal_target:{principal_target[0]}"))
        p_driven.add(principal_target)
    in_eps: List[Tuple[str, str]] = [(ch.dest_id, ch.dest_slot) for ch in in_chs]
    for mid in m_sorted:
        if mid in node_map:
            asrc = node_map[mid].action_source
            src_ports = {sp.port_id for sp in node_map[asrc].input_ports} if (asrc and asrc in mset and asrc in node_map) else set()
            in_eps.extend((mid, p.port_id) for p in node_map[mid].input_ports if p.accepts_external and p.port_id not in src_ports and (mid, p.port_id) not in internally_driven and (mid, p.port_id) not in p_driven)
        else:
            in_eps.extend((mid, ib.port_id) for ib in pkg_map[mid].input_bindings if (not ib.principal_bound) and (mid, ib.port_id) not in internally_driven and (mid, ib.port_id) not in p_driven)
    in_eps = list(dict.fromkeys(sorted(in_eps)))
    port_counts: Dict[str, int] = {}
    for _tid, tslot in in_eps: port_counts[tslot] = port_counts.get(tslot, 0) + 1
    in_name_map: Dict[Tuple[str, str], str] = {(tid, ts): (ts if (port_counts[ts] == 1 and ts != principal_port) else f"{tid}__{ts}") for tid, ts in in_eps}
    in_binds: List[PackageInput] = [PackageInput(in_name_map[(tid, ts)], tid, ts, False) for tid, ts in in_eps]
    out_eps: List[Tuple[str, str]] = list(dict.fromkeys(sorted((ch.source_id, ch.source_field) for ch in out_chs)))
    field_counts: Dict[str, int] = {}
    for _sid, sfield in out_eps: field_counts[sfield] = field_counts.get(sfield, 0) + 1
    out_name_map: Dict[Tuple[str, str], str] = {(sid, sf): (sf if field_counts[sf] == 1 else f"{sid}__{sf}") for sid, sf in out_eps}
    out_binds = tuple(PackageOutput(out_name_map[(sid, sf)], sid, sf) for sid, sf in out_eps)
    new_channels = list(keep_chs)
    for ch in in_chs: new_channels.append(Channel(ch.channel_id, ch.source_id, ch.source_field, package_id, in_name_map[(ch.dest_id, ch.dest_slot)], ch.delay, ch.principal_bound, ch.dest_is_external, ch.source_is_external, ch.init_value, ch.immutable_old))
    for ch in out_chs: new_channels.append(Channel(ch.channel_id, package_id, out_name_map[(ch.source_id, ch.source_field)], ch.dest_id, ch.dest_slot, ch.delay, ch.principal_bound, ch.dest_is_external, ch.source_is_external, ch.init_value, ch.immutable_old))
    if principal_port is not None and principal_target is not None:
        in_binds.append(PackageInput(principal_port, principal_target[0], principal_target[1], True))
        new_channels.append(Channel(f"ch_{package_id}_principal", "__PRINCIPAL__", principal_field, package_id, principal_port, 0, True, False, True))
    pkg = Package(package_id, m_sorted, tuple(in_binds), out_binds, m_sorted, tuple(candidate_principals), tuple(contract_ids))
    cand_g, new_focus = Graph(graph.version + 1, graph.nodes, tuple(new_channels), graph.receivers, graph.packages + (pkg,)), dict(snapshot.focus_map())
    new_focus[package_id] = None
    try:
        resolve_schedule_and_channels(cand_g, new_focus)
        closed, witness = is_package_zero_tick_closed(cand_g, package_id, new_focus)
    except Exception as exc:
        return PackageOutcome(False, None, None, snapshot.focus, False, None, Obstruction("UNKNOWN", package_id, str(exc)))
    return PackageOutcome(True, cand_g, pkg, tuple((eid, new_focus.get(eid)) for eid in sorted(cand_g.focus_entity_ids())), closed, witness, None)
def bind_package_principal_port(
    graph: Graph, package_id: str, target_member: str, target_port: str, *,
    port_id: str = "p_in", source_field: str = "val", candidate_principals: Sequence[str] = (),
) -> Graph:
    pkg = graph.package(package_id)
    new_pkg = Package(pkg.package_id, pkg.members, pkg.input_bindings + (PackageInput(port_id, target_member, target_port, True),), pkg.output_bindings, pkg.action_targets, tuple(candidate_principals) if candidate_principals else pkg.candidate_principals, pkg.contract_ids)
    ch = Channel(f"ch_{package_id}_principal", "__PRINCIPAL__", source_field, package_id, port_id, 0, True, False, True)
    return Graph(graph.version + 1, graph.nodes, graph.channels + (ch,), graph.receivers, tuple(new_pkg if p.package_id == package_id else p for p in graph.packages))
