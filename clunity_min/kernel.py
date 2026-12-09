"""Unified Minimal CLUnity Execution & Pure-Integer Pullback Engine."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from .model import ABSENT, BIPOLAR_ZERO, Bipolar, Channel, Frame, Graph, InFlightPacket, Node, Obstruction, PortReadout, Snapshot, clamp, lcg_next, round_div
SCALE: int = 4096
@dataclass(frozen=True)
class Delivery:
    channel_id: str
    sender_id: str
    receiver_id: str
    slot_name: str
    delay: int
    value: Any
    immutable_old: bool
@dataclass(frozen=True)
class StepResult:
    snapshot_next: Snapshot
    deliveries: Tuple[Delivery, ...]
    receiver_overloads: Tuple[Tuple[str, str], ...]
    node_poles: Mapping[str, Bipolar]
    node_stress: Mapping[str, int]
    total_ops: int
    slot_deliveries: Mapping[Tuple[str, str], Any] = field(default_factory=dict)
@dataclass(frozen=True)
class SupervisionTarget:
    tick_idx: int
    receiver_id: str
    slot_name: str
    target_value: Any
    weight: int = 1
    is_old: bool = False
@dataclass(frozen=True)
class PullbackReport:
    candidate_graph: Graph
    adjusted_params: Tuple[str, ...]
    failed_trajectories: Tuple[int, ...]
    train_rmse: int
    train_max_err: int
    train_exact_errors: int
    train_l1_loss: int
    old_violations_per_epoch: Tuple[int, ...]
    training_ops: int
    obstruction: Obstruction
def _resolve_pkg_output(graph: Graph, entity_id: str, field_name: str) -> Tuple[str, str]:
    node_set, cur_id, cur_f = set(graph.node_ids()), entity_id, field_name
    for _ in range(len(graph.packages) + 1):
        if cur_id in node_set:
            if cur_f not in graph.node(cur_id).output_map(): raise ValueError(f"INVALID_PACKAGE:unknown_output_field:{cur_id}.{cur_f}")
            return cur_id, cur_f
        nxt = next((o for o in graph.package(cur_id).output_bindings if o.field_name == cur_f), None)
        if nxt is None: raise ValueError(f"INVALID_PACKAGE:unbound_output:{cur_id}.{cur_f}")
        cur_id, cur_f = nxt.source_id, nxt.source_field
    raise ValueError(f"INVALID_PACKAGE:output_cycle:{entity_id}.{field_name}")
def _resolve_pkg_input(graph: Graph, entity_id: str, slot_name: str) -> Tuple[Tuple[str, str], ...]:
    if entity_id in set(graph.node_ids()):
        if all(p.port_id != slot_name for p in graph.node(entity_id).input_ports): raise ValueError(f"INVALID_PACKAGE:unknown_input_port:{entity_id}.{slot_name}")
        return ((entity_id, slot_name),)
    matches = [b for b in graph.package(entity_id).input_bindings if b.port_id == slot_name]
    if not matches: raise ValueError(f"INVALID_PACKAGE:unbound_input:{entity_id}.{slot_name}")
    out: List[Tuple[str, str]] = []
    for b in matches: out.extend(_resolve_pkg_input(graph, b.target_id, b.target_port))
    return tuple(dict.fromkeys(out))
def validate_packages(graph: Graph) -> None:
    if not graph.packages: return
    node_set, rec_set = set(graph.node_ids()), set(graph.receiver_map().keys())
    pids = [p.package_id for p in graph.packages]
    if len(set(pids)) != len(pids): raise ValueError("INVALID_PACKAGE:duplicate_package_id")
    pkg_set = set(pids)
    for pid in pids:
        if "/" in pid or pid in node_set or pid in rec_set: raise ValueError(f"INVALID_PACKAGE:bad_package_id:{pid}")
    all_ent, owned = node_set | pkg_set, set()
    for p in graph.packages:
        if not p.members: raise ValueError(f"INVALID_PACKAGE:empty_package:{p.package_id}")
        for mid in p.members:
            if mid not in all_ent: raise ValueError(f"INVALID_PACKAGE:unknown_member:{p.package_id}:{mid}")
            if mid in owned: raise ValueError(f"INVALID_PACKAGE:multi_parent_member:{mid}")
            owned.add(mid)
    for p in graph.packages:
        graph.atomic_members(p.package_id)
        mset = set(p.members)
        for at in p.action_targets:
            if at not in mset: raise ValueError(f"INVALID_PACKAGE:bad_action_target:{p.package_id}:{at}")
        out_names = [o.field_name for o in p.output_bindings]
        if len(set(out_names)) != len(out_names): raise ValueError(f"INVALID_PACKAGE:duplicate_output:{p.package_id}")
        for o in p.output_bindings:
            if o.source_id not in mset: raise ValueError(f"INVALID_PACKAGE:output_not_member:{p.package_id}:{o.source_id}")
            _resolve_pkg_output(graph, p.package_id, o.field_name)
        for ib in p.input_bindings:
            if ib.target_id not in mset: raise ValueError(f"INVALID_PACKAGE:input_not_member:{p.package_id}:{ib.target_id}")
            if not _resolve_pkg_input(graph, ib.target_id, ib.target_port): raise ValueError(f"INVALID_PACKAGE:empty_input_target:{p.package_id}:{ib.port_id}")
def expand_frame(graph: Graph, frame: Frame) -> Frame:
    if not graph.packages: return frame
    node_set, pkg_map, pmap = set(graph.node_ids()), graph.package_map(), graph.parent_map()
    exp_acts, pkg_acts = {}, {}
    for k, act in frame.actions.items():
        tgt = graph.resolve_target(k)[0] if "/" in k else k
        if tgt in node_set: exp_acts[tgt] = act
        elif tgt in pkg_map: pkg_acts[tgt] = act
    for nid in node_set:
        if nid in exp_acts: continue
        nd, cur = graph.node(nid), nid
        if nd.action_source and nd.action_source in frame.actions: continue
        while cur in pmap:
            par = pmap[cur]
            ppkg = pkg_map[par]
            if ppkg.action_targets and cur not in ppkg.action_targets: break
            if par in pkg_acts and pkg_acts[par] in nd.actions:
                exp_acts[nid] = pkg_acts[par]; break
            cur = par
    exp_ext: Dict[str, Dict[str, Any]] = {}
    def _acc_ext(nid: str, port_id: str, val: Any) -> None:
        if val is ABSENT: return
        d = exp_ext.setdefault(nid, {})
        d[port_id] = _to_bipolar(d[port_id]).add(_to_bipolar(val)) if port_id in d else val
    for k, pdict in sorted(frame.external_inputs.items()):
        tgt = graph.resolve_target(k)[0] if "/" in k else k
        if tgt in node_set:
            for pid, val in sorted(pdict.items()): _acc_ext(tgt, pid, val)
        elif tgt in pkg_map:
            for pid, val in sorted(pdict.items()):
                if val is ABSENT: continue
                for leaf_id, leaf_port in _resolve_pkg_input(graph, tgt, pid): _acc_ext(leaf_id, leaf_port, val)
    return Frame(exp_acts, exp_ext, frame.env_readings)
def _focus_ctrls_and_targets(graph: Graph) -> Tuple[Dict[str, Tuple[Channel, str, str]], Dict[str, Tuple[str, ...]]]:
    node_set, pkg_set = set(graph.node_ids()), set(graph.package_ids())
    ctrl_by_dest: Dict[str, Tuple[Channel, str, str]] = {}
    p_tgts: Dict[str, List[str]] = {}
    for ch in sorted(graph.channels, key=lambda c: c.channel_id):
        if ch.dest_slot == "__FOCUS__":
            if ch.principal_bound or ch.dest_is_external or ch.dest_id not in (node_set | pkg_set) or ch.source_is_external:
                raise ValueError(f"INVALID_FOCUS_CHANNEL:{ch.channel_id}")
            if ch.dest_id in ctrl_by_dest:
                raise ValueError(f"DUPLICATE_FOCUS_CHANNEL:{ch.dest_id}")
            s_id, s_f = _resolve_pkg_output(graph, ch.source_id, ch.source_field) if ch.source_id in pkg_set else (ch.source_id, ch.source_field)
            if s_id not in node_set or s_f not in graph.node(s_id).output_map():
                raise ValueError(f"INVALID_FOCUS_CHANNEL:{ch.channel_id}")
            ctrl_by_dest[ch.dest_id] = (ch, s_id, s_f)
        elif ch.principal_bound and not ch.dest_is_external:
            tgts = (ch.dest_id,) if ch.dest_id in node_set else tuple(x[0] for x in _resolve_pkg_input(graph, ch.dest_id, ch.dest_slot))
            p_tgts.setdefault(ch.dest_id, []).extend(tgts)
    tgt_atoms = {ent: (tuple(dict.fromkeys(p_tgts[ent])) if ent in p_tgts else ((ent,) if ent in node_set else graph.atomic_members(ent))) for ent in ctrl_by_dest}
    return ctrl_by_dest, tgt_atoms
def _expand_data_channels(graph: Graph, focus: Mapping[str, Optional[str]]) -> Tuple[Channel, ...]:
    node_set, pkg_set, resolved = set(graph.node_ids()), set(graph.package_ids()), []
    for ch in sorted(graph.channels, key=lambda c: c.channel_id):
        if ch.dest_slot == "__FOCUS__": continue
        if ch.principal_bound:
            actual_src = focus.get(ch.dest_id)
            if actual_src is None: continue
            src_id, src_ext = actual_src, (actual_src not in node_set) and (actual_src not in pkg_set)
        else:
            src_id, src_ext = ch.source_id, ch.source_is_external
        src_field = ch.source_field
        if (not src_ext) and (src_id in pkg_set): src_id, src_field = _resolve_pkg_output(graph, src_id, ch.source_field)
        dests = ((ch.dest_id, ch.dest_slot),) if (ch.dest_is_external or ch.dest_id not in pkg_set) else _resolve_pkg_input(graph, ch.dest_id, ch.dest_slot)
        if len(dests) == 1:
            resolved.append(Channel(ch.channel_id, src_id, src_field, dests[0][0], dests[0][1], ch.delay, ch.principal_bound, ch.dest_is_external, src_ext, ch.init_value, ch.immutable_old))
        else:
            if ch.delay == 1: raise ValueError(f"DELAY1_PACKAGE_FANOUT:{ch.channel_id}")
            for idx, (did, dslot) in enumerate(dests):
                resolved.append(Channel(f"{ch.channel_id}@{idx}", src_id, src_field, did, dslot, ch.delay, ch.principal_bound, ch.dest_is_external, src_ext, ch.init_value, ch.immutable_old))
    return tuple(resolved)
def _topo_schedule(node_set: Set[str], extra_edges: Sequence[Tuple[str, str]]) -> Tuple[str, ...]:
    adj: Dict[str, Set[str]] = {n: set() for n in node_set}
    indeg: Dict[str, int] = {n: 0 for n in node_set}
    for u, v in extra_edges:
        if u in node_set and v in node_set and v not in adj[u]:
            adj[u].add(v); indeg[v] += 1
    ready = sorted(n for n, deg in indeg.items() if deg == 0)
    sched: List[str] = []
    while ready:
        cur = ready.pop(0); sched.append(cur)
        for nxt in sorted(adj[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0: ready.append(nxt); ready.sort()
    if len(sched) != len(node_set): raise ValueError("UNSUPPORTED_ZERO_TICK_CYCLE")
    return tuple(sched)
def resolve_schedule_and_channels(graph: Graph, focus: Mapping[str, Optional[str]]) -> Tuple[Tuple[str, ...], Tuple[Channel, ...]]:
    if graph.packages: validate_packages(graph)
    node_set = set(graph.node_ids())
    ctrl_by_dest, tgt_atoms = _focus_ctrls_and_targets(graph)
    resolved = _expand_data_channels(graph, focus)
    edges = [(ch.source_id, ch.dest_id) for ch in resolved if ch.delay == 0 and (not ch.source_is_external) and (not ch.dest_is_external)]
    for ent, (cch, s_id, _sf) in ctrl_by_dest.items():
        if cch.delay == 0:
            edges.extend((s_id, ta) for ta in tgt_atoms[ent])
    return _topo_schedule(node_set, edges), resolved
def is_package_zero_tick_closed(graph: Graph, package_id: str, focus: Mapping[str, Optional[str]]) -> Tuple[bool, Optional[Tuple[str, ...]]]:
    _sched, channels = resolve_schedule_and_channels(graph, focus)
    m_atoms, adj = set(graph.atomic_members(package_id)), {}
    for ch in channels:
        if ch.delay == 0 and (not ch.source_is_external) and (not ch.dest_is_external): adj.setdefault(ch.source_id, set()).add(ch.dest_id)
    for m1 in sorted(m_atoms):
        for ext in sorted(adj.get(m1, ())):
            if ext in m_atoms: continue
            parent_walk: Dict[str, Optional[str]] = {ext: m1}
            q_walk: List[str] = [ext]
            while q_walk:
                u = q_walk.pop(0)
                for v in sorted(adj.get(u, ())):
                    if v in m_atoms:
                        path, cur = [v, u], parent_walk[u]
                        while cur is not None: path.append(cur); cur = parent_walk.get(cur)
                        return False, tuple(reversed(path))
                    if v not in parent_walk: parent_walk[v] = u; q_walk.append(v)
    return True, None
def _to_bipolar(val: Any) -> Bipolar:
    return val if isinstance(val, Bipolar) else Bipolar.signed(int(val))
def _accum_bipolar_val(rv: Any, mult: int) -> Tuple[int, int]:
    if isinstance(rv, Bipolar):
        return rv.pos * mult, rv.neg * mult
    vi = int(rv)
    return (vi * mult, 0) if vi >= 0 else (0, (-vi) * mult)
def step_graph(graph: Graph, snapshot: Snapshot, frame: Frame) -> StepResult:
    """Authoritative exact (`scale=1`) graph execution using unified `PortReadout` and `__FOCUS__` judge channels."""
    if graph.packages: validate_packages(graph)
    focus, cur_b, buf_map, cur_tick = snapshot.focus_map(), snapshot.bucket_map(), snapshot.buffer_map(), snapshot.tick_idx
    frame = expand_frame(graph, frame)
    ctrl_by_dest, tgt_atoms = _focus_ctrls_and_targets(graph)
    sched, channels = resolve_schedule_and_channels(graph, focus)
    node_set, pkg_set, rec_map = set(sched), set(graph.package_ids()), graph.receiver_map()
    eff_focus = dict(focus)
    p_ents_for_node: Dict[str, List[str]] = {}
    if ctrl_by_dest:
        base_edges = [(ch.source_id, ch.dest_id) for ch in channels if ch.delay == 0 and (not ch.source_is_external) and (not ch.dest_is_external)]
        for ent, (cch, s_id, _sf) in ctrl_by_dest.items():
            for ta in tgt_atoms[ent]:
                p_ents_for_node.setdefault(ta, []).append(ent)
                if cch.delay == 0: base_edges.append((s_id, ta))
        for ch in graph.channels:
            if ch.principal_bound and ch.delay == 0 and ch.dest_id in ctrl_by_dest:
                cands = graph.package(ch.dest_id).candidate_principals if ch.dest_id in pkg_set else graph.node(ch.dest_id).candidate_principals
                for cp in cands:
                    if cp in (node_set | pkg_set):
                        cp_atoms = (cp,) if cp in node_set else graph.atomic_members(cp)
                        for ca in cp_atoms:
                            for ta in tgt_atoms[ch.dest_id]: base_edges.append((ca, ta))
        sched = _topo_schedule(node_set, base_edges)
        static_chs = [ch for ch in channels if not ch.principal_bound]
    staged_b, cur_pub, next_bufs = {}, {}, {}
    deliveries: List[Delivery] = []
    rec_slot_vals: Dict[Tuple[str, str], Bipolar] = {}
    rec_slot_is_bip: Dict[Tuple[str, str], bool] = {}
    node_poles, node_stress = {}, {}
    ops, resolved_ents = 0, set()
    def _resolve_ent(ent: str) -> None:
        if ent in resolved_ents or ent not in ctrl_by_dest: return
        resolved_ents.add(ent)
        cch, s_leaf, s_field = ctrl_by_dest[ent]
        sel_v = cur_pub.get(s_leaf, {}).get(s_field) if cch.delay == 0 else (buf_map[cch.channel_id].value if (cch.channel_id in buf_map and buf_map[cch.channel_id].arrival_tick == cur_tick) else None)
        cands = graph.package(ent).candidate_principals if ent in pkg_set else graph.node(ent).candidate_principals
        if sel_v is not None:
            si = sel_v.net if isinstance(sel_v, Bipolar) else int(sel_v)
            eff_focus[ent] = cands[si] if 0 <= si < len(cands) else None
    def _push_rec(cid: str, sid: str, did: str, dslot: str, delay: int, val: Any, imm: bool) -> None:
        deliveries.append(Delivery(cid, sid, did, dslot, delay, val, imm))
        k = (did, dslot)
        rec_slot_is_bip[k] = rec_slot_is_bip.get(k, False) or isinstance(val, Bipolar)
        rec_slot_vals[k] = rec_slot_vals.get(k, BIPOLAR_ZERO).add(_to_bipolar(val))
    for ch in channels:
        if ch.delay == 1 and ch.dest_is_external:
            pkt = buf_map.get(ch.channel_id)
            if pkt is not None and pkt.source_id == ch.source_id and pkt.dest_id == ch.dest_id and pkt.arrival_tick == cur_tick:
                _push_rec(ch.channel_id, ch.source_id, ch.dest_id, ch.dest_slot, ch.delay, pkt.value, ch.immutable_old)
    for pkt in sorted(snapshot.draining, key=lambda p: p.channel_id):
        if pkt.arrival_tick == cur_tick and (pkt.dest_is_external or pkt.dest_id in rec_map):
            _push_rec(pkt.channel_id, pkt.source_id, pkt.dest_id, pkt.dest_slot or "out", 1, pkt.value, pkt.immutable_old)
    for nid in sched:
        if ctrl_by_dest:
            for ent in sorted(set(p_ents_for_node.get(nid, ())) | ({nid} if nid in ctrl_by_dest else set())):
                _resolve_ent(ent)
            nid_chs = static_chs + [ch for ch in _expand_data_channels(graph, eff_focus) if ch.principal_bound and ch.dest_id == nid]
        else:
            nid_chs = channels
        nd = graph.node(nid)
        q_b = cur_b[nid]
        act = frame.actions.get(nid, frame.actions.get(nd.action_source, nd.actions[0]) if nd.action_source else nd.actions[0])
        slot_map = {p.port_id: p for p in nd.input_ports}
        slot_vals: Dict[str, Any] = {}
        sampled: Set[Tuple[str, str, int, str, str]] = set()
        def _acc(sid: str, val: Any) -> None:
            if sid not in slot_map or val is ABSENT:
                return
            slot_vals[sid] = _to_bipolar(slot_vals[sid]).add(_to_bipolar(val)) if sid in slot_vals else val
        ext_nd = dict(frame.external_inputs.get(nd.action_source, {})) if nd.action_source else {}
        ext_nd.update(frame.external_inputs.get(nid, {}))
        for sid, val in sorted(ext_nd.items()):
            _acc(sid, val)
        for pkt in sorted(snapshot.draining, key=lambda p: p.channel_id):
            if pkt.arrival_tick == cur_tick and (not pkt.dest_is_external) and pkt.dest_id == nid and pkt.dest_slot in slot_map:
                _acc(pkt.dest_slot, pkt.value)
        for ch in nid_chs:
            if ch.dest_id != nid:
                continue
            rk = (ch.source_id, ch.source_field, ch.delay, nid, ch.dest_slot)
            if rk in sampled:
                continue
            val = None
            if ch.delay == 1:
                pkt = buf_map.get(ch.channel_id)
                if pkt is not None and pkt.source_id == ch.source_id and pkt.dest_id == nid and pkt.arrival_tick == cur_tick:
                    val = pkt.value
            elif ch.source_is_external:
                val = frame.env_readings.get(ch.source_id, {}).get(ch.source_field)
            else:
                val = cur_pub.get(ch.source_id, {}).get(ch.source_field)
            if val is not None:
                sampled.add(rk)
                _acc(ch.dest_slot, val)
        z = nd.bias[q_b]
        w_row = nd.weights[q_b]
        ops += 1 + len(nd.input_ports)
        for j, port in enumerate(nd.input_ports):
            rv = slot_vals.get(port.port_id, ABSENT)
            xb = (port.default_bipolar if port.max_val >= 0 else BIPOLAR_ZERO) if rv is ABSENT else _to_bipolar(rv)
            z = z.add(w_row[j].mul(xb))
        node_poles[nid], node_stress[nid] = z, z.stress
        cur_pub[nid] = {r.field_name: r.evaluate(z) for r in nd.outputs}
        staged_b[nid] = nd.next_bucket(q_b, act, tuple(ic.evaluate(slot_vals.get(ic.port_id, ABSENT)) for ic in nd.input_conds))
    if ctrl_by_dest:
        for ent in sorted(ctrl_by_dest): _resolve_ent(ent)
        final_chs = _expand_data_channels(graph, eff_focus)
        for cch, s_leaf, s_field in ctrl_by_dest.values():
            if cch.delay == 1 and s_field in cur_pub.get(s_leaf, {}):
                next_bufs[cch.channel_id] = InFlightPacket(cch.channel_id, s_leaf, cch.dest_id, cur_tick + 1, cur_pub[s_leaf][s_field], graph.version, "__FOCUS__", False, False)
    else:
        final_chs = channels
    for ch in final_chs:
        src_val = (frame.env_readings if ch.source_is_external else cur_pub).get(ch.source_id, {}).get(ch.source_field)
        if src_val is None:
            continue
        if ch.delay == 0 and ch.dest_is_external:
            _push_rec(ch.channel_id, ch.source_id, ch.dest_id, ch.dest_slot, ch.delay, src_val, ch.immutable_old)
        elif ch.delay == 1:
            next_bufs[ch.channel_id] = InFlightPacket(ch.channel_id, ch.source_id, ch.dest_id, cur_tick + 1, src_val, graph.version, ch.dest_slot, ch.dest_is_external, ch.immutable_old)
    overloads = []
    for rid, rec in sorted(rec_map.items()):
        for sname, (lo, hi) in rec.slot_caps.items():
            if (rid, sname) in rec_slot_vals:
                sv = rec_slot_vals[(rid, sname)]
                if sv.net < lo or sv.net > hi:
                    overloads.append((rid, sname))
                scap = rec.stress_caps.get(sname)
                if scap is not None and sv.stress > scap:
                    overloads.append((rid, f"{sname}:stress"))
    slot_delivs = {k: (v if rec_slot_is_bip[k] else v.net) for k, v in rec_slot_vals.items()}
    rem_drain = tuple(p for p in snapshot.draining if p.arrival_tick > cur_tick)
    nxt_snap = Snapshot(graph.version, cur_tick + 1, snapshot.live_step_seq + 1, tuple((n, staged_b[n]) for n in sorted(node_set)),
                        tuple((eid, eff_focus.get(eid)) for eid in sorted(graph.focus_entity_ids())), tuple(sorted(next_bufs.values(), key=lambda p: p.channel_id)), rem_drain)
    return StepResult(nxt_snap, tuple(deliveries), tuple(overloads), node_poles, node_stress, ops, slot_delivs)
@dataclass(frozen=True)
class _EdgeRef:
    src_tick: int
    src_idx: int
    src_field: str
    src_is_bipolar: bool
@dataclass(frozen=True)
class _SlotRef:
    stat_xp_s: int
    stat_xn_s: int
    edges: Tuple[_EdgeRef, ...]
@dataclass(frozen=True)
class _StepRef:
    t: int
    nid_idx: int
    nid: str
    q_before: int
    slots: Tuple[_SlotRef, ...]
    ops_cost: int
@dataclass(frozen=True)
class _TargRef:
    tick_idx: int
    receiver_id: str
    slot_name: str
    target_val: Any
    weight: int
    is_old: bool
    edges: Tuple[_EdgeRef, ...]
    stat_p_s: int
    stat_n_s: int
    has_static: bool
@dataclass(frozen=True)
class _CompiledEpisodes:
    schedule: Tuple[str, ...]
    episodes: Tuple[Tuple[int, Tuple[Tuple[_StepRef, ...], ...], Tuple[_TargRef, ...]], ...]
    ext_max: Mapping[str, int]
    y_max: int
    feeds_external: Set[str]
    anchor_inputs: Tuple[Mapping[str, Tuple[int, ...]], ...]
def _compile_episodes(graph: Graph, episodes: Sequence[Tuple[Snapshot, Sequence[Frame], Sequence[SupervisionTarget]]]) -> _CompiledEpisodes:
    has_focus_ctrl = any(ch.dest_slot == "__FOCUS__" for ch in graph.channels)
    base_focus = episodes[0][0].focus_map()
    sched, channels = resolve_schedule_and_channels(graph, base_focus)
    nid_to_idx = {nid: i for i, nid in enumerate(sched)}
    out_is_bip = {(nid, r.field_name): (r.kind == "bipolar") for nid in sched for r in graph.node(nid).outputs}
    out_fields = {nid: set(graph.node(nid).output_map().keys()) for nid in sched}
    feeds_ext = {ch.source_id for ch in channels if ch.dest_is_external and not ch.source_is_external}
    ext_max: Dict[str, int] = {nid: 1 for nid in sched}
    y_max = 1
    comp_eps, anchor_vecs = [], []
    for snap0, frames, targs in episodes:
        for tg in targs:
            y_max = max(y_max, tg.target_value.pos, tg.target_value.neg) if isinstance(tg.target_value, Bipolar) else max(y_max, abs(int(tg.target_value)))
        cur_b = snap0.bucket_map()
        buf_meta = {cid: (p.arrival_tick, "initial", -1, p.source_id, p.value) for cid, p in snap0.buffer_map().items()}
        deliv_edges: Dict[Tuple[int, str, str], List[_EdgeRef]] = {}
        deliv_sp: Dict[Tuple[int, str, str], int] = {}
        deliv_sn: Dict[Tuple[int, str, str], int] = {}
        deliv_hs: Set[Tuple[int, str, str]] = set()
        steps_all, ep_anchor, node_stat_net = [], {}, {}
        rec_ids = set(graph.receiver_map().keys())
        cur_s_dyn = Snapshot(graph.version, snap0.tick_idx, snap0.live_step_seq, snap0.buckets, snap0.focus, snap0.buffers, snap0.draining)
        for t, fr_raw in enumerate(frames):
            fr = expand_frame(graph, fr_raw)
            cur_tick = snap0.tick_idx + t
            next_b, next_buf = {}, {}
            if has_focus_ctrl:
                sr_t = step_graph(graph, cur_s_dyn, fr_raw)
                eff_f = sr_t.snapshot_next.focus_map()
                t_sched, t_channels = resolve_schedule_and_channels(graph, eff_f)
                cur_s_dyn = sr_t.snapshot_next
            else:
                t_sched, t_channels = sched, channels
            for ch in t_channels:
                if ch.delay == 1 and ch.dest_is_external:
                    bm = buf_meta.get(ch.channel_id)
                    if bm is not None and bm[0] == cur_tick and bm[3] == ch.source_id:
                        kd = (t, ch.dest_id, ch.dest_slot)
                        if bm[1] == "internal":
                            deliv_edges.setdefault(kd, []).append(_EdgeRef(bm[2], nid_to_idx[bm[3]], ch.source_field, out_is_bip[(bm[3], ch.source_field)]))
                        else:
                            px, nx = _accum_bipolar_val(bm[4], SCALE)
                            deliv_sp[kd] = deliv_sp.get(kd, 0) + px; deliv_sn[kd] = deliv_sn.get(kd, 0) + nx; deliv_hs.add(kd)
            for pkt in sorted(snap0.draining, key=lambda p: p.channel_id):
                if pkt.arrival_tick == cur_tick and (pkt.dest_is_external or pkt.dest_id in rec_ids):
                    kd = (t, pkt.dest_id, pkt.dest_slot or "out")
                    px, nx = _accum_bipolar_val(pkt.value, SCALE)
                    deliv_sp[kd] = deliv_sp.get(kd, 0) + px; deliv_sn[kd] = deliv_sn.get(kd, 0) + nx; deliv_hs.add(kd)
            t_steps: List[_StepRef] = []
            for nid in t_sched:
                n_idx = nid_to_idx[nid]
                nd = graph.node(nid)
                q_b = cur_b[nid]
                act = fr.actions.get(nid, fr.actions.get(nd.action_source, nd.actions[0]) if nd.action_source else nd.actions[0])
                pmap = {p.port_id: p for p in nd.input_ports}
                s_xp = {p.port_id: 0 for p in nd.input_ports}
                s_xn = {p.port_id: 0 for p in nd.input_ports}
                edges_m: Dict[str, List[_EdgeRef]] = {p.port_id: [] for p in nd.input_ports}
                sampled: Set[Tuple[str, str, int, str, str]] = set()
                has_v = {p.port_id: False for p in nd.input_ports}
                ext_nd = dict(fr.external_inputs.get(nd.action_source, {})) if nd.action_source else {}
                ext_nd.update(fr.external_inputs.get(nid, {}))
                for sid, val in sorted(ext_nd.items()):
                    if sid in pmap and val is not ABSENT:
                        has_v[sid] = True
                        px, nx = _accum_bipolar_val(val, SCALE)
                        s_xp[sid] += px; s_xn[sid] += nx
                        ext_max[nid] = max(ext_max[nid], abs(val.net) if isinstance(val, Bipolar) else abs(int(val)))
                for ch in t_channels:
                    if ch.dest_id != nid:
                        continue
                    rk = (ch.source_id, ch.source_field, ch.delay, nid, ch.dest_slot)
                    if rk in sampled or ch.dest_slot not in pmap:
                        continue
                    if ch.delay == 1:
                        bm = buf_meta.get(ch.channel_id)
                        if bm is None or bm[0] != cur_tick or bm[3] != ch.source_id:
                            continue
                        sampled.add(rk); has_v[ch.dest_slot] = True
                        if bm[1] == "internal":
                            edges_m[ch.dest_slot].append(_EdgeRef(bm[2], nid_to_idx[ch.source_id], ch.source_field, out_is_bip[(ch.source_id, ch.source_field)]))
                        else:
                            px, nx = _accum_bipolar_val(bm[4], SCALE)
                            s_xp[ch.dest_slot] += px; s_xn[ch.dest_slot] += nx
                    elif ch.source_is_external:
                        rmap = fr.env_readings.get(ch.source_id, {})
                        if ch.source_field in rmap:
                            sampled.add(rk); has_v[ch.dest_slot] = True
                            rv = rmap[ch.source_field]
                            px, nx = _accum_bipolar_val(rv, SCALE)
                            s_xp[ch.dest_slot] += px; s_xn[ch.dest_slot] += nx
                            ext_max[nid] = max(ext_max[nid], max(rv.pos, rv.neg) if isinstance(rv, Bipolar) else abs(int(rv)))
                    elif ch.source_field in out_fields[ch.source_id]:
                        sampled.add(rk); has_v[ch.dest_slot] = True
                        edges_m[ch.dest_slot].append(_EdgeRef(t, nid_to_idx[ch.source_id], ch.source_field, out_is_bip[(ch.source_id, ch.source_field)]))
                slots_l = tuple(_SlotRef(s_xp[p.port_id] if has_v[p.port_id] else p.default_bipolar.pos * SCALE,
                                         s_xn[p.port_id] if has_v[p.port_id] else p.default_bipolar.neg * SCALE,
                                         tuple(edges_m[p.port_id])) for p in nd.input_ports)
                if t == 0:
                    if all(not sl.edges for sl in slots_l):
                        v0 = tuple(round_div(sl.stat_xp_s - sl.stat_xn_s, SCALE) for sl in slots_l)
                        ep_anchor[nid] = v0
                        if nd.weights and nd.weights[q_b]:
                            node_stat_net[n_idx] = nd.bias[q_b].net + sum(nd.weights[q_b][k].net * v0[k] for k in range(len(v0)))
                    else:
                        ep_anchor[nid] = tuple(round_div(sl.stat_xp_s - sl.stat_xn_s, SCALE) + sum(node_stat_net.get(e.src_idx, 0) for e in sl.edges) for sl in slots_l)
                t_steps.append(_StepRef(t, n_idx, nid, q_b, slots_l, 1 + len(nd.input_ports)))
                next_b[nid] = nd.next_bucket(q_b, act, ())
            for ch in t_channels:
                if ch.delay == 0 and ch.dest_is_external:
                    kd = (t, ch.dest_id, ch.dest_slot)
                    if ch.source_is_external:
                        rmap = fr.env_readings.get(ch.source_id, {})
                        if ch.source_field in rmap:
                            px, nx = _accum_bipolar_val(rmap[ch.source_field], SCALE)
                            deliv_sp[kd] = deliv_sp.get(kd, 0) + px; deliv_sn[kd] = deliv_sn.get(kd, 0) + nx; deliv_hs.add(kd)
                    elif ch.source_field in out_fields[ch.source_id]:
                        deliv_edges.setdefault(kd, []).append(_EdgeRef(t, nid_to_idx[ch.source_id], ch.source_field, out_is_bip[(ch.source_id, ch.source_field)]))
                elif ch.delay == 1:
                    if ch.source_is_external:
                        rmap = fr.env_readings.get(ch.source_id, {})
                        if ch.source_field in rmap:
                            next_buf[ch.channel_id] = (cur_tick + 1, "env", t, ch.source_id, rmap[ch.source_field])
                    elif ch.source_field in out_fields[ch.source_id]:
                        next_buf[ch.channel_id] = (cur_tick + 1, "internal", t, ch.source_id, None)
            cur_b, buf_meta = next_b, next_buf
            steps_all.append(tuple(t_steps))
        t_refs = tuple(_TargRef(tg.tick_idx, tg.receiver_id, tg.slot_name, tg.target_value, tg.weight, tg.is_old,
                                tuple(deliv_edges.get((tg.tick_idx, tg.receiver_id, tg.slot_name), ())),
                                deliv_sp.get((tg.tick_idx, tg.receiver_id, tg.slot_name), 0),
                                deliv_sn.get((tg.tick_idx, tg.receiver_id, tg.slot_name), 0),
                                (tg.tick_idx, tg.receiver_id, tg.slot_name) in deliv_hs) for tg in targs)
        comp_eps.append((len(frames), tuple(steps_all), t_refs))
        anchor_vecs.append(ep_anchor)
    for _ in range(len(sched)):
        for st in comp_eps[0][1][0]:
            for sl in st.slots:
                for e in sl.edges:
                    ext_max[st.nid] = max(ext_max[st.nid], ext_max[sched[e.src_idx]])
    return _CompiledEpisodes(sched, tuple(comp_eps), ext_max, y_max, feeds_ext, tuple(anchor_vecs))
def _forward_backward_compiled(
    cplan: _CompiledEpisodes, graph_t: Graph, trainable_set: Set[str],
    sh_b: Mapping[Tuple[str, int], Sequence[int]], sh_w: Mapping[Tuple[str, int, int], Sequence[int]], sh_ro: Mapping[Tuple[str, str], Sequence[int]],
    *, ste_forward: bool = False, leaky_div: int = 0, w_caps: Mapping[str, int], b_caps: Mapping[str, int], ro_cap: int = 16, only_old: Optional[bool] = None, unit_old_idx: Optional[int] = None,
) -> Tuple[Dict[Tuple[str, int], List[int]], Dict[Tuple[str, int, int], List[int]], Dict[Tuple[str, str], List[int]], int, int]:
    """Unified scaled forward & reverse-mode pullback with unified P==N convex midpoint adjoint."""
    sched = cplan.schedule
    nodes = [graph_t.node(nid) for nid in sched]
    eff_b, eff_w, eff_ro = {}, {}, {}
    for nid in sched:
        nd = graph_t.node(nid)
        for q in range(nd.num_buckets):
            if nid in trainable_set:
                vs, bc, wc = sh_b[(nid, q)], b_caps[nid], w_caps[nid]
                eff_b[(nid, q)] = (clamp(round_div(vs[0], SCALE), 0, bc) * SCALE, clamp(round_div(vs[1], SCALE), 0, bc) * SCALE) if ste_forward else (vs[0], vs[1])
                for j in range(len(nd.input_ports)):
                    ws = sh_w[(nid, q, j)]
                    eff_w[(nid, q, j)] = (clamp(round_div(ws[0], SCALE), 0, wc) * SCALE, clamp(round_div(ws[1], SCALE), 0, wc) * SCALE) if ste_forward else (ws[0], ws[1])
            else:
                eff_b[(nid, q)] = (nd.bias[q].pos * SCALE, nd.bias[q].neg * SCALE)
                for j in range(len(nd.input_ports)):
                    eff_w[(nid, q, j)] = (nd.weights[q][j].pos * SCALE, nd.weights[q][j].neg * SCALE)
        for r in nd.outputs:
            kr = (nid, r.field_name)
            if nid in trainable_set and r.learnable and kr in sh_ro:
                rs = sh_ro[kr]
                eff_ro[kr] = tuple(clamp(round_div(x, SCALE), -ro_cap, ro_cap) * SCALE for x in rs) if ste_forward else (rs[0], rs[1], rs[2])
            else:
                eff_ro[kr] = (r.alpha_pos * SCALE, r.alpha_neg * SCALE, r.alpha_tau * SCALE)
    gb = {k: [0, 0] for k in sh_b}
    gw = {k: [0, 0] for k in sh_w}
    gro = {k: [0, 0, 0] for k in sh_ro}
    loss_s, ops, old_cnt = 0, 0, 0
    for T, steps_by_tick, targs in cplan.episodes:
        pub_vals: Dict[Tuple[int, int, str], Any] = {}
        z_cache: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {}
        in_cache: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for t in range(T):
            for st in steps_by_tick[t]:
                ops += st.ops_cost
                nd, q_b = nodes[st.nid_idx], st.q_before
                z_p, z_n = eff_b[(st.nid, q_b)]
                sc_in: List[Tuple[int, int]] = []
                for j, sl in enumerate(st.slots):
                    xp_s, xn_s = sl.stat_xp_s, sl.stat_xn_s
                    for edge in sl.edges:
                        rv = pub_vals[(edge.src_tick, edge.src_idx, edge.src_field)]
                        if edge.src_is_bipolar:
                            xp_s += rv[0]; xn_s += rv[1]
                        elif rv >= 0:
                            xp_s += rv
                        else:
                            xn_s += -rv
                    sc_in.append((xp_s, xn_s))
                    ap_s, an_s = eff_w[(st.nid, q_b, j)]
                    z_p += round_div(ap_s * xp_s + an_s * xn_s, SCALE)
                    z_n += round_div(ap_s * xn_s + an_s * xp_s, SCALE)
                tau = z_p if z_p <= z_n else z_n
                e_p, e_n = z_p - tau, z_n - tau
                z_cache[(t, st.nid_idx)] = (z_p, z_n, tau, e_p, e_n)
                in_cache[(t, st.nid_idx)] = sc_in
                for r in nd.outputs:
                    kf = (t, st.nid_idx, r.field_name)
                    if r.kind == "bipolar":
                        pub_vals[kf] = (z_p, z_n)
                    else:
                        ap_r, an_r, at_r = eff_ro[(st.nid, r.field_name)]
                        if ste_forward:
                            zpi, zni = max(0, round_div(z_p, SCALE)), max(0, round_div(z_n, SCALE))
                            ti = zpi if zpi <= zni else zni
                            yi = (round_div(ap_r, SCALE) * (zpi - ti) + round_div(an_r, SCALE) * (zni - ti) + round_div(at_r, SCALE) * ti) // r.divisor
                            pub_vals[kf] = ((1 if yi >= r.threshold else 0) if r.threshold is not None else yi) * SCALE
                        else:
                            u_s = round_div(ap_r * e_p + an_r * e_n + at_r * tau, SCALE)
                            if leaky_div > 0 and e_n > 0 and an_r == 0 and at_r == 0 and ap_r != 0:
                                u_s -= round_div(ap_r * e_n, leaky_div * SCALE)
                            pub_vals[kf] = u_s if r.divisor == 1 else round_div(u_s, r.divisor)
        g_sf: Dict[Tuple[int, int, str], int] = {}
        g_bf: Dict[Tuple[int, int, str], Tuple[int, int]] = {}
        for tg in targs:
            if unit_old_idx is not None:
                if not tg.is_old:
                    continue
                is_pick = (old_cnt == unit_old_idx); old_cnt += 1
                if not is_pick:
                    continue
                for e in tg.edges:
                    kf = (e.src_tick, e.src_idx, e.src_field)
                    if e.src_is_bipolar:
                        op_v, on_v = g_bf.get(kf, (0, 0)); g_bf[kf] = (op_v + SCALE, on_v - SCALE)
                    else:
                        g_sf[kf] = g_sf.get(kf, 0) + SCALE
                continue
            if only_old is not None and tg.is_old != only_old:
                continue
            pred_p, pred_n = tg.stat_p_s, tg.stat_n_s
            for e in tg.edges:
                rv = pub_vals[(e.src_tick, e.src_idx, e.src_field)]
                if e.src_is_bipolar:
                    pred_p += rv[0]; pred_n += rv[1]
                elif rv >= 0:
                    pred_p += rv
                else:
                    pred_n += -rv
            wt = tg.weight
            if isinstance(tg.target_val, Bipolar):
                dp, dn = pred_p - tg.target_val.pos * SCALE, pred_n - tg.target_val.neg * SCALE
                loss_s += wt * round_div(dp * dp + dn * dn, SCALE)
                for e in tg.edges:
                    kf = (e.src_tick, e.src_idx, e.src_field)
                    if e.src_is_bipolar:
                        op_v, on_v = g_bf.get(kf, (0, 0)); g_bf[kf] = (op_v + wt * dp, on_v + wt * dn)
                    else:
                        g_sf[kf] = g_sf.get(kf, 0) + (wt * dp if pub_vals[kf] >= 0 else -wt * dn)
            else:
                ti = int(tg.target_val)
                e0 = tg.edges[0] if (len(tg.edges) == 1 and not tg.has_static) else None
                src_ro = nodes[e0.src_idx].output_map().get(e0.src_field) if e0 is not None else None
                if src_ro is not None and src_ro.threshold is not None:
                    zp_c, zn_c, tau_c, ep_c, en_c = z_cache[(e0.src_tick, e0.src_idx)]
                    ap_r, an_r, at_r = eff_ro[(nodes[e0.src_idx].node_id, e0.src_field)]
                    m_s = round_div(ap_r * ep_c + an_r * en_c + at_r * tau_c, SCALE) - src_ro.threshold * src_ro.divisor * SCALE
                    kf = (e0.src_tick, e0.src_idx, e0.src_field)
                    if ti >= 1 and m_s < 0:
                        viol = -m_s + (SCALE // 2); loss_s += wt * round_div(viol * viol, SCALE); g_sf[kf] = g_sf.get(kf, 0) - wt * viol
                    elif ti == 0 and m_s >= 0:
                        viol = m_s + (SCALE // 2); loss_s += wt * round_div(viol * viol, SCALE); g_sf[kf] = g_sf.get(kf, 0) + wt * viol
                else:
                    diff_s = (pred_p - pred_n) - ti * SCALE
                    loss_s += wt * round_div(diff_s * diff_s, SCALE)
                    gs = wt * diff_s
                    if gs != 0:
                        for e in tg.edges:
                            kf = (e.src_tick, e.src_idx, e.src_field)
                            if e.src_is_bipolar:
                                op_v, on_v = g_bf.get(kf, (0, 0)); g_bf[kf] = (op_v + gs, on_v - gs)
                            else:
                                g_sf[kf] = g_sf.get(kf, 0) + gs
        for t in range(T - 1, -1, -1):
            for st in reversed(steps_by_tick[t]):
                nd = nodes[st.nid_idx]
                z_p, z_n, tau, e_p, e_n = z_cache[(t, st.nid_idx)]
                g_P, g_N = 0, 0
                for r in nd.outputs:
                    kf = (t, st.nid_idx, r.field_name)
                    if r.kind == "bipolar":
                        gf = g_bf.get(kf)
                        if gf is not None:
                            g_P += gf[0]; g_N += gf[1]
                    else:
                        gs = g_sf.get(kf, 0)
                        if gs == 0:
                            continue
                        g_u = gs if r.divisor == 1 else round_div(gs, r.divisor)
                        ap_r, an_r, at_r = eff_ro[(st.nid, r.field_name)]
                        if st.nid in trainable_set and r.learnable and (st.nid, r.field_name) in gro:
                            gr = gro[(st.nid, r.field_name)]
                            gr[0] += round_div(g_u * e_p, SCALE); gr[1] += round_div(g_u * e_n, SCALE); gr[2] += round_div(g_u * tau, SCALE)
                        if z_p > z_n:
                            g_P += round_div(g_u * ap_r, SCALE); g_N += round_div(g_u * (at_r - ap_r), SCALE)
                        elif z_n > z_p:
                            g_P += round_div(g_u * (at_r - an_r), SCALE); g_N += round_div(g_u * an_r, SCALE)
                            if leaky_div > 0 and an_r == 0 and at_r == 0 and ap_r != 0:
                                g_l = round_div(g_u * ap_r, leaky_div * SCALE); g_P += g_l; g_N -= g_l
                        else:
                            g_P += round_div(g_u * (ap_r + at_r - an_r), 2 * SCALE); g_N += round_div(g_u * (at_r - ap_r + an_r), 2 * SCALE)
                if g_P == 0 and g_N == 0:
                    continue
                q_b = st.q_before
                if st.nid in trainable_set:
                    gb[(st.nid, q_b)][0] += g_P; gb[(st.nid, q_b)][1] += g_N
                for j, sl in enumerate(st.slots):
                    xp_s, xn_s = in_cache[(t, st.nid_idx)][j]
                    ap_s, an_s = eff_w[(st.nid, q_b, j)]
                    if st.nid in trainable_set:
                        gw[(st.nid, q_b, j)][0] += round_div(xp_s * g_P + xn_s * g_N, SCALE)
                        gw[(st.nid, q_b, j)][1] += round_div(xn_s * g_P + xp_s * g_N, SCALE)
                    gxp, gxn = round_div(ap_s * g_P + an_s * g_N, SCALE), round_div(an_s * g_P + ap_s * g_N, SCALE)
                    if gxp != 0 or gxn != 0:
                        for edge in sl.edges:
                            kfe = (edge.src_tick, edge.src_idx, edge.src_field)
                            if edge.src_is_bipolar:
                                op_v, on_v = g_bf.get(kfe, (0, 0)); g_bf[kfe] = (op_v + gxp, on_v + gxn)
                            else:
                                val_i = int(pub_vals[kfe])
                                gs_e = gxp if val_i > 0 else (-gxn if val_i < 0 else (gxp if (gxp < 0 and gxp <= gxn) else (-gxn if gxn < 0 else 0)))
                                if gs_e != 0:
                                    g_sf[kfe] = g_sf.get(kfe, 0) + gs_e
    return gb, gw, gro, loss_s, ops
def _build_updated_graph(
    graph0: Graph, trainable_nodes: Sequence[str],
    b_map: Mapping[Tuple[str, int], Tuple[int, int]], w_map: Mapping[Tuple[str, int, int], Tuple[int, int]], ro_map: Mapping[Tuple[str, str], Tuple[int, int, int]],
    new_version: int,
) -> Graph:
    tset = set(trainable_nodes)
    new_nodes: List[Node] = []
    for nd in graph0.nodes:
        nid = nd.node_id
        if nid not in tset:
            new_nodes.append(nd); continue
        bs = tuple(Bipolar(*b_map[(nid, q)]) for q in range(nd.num_buckets))
        ws = tuple(tuple(Bipolar(*w_map[(nid, q, j)]) for j in range(len(nd.input_ports))) for q in range(nd.num_buckets))
        outs = tuple(PortReadout(r.field_name, r.kind, *ro_map.get((nid, r.field_name), (r.alpha_pos, r.alpha_neg, r.alpha_tau)),
                                 divisor=r.divisor, threshold=r.threshold, learnable=r.learnable, immutable_old=r.immutable_old)
                     if (r.learnable and not r.immutable_old) else r for r in nd.outputs)
        new_nodes.append(Node(nid, nd.num_buckets, nd.capacity_limit, nd.init_bucket, nd.actions, nd.input_ports, bs, ws, outs, nd.input_conds, nd.transitions, nd.factored_transition, nd.candidate_principals, nd.action_source))
    return Graph(new_version, tuple(new_nodes), graph0.channels, graph0.receivers, graph0.packages)
def _eval_exact_graph(graph: Graph, episodes: Sequence[Tuple[Snapshot, Sequence[Frame], Sequence[SupervisionTarget]]]) -> Tuple[int, int, int, int, int, int, Tuple[int, ...], int]:
    old_e = new_e = l1 = l2 = max_e = ops = 0
    failed: List[int] = []
    for ep_i, (snap0, frames, targs) in enumerate(episodes):
        cur_s = Snapshot(graph.version, snap0.tick_idx, snap0.live_step_seq, snap0.buckets, snap0.focus, snap0.buffers, snap0.draining)
        deliv_slots: List[Mapping[Tuple[str, str], Any]] = []
        for fr in frames:
            sr = step_graph(graph, cur_s, fr)
            ops += sr.total_ops; deliv_slots.append(sr.slot_deliveries); cur_s = sr.snapshot_next
        bad = False
        for tg in targs:
            pred = deliv_slots[tg.tick_idx].get((tg.receiver_id, tg.slot_name), ABSENT)
            if tg.target_value is None:
                err = 0 if pred is ABSENT else 1
            elif pred is ABSENT:
                err = (tg.target_value.pos + tg.target_value.neg + 1) if isinstance(tg.target_value, Bipolar) else (abs(int(tg.target_value)) + 1)
            else:
                err = (abs(_to_bipolar(pred).pos - tg.target_value.pos) + abs(_to_bipolar(pred).neg - tg.target_value.neg)) if isinstance(tg.target_value, Bipolar) else abs((pred.net if isinstance(pred, Bipolar) else int(pred)) - int(tg.target_value))
            if err != 0:
                if tg.is_old:
                    old_e += 1
                else:
                    new_e += 1; l1 += err; l2 += err * err; max_e = max(max_e, err); bad = True
        if bad:
            failed.append(ep_i)
    n1 = sum(b.pos + b.neg for nd in graph.nodes for b in nd.bias) + sum(w.pos + w.neg for nd in graph.nodes for row in nd.weights for w in row) + sum(abs(r.alpha_pos) + abs(r.alpha_neg) + abs(r.alpha_tau) for nd in graph.nodes for r in nd.outputs)
    return old_e, new_e, l1, l2, max_e, n1, tuple(failed), ops
def align_gauges(
    graph0: Graph, trainable_nodes: Sequence[str],
    sh_b: Mapping[Tuple[str, int], Sequence[int]], sh_w: Mapping[Tuple[str, int, int], Sequence[int]], sh_ro: Mapping[Tuple[str, str], Sequence[int]],
    w_caps: Mapping[str, int], b_caps: Mapping[str, int], net_locked: Set[str], stress_nodes: Set[str], cplan: _CompiledEpisodes,
) -> Tuple[Dict[Tuple[str, int], Tuple[int, int]], Dict[Tuple[str, int, int], Tuple[int, int]], Dict[Tuple[str, str], Tuple[int, int, int]]]:
    """Positive-homogeneous gauge quotienting `(/~)` before rounding shadow weights to integer lattice."""
    int_b = {k: (clamp(round_div(v[0], SCALE), 0, b_caps[k[0]]), clamp(round_div(v[1], SCALE), 0, b_caps[k[0]])) for k, v in sh_b.items()}
    int_w = {k: (clamp(round_div(v[0], SCALE), 0, w_caps[k[0]]), clamp(round_div(v[1], SCALE), 0, w_caps[k[0]])) for k, v in sh_w.items()}
    int_ro = {k: (clamp(round_div(v[0], SCALE), -16, 16), clamp(round_div(v[1], SCALE), -16, 16), clamp(round_div(v[2], SCALE), -16, 16)) for k, v in sh_ro.items()}
    tset = set(trainable_nodes)
    for N in trainable_nodes:
        nd = graph0.node(N)
        if N in net_locked or nd.num_buckets != 1 or max(w_caps[N], b_caps[N]) > 16 or len(nd.outputs) != 1:
            continue
        r0 = nd.outputs[0]
        kr = (N, r0.field_name)
        if (not r0.learnable) or r0.immutable_old or r0.kind != "scalar" or r0.divisor != 1 or r0.threshold is not None or kr not in sh_ro:
            continue
        bp_s, bn_s = max(0, sh_b[(N, 0)][0]), max(0, sh_b[(N, 0)][1])
        ws_s = [(max(0, sh_w[(N, 0, j)][0]), max(0, sh_w[(N, 0, j)][1])) for j in range(len(nd.input_ports))]
        ro_s = sh_ro[kr]
        bw_flat = [bp_s, bn_s] + [v for p in ws_s for v in p]
        if max(bw_flat, default=0) < SCALE // 4 or max((abs(v) for v in ro_s), default=0) < SCALE // 4:
            continue
        alphas_n: Set[int] = {SCALE}
        for rv in ro_s:
            if abs(rv) >= SCALE // 4:
                for m in range(1, 17):
                    alphas_n.add(max(1, round_div(abs(rv), m)))
        for bv in bw_flat:
            if bv >= SCALE // 4:
                for m in range(1, min(max(b_caps[N], w_caps[N]), 16) + 1):
                    alphas_n.add(max(1, round_div(m * SCALE * SCALE, bv)))
        best_n = None
        bc_n, wc_n = b_caps[N], w_caps[N]
        for a_s in sorted(alphas_n):
            sb = (round_div(bp_s * a_s, SCALE), round_div(bn_s * a_s, SCALE))
            sw = [(round_div(wp * a_s, SCALE), round_div(wn * a_s, SCALE)) for wp, wn in ws_s]
            sr = tuple(round_div(rv * SCALE, a_s) for rv in ro_s)
            ib_t = (round_div(sb[0], SCALE), round_div(sb[1], SCALE))
            iw_t = [(round_div(wp, SCALE), round_div(wn, SCALE)) for wp, wn in sw]
            ir_t = tuple(round_div(rv, SCALE) for rv in sr)
            if max(ib_t) > bc_n or any(max(p) > wc_n for p in iw_t) or any(abs(rv) > 16 for rv in ir_t):
                continue
            err = abs(sb[0] - ib_t[0] * SCALE) + abs(sb[1] - ib_t[1] * SCALE)
            err += sum(abs(sw[j][k] - iw_t[j][k] * SCALE) for j in range(len(sw)) for k in (0, 1))
            err += sum(abs(sr[k] - ir_t[k] * SCALE) for k in (0, 1, 2))
            norm = sum(ib_t) + sum(p[0] + p[1] for p in iw_t) + sum(abs(rv) for rv in ir_t)
            cand = (err, norm, ib_t, iw_t, ir_t)
            if best_n is None or cand < best_n:
                best_n = cand
        if best_n is not None:
            _e, _nm, ib_t, iw_t, ir_t = best_n
            int_b[(N, 0)] = ib_t
            for j, wp in enumerate(iw_t):
                int_w[(N, 0, j)] = wp
            int_ro[kr] = ir_t
    if len(trainable_nodes) <= 1 or max((w_caps[n] for n in trainable_nodes), default=8) > 16:
        return int_b, int_w, int_ro
    _s, channels = resolve_schedule_and_channels(graph0, {n: None for n in graph0.node_ids()})
    port_idx = {nid: {p.port_id: j for j, p in enumerate(graph0.node(nid).input_ports)} for nid in graph0.node_ids()}
    consumers: Dict[str, List[Tuple[str, int]]] = {n: [] for n in trainable_nodes}
    slot_cnt: Dict[Tuple[str, int], int] = {}
    for ch in channels:
        if not ch.dest_is_external:
            sidx = port_idx[ch.dest_id].get(ch.dest_slot)
            if sidx is not None:
                slot_cnt[(ch.dest_id, sidx)] = slot_cnt.get((ch.dest_id, sidx), 0) + 1
                if (not ch.source_is_external) and (ch.source_id in tset) and (ch.dest_id, sidx) not in consumers[ch.source_id]:
                    consumers[ch.source_id].append((ch.dest_id, sidx))
    for H in trainable_nodes:
        nd = graph0.node(H)
        cons = consumers[H]
        if H in cplan.feeds_external or H in stress_nodes or H in net_locked or nd.num_buckets != 1 or not cons or any(r.kind == "bipolar" or r.threshold is not None or r.divisor != 1 for r in nd.outputs):
            continue
        if not all((cn in tset and cn not in stress_nodes and cn not in net_locked and graph0.node(cn).num_buckets == 1 and slot_cnt[(cn, sidx)] == 1) for cn, sidx in cons):
            continue
        in_b_s = sh_b[(H, 0)][0] - sh_b[(H, 0)][1]
        in_w_s = [sh_w[(H, 0, j)][0] - sh_w[(H, 0, j)][1] for j in range(len(nd.input_ports))]
        out_w_s = [sh_w[(cn, 0, sidx)][0] - sh_w[(cn, 0, sidx)][1] for cn, sidx in cons]
        if max(abs(v) for v in out_w_s) < SCALE // 4 or max([abs(in_b_s)] + [abs(v) for v in in_w_s]) < SCALE // 4:
            int_b[(H, 0)] = (0, 0)
            for j in range(len(nd.input_ports)):
                int_w[(H, 0, j)] = (0, 0)
            for cn, sidx in cons:
                int_w[(cn, 0, sidx)] = (0, 0)
            continue
        bc_h, wc_h, out_cap = b_caps[H], w_caps[H], max(w_caps[cn] for cn, _ in cons)
        alphas: Set[int] = {SCALE}
        for cv in out_w_s:
            if abs(cv) >= SCALE // 4:
                for m in range(1, min(out_cap, 8) + 1):
                    alphas.add(max(1, round_div(abs(cv), m)))
        for uv in [in_b_s] + in_w_s:
            if abs(uv) >= SCALE // 4:
                for m in range(1, min(max(bc_h, wc_h), 8) + 1):
                    alphas.add(max(1, round_div(m * SCALE * SCALE, abs(uv))))
        best_g = None
        for a_s in sorted(alphas):
            bs_s, ws_s, cs_s = round_div(in_b_s * a_s, SCALE), [round_div(v * a_s, SCALE) for v in in_w_s], [round_div(v * SCALE, a_s) for v in out_w_s]
            bi, wi, ci = round_div(bs_s, SCALE), [round_div(v, SCALE) for v in ws_s], [round_div(v, SCALE) for v in cs_s]
            if abs(bi) > bc_h or any(abs(v) > wc_h for v in wi) or any(abs(ci[i]) > w_caps[cons[i][0]] for i in range(len(cons))):
                continue
            cand = (abs(bs_s - bi * SCALE) + sum(abs(a - b * SCALE) for a, b in zip(ws_s, wi)) + sum(abs(a - b * SCALE) for a, b in zip(cs_s, ci)), abs(bi) + sum(abs(v) for v in wi + ci), bi, wi, ci)
            if best_g is None or cand < best_g:
                best_g = cand
        if best_g is not None:
            _d, _n, bi, wi, ci = best_g
            int_b[(H, 0)] = (bi, 0) if bi >= 0 else (0, -bi)
            for j, wv in enumerate(wi):
                int_w[(H, 0, j)] = (wv, 0) if wv >= 0 else (0, -wv)
            for idx, (cn, sidx) in enumerate(cons):
                int_w[(cn, 0, sidx)] = (ci[idx], 0) if ci[idx] >= 0 else (0, -ci[idx])
    return int_b, int_w, int_ro
def prune_dead_nodes(
    cand_g: Graph, graph0: Graph, trainable_nodes: Sequence[str],
    episodes: Sequence[Tuple[Snapshot, Sequence[Frame], Sequence[SupervisionTarget]]],
    cplan: _CompiledEpisodes, stress_nodes: Set[str], net_locked: Set[str],
) -> Graph:
    if len(trainable_nodes) <= 1:
        return cand_g
    tset = set(trainable_nodes)
    _s, channels = resolve_schedule_and_channels(cand_g, episodes[0][0].focus_map())
    port_idx = {nid: {p.port_id: j for j, p in enumerate(cand_g.node(nid).input_ports)} for nid in cand_g.node_ids()}
    consumers: Dict[str, List[Tuple[str, int]]] = {n: [] for n in trainable_nodes}
    for ch in channels:
        if (not ch.source_is_external) and (not ch.dest_is_external) and (ch.source_id in tset):
            sidx = port_idx[ch.dest_id].get(ch.dest_slot)
            if sidx is not None and (ch.dest_id, sidx) not in consumers[ch.source_id]:
                consumers[ch.source_id].append((ch.dest_id, sidx))
    active_nz = {n: False for n in trainable_nodes}
    for snap0, frames, _ts in episodes:
        cs = Snapshot(cand_g.version, snap0.tick_idx, snap0.live_step_seq, snap0.buckets, snap0.focus, snap0.buffers, snap0.draining)
        for fr in frames:
            sr = step_graph(cand_g, cs, fr)
            for nid in trainable_nodes:
                if not active_nz[nid] and any(r.evaluate(sr.node_poles[nid]) not in (0, BIPOLAR_ZERO) for r in cand_g.node(nid).outputs):
                    active_nz[nid] = True
            cs = sr.snapshot_next
    bm = {(n, q): (cand_g.node(n).bias[q].pos, cand_g.node(n).bias[q].neg) for n in trainable_nodes for q in range(cand_g.node(n).num_buckets)}
    wm = {(n, q, j): (cand_g.node(n).weights[q][j].pos, cand_g.node(n).weights[q][j].neg) for n in trainable_nodes for q in range(cand_g.node(n).num_buckets) for j in range(len(cand_g.node(n).input_ports))}
    rm = {(n, r.field_name): (r.alpha_pos, r.alpha_neg, r.alpha_tau) for n in trainable_nodes for r in cand_g.node(n).outputs}
    def _zero(H: str, bd: Dict[Any, Any], wd: Dict[Any, Any]) -> bool:
        chg = bd[(H, 0)] != (0, 0)
        bd[(H, 0)] = (0, 0)
        for j in range(len(cand_g.node(H).input_ports)):
            chg = chg or (wd[(H, 0, j)] != (0, 0))
            wd[(H, 0, j)] = (0, 0)
        for cn, sidx in consumers.get(H, ()):
            chg = chg or (wd[(cn, 0, sidx)] != (0, 0))
            wd[(cn, 0, sidx)] = (0, 0)
        return chg
    eligible = [H for H in trainable_nodes if H not in cplan.feeds_external and H not in stress_nodes and H not in net_locked and cand_g.node(H).num_buckets == 1 and consumers[H] and all(cn in tset and cand_g.node(cn).num_buckets == 1 for cn, _ in consumers[H])]
    changed = any((not active_nz[H]) and _zero(H, bm, wm) for H in eligible)
    cur_g = _build_updated_graph(graph0, trainable_nodes, bm, wm, rm, cand_g.version) if changed else cand_g
    sc0 = _eval_exact_graph(cur_g, episodes)
    if sc0[0] == 0 and sc0[1] == 0 and sc0[2] == 0:
        for H in eligible:
            bt, wt = dict(bm), dict(wm)
            if _zero(H, bt, wt):
                gt = _build_updated_graph(graph0, trainable_nodes, bt, wt, rm, cand_g.version)
                sct = _eval_exact_graph(gt, episodes)
                if sct[0] == 0 and sct[1] == 0 and sct[2] == 0 and sct[5] < sc0[5]:
                    bm, wm, cur_g, sc0 = bt, wt, gt, sct
    return cur_g
def detect_same_visible_conflict(graph: Graph, episodes: Sequence[Tuple[Snapshot, Sequence[Frame], Sequence[SupervisionTarget]]], target_node: str) -> Optional[Obstruction]:
    seen: Dict[Tuple[Any, ...], Tuple[int, Any]] = {}
    leaf_ids = graph.atomic_members(target_node)
    has_focus_ctrl = any(ch.dest_slot == "__FOCUS__" for ch in graph.channels)
    for idx, (snap0, frames, targs) in enumerate(episodes):
        if not frames or any((not tg.is_old) and tg.tick_idx != 0 for tg in targs):
            continue
        fr = expand_frame(graph, frames[0])
        bm = snap0.bucket_map()
        eff_focus = step_graph(graph, snap0, frames[0]).snapshot_next.focus_map() if has_focus_ctrl else snap0.focus_map()
        _s, active_chs = resolve_schedule_and_channels(graph, eff_focus)
        vis_b = set(leaf_ids)
        changed = True
        while changed:
            changed = False
            for ch in active_chs:
                if (not ch.source_is_external) and (not ch.dest_is_external) and ch.dest_id in vis_b and ch.source_id not in vis_b:
                    vis_b.add(ch.source_id); changed = True
        vis_ids = tuple(sorted(vis_b))
        q = tuple(bm[vid] for vid in vis_ids)
        act = tuple(fr.actions.get(vid, graph.node(vid).actions[0]) for vid in vis_ids)
        vis_sources = sorted({(ch.source_id, ch.source_field) for ch in active_chs if ch.source_is_external})
        ext = tuple((nid, tuple(sorted((k, v.pos if isinstance(v, Bipolar) else v, v.neg if isinstance(v, Bipolar) else 0) for k, v in d.items()))) for nid, d in sorted(fr.external_inputs.items()))
        env_vis = tuple((sid, sf, (rv.pos, rv.neg) if isinstance(rv, Bipolar) else (rv, 0)) for sid, sf in vis_sources for rv in (fr.env_readings.get(sid, {}).get(sf),) )
        for tg in targs:
            if tg.is_old:
                continue
            key = (q, act, ext, env_vis, tg.receiver_id, tg.slot_name)
            tv = (tg.target_value.pos, tg.target_value.neg) if isinstance(tg.target_value, Bipolar) else int(tg.target_value)
            if key in seen and seen[key][1] != tv:
                return Obstruction("SAME_VISIBLE_CONFLICT", target_node, (seen[key][0], idx))
            seen[key] = (idx, tv)
    return None
def _project_nullspace_vec(g_new: List[int], g_old: List[int]) -> List[int]:
    dot_oo = sum(v * v for v in g_old)
    if dot_oo == 0:
        return g_new
    dot_no = sum(a * b for a, b in zip(g_new, g_old))
    return [gn - round_div(dot_no * go, dot_oo) for gn, go in zip(g_new, g_old)]
def run_pullback_revision(
    graph0: Graph, episodes: Sequence[Tuple[Snapshot, Sequence[Frame], Sequence[SupervisionTarget]]],
    *, trainable_nodes: Sequence[str], max_param: int = 8, weight_caps: Optional[Mapping[str, int]] = None, bias_caps: Optional[Mapping[str, int]] = None,
    n_epochs: int = 120, n_restarts: int = 4, learner_seed: int = 1, rmse_cap: Optional[int] = None, max_err_cap: Optional[int] = None, use_anchor_init: bool = False,
) -> PullbackReport:
    """ONE horizon-normalized pure-integer optimizer with equal-pole invariance, gauge alignment & dead pruning."""
    tset = set(trainable_nodes)
    w_caps = {n: int(weight_caps[n]) if (weight_caps and n in weight_caps) else max_param for n in trainable_nodes}
    b_caps = {n: int(bias_caps[n]) if (bias_caps and n in bias_caps) else max_param for n in trainable_nodes}
    cplan = _compile_episodes(graph0, episodes)
    active_bks = {(st.nid, st.q_before) for _T, steps_t, _ts in cplan.episodes for ts_tick in steps_t for st in ts_tick}
    stress_nodes: Set[str] = set()
    has_old_net: Set[str] = set()
    for nid in trainable_nodes:
        for r in graph0.node(nid).outputs:
            if r.immutable_old and r.alpha_pos == -r.alpha_neg != 0 and r.alpha_tau == 0:
                has_old_net.add(nid)
            if r.alpha_tau != 0 or r.kind == "bipolar":
                stress_nodes.add(nid)
    for _t_ep in cplan.episodes:
        for tg in _t_ep[2]:
            if (not tg.is_old) and isinstance(tg.target_val, Bipolar):
                for e in tg.edges:
                    stress_nodes.add(cplan.schedule[e.src_idx])
    for nid in graph0.node_ids():
        if nid not in tset and any(r.alpha_tau != 0 or r.kind == "bipolar" for r in graph0.node(nid).outputs):
            for ch in graph0.channels:
                if ch.dest_id == nid and (not ch.source_is_external) and (ch.source_id in tset):
                    stress_nodes.add(ch.source_id)
    has_general_old = any(tg.is_old for _T, _s, ts in cplan.episodes for tg in ts)
    net_locked = has_old_net & stress_nodes
    pure_stress = stress_nodes - net_locked
    d_out_max = max((r.divisor for n in trainable_nodes for r in graph0.node(n).outputs), default=1)
    x_max_all = max(cplan.ext_max.values(), default=1)
    u_w, u_b = {}, {}
    for nid in trainable_nodes:
        wc, bc = w_caps[nid], b_caps[nid]
        if wc <= 16 and bc <= 16 and d_out_max == 1:
            u_w[nid], u_b[nid] = 1, 1
        elif nid in cplan.feeds_external:
            dm = max((r.divisor for r in graph0.node(nid).outputs), default=1)
            u_w[nid] = max(1, min(wc // 4, round_div(cplan.y_max * dm, 16 * max(1, x_max_all))))
            u_b[nid] = max(1, min(bc // 2, cplan.y_max * dm))
        else:
            u_w[nid] = max(1, min(16, wc // 4))
            u_b[nid] = max(1, min(bc // 2, u_w[nid] * max(1, cplan.ext_max.get(nid, x_max_all))))
    use_precision_rank = (rmse_cap is not None) or (d_out_max > 1) or (max(b_caps.values(), default=8) > 32)
    ro_cap, new_ver, tot_ops = 16, graph0.version + 1, 0
    best_g = _build_updated_graph(
        graph0, trainable_nodes,
        {(n, q): (graph0.node(n).bias[q].pos, graph0.node(n).bias[q].neg) for n in trainable_nodes for q in range(graph0.node(n).num_buckets)},
        {(n, q, j): (graph0.node(n).weights[q][j].pos, graph0.node(n).weights[q][j].neg) for n in trainable_nodes for q in range(graph0.node(n).num_buckets) for j in range(len(graph0.node(n).input_ports))},
        {(n, r.field_name): (r.alpha_pos, r.alpha_neg, r.alpha_tau) for n in trainable_nodes for r in graph0.node(n).outputs}, new_ver,
    )
    def _rank(sc: Tuple[int, int, int, int, int, int, Tuple[int, ...], int]) -> Tuple[int, int, int, int]:
        return (sc[0], sc[3], sc[2], sc[5]) if use_precision_rank else (sc[0], sc[1], sc[2], sc[5])
    best_sc = _eval_exact_graph(best_g, episodes)
    best_rk = _rank(best_sc)
    tot_ops += best_sc[7]
    lr_0 = clamp(25000 // max(1, n_epochs), 50, 250)
    w1_ema = clamp(n_epochs // 40, 3, 10)
    w2_ema = clamp(10 + ((max(0, n_epochs - 100)) ** 2) // 600, 10, 280)
    eps_adam = clamp(round_div(64 * 10, w2_ema), 6, 64)
    small_lattice = not use_precision_rank
    small_cap_multi = (len(trainable_nodes) > 1) and small_lattice
    rng = (learner_seed * 6364136223846793005 + 17) & ((1 << 64) - 1)
    mean_y_s = 0
    if use_anchor_init and episodes:
        ys_flat = [int(tg.target_value) for _s, _f, ts in episodes for tg in ts if (not tg.is_old) and isinstance(tg.target_value, int)]
        if ys_flat:
            mean_y_s = round_div(sum(ys_flat) * d_out_max * SCALE, len(ys_flat))
    old_viol_log: List[int] = []
    hidden_nids = [n for n in trainable_nodes if n not in cplan.feeds_external]
    h_idx_map = {n: i for i, n in enumerate(hidden_nids)}
    def _proj(a_s: int, b_s: int, cap: int, allow_both: bool) -> List[int]:
        cs = cap * SCALE
        if allow_both:
            return [clamp(a_s, 0, cs), clamp(b_s, 0, cs)]
        ns = clamp(a_s - b_s, -cs, cs)
        return [ns, 0] if ns >= 0 else [0, -ns]
    def _step_ema(val: int, mc: int, vc: int, g: int, u_s: int, lrm: int) -> Tuple[int, int, int]:
        mn = round_div((w1_ema - 1) * mc + g, w1_ema)
        vn = round_div((w2_ema - 1) * vc + g * g, w2_ema)
        return val - round_div(lrm * u_s * SCALE * mn, 1000 * (math.isqrt(max(0, vn)) + eps_adam)), mn, vn
    for r_idx in range(max(1, n_restarts)):
        sh_b, sh_w, sh_ro, sh_eq_b = {}, {}, {}, {}
        m_b, v_b, m_w, v_w, m_ro, v_ro = {}, {}, {}, {}, {}, {}
        for ni, nid in enumerate(trainable_nodes):
            nd, wc, bc, is_hid = graph0.node(nid), w_caps[nid], b_caps[nid], nid in h_idx_map
            for r in nd.outputs:
                if r.learnable and not r.immutable_old:
                    if r_idx > 0 and r_idx % 3 == 1:
                        sh_ro[(nid, r.field_name)] = [SCALE, SCALE, 0]
                    elif r_idx > 0 and r_idx % 3 == 2:
                        sh_ro[(nid, r.field_name)] = [SCALE, 0, 0]
                    else:
                        sh_ro[(nid, r.field_name)] = [r.alpha_pos * SCALE, r.alpha_neg * SCALE, r.alpha_tau * SCALE]
                    m_ro[(nid, r.field_name)] = [0, 0, 0]; v_ro[(nid, r.field_name)] = [0, 0, 0]
            for q in range(nd.num_buckets):
                b0 = nd.bias[q]
                for j in range(len(nd.input_ports)):
                    w0 = nd.weights[q][j]
                    if nid in net_locked:
                        sh_w[(nid, q, j)] = [w0.pos * SCALE, w0.neg * SCALE]
                    elif use_anchor_init and is_hid:
                        rng = lcg_next(rng); rv = (((rng >> 16) % 13) - 6) or (3 if ((h_idx_map[nid] + j) % 2 == 0) else -3)
                        sh_w[(nid, q, j)] = _proj(round_div(rv * u_w[nid] * SCALE, 4), 0, wc, nid in pure_stress)
                    elif use_anchor_init and (nid in cplan.feeds_external) and d_out_max > 1:
                        sh_w[(nid, q, j)] = _proj((u_w[nid] // 4 if (j % 2 == 0) else -(u_w[nid] // 4)) * SCALE, 0, wc, nid in pure_stress)
                    elif r_idx in (1, 2) and len(trainable_nodes) > 1 and small_lattice:
                        base_s = 1 if (j % 2 == 0) else -1
                        sgn = 1 if is_hid else (base_s if r_idx == 1 else -base_s)
                        sh_w[(nid, q, j)] = _proj(sgn * u_w[nid] * SCALE, 0, wc, nid in pure_stress)
                    elif r_idx == 0 or (nid, q) not in active_bks:
                        sh_w[(nid, q, j)] = [w0.pos * SCALE, w0.neg * SCALE]
                    else:
                        rng = lcg_next(rng)
                        iv = ((-2, -1, 1, 2)[((rng >> 16) + ni + j + r_idx) % 4] * u_w[nid] * SCALE) if len(trainable_nodes) > 1 else (w0.net * SCALE + (((rng >> 16) % 5) - 2) * u_w[nid] * SCALE)
                        sh_w[(nid, q, j)] = _proj(iv, 0, wc, nid in pure_stress)
                    m_w[(nid, q, j)] = [0, 0]; v_w[(nid, q, j)] = [0, 0]
                if nid in net_locked:
                    sh_eq_b[(nid, q)] = 0; sh_b[(nid, q)] = [b0.pos * SCALE, b0.neg * SCALE]
                elif use_anchor_init and is_hid and cplan.anchor_inputs:
                    ep_pick = ((h_idx_map[nid] + r_idx * 3) * len(cplan.anchor_inputs)) // max(1, len(hidden_nids)) % len(cplan.anchor_inputs)
                    anc = cplan.anchor_inputs[ep_pick].get(nid, ())
                    sh_b[(nid, q)] = _proj(-sum((sh_w[(nid, q, j)][0] - sh_w[(nid, q, j)][1]) * anc[j] for j in range(min(len(nd.input_ports), len(anc)))), 0, bc, nid in pure_stress)
                elif use_anchor_init and (nid in cplan.feeds_external) and d_out_max > 1 and mean_y_s != 0:
                    sh_b[(nid, q)] = _proj(mean_y_s, 0, bc, nid in pure_stress)
                elif r_idx in (1, 2) and len(trainable_nodes) > 1 and small_lattice:
                    bv = (-(h_idx_map[nid] % 3) * u_b[nid] * SCALE) if is_hid else (0 if r_idx == 1 else u_b[nid] * SCALE)
                    sh_b[(nid, q)] = _proj(bv, 0, bc, nid in pure_stress)
                elif r_idx == 0 or (nid, q) not in active_bks:
                    sh_b[(nid, q)] = [b0.pos * SCALE, b0.neg * SCALE]
                else:
                    rng = lcg_next(rng)
                    sh_b[(nid, q)] = _proj(b0.pos * SCALE + (((rng >> 16) % 5) - 2) * u_b[nid] * SCALE, b0.neg * SCALE, bc, nid in pure_stress)
                m_b[(nid, q)] = [0, 0]; v_b[(nid, q)] = [0, 0]
        for ep in range(1, n_epochs + 1):
            leak_d = 8 if (small_cap_multi and ep <= n_epochs // 4) else (16 if (small_cap_multi and ep <= n_epochs // 2) else 0)
            use_ste = (not small_lattice) and (ep > (4 * n_epochs) // 5)
            gb, gw, gro, _ls, ep_ops = _forward_backward_compiled(
                cplan, graph0, tset, sh_b, sh_w, sh_ro, ste_forward=use_ste, leaky_div=leak_d, w_caps=w_caps, b_caps=b_caps, ro_cap=ro_cap,
                only_old=False if (net_locked or has_general_old) else None,
            )
            tot_ops += ep_ops
            if (not net_locked) and has_general_old:
                gb_o, gw_o, gro_o, old_l_s, o_ops = _forward_backward_compiled(cplan, graph0, tset, sh_b, sh_w, sh_ro, ste_forward=use_ste, leaky_div=leak_d, w_caps=w_caps, b_caps=b_caps, ro_cap=ro_cap, only_old=True )
                tot_ops += o_ops
                g_proj = [gb[k][ip] for k in sorted(sh_b) for ip in (0, 1)] + [gw[k][ip] for k in sorted(sh_w) for ip in (0, 1)] + [gro[k][ip] for k in sorted(sh_ro) for ip in (0, 1, 2)]
                g_old_f = [gb_o[k][ip] for k in sorted(sh_b) for ip in (0, 1)] + [gw_o[k][ip] for k in sorted(sh_w) for ip in (0, 1)] + [gro_o[k][ip] for k in sorted(sh_ro) for ip in (0, 1, 2)]
                basis: List[List[int]] = []
                n_old_rows = sum(1 for _T, _s, ts in cplan.episodes for tg in ts if tg.is_old)
                for oi in range(min(n_old_rows, 12)):
                    gb_u, gw_u, gro_u, _, u_ops = _forward_backward_compiled(cplan, graph0, tset, sh_b, sh_w, sh_ro, ste_forward=use_ste, leaky_div=leak_d, w_caps=w_caps, b_caps=b_caps, ro_cap=ro_cap, unit_old_idx=oi )
                    tot_ops += u_ops
                    row = [gb_u[k][ip] for k in sorted(sh_b) for ip in (0, 1)] + [gw_u[k][ip] for k in sorted(sh_w) for ip in (0, 1)] + [gro_u[k][ip] for k in sorted(sh_ro) for ip in (0, 1, 2)]
                    for u_vec in basis:
                        row = _project_nullspace_vec(row, u_vec)
                    if any(v != 0 for v in row):
                        basis.append(row)
                        g_proj = _project_nullspace_vec(g_proj, row)
                if old_l_s > 0:
                    g_proj = [gp + 2 * go for gp, go in zip(g_proj, g_old_f)]
                pos = 0
                for k in sorted(sh_b):
                    gb[k] = [g_proj[pos], g_proj[pos + 1]]; pos += 2
                for k in sorted(sh_w):
                    gw[k] = [g_proj[pos], g_proj[pos + 1]]; pos += 2
                for k in sorted(sh_ro):
                    gro[k] = [g_proj[pos], g_proj[pos + 1], g_proj[pos + 2]]; pos += 3
            lr_m = lr_0 if ep <= (2 * n_epochs) // 5 else (max(1, (lr_0 * 45) // 100) if ep <= (3 * n_epochs) // 4 else max(1, (lr_0 * 15) // 100))
            q_pull = 1 if (small_lattice and ep >= (17 * n_epochs) // 20) else 0
            for is_b, pdict, gdict, mdict, vdict, caps_m in (
                (True, sh_b, gb, m_b, v_b, b_caps), (False, sh_w, gw, m_w, v_w, w_caps)
            ):
                u_map = u_b if is_b else u_w
                for k, vals in pdict.items():
                    nid, cap = k[0], (b_caps if is_b else w_caps)[k[0]]
                    if nid in net_locked:
                        p0 = graph0.node(nid).bias[k[1]] if is_b else graph0.node(nid).weights[k[1]][k[2]]
                        min_d, max_d = -min(p0.pos, p0.neg) * SCALE, (cap - max(p0.pos, p0.neg)) * SCALE
                        cur_d = sh_eq_b[k] if is_b else (vals[0] - p0.pos * SCALE)
                        g_eq = gdict[k][0] + gdict[k][1] + (round_div(cur_d - round_div(cur_d, SCALE) * SCALE, 8) if q_pull else 0)
                        nd_v, mdict[k][0], vdict[k][0] = _step_ema(cur_d, mdict[k][0], vdict[k][0], g_eq, u_map[nid], max(1, lr_m // 2))
                        dc = clamp(nd_v, min_d, max_d)
                        if is_b:
                            sh_eq_b[k] = dc
                        pdict[k] = [p0.pos * SCALE + dc, p0.neg * SCALE + dc]
                    elif nid in pure_stress:
                        for ip in (0, 1):
                            vals[ip], mdict[k][ip], vdict[k][ip] = _step_ema(vals[ip], mdict[k][ip], vdict[k][ip], gdict[k][ip], u_map[nid], lr_m)
                        pdict[k] = _proj(vals[0], vals[1], cap, True)
                    else:
                        nc = vals[0] - vals[1]
                        gn = gdict[k][0] - gdict[k][1] + (round_div(nc - round_div(nc, SCALE) * SCALE, 8) if q_pull else 0)
                        nn, mdict[k][0], vdict[k][0] = _step_ema(nc, mdict[k][0], vdict[k][0], gn, u_map[nid], lr_m)
                        pdict[k] = _proj(nn, 0, cap, False)
            for k, vals in sh_ro.items():
                for ip in (0, 1, 2):
                    g = gro[k][ip] + (round_div(vals[ip] - round_div(vals[ip], SCALE) * SCALE, 8) if q_pull else 0)
                    nv, m_ro[k][ip], v_ro[k][ip] = _step_ema(vals[ip], m_ro[k][ip], v_ro[k][ip], g, 1, lr_m)
                    vals[ip] = clamp(nv, -ro_cap * SCALE, ro_cap * SCALE)
            freq = 15 if len(trainable_nodes) > 1 else 5
            check_now = (ep % freq == 0) or (ep == n_epochs)
            if check_now or net_locked or has_general_old:
                ib, iw, iro = align_gauges(graph0, trainable_nodes, sh_b, sh_w, sh_ro, w_caps, b_caps, net_locked, stress_nodes, cplan)
                cg = _build_updated_graph(graph0, trainable_nodes, ib, iw, iro, new_ver)
                if small_cap_multi and check_now:
                    cg = prune_dead_nodes(cg, graph0, trainable_nodes, episodes, cplan, stress_nodes, net_locked)
                scc = _eval_exact_graph(cg, episodes)
                tot_ops += scc[7]; old_viol_log.append(scc[0])
                if check_now and _rank(scc) < best_rk:
                    best_rk, best_sc, best_g = _rank(scc), scc, cg
                if small_lattice and check_now and scc[0] == 0 and scc[1] == 0:
                    break
        if small_lattice and best_sc[0] == 0 and best_sc[1] == 0:
            break
    if small_lattice and best_sc[0] == 0 and best_sc[1] == 0 and any(r.learnable and not r.immutable_old for n in trainable_nodes for r in best_g.node(n).outputs):
        cb0 = {(n, q): (best_g.node(n).bias[q].pos, best_g.node(n).bias[q].neg) for n in trainable_nodes for q in range(best_g.node(n).num_buckets)}
        cw0 = {(n, q, j): (best_g.node(n).weights[q][j].pos, best_g.node(n).weights[q][j].neg) for n in trainable_nodes for q in range(best_g.node(n).num_buckets) for j in range(len(best_g.node(n).input_ports))}
        cro0 = {(n, r.field_name): (r.alpha_pos, r.alpha_neg, r.alpha_tau) for n in trainable_nodes for r in best_g.node(n).outputs if r.learnable and not r.immutable_old}
        for k in sorted(cro0):
            for ip in (2, 1, 0):
                if cro0[k][ip] != 0:
                    prev_t = cro0[k]; ct_l = list(prev_t); ct_l[ip] = 0; cro0[k] = tuple(ct_l)
                    gt = _build_updated_graph(graph0, trainable_nodes, cb0, cw0, cro0, new_ver)
                    sct = _eval_exact_graph(gt, episodes); tot_ops += sct[7]
                    if sct[0] == 0 and sct[1] == 0 and sct[2] == 0 and _rank(sct) < best_rk:
                        best_rk, best_sc, best_g = _rank(sct), sct, gt
                    else:
                        cro0[k] = prev_t
    if small_lattice and (best_sc[0] > 0 or best_sc[1] > 0):
        cb = {(n, q): (best_g.node(n).bias[q].pos, best_g.node(n).bias[q].neg) for n in trainable_nodes for q in range(best_g.node(n).num_buckets)}
        cw = {(n, q, j): (best_g.node(n).weights[q][j].pos, best_g.node(n).weights[q][j].neg) for n in trainable_nodes for q in range(best_g.node(n).num_buckets) for j in range(len(best_g.node(n).input_ports))}
        cro = {(n, r.field_name): (r.alpha_pos, r.alpha_neg, r.alpha_tau) for n in trainable_nodes for r in best_g.node(n).outputs if r.learnable and not r.immutable_old}
        for _ in range(4):
            imp = False
            for pmap, caps_m in ((cb, b_caps), (cw, w_caps)):
                for k in sorted(pmap):
                    nid, cap = k[0], caps_m[k[0]]
                    if (nid, k[1]) not in active_bks:
                        continue
                    deltas = ((1, 1), (-1, -1)) if nid in net_locked else ((1, -1), (-1, 1), (1, 0), (-1, 0), (0, 1), (0, -1))
                    for dp, dn in deltas:
                        p0, n0 = pmap[k]
                        np_, nn_ = p0 + dp, n0 + dn
                        if (nid not in stress_nodes) and np_ > 0 and nn_ > 0:
                            nv = np_ - nn_; np_, nn_ = (nv, 0) if nv >= 0 else (0, -nv)
                        if not (0 <= np_ <= cap and 0 <= nn_ <= cap) or (np_, nn_) == (p0, n0):
                            continue
                        pmap[k] = (np_, nn_)
                        gt = _build_updated_graph(graph0, trainable_nodes, cb, cw, cro, new_ver)
                        sct = _eval_exact_graph(gt, episodes)
                        tot_ops += sct[7]
                        if _rank(sct) < best_rk:
                            best_rk, best_sc, best_g, imp = _rank(sct), sct, gt, True; break
                        pmap[k] = (p0, n0)
            for k in sorted(cro):
                for ip in (0, 1, 2):
                    for d_ro in (1, -1):
                        cur_t = list(cro[k]); nv = cur_t[ip] + d_ro
                        if abs(nv) > ro_cap:
                            continue
                        prev_t = cro[k]; cur_t[ip] = nv; cro[k] = tuple(cur_t)
                        gt = _build_updated_graph(graph0, trainable_nodes, cb, cw, cro, new_ver)
                        sct = _eval_exact_graph(gt, episodes)
                        tot_ops += sct[7]
                        if _rank(sct) < best_rk:
                            best_rk, best_sc, best_g, imp = _rank(sct), sct, gt, True; break
                        cro[k] = prev_t
            if not imp or (best_sc[0] == 0 and best_sc[1] == 0):
                break
    n_new = max(1, sum(1 for _s, _f, ts in episodes for tg in ts if not tg.is_old))
    tr_rmse = math.isqrt(best_sc[3] // n_new)
    obs = Obstruction("NONE", ",".join(trainable_nodes))
    if best_sc[1] > 0 and (rmse_cap is None or tr_rmse > rmse_cap or (max_err_cap is not None and best_sc[4] > max_err_cap)):
        obs = detect_same_visible_conflict(graph0, episodes, trainable_nodes[-1]) or Obstruction("EXPRESSIVITY_INSUFFICIENT", ",".join(trainable_nodes), witness=best_sc[6])
    adj = [f"{n}.{f}" for n in trainable_nodes for f, cond in (("bias", best_g.node(n).bias != graph0.node(n).bias), ("weights", best_g.node(n).weights != graph0.node(n).weights), ("readout", best_g.node(n).outputs != graph0.node(n).outputs)) if cond]
    return PullbackReport(best_g, tuple(adj), best_sc[6], tr_rmse, best_sc[4], best_sc[1], best_sc[2], tuple(old_viol_log) if old_viol_log else (best_sc[0],), tot_ops, obs)
