"""CLUnity v2 Pure Runtime Engine: Principal Transport Resolution, Single-Node Step & Network Clock."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .types_and_algebra import (
    ABSENT,
    BIPOLAR_ZERO,
    Bipolar,
    CandidateRelation,
    CertifiedZeroTickCycle,
    DeliveredMessageV2,
    DeliveryContract,
    ExternalFrameV2,
    FieldRoute,
    GraphProgramV2,
    InFlightPacket,
    LiveSnapshotV2,
    MutableResourceLedgerV2,
    NodeObservationV2,
    NodeProgram,
    PortSpec,
    ReceiverObservationV2,
    ReceiverSpec,
    canonical_sha256,
    encode_payload_val,
    require_exact_int,
)


@dataclass(frozen=True)
class ResolvedChannel:
    channel_id: str
    source_id: str
    source_is_external: bool
    destination: str
    dest_is_external: bool
    field_routes: Tuple[FieldRoute, ...]
    delay: int
    contract_kind: str  # "principal_influence" | "fixed_delivery" | "ordinary_input" | "authorized_action"
    init_payload: Optional[Tuple[Tuple[str, Any], ...]] = None


@dataclass(frozen=True)
class ResolvedTransportPlan:
    channels: Tuple[ResolvedChannel, ...]
    schedule: Tuple[Any, ...]  # str node_id or CertifiedZeroTickCycle
    deduplicated_sample_keys: Tuple[Tuple[str, str, int, str, str], ...]


@dataclass(frozen=True)
class NodeStepResultV2:
    q_next: int
    poles: Bipolar
    stress: int
    public_fields: Tuple[Tuple[str, Any], ...]
    used_fixed_point_skip: bool
    compute_ops: int


@dataclass(frozen=True)
class GraphStepResultV2:
    snapshot_next: LiveSnapshotV2
    deliveries: Tuple[DeliveredMessageV2, ...]
    node_observations: Tuple[NodeObservationV2, ...]
    receiver_observations: Tuple[ReceiverObservationV2, ...]
    resolved_plan: ResolvedTransportPlan
    total_compute_ops: int


def validate_external_input_value_v2(node_id: str, port: PortSpec, raw_val: Any) -> None:
    if raw_val is ABSENT:
        if not port.optional:
            raise ValueError(f"Non-optional port {node_id}.{port.port_id} received ABSENT")
        return
    if port.kind == "scalar":
        v = require_exact_int(raw_val, f"{node_id}.{port.port_id}")
        if not (port.min_val <= v <= port.max_val):
            raise ValueError(
                f"External scalar {node_id}.{port.port_id}={v} out of declared [{port.min_val}, {port.max_val}]"
            )
    else:
        if not isinstance(raw_val, Bipolar):
            raise TypeError(f"Port {node_id}.{port.port_id} expects Bipolar, got {type(raw_val).__name__}")
        if not (port.min_val <= raw_val.pos <= port.max_val) or not (port.min_val <= raw_val.neg <= port.max_val):
            raise ValueError(
                f"External Bipolar {node_id}.{port.port_id}={raw_val} out of declared [{port.min_val}, {port.max_val}]"
            )


def _resolve_bipolar_slot_value(port: PortSpec, raw_val: Any) -> Tuple[Bipolar, Any]:
    if raw_val is ABSENT:
        if port.absent_behavior == "error" and not port.optional:
            raise ValueError(f"Mandatory port {port.port_id!r} received ABSENT")
        if port.absent_behavior == "default_bipolar":
            return port.default_bipolar, ABSENT
        return BIPOLAR_ZERO, ABSENT

    if port.kind == "scalar":
        v = require_exact_int(raw_val, f"port.{port.port_id}")
        if not (port.min_val <= v <= port.max_val):
            raise ValueError(f"Port {port.port_id!r} scalar {v} outside [{port.min_val}, {port.max_val}]")
        bip = Bipolar(v, 0) if v >= 0 else Bipolar(0, -v)
        return bip, v

    if isinstance(raw_val, Bipolar):
        return raw_val, raw_val
    raise TypeError(f"Port {port.port_id!r} expects Bipolar, got {type(raw_val).__name__}: {raw_val!r}")


def _inputs_digest_v2(
    program: NodeProgram,
    inputs: Mapping[str, Any],
    timed_events: Tuple[str, ...],
) -> str:
    items = []
    for port in program.input_ports:
        rv = inputs.get(port.port_id, ABSENT)
        items.append([port.port_id, encode_payload_val(rv)])
    for sid, val in sorted(inputs.items()):
        if all(p.port_id != sid for p in program.input_ports):
            items.append([sid, encode_payload_val(val)])
    return canonical_sha256({"inputs": items, "timed_events": list(timed_events)})


def resolve_transport_plan(
    gp: GraphProgramV2,
    principal_focus: Mapping[str, Optional[str]],
) -> Tuple[Optional[ResolvedTransportPlan], Optional[str]]:
    """Builds the per-tick execution & data-flow plan from static contracts + active `m_t(A)` focus.

    Data direction: when `A -> B` (`principal_focus[A] == B`), channel runs `B ~> A` (producer ~> consumer).
    """
    node_set = set(gp.node_ids())
    rec_map = gp.receiver_map()
    channels: List[ResolvedChannel] = []

    # 1. Principal-resolved channels (`m_t(A) = B` => `B ~> A`)
    for owner in sorted(node_set):
        tgt = principal_focus.get(owner, None)
        if tgt is None:
            continue
        cr = gp.candidates_for(owner).get(tgt)
        if cr is None:
            return None, f"PRINCIPAL_NOT_IN_CANDIDATES:{owner}->{tgt}"
        if cr.target_is_external:
            rec = rec_map.get(tgt)
            if rec is None or not rec.is_registered_env_object:
                return None, f"UNREGISTERED_ENV_PRINCIPAL:{owner}->{tgt}"
            for fr in cr.permitted_routes:
                if fr.output_field not in rec.readable_fields:
                    return None, f"UNPERMITTED_ENV_FIELD:{tgt}.{fr.output_field}"
        elif tgt not in node_set:
            return None, f"MISSING_INTERNAL_PRINCIPAL:{owner}->{tgt}"
        channels.append(
            ResolvedChannel(
                channel_id=cr.channel_id,
                source_id=cr.target_id,
                source_is_external=cr.target_is_external,
                destination=cr.owner_node,
                dest_is_external=False,
                field_routes=cr.permitted_routes,
                delay=cr.delay,
                contract_kind="principal_influence",
                init_payload=cr.init_payload,
            )
        )

    # 2. Static delivery contracts (fixed outputs, ordinary inputs, authorized pushback actions)
    for dc in sorted(gp.delivery_contracts, key=lambda x: x.channel_id):
        if dc.source_id not in node_set and dc.source_id not in rec_map:
            return None, f"CONTRACT_UNKNOWN_SOURCE:{dc.channel_id}:{dc.source_id}"
        dest_ext = dc.destination in rec_map
        if dc.destination not in node_set and not dest_ext:
            return None, f"CONTRACT_UNKNOWN_DEST:{dc.channel_id}:{dc.destination}"
        channels.append(
            ResolvedChannel(
                channel_id=dc.channel_id,
                source_id=dc.source_id,
                source_is_external=dc.source_id in rec_map,
                destination=dc.destination,
                dest_is_external=dest_ext,
                field_routes=dc.field_routes,
                delay=dc.delay,
                contract_kind=dc.contract_kind,
                init_payload=dc.init_payload,
            )
        )

    # 3. Duplicate-sampling detection (§1: source serving both ordinary & principal role is reused once)
    seen_routes: Set[Tuple[str, str, int, str, str]] = set()
    dedup_keys: Set[Tuple[str, str, int, str, str]] = set()
    for ch in channels:
        if ch.dest_is_external:
            continue
        for fr in ch.field_routes:
            rk = (ch.source_id, fr.output_field, ch.delay, ch.destination, fr.target_slot)
            if rk in seen_routes:
                dedup_keys.add(rk)
            seen_routes.add(rk)

    # 4. Zero-tick actual data dependency schedule (`source ~> destination` with delay==0, both internal nodes)
    adj: Dict[str, Set[str]] = {n: set() for n in node_set}
    for ch in channels:
        if ch.delay == 0 and ch.source_id in node_set and ch.destination in node_set:
            adj[ch.source_id].add(ch.destination)

    # Tarjan SCC on zero-tick data flow graph
    index = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    sccs: List[Tuple[str, ...]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj[v]):
            if w not in indices:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif w in on_stack:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
        if lowlink[v] == indices[v]:
            comp: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(tuple(sorted(comp)))

    for n in sorted(node_set):
        if n not in indices:
            strongconnect(n)

    node_to_scc: Dict[str, int] = {}
    for idx_s, comp in enumerate(sccs):
        for n in comp:
            node_to_scc[n] = idx_s

    cert_by_members: Dict[Tuple[str, ...], CertifiedZeroTickCycle] = {
        tuple(sorted(c.member_nodes)): c for c in gp.certified_cycles
    }
    comp_unit: Dict[int, Any] = {}
    for idx_s, comp in enumerate(sccs):
        has_self_loop = len(comp) == 1 and comp[0] in adj[comp[0]]
        if len(comp) > 1 or has_self_loop:
            cert = cert_by_members.get(comp)
            if cert is None or not cert.verified_unique_convergence:
                return None, f"UNCERTIFIED_ZERO_TICK_DATA_CYCLE:{list(comp)}"
            comp_unit[idx_s] = cert
        else:
            comp_unit[idx_s] = comp[0]

    # Lexicographic topological sort over condensed DAG
    cond_adj: Dict[int, Set[int]] = {i: set() for i in range(len(sccs))}
    indeg: Dict[int, int] = {i: 0 for i in range(len(sccs))}
    for u in node_set:
        su = node_to_scc[u]
        for v in adj[u]:
            sv = node_to_scc[v]
            if su != sv and sv not in cond_adj[su]:
                cond_adj[su].add(sv)
                indeg[sv] += 1

    def unit_key(idx_s: int) -> str:
        u = comp_unit[idx_s]
        return u if isinstance(u, str) else u.member_nodes[0]

    heap: List[Tuple[str, int]] = [(unit_key(i), i) for i, deg in indeg.items() if deg == 0]
    heapq.heapify(heap)
    order: List[Any] = []
    while heap:
        _, idx_s = heapq.heappop(heap)
        order.append(comp_unit[idx_s])
        for nxt in sorted(cond_adj[idx_s], key=unit_key):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (unit_key(nxt), nxt))

    return (
        ResolvedTransportPlan(
            channels=tuple(channels),
            schedule=tuple(order),
            deduplicated_sample_keys=tuple(sorted(dedup_keys)),
        ),
        None,
    )


def step_node(
    program: NodeProgram,
    q: int,
    action: str,
    resolved_inputs: Mapping[str, Any],
    *,
    ledger: Optional[MutableResourceLedgerV2] = None,
    timed_events: Tuple[str, ...] = (),
) -> NodeStepResultV2:
    """Section 1 & 2 pure single-node forward evaluation & transition."""
    if not (0 <= q < program.num_buckets):
        raise ValueError(f"Bucket q={q} out of range [0, {program.num_buckets}) for {program.program_id}")
    if action not in program.actions:
        raise ValueError(f"Action {action!r} not in {program.actions} for {program.program_id}")

    if program.fixed_point_certs:
        prog_digest = program.semantic_digest()
        in_digest = _inputs_digest_v2(program, resolved_inputs, timed_events)
        for cert in program.fixed_point_certs:
            if (
                cert.program_digest == prog_digest
                and cert.q == q
                and cert.action == action
                and cert.expected_inputs_digest == in_digest
            ):
                if ledger is not None:
                    ledger.per_tick_ops += 1
                return NodeStepResultV2(
                    q_next=q,
                    poles=cert.expected_poles,
                    stress=cert.expected_stress,
                    public_fields=cert.expected_public_fields,
                    used_fixed_point_skip=True,
                    compute_ops=1,
                )

    ops = 1
    z = program.bias[q]
    resolved_for_cond: Dict[str, Any] = {}
    w_row = program.weights[q]
    for idx, port in enumerate(program.input_ports):
        raw_val = resolved_inputs.get(port.port_id, ABSENT)
        bip_in, cond_val = _resolve_bipolar_slot_value(port, raw_val)
        resolved_for_cond[port.port_id] = cond_val
        w = w_row[idx]
        if w != BIPOLAR_ZERO or bip_in != BIPOLAR_ZERO:
            z = z.add(w.mul(bip_in))
            ops += 2
        else:
            ops += 1

    stress = z.stress
    ops += 1

    public_list: List[Tuple[str, Any]] = []
    for rule in program.output_fields:
        public_list.append((rule.field_name, rule.evaluate(z)))
        ops += rule.readout_cost

    cond_list: List[int] = []
    for cspec in program.input_conds:
        raw_c = resolved_for_cond.get(cspec.slot_id, resolved_inputs.get(cspec.slot_id, ABSENT))
        cond_list.append(cspec.classify(raw_c))
        ops += cspec.cond_cost
    cond_tuple = tuple(cond_list)

    if program.factored_transition is not None:
        ft = program.factored_transition
        pre_vals = ft.decode(q)
        next_vals: Dict[str, int] = {}
        for factor in ft.factors:
            dep_conds = tuple(cond_tbl[pre_vals[dn]] for dn, cond_tbl in zip(factor.dep_factors, factor.dep_cond_tables))
            ext_conds = tuple(cond_list[idx] for idx in factor.ext_cond_indices)
            fmap = factor.transition_map()
            key_f = (pre_vals[factor.factor_name], action, dep_conds, ext_conds)
            if key_f not in fmap:
                raise KeyError(f"Missing factored transition {key_f} in {program.program_id}.{factor.factor_name}")
            next_vals[factor.factor_name] = fmap[key_f]
            ops += 1
        q_next = ft.encode(next_vals)
    else:
        tmap = program.transition_map()
        tkey = (q, action, cond_tuple)
        if tkey not in tmap:
            raise KeyError(f"Missing transition {tkey} in {program.program_id}")
        q_next = tmap[tkey]
        ops += 1

    if ledger is not None:
        ledger.per_tick_ops += ops

    return NodeStepResultV2(
        q_next=q_next,
        poles=z,
        stress=stress,
        public_fields=tuple(public_list),
        used_fixed_point_skip=False,
        compute_ops=ops,
    )


def _accumulate_slot_delivery_v2(
    slot_map: Mapping[str, PortSpec],
    accum: Dict[str, Any],
    slot_id: str,
    val: Any,
) -> None:
    if slot_id not in slot_map or val is ABSENT:
        return
    port = slot_map[slot_id]
    if port.kind == "bipolar":
        bip = val if isinstance(val, Bipolar) else (Bipolar(val, 0) if val >= 0 else Bipolar(0, -val))
        prev = accum.get(slot_id, BIPOLAR_ZERO)
        accum[slot_id] = prev.add(bip)
    else:
        if slot_id in accum:
            raise ValueError(f"Multiple values routed to scalar slot {slot_id!r}")
        accum[slot_id] = val


def _action_for_node(node_id: str, prog: NodeProgram, frame: ExternalFrameV2) -> str:
    if node_id in frame.actions:
        return frame.actions[node_id]
    if "*" in frame.actions:
        return frame.actions["*"]
    if len(prog.actions) == 1:
        return prog.actions[0]
    raise KeyError(f"Missing action for node {node_id!r}")


def _assemble_node_inputs_v2(
    node_id: str,
    prog: NodeProgram,
    external_frame: ExternalFrameV2,
    plan: ResolvedTransportPlan,
    cur_tick: int,
    buf_map: Mapping[str, InFlightPacket],
    current_zero_tick_public: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Collects ordinary external inputs + 1-tick channel packets + 0-tick messages with §1 deduplication."""
    slot_map = {p.port_id: p for p in prog.input_ports}
    accum: Dict[str, Any] = {}

    wired_scalar_slots: Set[str] = {
        fr.target_slot
        for ch in plan.channels
        if ch.destination == node_id
        for fr in ch.field_routes
        if fr.target_slot in slot_map and slot_map[fr.target_slot].kind == "scalar"
    }

    ext_in = external_frame.external_inputs.get(node_id, {})
    for sid, val in sorted(ext_in.items()):
        if sid in slot_map:
            if val is not ABSENT and not slot_map[sid].accepts_external:
                raise ValueError(f"External input forbidden on internal/principal-only slot {node_id}.{sid}")
            if val is not ABSENT and sid in wired_scalar_slots:
                raise ValueError(f"External scalar input forbidden on wired scalar slot {node_id}.{sid}")
            validate_external_input_value_v2(node_id, slot_map[sid], val)
            _accumulate_slot_delivery_v2(slot_map, accum, sid, val)

    # Deduplicate same `(source_id, output_field, delay, destination, target_slot)` across channels (§1)
    sampled_keys: Set[Tuple[str, str, int, str, str]] = set()
    for ch in plan.channels:
        if ch.destination != node_id:
            continue
        src_fields: Optional[Mapping[str, Any]] = None
        if ch.delay == 1:
            pkt = buf_map.get(ch.channel_id)
            if (
                pkt is not None
                and pkt.original_source == ch.source_id
                and pkt.destination == node_id
                and pkt.arrival_tick == cur_tick
            ):
                src_fields = pkt.field_dict()
        else:
            if ch.source_is_external:
                src_fields = external_frame.env_object_readings.get(ch.source_id)
            else:
                src_fields = current_zero_tick_public.get(ch.source_id)
        if src_fields is None:
            continue
        for fr in ch.field_routes:
            rk = (ch.source_id, fr.output_field, ch.delay, node_id, fr.target_slot)
            if rk in sampled_keys:
                continue  # §1: reuse once, never double-add!
            if fr.output_field in src_fields:
                sampled_keys.add(rk)
                _accumulate_slot_delivery_v2(slot_map, accum, fr.target_slot, src_fields[fr.output_field])

    return accum


def step_graph(
    gp: GraphProgramV2,
    snapshot: LiveSnapshotV2,
    external_frame: ExternalFrameV2,
    *,
    ledger: Optional[MutableResourceLedgerV2] = None,
) -> GraphStepResultV2:
    """Section 3 single network clock step driven by actual resolved data dependencies."""
    if snapshot.graph_version != gp.graph_version:
        raise ValueError(f"Snapshot version {snapshot.graph_version} != GraphProgramV2 version {gp.graph_version}")

    cur_buckets = snapshot.bucket_map()
    focus_map = snapshot.focus_map()
    node_set = set(gp.node_ids())
    if set(cur_buckets.keys()) != node_set or set(focus_map.keys()) != node_set:
        raise ValueError("LiveSnapshotV2 keys mismatch GraphProgramV2 node_ids")

    plan, err = resolve_transport_plan(gp, focus_map)
    if err is not None or plan is None:
        raise ValueError(f"Invalid transport plan: {err}")

    rec_map = gp.receiver_map()
    buf_map = snapshot.buffer_map()
    cur_tick = snapshot.tick_idx

    staged_buckets: Dict[str, int] = {}
    current_zero_tick_public: Dict[str, Dict[str, Any]] = {}
    node_obs: Dict[str, NodeObservationV2] = {}
    deliveries: List[DeliveredMessageV2] = []
    next_bufs: Dict[str, InFlightPacket] = {}
    total_ops = 0

    # Deliver any delay==1 packets destined for external receivers arriving on `cur_tick`
    for ch in plan.channels:
        if ch.delay == 1 and ch.dest_is_external:
            pkt = buf_map.get(ch.channel_id)
            if (
                pkt is not None
                and pkt.original_source == ch.source_id
                and pkt.destination == ch.destination
                and pkt.arrival_tick == cur_tick
                and pkt.fields is not None
            ):
                fmap = gp.node_program(ch.source_id).output_field_map() if ch.source_id in node_set else {}
                bits = sum(fmap[fr.output_field].bit_width for fr in ch.field_routes if fr.output_field in fmap)
                fdict = dict(pkt.fields)
                d_fields = tuple((fr.target_slot, fdict[fr.output_field]) for fr in ch.field_routes if fr.output_field in fdict)
                dmsg = DeliveredMessageV2(
                    channel_id=ch.channel_id,
                    contract_kind=ch.contract_kind,
                    sender_id=ch.source_id,
                    receiver_id=ch.destination,
                    delay=1,
                    fields=d_fields,
                    bit_width_total=bits,
                )
                deliveries.append(dmsg)
                if ledger is not None:
                    if ch.contract_kind == "authorized_action":
                        ledger.action_transfers += 1
                        ledger.action_bits += bits
                    else:
                        ledger.cross_edge_transfers += 1
                        ledger.cross_edge_bits += bits

    # Evaluate acyclic producers once & zero-tick cycle components up to convergence
    for unit in plan.schedule:
        if isinstance(unit, str):
            nid = unit
            prog = gp.node_program(nid)
            q_b = cur_buckets[nid]
            act = _action_for_node(nid, prog, external_frame)
            in_dict = _assemble_node_inputs_v2(
                nid, prog, external_frame, plan, cur_tick, buf_map, current_zero_tick_public
            )
            res = step_node(prog, q_b, act, in_dict, ledger=ledger, timed_events=external_frame.timed_events)
            total_ops += res.compute_ops
            staged_buckets[nid] = res.q_next
            current_zero_tick_public[nid] = dict(res.public_fields)
            node_obs[nid] = NodeObservationV2(
                node_id=nid,
                principal_target=focus_map[nid],
                q_before=q_b,
                q_next=res.q_next,
                poles=res.poles,
                stress=res.stress,
                public_fields=res.public_fields,
                used_fixed_point_skip=res.used_fixed_point_skip,
            )
        else:
            cyc: CertifiedZeroTickCycle = unit
            init_map = {cid: dict(pl) for cid, pl in cyc.init_edge_values}
            # Seed internal zero-tick channels inside SCC from cert init_edge_values
            for ch in plan.channels:
                if ch.delay == 0 and ch.source_id in cyc.member_nodes and ch.destination in cyc.member_nodes:
                    init_f = init_map.get(ch.channel_id)
                    if init_f is not None:
                        current_zero_tick_public[ch.source_id] = dict(init_f)
            converged = False
            last_res: Dict[str, NodeStepResultV2] = {}
            for _sub in range(cyc.max_substeps):
                prev_pub = {nid: current_zero_tick_public.get(nid, {}) for nid in cyc.member_nodes}
                for nid in cyc.eval_order:
                    prog = gp.node_program(nid)
                    act = _action_for_node(nid, prog, external_frame)
                    in_dict = _assemble_node_inputs_v2(
                        nid, prog, external_frame, plan, cur_tick, buf_map, current_zero_tick_public
                    )
                    res = step_node(
                        prog, cur_buckets[nid], act, in_dict, ledger=ledger, timed_events=external_frame.timed_events
                    )
                    total_ops += res.compute_ops
                    last_res[nid] = res
                    current_zero_tick_public[nid] = dict(res.public_fields)
                cur_pub = {nid: current_zero_tick_public.get(nid, {}) for nid in cyc.member_nodes}
                if cur_pub == prev_pub:
                    converged = True
                    break
            if not converged:
                raise RuntimeError(f"Zero-tick cycle {cyc.component_id!r} failed to converge in {cyc.max_substeps} substeps")
            for nid in cyc.member_nodes:
                res = last_res[nid]
                staged_buckets[nid] = res.q_next
                node_obs[nid] = NodeObservationV2(
                    node_id=nid,
                    principal_target=focus_map[nid],
                    q_before=cur_buckets[nid],
                    q_next=res.q_next,
                    poles=res.poles,
                    stress=res.stress,
                    public_fields=res.public_fields,
                    used_fixed_point_skip=res.used_fixed_point_skip,
                )

    # Emit/latch point-to-point channel transfers & bill each destination edge once
    rec_accum: Dict[str, Tuple[Dict[str, PortSpec], Dict[str, Any]]] = {
        rid: ({p.port_id: p for p in r.ports}, {}) for rid, r in rec_map.items()
    }
    for ch in plan.channels:
        if ch.source_is_external:
            src_pub = external_frame.env_object_readings.get(ch.source_id, {})
            fmap: Dict[str, Any] = {}
        else:
            src_pub = current_zero_tick_public.get(ch.source_id, {})
            fmap = gp.node_program(ch.source_id).output_field_map()

        out_payload = tuple((fr.output_field, src_pub[fr.output_field]) for fr in ch.field_routes if fr.output_field in src_pub)
        bits = sum(fmap[fr.output_field].bit_width if fr.output_field in fmap else 16 for fr in ch.field_routes if fr.output_field in src_pub)

        if ch.delay == 0:
            if ch.dest_is_external:
                slot_map_r, accum_r = rec_accum[ch.destination]
                d_fields = []
                for fr in ch.field_routes:
                    if fr.output_field in src_pub:
                        d_fields.append((fr.target_slot, src_pub[fr.output_field]))
                        _accumulate_slot_delivery_v2(slot_map_r, accum_r, fr.target_slot, src_pub[fr.output_field])
                deliveries.append(
                    DeliveredMessageV2(
                        channel_id=ch.channel_id,
                        contract_kind=ch.contract_kind,
                        sender_id=ch.source_id,
                        receiver_id=ch.destination,
                        delay=0,
                        fields=tuple(d_fields),
                        bit_width_total=bits,
                    )
                )
            elif ledger is not None:
                # Internal delay==0 point-to-point delivery already read by consumer; bill once per destination!
                pass
            if ledger is not None and out_payload:
                if ch.contract_kind == "authorized_action":
                    ledger.action_transfers += 1
                    ledger.action_bits += bits
                else:
                    ledger.cross_edge_transfers += 1
                    ledger.cross_edge_bits += bits
        else:
            # Delay==1: latch into channel_buffers keyed by channel_id; also count internal arriving packets consumed this tick
            next_bufs[ch.channel_id] = InFlightPacket(
                channel_id=ch.channel_id,
                original_source=ch.source_id,
                destination=ch.destination,
                emitted_version=gp.graph_version,
                arrival_tick=cur_tick + 1,
                fields=out_payload if out_payload else None,
            )
            if ledger is not None and not ch.dest_is_external:
                pkt_in = buf_map.get(ch.channel_id)
                if pkt_in is not None and pkt_in.original_source == ch.source_id and pkt_in.arrival_tick == cur_tick:
                    in_bits = sum(fmap[fr.output_field].bit_width if fr.output_field in fmap else 16 for fr in ch.field_routes)
                    if ch.contract_kind == "authorized_action":
                        ledger.action_transfers += 1
                        ledger.action_bits += in_bits
                    else:
                        ledger.cross_edge_transfers += 1
                        ledger.cross_edge_bits += in_bits

    # Also apply any external delayed arrivals already unpacked above into receiver accumulators
    for dm in deliveries:
        if dm.delay == 1 and dm.receiver_id in rec_accum:
            slot_map_r, accum_r = rec_accum[dm.receiver_id]
            for sid, val in dm.fields:
                _accumulate_slot_delivery_v2(slot_map_r, accum_r, sid, val)

    # Check post-confluence receiver stress & pole caps
    rec_obs: List[ReceiverObservationV2] = []
    for rid, rec in sorted(rec_map.items()):
        if rec.is_registered_env_object and rid not in rec_accum:
            continue
        slot_map_r, accum_r = rec_accum[rid]
        sv_list: List[Tuple[str, Any]] = []
        ss_list: List[Tuple[str, int]] = []
        overloads: List[str] = []
        for p in rec.ports:
            raw_s = accum_r.get(p.port_id, ABSENT)
            if raw_s is ABSENT:
                if p.absent_behavior == "default_bipolar":
                    raw_s = p.default_bipolar
                elif p.absent_behavior == "zero" and p.kind == "bipolar":
                    raw_s = BIPOLAR_ZERO
            if isinstance(raw_s, Bipolar):
                st_s = raw_s.stress
                sv_list.append((p.port_id, raw_s))
                ss_list.append((p.port_id, st_s))
                if p.stress_cap is not None and st_s > p.stress_cap:
                    overloads.append(p.port_id)
                if p.max_pole_cap is not None and (raw_s.pos > p.max_pole_cap or raw_s.neg > p.max_pole_cap):
                    if p.port_id not in overloads:
                        overloads.append(p.port_id)
            else:
                sv_list.append((p.port_id, raw_s))
                ss_list.append((p.port_id, 0))
                if isinstance(raw_s, int) and not isinstance(raw_s, bool):
                    if not (p.min_val <= raw_s <= p.max_val):
                        overloads.append(p.port_id)
                    if p.max_pole_cap is not None and abs(raw_s) > p.max_pole_cap:
                        if p.port_id not in overloads:
                            overloads.append(p.port_id)
        rec_obs.append(
            ReceiverObservationV2(
                receiver_id=rid,
                slot_values=tuple(sv_list),
                slot_stresses=tuple(ss_list),
                overload_slots=tuple(sorted(overloads)),
            )
        )

    # Keep only un-arrived draining packets
    remaining_draining = tuple(p for p in snapshot.draining_packets if p.arrival_tick > cur_tick)

    next_snap = LiveSnapshotV2(
        graph_version=gp.graph_version,
        tick_idx=cur_tick + 1,
        live_step_seq=snapshot.live_step_seq + 1,
        node_buckets=tuple((nid, staged_buckets[nid]) for nid in sorted(node_set)),
        principal_focus=tuple((nid, focus_map[nid]) for nid in sorted(node_set)),
        channel_buffers=tuple(sorted(next_bufs.values(), key=lambda x: x.channel_id)),
        draining_packets=remaining_draining,
    )

    return GraphStepResultV2(
        snapshot_next=next_snap,
        deliveries=tuple(deliveries),
        node_observations=tuple(node_obs[nid] for nid in sorted(node_set)),
        receiver_observations=tuple(rec_obs),
        resolved_plan=plan,
        total_compute_ops=total_ops,
    )


def enumerate_legal_external_frames_v2(
    gp: GraphProgramV2,
    principal_focus: Mapping[str, Optional[str]],
    *,
    max_frames: int = 256,
) -> Tuple[List[ExternalFrameV2], bool]:
    """Shared legal external input/action/env-reading enumerator (testing ABSENT + endpoints)."""
    nids = list(gp.node_ids())
    act_sets = [list(gp.node_program(nid).actions) for nid in nids]
    wired_scalar: Set[Tuple[str, str]] = set()
    plan, _ = resolve_transport_plan(gp, principal_focus)
    if plan is not None:
        for ch in plan.channels:
            if not ch.dest_is_external:
                pmap = {p.port_id: p for p in gp.node_program(ch.destination).input_ports}
                for fr in ch.field_routes:
                    if fr.target_slot in pmap and pmap[fr.target_slot].kind == "scalar":
                        wired_scalar.add((ch.destination, fr.target_slot))

    ext_choices: List[Tuple[str, str, List[Any]]] = []
    all_exh = True
    for nid in nids:
        for p in gp.node_program(nid).input_ports:
            if not p.accepts_external or (nid, p.port_id) in wired_scalar:
                continue
            vals: List[Any] = []
            if p.optional:
                vals.append(ABSENT)
            if p.kind == "scalar":
                span = p.max_val - p.min_val + 1
                if span <= 8:
                    vals.extend(range(p.min_val, p.max_val + 1))
                else:
                    vals.extend(sorted({p.min_val, 0 if p.min_val <= 0 <= p.max_val else p.min_val, p.max_val}))
                    all_exh = False
            else:
                lo, hi = p.min_val, min(p.max_val, p.max_pole_cap if p.max_pole_cap is not None else p.max_val)
                if hi - lo <= 3:
                    for pos in range(lo, hi + 1):
                        for neg in range(lo, hi + 1):
                            vals.append(Bipolar(pos, neg))
                else:
                    vals.extend([Bipolar(lo, lo), Bipolar(hi, lo), Bipolar(lo, hi), Bipolar(hi, hi)])
                    all_exh = False
            ext_choices.append((nid, p.port_id, vals))

    # Registered env principal readings if any active channel reads one
    env_choices: List[Tuple[str, str, List[Any]]] = []
    if plan is not None:
        needed_env: Dict[str, Set[str]] = {}
        for ch in plan.channels:
            if ch.source_is_external:
                needed_env.setdefault(ch.source_id, set()).update(fr.output_field for fr in ch.field_routes)
        rec_map = gp.receiver_map()
        for eid, fset in sorted(needed_env.items()):
            rec = rec_map.get(eid)
            pmap_e = {p.port_id: p for p in rec.ports} if rec else {}
            for fn in sorted(fset):
                pspec = pmap_e.get(fn)
                if pspec is not None:
                    vals_e = [Bipolar(pspec.min_val, pspec.min_val), Bipolar(pspec.max_val, pspec.max_val)]
                    all_exh = False
                else:
                    vals_e = [Bipolar(0, 0), Bipolar(1, 0)]
                    all_exh = False
                env_choices.append((eid, fn, vals_e))

    frames: List[ExternalFrameV2] = []
    in_prod = list(itertools.product(*[x[2] for x in ext_choices])) if ext_choices else [()]
    env_prod = list(itertools.product(*[x[2] for x in env_choices])) if env_choices else [()]
    for ac in itertools.product(*act_sets):
        ad = dict(zip(nids, ac))
        for ic in in_prod:
            ext_in: Dict[str, Dict[str, Any]] = {}
            for (nid, pid, _), v in zip(ext_choices, ic):
                if v is not ABSENT:
                    ext_in.setdefault(nid, {})[pid] = v
            for ec in env_prod:
                env_r: Dict[str, Dict[str, Any]] = {}
                for (eid, fn, _), v in zip(env_choices, ec):
                    env_r.setdefault(eid, {})[fn] = v
                frames.append(ExternalFrameV2(actions=ad, external_inputs=ext_in, env_object_readings=env_r))
                if len(frames) >= max_frames:
                    return frames, False
    return frames, all_exh


def compute_post_confluence_slot_envelopes_v2(
    gp: GraphProgramV2,
    principal_focus: Mapping[str, Optional[str]],
) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """Computes conservative post-confluence net envelopes for each node slot & external receiver slot."""
    plan, _ = resolve_transport_plan(gp, principal_focus)
    node_set = set(gp.node_ids())
    node_max_b: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for nid in gp.node_ids():
        prog = gp.node_program(nid)
        max_pos_net = 0
        max_neg_net = 0
        for q in range(prog.num_buckets):
            pos_q = prog.bias[q].pos
            neg_q = prog.bias[q].neg
            for idx, p in enumerate(prog.input_ports):
                w = prog.weights[q][idx]
                hi = p.max_pole_cap if p.max_pole_cap is not None else p.max_val
                lo = p.min_val
                if p.kind == "scalar":
                    mag = max(abs(lo), abs(hi))
                    pos_q += (w.pos + w.neg) * mag
                    neg_q += (w.pos + w.neg) * mag
                else:
                    pos_q += (w.pos + w.neg) * hi
                    neg_q += (w.pos + w.neg) * hi
            max_pos_net = max(max_pos_net, pos_q)
            max_neg_net = max(max_neg_net, neg_q)
        node_max_b[nid] = {
            r.field_name: (-max_neg_net, max_pos_net) for r in prog.output_fields
        }

    envs: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for nid in gp.node_ids():
        envs[nid] = {}
        for p in gp.node_program(nid).input_ports:
            hi = p.max_pole_cap if p.max_pole_cap is not None else p.max_val
            lo = p.min_val if p.kind == "scalar" else -hi
            envs[nid][p.port_id] = (lo, hi)

    if plan is not None:
        for ch in plan.channels:
            if ch.dest_is_external or ch.source_id not in node_set:
                continue
            dest_map = envs.setdefault(ch.destination, {})
            for fr in ch.field_routes:
                s_lo, s_hi = node_max_b[ch.source_id].get(fr.output_field, (-128, 128))
                cur_lo, cur_hi = dest_map.get(fr.target_slot, (0, 0))
                dest_map[fr.target_slot] = (min(cur_lo, s_lo), max(cur_hi, s_hi))
    return envs
