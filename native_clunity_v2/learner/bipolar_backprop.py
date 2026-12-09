"""Pure-Integer Exact-Replay Bipolar Backpropagation Parameter Patch Engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from clunity_ref_v2.runtime import ResolvedChannel, _action_for_node, resolve_transport_plan, step_node
from clunity_ref_v2.types_and_algebra import (
    ABSENT,
    BIPOLAR_ZERO,
    Bipolar,
    DeliveredMessageV2,
    ExternalFrameV2,
    GraphProgramV2,
    InFlightPacket,
    LiveSnapshotV2,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    decode_payload_val,
    encode_payload_val,
)

from .frozen_spec import B_MAX, B_MIN, R1_MAX_COORD_ITERS, W_MAX, W_MIN, lcg_next
from .r1_local_fit import fit_r1_bucket, signed_to_bipolar

SCALE: int = 1024


def serialize_external_frame(frame: ExternalFrameV2) -> Dict[str, Any]:
    return {
        "actions": [[str(k), str(v)] for k, v in sorted(frame.actions.items())],
        "env_object_readings": [
            [str(eid), [[str(fk), encode_payload_val(fv)] for fk, fv in sorted(fmap.items())]]
            for eid, fmap in sorted(frame.env_object_readings.items())
        ],
        "external_inputs": [
            [str(nid), [[str(sid), encode_payload_val(sv)] for sid, sv in sorted(smap.items())]]
            for nid, smap in sorted(frame.external_inputs.items())
        ],
        "timed_events": [str(te) for te in frame.timed_events],
    }


def deserialize_external_frame(d: Mapping[str, Any]) -> ExternalFrameV2:
    acts = {str(k): str(v) for k, v in d.get("actions", ())}
    ext_in = {
        str(nid): {str(sid): decode_payload_val(sv) for sid, sv in smap}
        for nid, smap in d.get("external_inputs", ())
    }
    env_r = {
        str(eid): {str(fk): decode_payload_val(fv) for fk, fv in fmap}
        for eid, fmap in d.get("env_object_readings", ())
    }
    te = tuple(str(x) for x in d.get("timed_events", ()))
    return ExternalFrameV2(actions=acts, external_inputs=ext_in, env_object_readings=env_r, timed_events=te)


@dataclass(frozen=True)
class SlotContribution:
    source_kind: str  # "external_input" | "internal_node" | "env_object" | "initial_buffer"
    src_tick: int
    src_node: str
    src_field: str
    raw_value: Any
    is_scalar_to_bipolar: bool


@dataclass(frozen=True)
class NodeStepTape:
    tick_idx: int
    node_id: str
    q_before: int
    q_next: int
    action: str
    slot_raw_inputs: Tuple[Tuple[str, Any], ...]
    slot_bipolar_inputs: Tuple[Bipolar, ...]
    slot_sources: Tuple[Tuple[str, Tuple[SlotContribution, ...]], ...]
    poles: Bipolar
    stress: int
    public_fields: Tuple[Tuple[str, Any], ...]


@dataclass(frozen=True)
class ForwardTape:
    gp: GraphProgramV2
    init_snapshot: LiveSnapshotV2
    schedule: Tuple[str, ...]
    channels: Tuple[ResolvedChannel, ...]
    num_ticks: int
    node_steps: Mapping[Tuple[int, str], NodeStepTape]
    deliveries_by_tick: Tuple[Tuple[DeliveredMessageV2, ...], ...]
    delivery_sources: Mapping[Tuple[int, str, str], Tuple[SlotContribution, ...]]
    final_snapshot: LiveSnapshotV2


@dataclass(frozen=True)
class SupervisionTarget:
    tick_idx: int
    receiver_id: str
    field_name: str
    target_value: Any
    loss_weight: int = 1
    loss_kind: str = "sq"  # "sq" | "net_ge_margin" | "bipolar_sq" | "unit_scalar" | "unit_pos" | "unit_neg"


@dataclass(frozen=True)
class BackwardResult:
    grad_bias: Dict[Tuple[str, int], Tuple[int, int]]
    grad_weights: Dict[Tuple[str, int, int], Tuple[int, int]]
    grad_external_inputs: Dict[Tuple[int, str, str], Tuple[int, int]]
    total_loss: int
    exact_errors: int
    l1_error: int
    backward_ops: int


@dataclass(frozen=True)
class BackpropRevisionResult:
    candidate_gp: GraphProgramV2
    old_train_violations: int
    new_train_exact_errors: int
    new_train_l1_loss: int
    training_ops: int
    epochs_run: int
    restarts_run: int


def _to_bipolar_from_port(port: PortSpec, raw_val: Any) -> Bipolar:
    if raw_val is ABSENT:
        if port.absent_behavior == "default_bipolar":
            return port.default_bipolar
        if port.absent_behavior == "zero":
            return BIPOLAR_ZERO
        return BIPOLAR_ZERO
    if isinstance(raw_val, Bipolar):
        return raw_val
    v = int(raw_val)
    return Bipolar(v, 0) if v >= 0 else Bipolar(0, -v)


def _assemble_node_inputs_and_sources(
    node_id: str,
    prog: NodeProgram,
    frame: ExternalFrameV2,
    channels: Sequence[ResolvedChannel],
    cur_tick: int,
    buf_map: Mapping[str, InFlightPacket],
    buf_origin_tick: Mapping[str, int],
    current_zero_tick_public: Mapping[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, List[SlotContribution]]]:
    slot_map = {p.port_id: p for p in prog.input_ports}
    accum: Dict[str, Any] = {}
    sources: Dict[str, List[SlotContribution]] = {p.port_id: [] for p in prog.input_ports}

    def add_val(slot_id: str, val: Any, contrib: SlotContribution) -> None:
        if slot_id not in slot_map or val is ABSENT:
            return
        port = slot_map[slot_id]
        if port.kind == "bipolar":
            bip = val if isinstance(val, Bipolar) else (Bipolar(val, 0) if int(val) >= 0 else Bipolar(0, -int(val)))
            prev = accum.get(slot_id, BIPOLAR_ZERO)
            accum[slot_id] = prev.add(bip)
        else:
            if slot_id in accum:
                raise ValueError(f"Multiple values routed to scalar slot {slot_id!r}")
            accum[slot_id] = val
        sources[slot_id].append(contrib)

    ext_in = frame.external_inputs.get(node_id, {})
    for sid, val in sorted(ext_in.items()):
        if sid in slot_map and val is not ABSENT:
            is_s2b = (slot_map[sid].kind == "bipolar") and (not isinstance(val, Bipolar))
            add_val(
                sid,
                val,
                SlotContribution(
                    source_kind="external_input",
                    src_tick=cur_tick,
                    src_node=node_id,
                    src_field=sid,
                    raw_value=val,
                    is_scalar_to_bipolar=is_s2b,
                ),
            )

    sampled_keys: Set[Tuple[str, str, int, str, str]] = set()
    for ch in channels:
        if ch.destination != node_id:
            continue
        src_fields: Optional[Mapping[str, Any]] = None
        src_kind = "internal_node"
        src_t = cur_tick
        if ch.delay == 1:
            pkt = buf_map.get(ch.channel_id)
            if (
                pkt is not None
                and pkt.original_source == ch.source_id
                and pkt.destination == node_id
                and pkt.arrival_tick == cur_tick
            ):
                src_fields = pkt.field_dict()
                if ch.channel_id in buf_origin_tick:
                    src_kind = "env_object" if ch.source_is_external else "internal_node"
                    src_t = buf_origin_tick[ch.channel_id]
                else:
                    src_kind = "initial_buffer"
                    src_t = -1
        else:
            if ch.source_is_external:
                src_fields = frame.env_object_readings.get(ch.source_id)
                src_kind = "env_object"
                src_t = cur_tick
            else:
                src_fields = current_zero_tick_public.get(ch.source_id)
                src_kind = "internal_node"
                src_t = cur_tick

        if src_fields is None:
            continue

        for fr in ch.field_routes:
            rk = (ch.source_id, fr.output_field, ch.delay, node_id, fr.target_slot)
            if rk in sampled_keys:
                continue
            if fr.output_field in src_fields:
                sampled_keys.add(rk)
                val_f = src_fields[fr.output_field]
                if fr.target_slot in slot_map:
                    is_s2b = (slot_map[fr.target_slot].kind == "bipolar") and (not isinstance(val_f, Bipolar))
                    add_val(
                        fr.target_slot,
                        val_f,
                        SlotContribution(
                            source_kind=src_kind,
                            src_tick=src_t,
                            src_node=ch.source_id,
                            src_field=fr.output_field,
                            raw_value=val_f,
                            is_scalar_to_bipolar=is_s2b,
                        ),
                    )
    return accum, sources


def replay_graph_with_tape(
    gp: GraphProgramV2,
    init_snapshot: LiveSnapshotV2,
    frames: Sequence[ExternalFrameV2],
) -> ForwardTape:
    """Replays `step_graph` over `frames` using resolved transport plan and records exact adjoint sources."""
    focus_map = init_snapshot.focus_map()
    plan, err = resolve_transport_plan(gp, focus_map)
    if err is not None or plan is None:
        raise ValueError(f"Invalid transport plan: {err}")

    sched_nodes: List[str] = []
    for unit in plan.schedule:
        if not isinstance(unit, str):
            raise ValueError("UNSUPPORTED_ZERO_TICK_CYCLE")
        sched_nodes.append(unit)
    sched_tuple = tuple(sched_nodes)

    node_set = set(gp.node_ids())
    rec_map = gp.receiver_map()
    cur_snap = init_snapshot
    buf_origin_tick: Dict[str, int] = {}

    node_steps: Dict[Tuple[int, str], NodeStepTape] = {}
    deliveries_by_tick: List[Tuple[DeliveredMessageV2, ...]] = []
    delivery_sources: Dict[Tuple[int, str, str], List[SlotContribution]] = {}

    for t, frame in enumerate(frames):
        cur_buckets = cur_snap.bucket_map()
        buf_map = cur_snap.buffer_map()
        cur_tick = cur_snap.tick_idx

        staged_buckets: Dict[str, int] = {}
        current_zero_tick_public: Dict[str, Dict[str, Any]] = {}
        deliveries: List[DeliveredMessageV2] = []
        next_bufs: Dict[str, InFlightPacket] = {}
        next_origin_tick: Dict[str, int] = {}

        # Delay==1 arrivals to external receivers at cur_tick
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
                    deliveries.append(
                        DeliveredMessageV2(
                            channel_id=ch.channel_id,
                            contract_kind=ch.contract_kind,
                            sender_id=ch.source_id,
                            receiver_id=ch.destination,
                            delay=1,
                            fields=d_fields,
                            bit_width_total=bits,
                        )
                    )
                    src_kind = (
                        "initial_buffer"
                        if ch.channel_id not in buf_origin_tick
                        else ("env_object" if ch.source_is_external else "internal_node")
                    )
                    src_t = buf_origin_tick.get(ch.channel_id, -1)
                    rec_ports = {p.port_id: p for p in rec_map[ch.destination].ports} if ch.destination in rec_map else {}
                    for fr in ch.field_routes:
                        if fr.output_field in fdict:
                            rv = fdict[fr.output_field]
                            pk = rec_ports.get(fr.target_slot)
                            is_s2b = (pk is not None and pk.kind == "bipolar") and (not isinstance(rv, Bipolar))
                            delivery_sources.setdefault((t, ch.destination, fr.target_slot), []).append(
                                SlotContribution(src_kind, src_t, ch.source_id, fr.output_field, rv, is_s2b)
                            )

        # Evaluate acyclic schedule
        for nid in sched_tuple:
            prog = gp.node_program(nid)
            q_b = cur_buckets[nid]
            act = _action_for_node(nid, prog, frame)
            in_dict, slot_srcs = _assemble_node_inputs_and_sources(
                nid, prog, frame, plan.channels, cur_tick, buf_map, buf_origin_tick, current_zero_tick_public
            )
            res = step_node(prog, q_b, act, in_dict, timed_events=frame.timed_events)
            staged_buckets[nid] = res.q_next
            current_zero_tick_public[nid] = dict(res.public_fields)

            bip_inputs = tuple(
                _to_bipolar_from_port(port, in_dict.get(port.port_id, ABSENT))
                for port in prog.input_ports
            )
            raw_items = tuple((port.port_id, in_dict.get(port.port_id, ABSENT)) for port in prog.input_ports)
            src_items = tuple((port.port_id, tuple(slot_srcs[port.port_id])) for port in prog.input_ports)
            node_steps[(t, nid)] = NodeStepTape(
                tick_idx=t,
                node_id=nid,
                q_before=q_b,
                q_next=res.q_next,
                action=act,
                slot_raw_inputs=raw_items,
                slot_bipolar_inputs=bip_inputs,
                slot_sources=src_items,
                poles=res.poles,
                stress=res.stress,
                public_fields=res.public_fields,
            )

        # Emit/latch channel payloads
        for ch in plan.channels:
            if ch.source_is_external:
                src_pub = frame.env_object_readings.get(ch.source_id, {})
                fmap = {}
            else:
                src_pub = current_zero_tick_public.get(ch.source_id, {})
                fmap = gp.node_program(ch.source_id).output_field_map()
            out_payload = tuple((fr.output_field, src_pub[fr.output_field]) for fr in ch.field_routes if fr.output_field in src_pub)
            bits = sum(fmap[fr.output_field].bit_width if fr.output_field in fmap else 16 for fr in ch.field_routes if fr.output_field in src_pub)

            if ch.delay == 0:
                if ch.dest_is_external:
                    d_fields = tuple((fr.target_slot, src_pub[fr.output_field]) for fr in ch.field_routes if fr.output_field in src_pub)
                    deliveries.append(
                        DeliveredMessageV2(
                            channel_id=ch.channel_id,
                            contract_kind=ch.contract_kind,
                            sender_id=ch.source_id,
                            receiver_id=ch.destination,
                            delay=0,
                            fields=d_fields,
                            bit_width_total=bits,
                        )
                    )
                    src_kind = "env_object" if ch.source_is_external else "internal_node"
                    rec_ports = {p.port_id: p for p in rec_map[ch.destination].ports} if ch.destination in rec_map else {}
                    for fr in ch.field_routes:
                        if fr.output_field in src_pub:
                            rv = src_pub[fr.output_field]
                            pk = rec_ports.get(fr.target_slot)
                            is_s2b = (pk is not None and pk.kind == "bipolar") and (not isinstance(rv, Bipolar))
                            delivery_sources.setdefault((t, ch.destination, fr.target_slot), []).append(
                                SlotContribution(src_kind, t, ch.source_id, fr.output_field, rv, is_s2b)
                            )
            else:
                next_bufs[ch.channel_id] = InFlightPacket(
                    channel_id=ch.channel_id,
                    original_source=ch.source_id,
                    destination=ch.destination,
                    emitted_version=gp.graph_version,
                    arrival_tick=cur_tick + 1,
                    fields=out_payload if out_payload else None,
                )
                next_origin_tick[ch.channel_id] = t

        deliveries_by_tick.append(tuple(deliveries))
        remaining_draining = tuple(p for p in cur_snap.draining_packets if p.arrival_tick > cur_tick)
        cur_snap = LiveSnapshotV2(
            graph_version=gp.graph_version,
            tick_idx=cur_tick + 1,
            live_step_seq=cur_snap.live_step_seq + 1,
            node_buckets=tuple((nid, staged_buckets[nid]) for nid in sorted(node_set)),
            principal_focus=tuple((nid, focus_map[nid]) for nid in sorted(node_set)),
            channel_buffers=tuple(sorted(next_bufs.values(), key=lambda x: x.channel_id)),
            draining_packets=remaining_draining,
        )
        buf_origin_tick = next_origin_tick

    final_srcs = {k: tuple(v) for k, v in delivery_sources.items()}
    return ForwardTape(
        gp=gp,
        init_snapshot=init_snapshot,
        schedule=sched_tuple,
        channels=plan.channels,
        num_ticks=len(frames),
        node_steps=node_steps,
        deliveries_by_tick=tuple(deliveries_by_tick),
        delivery_sources=final_srcs,
        final_snapshot=cur_snap,
    )


def _rule_adjoint(rule: ProjectionRule, poles: Bipolar, grad_out: Any) -> Tuple[int, int]:
    op = rule.op
    if op == "bipolar":
        gp_o, gn_o = grad_out if isinstance(grad_out, tuple) else (grad_out.pos, grad_out.neg)
        return int(gp_o), int(gn_o)
    gs = int(grad_out)
    if gs == 0:
        return 0, 0
    if op == "net" or op == "net_ge":
        return gs, -gs
    if op == "pos":
        return gs, 0
    if op == "neg":
        return 0, gs
    if op == "linear_net":
        return rule.param_a * gs, -rule.param_a * gs
    p, n = poles.pos, poles.neg
    if op == "stress":
        if p < n:
            return gs, 0
        if n < p:
            return 0, gs
        return gs, gs
    if op == "relu_pos":
        if p > n:
            return gs, -gs
        if p < n:
            return 0, 0
        return (gs, -gs) if gs < 0 else (0, 0)
    if op == "abs_net":
        if p > n:
            return gs, -gs
        if p < n:
            return -gs, gs
        return (gs, -gs) if gs < 0 else (0, 0)
    return 0, 0


def _push_scalar_or_bipolar_to_field(
    grad_scalar_field: Dict[Tuple[int, str, str], int],
    grad_bipolar_field: Dict[Tuple[int, str, str], Tuple[int, int]],
    contrib: SlotContribution,
    gx_p: int,
    gx_n: int,
) -> None:
    if contrib.source_kind != "internal_node" or contrib.src_tick < 0:
        return
    key = (contrib.src_tick, contrib.src_node, contrib.src_field)
    if not contrib.is_scalar_to_bipolar and isinstance(contrib.raw_value, Bipolar):
        op, on = grad_bipolar_field.get(key, (0, 0))
        grad_bipolar_field[key] = (op + gx_p, on + gx_n)
        return
    # runtime.py:415 scalar -> Bipolar bridge
    val = int(contrib.raw_value)
    if val > 0:
        gs = gx_p
    elif val < 0:
        gs = -gx_n
    else:
        if gx_p < 0 and gx_p <= gx_n:
            gs = gx_p
        elif gx_n < 0:
            gs = -gx_n
        else:
            gs = 0
    if gs != 0:
        grad_scalar_field[key] = grad_scalar_field.get(key, 0) + gs


def backward_graph_tape(
    tape: ForwardTape,
    targets: Sequence[SupervisionTarget],
) -> BackwardResult:
    """Exact pure-integer reverse-mode differentiation along resolved `ForwardTape` dependencies."""
    grad_scalar_field: Dict[Tuple[int, str, str], int] = {}
    grad_bipolar_field: Dict[Tuple[int, str, str], Tuple[int, int]] = {}
    grad_bias: Dict[Tuple[str, int], Tuple[int, int]] = {}
    grad_weights: Dict[Tuple[str, int, int], Tuple[int, int]] = {}
    grad_ext: Dict[Tuple[int, str, str], Tuple[int, int]] = {}

    total_loss = 0
    exact_errors = 0
    l1_error = 0
    bops = 0

    for targ in targets:
        t = targ.tick_idx
        contribs = tape.delivery_sources.get((t, targ.receiver_id, targ.field_name), ())
        pred_val: Any = None
        for dm in tape.deliveries_by_tick[t]:
            if dm.receiver_id == targ.receiver_id:
                fmap = dm.field_dict()
                if targ.field_name in fmap:
                    pred_val = fmap[targ.field_name]
                    break
        bops += 1
        w = int(targ.loss_weight)

        if targ.loss_kind in ("unit_scalar", "unit_pos", "unit_neg"):
            gx_p = 1 if targ.loss_kind in ("unit_scalar", "unit_pos") else 0
            gx_n = 1 if targ.loss_kind == "unit_neg" else 0
            for c in contribs:
                if targ.loss_kind == "unit_scalar" and isinstance(c.raw_value, int) and not isinstance(c.raw_value, bool):
                    if c.source_kind == "internal_node" and c.src_tick >= 0:
                        k = (c.src_tick, c.src_node, c.src_field)
                        grad_scalar_field[k] = grad_scalar_field.get(k, 0) + w
                else:
                    _push_scalar_or_bipolar_to_field(grad_scalar_field, grad_bipolar_field, c, w * gx_p, w * gx_n)
            continue

        if targ.loss_kind == "bipolar_sq":
            t_bip = targ.target_value if isinstance(targ.target_value, Bipolar) else Bipolar(int(targ.target_value[0]), int(targ.target_value[1]))
            p_bip = pred_val if isinstance(pred_val, Bipolar) else BIPOLAR_ZERO
            dp = p_bip.pos - t_bip.pos
            dn = p_bip.neg - t_bip.neg
            total_loss += w * (dp * dp + dn * dn)
            l1_error += abs(dp) + abs(dn)
            if dp != 0 or dn != 0:
                exact_errors += 1
            for c in contribs:
                _push_scalar_or_bipolar_to_field(grad_scalar_field, grad_bipolar_field, c, w * dp, w * dn)
            continue

        pred_i = int(pred_val) if pred_val is not None else 0
        targ_i = int(targ.target_value)
        if targ.loss_kind == "net_ge_margin":
            # Expects single internal net_ge producer; falls back smoothly if needed
            if pred_i != targ_i:
                exact_errors += 1
            for c in contribs:
                if c.source_kind == "internal_node" and c.src_tick >= 0:
                    st = tape.node_steps[(c.src_tick, c.src_node)]
                    rule = tape.gp.node_program(c.src_node).output_field_map()[c.src_field]
                    m = st.poles.net - rule.param_a
                    if targ_i >= 1 and m < 0:
                        viol = -m
                        total_loss += w * viol * viol
                        l1_error += viol
                        k = (c.src_tick, c.src_node, c.src_field)
                        grad_scalar_field[k] = grad_scalar_field.get(k, 0) - w * viol
                    elif targ_i == 0 and m >= 0:
                        viol = m + 1
                        total_loss += w * viol * viol
                        l1_error += viol
                        k = (c.src_tick, c.src_node, c.src_field)
                        grad_scalar_field[k] = grad_scalar_field.get(k, 0) + w * viol
            continue

        # Default "sq" scalar loss: 0.5 * w * (pred - target)^2 represented as unhalved w * diff^2, grad = w * diff
        diff = pred_i - targ_i
        total_loss += w * diff * diff
        l1_error += abs(diff)
        if diff != 0:
            exact_errors += 1
        g_s = w * diff
        if g_s != 0:
            for c in contribs:
                if c.source_kind != "internal_node" or c.src_tick < 0:
                    continue
                if c.is_scalar_to_bipolar:
                    _push_scalar_or_bipolar_to_field(grad_scalar_field, grad_bipolar_field, c, g_s, 0)
                else:
                    k = (c.src_tick, c.src_node, c.src_field)
                    grad_scalar_field[k] = grad_scalar_field.get(k, 0) + g_s

    rev_sched = tuple(reversed(tape.schedule))
    for t in range(tape.num_ticks - 1, -1, -1):
        for nid in rev_sched:
            st = tape.node_steps[(t, nid)]
            prog = tape.gp.node_program(nid)
            grad_bias.setdefault((nid, st.q_before), (0, 0))
            for idx in range(len(prog.input_ports)):
                grad_weights.setdefault((nid, st.q_before, idx), (0, 0))
            for c_list_idx, (pid_s, slot_contribs) in enumerate(st.slot_sources):
                for c in slot_contribs:
                    if c.source_kind == "external_input":
                        grad_ext.setdefault((t, nid, pid_s), (0, 0))
            g_P = 0
            g_N = 0
            for rule in prog.output_fields:
                key_f = (t, nid, rule.field_name)
                if rule.result_kind == "bipolar":
                    gf = grad_bipolar_field.get(key_f)
                    if gf is not None and (gf[0] != 0 or gf[1] != 0):
                        dp, dn = _rule_adjoint(rule, st.poles, gf)
                        g_P += dp
                        g_N += dn
                        bops += 2
                else:
                    gs = grad_scalar_field.get(key_f, 0)
                    if gs != 0:
                        dp, dn = _rule_adjoint(rule, st.poles, gs)
                        g_P += dp
                        g_N += dn
                        bops += 2

            if g_P == 0 and g_N == 0:
                continue

            bk = (nid, st.q_before)
            bp_g, bn_g = grad_bias.get(bk, (0, 0))
            grad_bias[bk] = (bp_g + g_P, bn_g + g_N)
            bops += 1

            w_row = prog.weights[st.q_before]
            for idx, port in enumerate(prog.input_ports):
                x_b = st.slot_bipolar_inputs[idx]
                w_b = w_row[idx]
                p, n = x_b.pos, x_b.neg
                a, b = w_b.pos, w_b.neg
                gw_p = p * g_P + n * g_N
                gw_n = n * g_P + p * g_N
                wk = (nid, st.q_before, idx)
                owp, own = grad_weights.get(wk, (0, 0))
                grad_weights[wk] = (owp + gw_p, own + gw_n)

                gx_p = a * g_P + b * g_N
                gx_n = b * g_P + a * g_N
                bops += 4
                if gx_p == 0 and gx_n == 0:
                    continue

                slot_contribs = st.slot_sources[idx][1]
                for c in slot_contribs:
                    if c.source_kind == "external_input":
                        ek = (t, nid, port.port_id)
                        oxp, oxn = grad_ext.get(ek, (0, 0))
                        grad_ext[ek] = (oxp + gx_p, oxn + gx_n)
                    elif c.source_kind == "internal_node":
                        _push_scalar_or_bipolar_to_field(grad_scalar_field, grad_bipolar_field, c, gx_p, gx_n)

    return BackwardResult(
        grad_bias=grad_bias,
        grad_weights=grad_weights,
        grad_external_inputs=grad_ext,
        total_loss=total_loss,
        exact_errors=exact_errors,
        l1_error=l1_error,
        backward_ops=bops,
    )


def _round_div(val: int, denom: int) -> int:
    if val >= 0:
        return (val + denom // 2) // denom
    return -((-val + denom // 2) // denom)


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def _build_patched_gp(
    gp0: GraphProgramV2,
    trainable_nodes: Sequence[str],
    bias_map: Mapping[Tuple[str, int], Tuple[int, int]],
    weights_map: Mapping[Tuple[str, int, int], Tuple[int, int]],
    new_version: int,
) -> GraphProgramV2:
    tset = set(trainable_nodes)
    new_progs: Dict[str, NodeProgram] = {}
    new_node_to_prog: List[Tuple[str, str]] = []
    for nid in gp0.node_ids():
        orig_p = gp0.node_program(nid)
        if nid not in tset:
            new_progs[orig_p.program_id] = orig_p
            new_node_to_prog.append((nid, orig_p.program_id))
            continue
        pid = orig_p.program_id
        biases = tuple(
            Bipolar(int(bias_map[(nid, q)][0]), int(bias_map[(nid, q)][1]))
            for q in range(orig_p.num_buckets)
        )
        w_rows = tuple(
            tuple(
                Bipolar(int(weights_map[(nid, q, j)][0]), int(weights_map[(nid, q, j)][1]))
                for j in range(len(orig_p.input_ports))
            )
            for q in range(orig_p.num_buckets)
        )
        new_progs[pid] = NodeProgram(
            program_id=pid,
            version=new_version,
            num_buckets=orig_p.num_buckets,
            capacity_limit=orig_p.capacity_limit,
            init_bucket=orig_p.init_bucket,
            actions=orig_p.actions,
            input_ports=orig_p.input_ports,
            bias=biases,
            weights=w_rows,
            input_conds=orig_p.input_conds,
            transitions=orig_p.transitions,
            output_fields=orig_p.output_fields,
            factored_transition=orig_p.factored_transition,
            fixed_point_certs=(),
        )
        new_node_to_prog.append((nid, pid))
    return GraphProgramV2(
        format_version=gp0.format_version,
        graph_version=new_version,
        programs=tuple(new_progs.values()),
        node_to_program=tuple(new_node_to_prog),
        candidate_relations=gp0.candidate_relations,
        delivery_contracts=gp0.delivery_contracts,
        receivers=gp0.receivers,
    )


def _eval_discrete_gp(
    gp: GraphProgramV2,
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
    *,
    use_old_supervision: bool,
) -> Tuple[int, int, int, int, int]:
    """Evaluates discrete candidate gp via exact `replay_graph_with_tape`, returning `(old_viol, new_errs, new_l1, norm1, ops)`."""
    old_viol = 0
    old_l1 = 0
    new_errs = 0
    new_l1 = 0
    ops = 0
    for snap0, frames, new_targs, old_targs in episodes:
        snap_v = LiveSnapshotV2(
            graph_version=gp.graph_version,
            tick_idx=snap0.tick_idx,
            live_step_seq=snap0.live_step_seq,
            node_buckets=snap0.node_buckets,
            principal_focus=snap0.principal_focus,
            channel_buffers=snap0.channel_buffers,
            draining_packets=snap0.draining_packets,
        )
        tape = replay_graph_with_tape(gp, snap_v, frames)
        ops += tape.num_ticks * len(tape.schedule)
        if old_targs:
            b_old = backward_graph_tape(tape, old_targs)
            old_viol += b_old.exact_errors
            old_l1 += b_old.l1_error
        b_new = backward_graph_tape(tape, new_targs)
        new_errs += b_new.exact_errors
        new_l1 += b_new.l1_error
    norm1 = 0
    for p in gp.programs:
        for b in p.bias:
            norm1 += b.pos + b.neg
        for row in p.weights:
            for w in row:
                norm1 += w.pos + w.neg
    eff_old = (old_viol + old_l1) if use_old_supervision else 0
    return eff_old, new_errs, new_l1, norm1, ops


def _extract_stress_sensitive_nodes(
    gp: GraphProgramV2,
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
) -> Set[str]:
    """Detects nodes whose outputs feed a stress/bipolar readout (directly or via downstream stress consumer)."""
    sensitive: Set[str] = set()
    for nid in gp.node_ids():
        p = gp.node_program(nid)
        if any(r.op in ("stress", "bipolar") for r in p.output_fields):
            sensitive.add(nid)
    if not episodes:
        return sensitive
    snap0 = episodes[0][0]
    plan, _ = resolve_transport_plan(gp, snap0.focus_map())
    if plan is None:
        return sensitive
    for ch in plan.channels:
        if not ch.source_is_external and not ch.dest_is_external:
            if ch.destination in sensitive:
                sensitive.add(ch.source_id)
    for rid, rec in gp.receiver_map().items():
        if any(rp.stress_cap is not None for rp in rec.ports):
            for ch in plan.channels:
                if ch.destination == rid and not ch.source_is_external:
                    sensitive.add(ch.source_id)
    return sensitive


def _shadow_forward_backward_epoch(
    gp_template: GraphProgramV2,
    trainable_set: Set[str],
    stress_sensitive: Set[str],
    shadow_bias: Dict[Tuple[str, int], List[int]],
    shadow_weights: Dict[Tuple[str, int, int], List[int]],
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
    *,
    use_old_supervision: bool,
    leaky_relu: bool = False,
) -> Tuple[Dict[Tuple[str, int], List[int]], Dict[Tuple[str, int, int], List[int]], int, int]:
    """Pure-integer fixed-point (`SCALE=1024`) forward & reverse-mode pass for multi-layer ReLU continuity."""
    focus_map = episodes[0][0].focus_map()
    plan, err = resolve_transport_plan(gp_template, focus_map)
    if err is not None or plan is None:
        raise ValueError(f"Invalid plan: {err}")
    sched = tuple(u for u in plan.schedule if isinstance(u, str))
    rec_map = gp_template.receiver_map()

    gb_acc: Dict[Tuple[str, int], List[int]] = {k: [0, 0] for k in shadow_bias}
    gw_acc: Dict[Tuple[str, int, int], List[int]] = {k: [0, 0] for k in shadow_weights}
    loss_s = 0
    ops = 0

    for snap0, frames, new_targs, old_targs in episodes:
        all_targs: List[Tuple[SupervisionTarget, int]] = [(tg, 1) for tg in new_targs]
        if use_old_supervision:
            all_targs.extend((tg, 2) for tg in old_targs)

        cur_buckets = snap0.bucket_map()
        buf_map: Dict[str, InFlightPacket] = dict(snap0.buffer_map())
        buf_origin_tick: Dict[str, int] = {}

        # Per (t, nid) stored poles (scaled * SCALE), inputs (scaled * SCALE), sources, bucket, outputs
        step_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        deliv_srcs: Dict[Tuple[int, str, str], List[SlotContribution]] = {}
        deliv_vals: Dict[Tuple[int, str, str], Any] = {}

        for t, frame in enumerate(frames):
            cur_tick = snap0.tick_idx + t
            next_buckets: Dict[str, int] = {}
            cur_pub: Dict[str, Dict[str, Any]] = {}
            next_bufs: Dict[str, InFlightPacket] = {}
            next_orig: Dict[str, int] = {}

            for ch in plan.channels:
                if ch.delay == 1 and ch.dest_is_external:
                    pkt = buf_map.get(ch.channel_id)
                    if pkt is not None and pkt.original_source == ch.source_id and pkt.destination == ch.destination and pkt.arrival_tick == cur_tick and pkt.fields is not None:
                        fdict = dict(pkt.fields)
                        src_kind = "initial_buffer" if ch.channel_id not in buf_origin_tick else "internal_node"
                        src_t = buf_origin_tick.get(ch.channel_id, -1)
                        rec_ports = {p.port_id: p for p in rec_map[ch.destination].ports} if ch.destination in rec_map else {}
                        for fr in ch.field_routes:
                            if fr.output_field in fdict:
                                rv = fdict[fr.output_field]
                                pk = rec_ports.get(fr.target_slot)
                                is_s2b = (pk is not None and pk.kind == "bipolar") and (not isinstance(rv, Bipolar))
                                deliv_srcs.setdefault((t, ch.destination, fr.target_slot), []).append(
                                    SlotContribution(src_kind, src_t, ch.source_id, fr.output_field, rv, is_s2b)
                                )
                                deliv_vals[(t, ch.destination, fr.target_slot)] = rv

            for nid in sched:
                prog = gp_template.node_program(nid)
                q_b = cur_buckets[nid]
                act = _action_for_node(nid, prog, frame)
                in_dict, slot_srcs = _assemble_node_inputs_and_sources(
                    nid, prog, frame, plan.channels, cur_tick, buf_map, buf_origin_tick, cur_pub
                )
                ops += 1 + len(prog.input_ports)

                if nid in trainable_set:
                    bp_s, bn_s = shadow_bias[(nid, q_b)]
                    w_list = [shadow_weights[(nid, q_b, j)] for j in range(len(prog.input_ports))]
                else:
                    bp_s, bn_s = prog.bias[q_b].pos * SCALE, prog.bias[q_b].neg * SCALE
                    w_list = [[prog.weights[q_b][j].pos * SCALE, prog.weights[q_b][j].neg * SCALE] for j in range(len(prog.input_ports))]

                z_p, z_n = bp_s, bn_s
                scaled_in: List[Tuple[int, int]] = []
                for j, port in enumerate(prog.input_ports):
                    rv = in_dict.get(port.port_id, ABSENT)
                    xp_s, xn_s = 0, 0
                    if rv is ABSENT:
                        if port.absent_behavior == "default_bipolar":
                            xp_s = port.default_bipolar.pos * SCALE
                            xn_s = port.default_bipolar.neg * SCALE
                    else:
                        for c in slot_srcs[port.port_id]:
                            mult = 1 if c.source_kind == "internal_node" else SCALE
                            if isinstance(c.raw_value, Bipolar):
                                xp_s += c.raw_value.pos * mult
                                xn_s += c.raw_value.neg * mult
                            else:
                                v_i = int(c.raw_value)
                                if v_i >= 0:
                                    xp_s += v_i * mult
                                else:
                                    xn_s += (-v_i) * mult
                    scaled_in.append((xp_s, xn_s))
                    ap_s, an_s = w_list[j]
                    z_p += (ap_s * xp_s + an_s * xn_s) // SCALE
                    z_n += (ap_s * xn_s + an_s * xp_s) // SCALE

                # Compute scaled public outputs & exact next bucket from rounded node step
                pub_map: Dict[str, Any] = {}
                for rule in prog.output_fields:
                    op = rule.op
                    if op == "bipolar":
                        pub_map[rule.field_name] = Bipolar(z_p, z_n)
                    elif op == "net" or op == "net_ge":
                        pub_map[rule.field_name] = z_p - z_n
                    elif op == "pos":
                        pub_map[rule.field_name] = z_p
                    elif op == "neg":
                        pub_map[rule.field_name] = z_n
                    elif op == "linear_net":
                        pub_map[rule.field_name] = rule.param_a * (z_p - z_n) + rule.param_b * SCALE
                    elif op == "stress":
                        pub_map[rule.field_name] = z_p if z_p <= z_n else z_n
                    elif op == "relu_pos":
                        net_s = z_p - z_n
                        if net_s >= 0:
                            pub_map[rule.field_name] = net_s
                        elif leaky_relu:
                            pub_map[rule.field_name] = -((-net_s) // 16)
                        else:
                            pub_map[rule.field_name] = 0
                    elif op == "abs_net":
                        st_v = z_p if z_p <= z_n else z_n
                        pub_map[rule.field_name] = z_p + z_n - 2 * st_v
                    else:
                        pub_map[rule.field_name] = int(rule.evaluate(Bipolar(max(0, z_p // SCALE), max(0, z_n // SCALE)))) * SCALE

                # Transition follows discrete rounded state
                if prog.factored_transition is not None:
                    next_buckets[nid] = prog.factored_transition.next_bucket(q_b, act, (), (), {}, ())
                elif prog.transitions:
                    tmap = prog.transition_map()
                    next_buckets[nid] = tmap.get((q_b, act, ()), q_b)
                else:
                    next_buckets[nid] = q_b

                cur_pub[nid] = pub_map
                step_cache[(t, nid)] = {
                    "q_before": q_b,
                    "scaled_in": scaled_in,
                    "slot_sources": tuple((p.port_id, tuple(slot_srcs[p.port_id])) for p in prog.input_ports),
                    "z_p": z_p,
                    "z_n": z_n,
                }

            for ch in plan.channels:
                src_pub = frame.env_object_readings.get(ch.source_id, {}) if ch.source_is_external else cur_pub.get(ch.source_id, {})
                out_payload = tuple((fr.output_field, src_pub[fr.output_field]) for fr in ch.field_routes if fr.output_field in src_pub)
                if ch.delay == 0 and ch.dest_is_external:
                    src_kind = "env_object" if ch.source_is_external else "internal_node"
                    rec_ports = {p.port_id: p for p in rec_map[ch.destination].ports} if ch.destination in rec_map else {}
                    for fr in ch.field_routes:
                        if fr.output_field in src_pub:
                            rv = src_pub[fr.output_field]
                            pk = rec_ports.get(fr.target_slot)
                            is_s2b = (pk is not None and pk.kind == "bipolar") and (not isinstance(rv, Bipolar))
                            if isinstance(rv, Bipolar):
                                rv_s = rv if src_kind == "internal_node" else Bipolar(rv.pos * SCALE, rv.neg * SCALE)
                            else:
                                rv_s = int(rv) if src_kind == "internal_node" else int(rv) * SCALE
                            deliv_srcs.setdefault((t, ch.destination, fr.target_slot), []).append(
                                SlotContribution(src_kind, t, ch.source_id, fr.output_field, rv_s, is_s2b)
                            )
                            deliv_vals[(t, ch.destination, fr.target_slot)] = rv_s
                elif ch.delay == 1:
                    next_bufs[ch.channel_id] = InFlightPacket(
                        channel_id=ch.channel_id,
                        original_source=ch.source_id,
                        destination=ch.destination,
                        emitted_version=gp_template.graph_version,
                        arrival_tick=cur_tick + 1,
                        fields=out_payload if out_payload else None,
                    )
                    next_orig[ch.channel_id] = t
            cur_buckets = next_buckets
            buf_map = next_bufs
            buf_origin_tick = next_orig

        # Scaled backward pass
        g_sf: Dict[Tuple[int, str, str], int] = {}
        g_bf: Dict[Tuple[int, str, str], Tuple[int, int]] = {}
        for tg, w_mult in all_targs:
            t = tg.tick_idx
            contribs = deliv_srcs.get((t, tg.receiver_id, tg.field_name), ())
            pred_s = deliv_vals.get((t, tg.receiver_id, tg.field_name), 0)
            wt = int(tg.loss_weight) * w_mult
            if tg.loss_kind == "bipolar_sq":
                tb = tg.target_value if isinstance(tg.target_value, Bipolar) else Bipolar(int(tg.target_value[0]), int(tg.target_value[1]))
                pb = pred_s if isinstance(pred_s, Bipolar) else BIPOLAR_ZERO
                dp = (pb.pos - tb.pos * SCALE)
                dn = (pb.neg - tb.neg * SCALE)
                loss_s += wt * ((dp * dp + dn * dn) // SCALE)
                for c in contribs:
                    _push_scalar_or_bipolar_to_field(g_sf, g_bf, c, wt * dp, wt * dn)
            elif tg.loss_kind == "net_ge_margin":
                t_i = int(tg.target_value)
                for c in contribs:
                    if c.source_kind == "internal_node" and c.src_tick >= 0:
                        st_c = step_cache[(c.src_tick, c.src_node)]
                        rule_c = gp_template.node_program(c.src_node).output_field_map()[c.src_field]
                        m_s = (st_c["z_p"] - st_c["z_n"]) - rule_c.param_a * SCALE
                        if t_i >= 1 and m_s < 0:
                            viol_s = -m_s
                            loss_s += wt * ((viol_s * viol_s) // SCALE)
                            k = (c.src_tick, c.src_node, c.src_field)
                            g_sf[k] = g_sf.get(k, 0) - wt * viol_s
                        elif t_i == 0 and m_s >= 0:
                            viol_s = m_s + (SCALE // 2)
                            loss_s += wt * ((viol_s * viol_s) // SCALE)
                            k = (c.src_tick, c.src_node, c.src_field)
                            g_sf[k] = g_sf.get(k, 0) + wt * viol_s
            else:
                diff_s = int(pred_s) - int(tg.target_value) * SCALE
                loss_s += wt * ((diff_s * diff_s) // SCALE)
                gs = wt * diff_s
                if gs != 0:
                    for c in contribs:
                        if c.source_kind != "internal_node" or c.src_tick < 0:
                            continue
                        if c.is_scalar_to_bipolar:
                            _push_scalar_or_bipolar_to_field(g_sf, g_bf, c, gs, 0)
                        else:
                            k = (c.src_tick, c.src_node, c.src_field)
                            g_sf[k] = g_sf.get(k, 0) + gs

        rev_sched = tuple(reversed(sched))
        for t in range(len(frames) - 1, -1, -1):
            for nid in rev_sched:
                sc = step_cache[(t, nid)]
                prog = gp_template.node_program(nid)
                poles_s = Bipolar(max(0, sc["z_p"]), max(0, sc["z_n"]))
                g_P = 0
                g_N = 0
                for rule in prog.output_fields:
                    kf = (t, nid, rule.field_name)
                    if rule.result_kind == "bipolar":
                        gf = g_bf.get(kf)
                        if gf is not None:
                            dp, dn = _rule_adjoint(rule, poles_s, gf)
                            g_P += dp
                            g_N += dn
                    else:
                        gs = g_sf.get(kf, 0)
                        if gs != 0:
                            if rule.op == "relu_pos" and leaky_relu and poles_s.pos < poles_s.neg:
                                g_leak = gs // 16 if gs >= 0 else -((-gs) // 16)
                                dp, dn = g_leak, -g_leak
                            else:
                                dp, dn = _rule_adjoint(rule, poles_s, gs)
                            g_P += dp
                            g_N += dn
                if g_P == 0 and g_N == 0:
                    continue
                q_b = sc["q_before"]
                if nid in trainable_set:
                    gb = gb_acc[(nid, q_b)]
                    gb[0] += g_P
                    gb[1] += g_N
                    w_list = [shadow_weights[(nid, q_b, j)] for j in range(len(prog.input_ports))]
                else:
                    w_list = [[prog.weights[q_b][j].pos * SCALE, prog.weights[q_b][j].neg * SCALE] for j in range(len(prog.input_ports))]

                for j, _port in enumerate(prog.input_ports):
                    xp_s, xn_s = sc["scaled_in"][j]
                    ap_s, an_s = w_list[j]
                    if nid in trainable_set:
                        gw = gw_acc[(nid, q_b, j)]
                        gw[0] += (xp_s * g_P + xn_s * g_N) // SCALE
                        gw[1] += (xn_s * g_P + xp_s * g_N) // SCALE
                    gxp = (ap_s * g_P + an_s * g_N) // SCALE
                    gxn = (an_s * g_P + ap_s * g_N) // SCALE
                    if gxp != 0 or gxn != 0:
                        for c in sc["slot_sources"][j][1]:
                            if c.source_kind == "internal_node":
                                _push_scalar_or_bipolar_to_field(g_sf, g_bf, c, gxp, gxn)

    return gb_acc, gw_acc, loss_s, ops


def revise_parameters_backprop(
    gp0: GraphProgramV2,
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
    *,
    trainable_nodes: Sequence[str],
    use_old_supervision: bool = True,
    max_param: int = 8,
    n_epochs: int = 120,
    n_restarts: int = 4,
    learner_seed: int = 1,
    allow_local_polish: bool = True,
) -> BackpropRevisionResult:
    """Scaled pure-integer RMSProp backprop reviser with pole-aware projection and exact `step_graph` materialization."""
    tset = set(trainable_nodes)
    stress_sensitive = _extract_stress_sensitive_nodes(gp0, episodes)
    param_cap_s = max_param * SCALE
    new_ver = gp0.graph_version + 1
    tot_ops = 0

    best_score = (10**12, 10**12, 10**12, 10**12)
    best_gp = _build_patched_gp(
        gp0,
        trainable_nodes,
        {(nid, q): (gp0.node_program(nid).bias[q].pos, gp0.node_program(nid).bias[q].neg) for nid in trainable_nodes for q in range(gp0.node_program(nid).num_buckets)},
        {(nid, q, j): (gp0.node_program(nid).weights[q][j].pos, gp0.node_program(nid).weights[q][j].neg) for nid in trainable_nodes for q in range(gp0.node_program(nid).num_buckets) for j in range(len(gp0.node_program(nid).input_ports))},
        new_ver,
    )
    sc0 = _eval_discrete_gp(best_gp, episodes, use_old_supervision=use_old_supervision)
    best_score = sc0[:4]
    tot_ops += sc0[4]

    rng = (learner_seed * 6364136223846793005 + 1) & ((1 << 64) - 1)
    epochs_tot = 0

    def project_pair(a_s: int, b_s: int, stress_keep: bool) -> List[int]:
        if stress_keep:
            return [_clamp(a_s, 0, param_cap_s), _clamp(b_s, 0, param_cap_s)]
        net_s = _clamp(a_s - b_s, -param_cap_s, param_cap_s)
        return [net_s, 0] if net_s >= 0 else [0, -net_s]

    for restart_idx in range(max(1, n_restarts)):
        sh_b: Dict[Tuple[str, int], List[int]] = {}
        sh_w: Dict[Tuple[str, int, int], List[int]] = {}
        m_b: Dict[Tuple[str, int], List[int]] = {}
        v_b: Dict[Tuple[str, int], List[int]] = {}
        m_w: Dict[Tuple[str, int, int], List[int]] = {}
        v_w: Dict[Tuple[str, int, int], List[int]] = {}

        for nid_i, nid in enumerate(trainable_nodes):
            prog = gp0.node_program(nid)
            is_ss = nid in stress_sensitive
            multi_n = len(trainable_nodes) > 1
            for q in range(prog.num_buckets):
                b0 = prog.bias[q]
                if restart_idx == 0:
                    sh_b[(nid, q)] = [b0.pos * SCALE, b0.neg * SCALE]
                else:
                    rng = lcg_next(rng)
                    jit_b = (((rng >> 16) % 5) - 2) * SCALE
                    sh_b[(nid, q)] = project_pair(b0.pos * SCALE + jit_b, b0.neg * SCALE, is_ss)
                m_b[(nid, q)] = [0, 0]
                v_b[(nid, q)] = [0, 0]
                for j in range(len(prog.input_ports)):
                    w0 = prog.weights[q][j]
                    if restart_idx == 0 and ((not multi_n) or (w0.pos != 0 or w0.neg != 0)):
                        sh_w[(nid, q, j)] = [w0.pos * SCALE, w0.neg * SCALE]
                    else:
                        rng = lcg_next(rng)
                        if multi_n:
                            nz_pool = (-2, -1, 1, 2)
                            init_sv = nz_pool[((rng >> 16) + nid_i + j + restart_idx) % 4] * SCALE
                            sh_w[(nid, q, j)] = project_pair(init_sv, 0, is_ss)
                        else:
                            jit_w = (((rng >> 16) % 5) - 2) * SCALE
                            sh_w[(nid, q, j)] = project_pair(w0.pos * SCALE + jit_w, w0.neg * SCALE, is_ss)
                    m_w[(nid, q, j)] = [0, 0]
                    v_w[(nid, q, j)] = [0, 0]

        for ep in range(n_epochs):
            epochs_tot += 1
            use_leaky = (len(trainable_nodes) > 1) and (ep < (3 * n_epochs // 4))
            gb, gw, _loss_s, ep_ops = _shadow_forward_backward_epoch(
                gp0,
                tset,
                stress_sensitive,
                sh_b,
                sh_w,
                episodes,
                use_old_supervision=use_old_supervision,
                leaky_relu=use_leaky,
            )
            tot_ops += ep_ops

            # Step-size schedule (pure integer scaled fractions of SCALE=1024)
            if ep < (n_epochs // 4):
                lr_s = 128
            elif ep < (n_epochs // 2):
                lr_s = 64
            elif ep < (3 * n_epochs // 4):
                lr_s = 32
            else:
                lr_s = 16
            q_pull = 1 if ep >= ((17 * n_epochs) // 20) else 0

            for k, vals in sh_b.items():
                nid = k[0]
                is_ss = nid in stress_sensitive
                g0, g1 = gb[k]
                if q_pull:
                    g0 += (vals[0] - _round_div(vals[0], SCALE) * SCALE) // 8
                    g1 += (vals[1] - _round_div(vals[1], SCALE) * SCALE) // 8
                for idx_p, gp_val in enumerate((g0, g1)):
                    m_b[k][idx_p] = (7 * m_b[k][idx_p] + 3 * gp_val) // 10
                    v_b[k][idx_p] = (9 * v_b[k][idx_p] + gp_val * gp_val) // 10
                    step = (lr_s * m_b[k][idx_p]) // (math.isqrt(v_b[k][idx_p]) + 16)
                    vals[idx_p] -= step
                sh_b[k] = project_pair(vals[0], vals[1], is_ss)

            for k, vals in sh_w.items():
                nid = k[0]
                is_ss = nid in stress_sensitive
                g0, g1 = gw[k]
                if q_pull:
                    g0 += (vals[0] - _round_div(vals[0], SCALE) * SCALE) // 8
                    g1 += (vals[1] - _round_div(vals[1], SCALE) * SCALE) // 8
                for idx_p, gp_val in enumerate((g0, g1)):
                    m_w[k][idx_p] = (7 * m_w[k][idx_p] + 3 * gp_val) // 10
                    v_w[k][idx_p] = (9 * v_w[k][idx_p] + gp_val * gp_val) // 10
                    step = (lr_s * m_w[k][idx_p]) // (math.isqrt(v_w[k][idx_p]) + 16)
                    vals[idx_p] -= step
                sh_w[k] = project_pair(vals[0], vals[1], is_ss)

            if (ep % 5 == 4) or (ep == n_epochs - 1):
                int_b = {k: (_clamp(_round_div(v[0], SCALE), 0, max_param), _clamp(_round_div(v[1], SCALE), 0, max_param)) for k, v in sh_b.items()}
                int_w = {k: (_clamp(_round_div(v[0], SCALE), 0, max_param), _clamp(_round_div(v[1], SCALE), 0, max_param)) for k, v in sh_w.items()}
                cand_gp = _build_patched_gp(gp0, trainable_nodes, int_b, int_w, new_ver)
                sc_c = _eval_discrete_gp(cand_gp, episodes, use_old_supervision=use_old_supervision)
                tot_ops += sc_c[4]
                if sc_c[:4] < best_score:
                    best_score = sc_c[:4]
                    best_gp = cand_gp
                if best_score[0] == 0 and best_score[1] == 0 and best_score[2] == 0:
                    break
        if best_score[0] == 0 and best_score[1] == 0 and best_score[2] == 0:
            break

    # Local integer coordinate polish around best rounded candidate (including paired (+1,+1)/(-1,-1) stress step)
    if allow_local_polish and (best_score[0] > 0 or best_score[1] > 0 or best_score[2] > 0):
        cur_b = {(nid, q): (best_gp.node_program(nid).bias[q].pos, best_gp.node_program(nid).bias[q].neg) for nid in trainable_nodes for q in range(best_gp.node_program(nid).num_buckets)}
        cur_w = {(nid, q, j): (best_gp.node_program(nid).weights[q][j].pos, best_gp.node_program(nid).weights[q][j].neg) for nid in trainable_nodes for q in range(best_gp.node_program(nid).num_buckets) for j in range(len(best_gp.node_program(nid).input_ports))}
        n_pol_iters = 4 if len(trainable_nodes) > 1 else 6
        for _pol in range(n_pol_iters):
            improved = False
            for k in sorted(cur_b.keys()):
                nid = k[0]
                if nid in stress_sensitive:
                    deltas = ((1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)) if use_old_supervision else ((1, 0), (-1, 0), (0, 1), (0, -1))
                else:
                    deltas = ((1, -1), (-1, 1), (1, 0), (-1, 0), (0, 1), (0, -1))
                for dp, dn in deltas:
                    p0, n0 = cur_b[k]
                    np, nn = p0 + dp, n0 + dn
                    if not (nid in stress_sensitive) and np > 0 and nn > 0:
                        net_v = np - nn
                        np, nn = (net_v, 0) if net_v >= 0 else (0, -net_v)
                    if not (0 <= np <= max_param and 0 <= nn <= max_param) or (np, nn) == (p0, n0):
                        continue
                    cur_b[k] = (np, nn)
                    cand_p = _build_patched_gp(gp0, trainable_nodes, cur_b, cur_w, new_ver)
                    sc_p = _eval_discrete_gp(cand_p, episodes, use_old_supervision=use_old_supervision)
                    tot_ops += sc_p[4]
                    if sc_p[:4] < best_score:
                        best_score = sc_p[:4]
                        best_gp = cand_p
                        improved = True
                        p0, n0 = np, nn
                    else:
                        cur_b[k] = (p0, n0)
            for k in sorted(cur_w.keys()):
                nid = k[0]
                deltas = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)) if (nid in stress_sensitive) else ((1, -1), (-1, 1), (1, 0), (-1, 0), (0, 1), (0, -1))
                for dp, dn in deltas:
                    p0, n0 = cur_w[k]
                    np, nn = p0 + dp, n0 + dn
                    if not (nid in stress_sensitive) and np > 0 and nn > 0:
                        net_v = np - nn
                        np, nn = (net_v, 0) if net_v >= 0 else (0, -net_v)
                    if not (0 <= np <= max_param and 0 <= nn <= max_param) or (np, nn) == (p0, n0):
                        continue
                    cur_w[k] = (np, nn)
                    cand_p = _build_patched_gp(gp0, trainable_nodes, cur_b, cur_w, new_ver)
                    sc_p = _eval_discrete_gp(cand_p, episodes, use_old_supervision=use_old_supervision)
                    tot_ops += sc_p[4]
                    if sc_p[:4] < best_score:
                        best_score = sc_p[:4]
                        best_gp = cand_p
                        improved = True
                        p0, n0 = np, nn
                    else:
                        cur_w[k] = (p0, n0)
            if not improved or (best_score[0] == 0 and best_score[1] == 0 and best_score[2] == 0):
                break

    # Final exact violation count on old_targets explicitly (even if use_old_supervision=False!)
    old_viol_true = 0
    for snap0, frames, _nt, old_targs in episodes:
        if old_targs:
            snap_v = LiveSnapshotV2(
                graph_version=best_gp.graph_version,
                tick_idx=snap0.tick_idx,
                live_step_seq=snap0.live_step_seq,
                node_buckets=snap0.node_buckets,
                principal_focus=snap0.principal_focus,
                channel_buffers=snap0.channel_buffers,
                draining_packets=snap0.draining_packets,
            )
            tape = replay_graph_with_tape(best_gp, snap_v, frames)
            old_viol_true += backward_graph_tape(tape, old_targs).exact_errors

    return BackpropRevisionResult(
        candidate_gp=best_gp,
        old_train_violations=old_viol_true,
        new_train_exact_errors=best_score[1],
        new_train_l1_loss=best_score[2],
        training_ops=tot_ops,
        epochs_run=epochs_tot,
        restarts_run=max(1, n_restarts),
    )


def fit_single_node_coord_expanded(
    samples: Sequence[Tuple[Mapping[str, Any], int]],
    port_names: Sequence[str],
    *,
    allowed_ops: Sequence[str] = ("net",),
    w_min: int = W_MIN,
    w_max: int = W_MAX,
    b_min: int = B_MIN,
    b_max: int = B_MAX,
    max_iters: int = 20,
    cur_bias: int = 0,
    cur_weights: Optional[Sequence[int]] = None,
) -> Tuple[int, Tuple[int, ...], str, int, int, int]:
    """Expanded coordinate-search comparator (20 passes + L1/L2 tie-break over `[w_min, w_max]^d`)."""
    d = len(port_names)
    if max_iters <= R1_MAX_COORD_ITERS and w_min == W_MIN and w_max == W_MAX:
        return fit_r1_bucket(samples, port_names, allowed_ops=allowed_ops, cur_bias=cur_bias, cur_weights=cur_weights)

    xs = [[int(s.get(p, 0).net) if isinstance(s.get(p, 0), Bipolar) else int(s.get(p, 0)) for p in port_names] for s, _ in samples]
    ys = [int(y) for _, y in samples]
    ops = 0

    def eval_vec(b_v: int, w_v: Sequence[int]) -> Tuple[int, int, int, int]:
        l2 = 0
        l1 = 0
        wrong = 0
        for row, yt in zip(xs, ys):
            pred = b_v
            for wj, xj in zip(w_v, row):
                pred += wj * xj
            diff = pred - yt
            if diff != 0:
                wrong += 1
                l1 += abs(diff)
                l2 += diff * diff
        return l2, l1, wrong, sum(abs(wi) for wi in w_v) + abs(b_v)

    n_samples = max(1, len(xs))

    def opt_bias_candidates(w_v: Sequence[int], cur_b: int) -> Tuple[int, ...]:
        resids = [yt - sum(wj * xj for wj, xj in zip(w_v, row)) for row, yt in zip(xs, ys)]
        b_opt = _clamp(_round_div(sum(resids), n_samples), b_min, b_max) if resids else cur_b
        return tuple(sorted({cur_b, b_opt, _clamp(b_opt - 1, b_min, b_max), _clamp(b_opt + 1, b_min, b_max)}))

    w = [max(w_min, min(w_max, int(x))) for x in (cur_weights if cur_weights is not None else [0] * d)]
    b = max(b_min, min(b_max, int(cur_bias)))
    best_sc = eval_vec(b, w)
    ops += 1

    for _it in range(max_iters):
        improved = False
        # Exact optimal integer bias candidates (L2 mean + L1 median/residuals)
        resids = [yt - sum(wj * xj for wj, xj in zip(w, row)) for row, yt in zip(xs, ys)]
        resids_sorted = sorted(resids)
        med_r = resids_sorted[len(resids_sorted) // 2] if resids_sorted else b
        cand_bs = sorted(
            set(opt_bias_candidates(w, b))
            | {_clamp(med_r, b_min, b_max)}
            | {_clamp(rv, b_min, b_max) for rv in resids}
        )
        for bc in cand_bs:
            ops += 1
            sc = eval_vec(bc, w)
            if sc < best_sc:
                best_sc = sc
                b = bc
                improved = True
        for j in range(d):
            orig = w[j]
            best_wj = orig
            best_bj = b
            for wv in range(w_min, w_max + 1):
                if wv == orig:
                    continue
                w[j] = wv
                for bc in opt_bias_candidates(w, best_bj):
                    ops += 1
                    sc = eval_vec(bc, w)
                    if sc < best_sc:
                        best_sc = sc
                        best_wj = wv
                        best_bj = bc
                        improved = True
            w[j] = best_wj
            b = best_bj
        if not improved or best_sc[0] == 0:
            break

    return b, tuple(w), "net", 0, best_sc[2], ops
