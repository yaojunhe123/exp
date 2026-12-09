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

SCALE: int = 4096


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
    if op == "floordiv_net":
        if rule.param_a == 1:
            return gs, -gs
        dg = _round_div(gs, rule.param_a)
        return dg, -dg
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


def _eval_discrete_gp_full(
    gp: GraphProgramV2,
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
    *,
    use_old_supervision: bool,
) -> Tuple[int, int, int, int, int, int]:
    """Evaluates discrete candidate gp via exact `replay_graph_with_tape`, returning `(old_viol, new_errs, new_l1, new_l2, norm1, ops)`."""
    old_viol = 0
    old_l1 = 0
    new_errs = 0
    new_l1 = 0
    new_l2 = 0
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
        new_l2 += b_new.total_loss
    norm1 = 0
    for p in gp.programs:
        for b in p.bias:
            norm1 += b.pos + b.neg
        for row in p.weights:
            for w in row:
                norm1 += w.pos + w.neg
    eff_old = (old_viol + old_l1) if use_old_supervision else 0
    return eff_old, new_errs, new_l1, new_l2, norm1, ops


def _eval_discrete_gp(
    gp: GraphProgramV2,
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
    *,
    use_old_supervision: bool,
) -> Tuple[int, int, int, int, int]:
    """Backwards-compatible 5-tuple evaluator `(old_viol, new_errs, new_l1, norm1, ops)`."""
    eff_old, new_errs, new_l1, _new_l2, norm1, ops = _eval_discrete_gp_full(
        gp, episodes, use_old_supervision=use_old_supervision
    )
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


@dataclass(frozen=True)
class _CompiledInternalEdge:
    src_tick: int
    src_nid_idx: int
    src_field_name: str
    src_is_bipolar: bool
    is_scalar_to_bipolar: bool


@dataclass(frozen=True)
class _CompiledSlot:
    static_xp_s: int
    static_xn_s: int
    internal_edges: Tuple[_CompiledInternalEdge, ...]


@dataclass(frozen=True)
class _CompiledNodeStep:
    t: int
    nid_idx: int
    nid: str
    q_before: int
    slots: Tuple[_CompiledSlot, ...]
    ops_cost: int


@dataclass(frozen=True)
class _CompiledTarget:
    tick_idx: int
    wt: int
    loss_kind: str
    target_value: Any
    static_pred_s: Any
    internal_contribs: Tuple[_CompiledInternalEdge, ...]


@dataclass(frozen=True)
class _CompiledEpisode:
    num_ticks: int
    steps_by_tick: Tuple[Tuple[_CompiledNodeStep, ...], ...]
    targets: Tuple[_CompiledTarget, ...]


@dataclass(frozen=True)
class _CompiledShadowPlan:
    gp_template: GraphProgramV2
    schedule: Tuple[str, ...]
    episodes: Tuple[_CompiledEpisode, ...]
    ext_input_max: Mapping[str, int]
    y_max: int
    d_out: Mapping[str, int]
    feeds_external: Set[str]
    anchor_inputs: Tuple[Mapping[str, Tuple[int, int]], ...]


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
    leaky_div: int = 0,
    use_ste_forward: bool = False,
    weight_caps: Optional[Mapping[str, int]] = None,
    bias_caps: Optional[Mapping[str, int]] = None,
    default_max_param: int = 8,
) -> Tuple[Dict[Tuple[str, int], List[int]], Dict[Tuple[str, int, int], List[int]], int, int]:
    """Pure-integer fixed-point (`SCALE=4096`) forward & reverse-mode pass with symmetric rounding."""
    focus_map = episodes[0][0].focus_map()
    plan, err = resolve_transport_plan(gp_template, focus_map)
    if err is not None or plan is None:
        raise ValueError(f"Invalid plan: {err}")
    sched = tuple(u for u in plan.schedule if isinstance(u, str))
    rec_map = gp_template.receiver_map()
    eff_leak_div = leaky_div if leaky_div > 0 else (16 if leaky_relu else 0)

    gb_acc: Dict[Tuple[str, int], List[int]] = {k: [0, 0] for k in shadow_bias}
    gw_acc: Dict[Tuple[str, int, int], List[int]] = {k: [0, 0] for k in shadow_weights}
    loss_s = 0
    ops = 0

    eff_b: Dict[Tuple[str, int], List[int]] = {}
    eff_w: Dict[Tuple[str, int, int], List[int]] = {}
    for k, vals in shadow_bias.items():
        if use_ste_forward:
            bcap = bias_caps.get(k[0], default_max_param) if bias_caps is not None else default_max_param
            eff_b[k] = [_clamp(_round_div(vals[0], SCALE), 0, bcap) * SCALE, _clamp(_round_div(vals[1], SCALE), 0, bcap) * SCALE]
        else:
            eff_b[k] = vals
    for k, vals in shadow_weights.items():
        if use_ste_forward:
            wcap = weight_caps.get(k[0], default_max_param) if weight_caps is not None else default_max_param
            eff_w[k] = [_clamp(_round_div(vals[0], SCALE), 0, wcap) * SCALE, _clamp(_round_div(vals[1], SCALE), 0, wcap) * SCALE]
        else:
            eff_w[k] = vals

    for snap0, frames, new_targs, old_targs in episodes:
        all_targs: List[Tuple[SupervisionTarget, int]] = [(tg, 1) for tg in new_targs]
        if use_old_supervision:
            all_targs.extend((tg, 2) for tg in old_targs)

        cur_buckets = snap0.bucket_map()
        buf_map: Dict[str, InFlightPacket] = dict(snap0.buffer_map())
        buf_origin_tick: Dict[str, int] = {}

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
                    bp_s, bn_s = eff_b[(nid, q_b)]
                    w_list = [eff_w[(nid, q_b, j)] for j in range(len(prog.input_ports))]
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
                    z_p += _round_div(ap_s * xp_s + an_s * xn_s, SCALE)
                    z_n += _round_div(ap_s * xn_s + an_s * xp_s, SCALE)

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
                    elif op == "floordiv_net":
                        if use_ste_forward:
                            pub_map[rule.field_name] = ((_round_div(z_p - z_n, SCALE)) // rule.param_a) * SCALE
                        else:
                            pub_map[rule.field_name] = _round_div(z_p - z_n, rule.param_a)
                    elif op == "stress":
                        pub_map[rule.field_name] = z_p if z_p <= z_n else z_n
                    elif op == "relu_pos":
                        net_s = z_p - z_n
                        if net_s >= 0:
                            pub_map[rule.field_name] = net_s
                        elif eff_leak_div > 0:
                            pub_map[rule.field_name] = _round_div(net_s, eff_leak_div)
                        else:
                            pub_map[rule.field_name] = 0
                    elif op == "abs_net":
                        st_v = z_p if z_p <= z_n else z_n
                        pub_map[rule.field_name] = z_p + z_n - 2 * st_v
                    else:
                        pub_map[rule.field_name] = int(rule.evaluate(Bipolar(max(0, _round_div(z_p, SCALE)), max(0, _round_div(z_n, SCALE))))) * SCALE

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
                loss_s += wt * _round_div(dp * dp + dn * dn, SCALE)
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
                            loss_s += wt * _round_div(viol_s * viol_s, SCALE)
                            k = (c.src_tick, c.src_node, c.src_field)
                            g_sf[k] = g_sf.get(k, 0) - wt * viol_s
                        elif t_i == 0 and m_s >= 0:
                            viol_s = m_s + (SCALE // 2)
                            loss_s += wt * _round_div(viol_s * viol_s, SCALE)
                            k = (c.src_tick, c.src_node, c.src_field)
                            g_sf[k] = g_sf.get(k, 0) + wt * viol_s
            else:
                diff_s = int(pred_s) - int(tg.target_value) * SCALE
                loss_s += wt * _round_div(diff_s * diff_s, SCALE)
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
                            if rule.op == "relu_pos" and eff_leak_div > 0 and poles_s.pos < poles_s.neg:
                                g_leak = _round_div(gs, eff_leak_div)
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
                    w_list = [eff_w[(nid, q_b, j)] for j in range(len(prog.input_ports))]
                else:
                    w_list = [[prog.weights[q_b][j].pos * SCALE, prog.weights[q_b][j].neg * SCALE] for j in range(len(prog.input_ports))]

                for j, _port in enumerate(prog.input_ports):
                    xp_s, xn_s = sc["scaled_in"][j]
                    ap_s, an_s = w_list[j]
                    if nid in trainable_set:
                        gw = gw_acc[(nid, q_b, j)]
                        gw[0] += _round_div(xp_s * g_P + xn_s * g_N, SCALE)
                        gw[1] += _round_div(xn_s * g_P + xp_s * g_N, SCALE)
                    gxp = _round_div(ap_s * g_P + an_s * g_N, SCALE)
                    gxn = _round_div(an_s * g_P + ap_s * g_N, SCALE)
                    if gxp != 0 or gxn != 0:
                        for c in sc["slot_sources"][j][1]:
                            if c.source_kind == "internal_node":
                                _push_scalar_or_bipolar_to_field(g_sf, g_bf, c, gxp, gxn)

    return gb_acc, gw_acc, loss_s, ops


def _compile_static_shadow_graph(
    gp_template: GraphProgramV2,
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
    *,
    use_old_supervision: bool,
) -> Optional[_CompiledShadowPlan]:
    """Compiles static acyclic graph routing once across episodes (zero input_conds & shared focus)."""
    if not episodes:
        return None
    focus_map = episodes[0][0].focus_map()
    for snap0, _fr, _nt, _ot in episodes:
        if snap0.focus_map() != focus_map:
            return None
    for nid in gp_template.node_ids():
        if gp_template.node_program(nid).input_conds:
            return None
    plan, err = resolve_transport_plan(gp_template, focus_map)
    if err is not None or plan is None:
        return None
    sched_l: List[str] = []
    for unit in plan.schedule:
        if not isinstance(unit, str):
            return None
        sched_l.append(unit)
    sched = tuple(sched_l)
    nid_to_idx = {nid: i for i, nid in enumerate(sched)}
    rec_map = gp_template.receiver_map()

    out_field_is_bip: Dict[Tuple[str, str], bool] = {}
    d_out: Dict[str, int] = {}
    feeds_external: Set[str] = set()
    for nid in sched:
        p = gp_template.node_program(nid)
        max_div = 1
        for r in p.output_fields:
            out_field_is_bip[(nid, r.field_name)] = (r.result_kind == "bipolar")
            if r.op == "floordiv_net" and r.param_a > max_div:
                max_div = r.param_a
        d_out[nid] = max_div
    for ch in plan.channels:
        if ch.dest_is_external and not ch.source_is_external:
            feeds_external.add(ch.source_id)

    ext_input_max: Dict[str, int] = {nid: 1 for nid in sched}
    y_max = 1
    anchor_inputs: List[Dict[str, Tuple[int, int]]] = []
    compiled_eps: List[_CompiledEpisode] = []

    for snap0, frames, new_targs, old_targs in episodes:
        all_targs: List[Tuple[SupervisionTarget, int]] = [(tg, 1) for tg in new_targs]
        if use_old_supervision:
            all_targs.extend((tg, 2) for tg in old_targs)
        for tg, _w in all_targs:
            if isinstance(tg.target_value, Bipolar):
                y_max = max(y_max, abs(tg.target_value.pos), abs(tg.target_value.neg))
            elif isinstance(tg.target_value, (tuple, list)):
                y_max = max(y_max, abs(int(tg.target_value[0])), abs(int(tg.target_value[1])))
            else:
                y_max = max(y_max, abs(int(tg.target_value)))

        cur_buckets = snap0.bucket_map()
        init_bufs = snap0.buffer_map()
        # delay=1 active buffers track either initial packet or (src_kind, src_t, src_nid, fields_set)
        buf_meta: Dict[str, Tuple[int, str, int, str, Optional[Mapping[str, Any]]]] = {}
        for cid, pkt in init_bufs.items():
            buf_meta[cid] = (pkt.arrival_tick, "initial_buffer", -1, pkt.original_source, pkt.field_dict())

        steps_by_tick: List[Tuple[_CompiledNodeStep, ...]] = []
        ep_deliv_srcs: Dict[Tuple[int, str, str], List[Tuple[str, Any, Optional[_CompiledInternalEdge]]]] = {}
        ep_deliv_static: Dict[Tuple[int, str, str], Any] = {}
        ep_anchor: Dict[str, Tuple[int, int]] = {}

        for t, frame in enumerate(frames):
            cur_tick = snap0.tick_idx + t
            next_buckets: Dict[str, int] = {}
            next_buf_meta: Dict[str, Tuple[int, str, int, str, Optional[Mapping[str, Any]]]] = {}

            for ch in plan.channels:
                if ch.delay == 1 and ch.dest_is_external:
                    bm = buf_meta.get(ch.channel_id)
                    if bm is not None and bm[0] == cur_tick and bm[3] == ch.source_id:
                        src_kind, src_t, src_node, init_fields = bm[1], bm[2], bm[3], bm[4]
                        rec_ports = {p.port_id: p for p in rec_map[ch.destination].ports} if ch.destination in rec_map else {}
                        for fr in ch.field_routes:
                            if src_kind == "initial_buffer":
                                if init_fields is None or fr.output_field not in init_fields:
                                    continue
                                rv = init_fields[fr.output_field]
                                pk = rec_ports.get(fr.target_slot)
                                is_s2b = (pk is not None and pk.kind == "bipolar") and (not isinstance(rv, Bipolar))
                                ep_deliv_srcs.setdefault((t, ch.destination, fr.target_slot), []).append((src_kind, rv, None))
                                ep_deliv_static[(t, ch.destination, fr.target_slot)] = rv
                            elif src_kind == "internal_node":
                                is_bip = out_field_is_bip.get((src_node, fr.output_field), False)
                                pk = rec_ports.get(fr.target_slot)
                                is_s2b = (pk is not None and pk.kind == "bipolar") and (not is_bip)
                                edge = _CompiledInternalEdge(src_t, nid_to_idx[src_node], fr.output_field, is_bip, is_s2b)
                                ep_deliv_srcs.setdefault((t, ch.destination, fr.target_slot), []).append((src_kind, None, edge))
                            else:
                                fdict = init_fields or {}
                                if fr.output_field in fdict:
                                    rv = fdict[fr.output_field]
                                    ep_deliv_srcs.setdefault((t, ch.destination, fr.target_slot), []).append((src_kind, rv, None))
                                    ep_deliv_static[(t, ch.destination, fr.target_slot)] = rv

            tick_steps: List[_CompiledNodeStep] = []
            for nid_idx, nid in enumerate(sched):
                prog = gp_template.node_program(nid)
                q_b = cur_buckets[nid]
                act = _action_for_node(nid, prog, frame)
                slot_map = {p.port_id: p for p in prog.input_ports}
                stat_xp: Dict[str, int] = {p.port_id: 0 for p in prog.input_ports}
                stat_xn: Dict[str, int] = {p.port_id: 0 for p in prog.input_ports}
                has_val: Dict[str, bool] = {p.port_id: False for p in prog.input_ports}
                int_edges: Dict[str, List[_CompiledInternalEdge]] = {p.port_id: [] for p in prog.input_ports}

                ext_in = frame.external_inputs.get(nid, {})
                for sid, val in sorted(ext_in.items()):
                    if sid in slot_map and val is not ABSENT:
                        has_val[sid] = True
                        if isinstance(val, Bipolar):
                            stat_xp[sid] += val.pos * SCALE
                            stat_xn[sid] += val.neg * SCALE
                            ext_input_max[nid] = max(ext_input_max[nid], val.pos, val.neg)
                        else:
                            vi = int(val)
                            ext_input_max[nid] = max(ext_input_max[nid], abs(vi))
                            if vi >= 0:
                                stat_xp[sid] += vi * SCALE
                            else:
                                stat_xn[sid] += (-vi) * SCALE

                sampled_keys: Set[Tuple[str, str, int, str, str]] = set()
                for ch in plan.channels:
                    if ch.destination != nid:
                        continue
                    if ch.delay == 1:
                        bm = buf_meta.get(ch.channel_id)
                        if bm is None or bm[0] != cur_tick or bm[3] != ch.source_id:
                            continue
                        src_kind, src_t, src_fields_map = bm[1], bm[2], bm[4]
                    else:
                        if ch.source_is_external:
                            src_kind = "env_object"
                            src_t = t
                            src_fields_map = frame.env_object_readings.get(ch.source_id)
                        else:
                            src_kind = "internal_node"
                            src_t = t
                            src_fields_map = {r.field_name: True for r in gp_template.node_program(ch.source_id).output_fields}
                    if src_fields_map is None:
                        continue
                    for fr in ch.field_routes:
                        rk = (ch.source_id, fr.output_field, ch.delay, nid, fr.target_slot)
                        if rk in sampled_keys:
                            continue
                        if fr.output_field in src_fields_map and fr.target_slot in slot_map:
                            sampled_keys.add(rk)
                            has_val[fr.target_slot] = True
                            if src_kind == "internal_node":
                                is_bip = out_field_is_bip.get((ch.source_id, fr.output_field), False)
                                is_s2b = (slot_map[fr.target_slot].kind == "bipolar") and (not is_bip)
                                int_edges[fr.target_slot].append(
                                    _CompiledInternalEdge(src_t, nid_to_idx[ch.source_id], fr.output_field, is_bip, is_s2b)
                                )
                            else:
                                rv = src_fields_map[fr.output_field]
                                if isinstance(rv, Bipolar):
                                    stat_xp[fr.target_slot] += rv.pos * SCALE
                                    stat_xn[fr.target_slot] += rv.neg * SCALE
                                    ext_input_max[nid] = max(ext_input_max[nid], rv.pos, rv.neg)
                                else:
                                    vi = int(rv)
                                    ext_input_max[nid] = max(ext_input_max[nid], abs(vi))
                                    if vi >= 0:
                                        stat_xp[fr.target_slot] += vi * SCALE
                                    else:
                                        stat_xn[fr.target_slot] += (-vi) * SCALE

                slots_t: List[_CompiledSlot] = []
                for port in prog.input_ports:
                    sxp = stat_xp[port.port_id]
                    sxn = stat_xn[port.port_id]
                    if (not has_val[port.port_id]) and port.absent_behavior == "default_bipolar":
                        sxp = port.default_bipolar.pos * SCALE
                        sxn = port.default_bipolar.neg * SCALE
                    slots_t.append(_CompiledSlot(sxp, sxn, tuple(int_edges[port.port_id])))

                if t == 0:
                    for j_p, port in enumerate(prog.input_ports):
                        ext_input_max[nid] = max(ext_input_max[nid], _round_div(abs(slots_t[j_p].static_xp_s - slots_t[j_p].static_xn_s), SCALE))
                    if slots_t:
                        # Record anchor input per external port index on tick 0 if no internal edges
                        pass
                ep_anchor[nid] = (0, 0)  # placeholder; per-port anchors built below

                tick_steps.append(_CompiledNodeStep(t, nid_idx, nid, q_b, tuple(slots_t), 1 + len(prog.input_ports)))
                if prog.factored_transition is not None:
                    next_buckets[nid] = prog.factored_transition.next_bucket(q_b, act, (), (), {}, ())
                elif prog.transitions:
                    next_buckets[nid] = prog.transition_map().get((q_b, act, ()), q_b)
                else:
                    next_buckets[nid] = q_b

            for ch in plan.channels:
                if ch.delay == 0 and ch.dest_is_external:
                    rec_ports = {p.port_id: p for p in rec_map[ch.destination].ports} if ch.destination in rec_map else {}
                    if ch.source_is_external:
                        fmap_e = frame.env_object_readings.get(ch.source_id, {})
                        for fr in ch.field_routes:
                            if fr.output_field in fmap_e:
                                rv = fmap_e[fr.output_field]
                                rv_s = Bipolar(rv.pos * SCALE, rv.neg * SCALE) if isinstance(rv, Bipolar) else int(rv) * SCALE
                                ep_deliv_srcs.setdefault((t, ch.destination, fr.target_slot), []).append(("env_object", rv_s, None))
                                ep_deliv_static[(t, ch.destination, fr.target_slot)] = rv_s
                    else:
                        fmap_i = gp_template.node_program(ch.source_id).output_field_map()
                        for fr in ch.field_routes:
                            if fr.output_field in fmap_i:
                                is_bip = out_field_is_bip.get((ch.source_id, fr.output_field), False)
                                pk = rec_ports.get(fr.target_slot)
                                is_s2b = (pk is not None and pk.kind == "bipolar") and (not is_bip)
                                edge = _CompiledInternalEdge(t, nid_to_idx[ch.source_id], fr.output_field, is_bip, is_s2b)
                                ep_deliv_srcs.setdefault((t, ch.destination, fr.target_slot), []).append(("internal_node", None, edge))
                elif ch.delay == 1:
                    if ch.source_is_external:
                        fdict_o = frame.env_object_readings.get(ch.source_id, {})
                        out_d = {fr.output_field: fdict_o[fr.output_field] for fr in ch.field_routes if fr.output_field in fdict_o}
                        next_buf_meta[ch.channel_id] = (cur_tick + 1, "env_object", t, ch.source_id, out_d if out_d else None)
                    else:
                        fmap_i = gp_template.node_program(ch.source_id).output_field_map()
                        has_f = {fr.output_field: True for fr in ch.field_routes if fr.output_field in fmap_i}
                        next_buf_meta[ch.channel_id] = (cur_tick + 1, "internal_node", t, ch.source_id, has_f if has_f else None)

            cur_buckets = next_buckets
            buf_meta = next_buf_meta
            steps_by_tick.append(tuple(tick_steps))

        comp_targs: List[_CompiledTarget] = []
        for tg, w_mult in all_targs:
            t_i = tg.tick_idx
            wt = int(tg.loss_weight) * w_mult
            srcs = ep_deliv_srcs.get((t_i, tg.receiver_id, tg.field_name), [])
            int_c = tuple(edge for _sk, _rv, edge in srcs if edge is not None)
            stat_p = ep_deliv_static.get((t_i, tg.receiver_id, tg.field_name), None)
            if stat_p is not None and not isinstance(stat_p, Bipolar):
                stat_p = int(stat_p) * SCALE if (srcs and srcs[0][0] == "initial_buffer") else stat_p
            comp_targs.append(_CompiledTarget(t_i, wt, tg.loss_kind, tg.target_value, stat_p, int_c))

        compiled_eps.append(_CompiledEpisode(len(frames), tuple(steps_by_tick), tuple(comp_targs)))

    # Compute effective input magnitude per internal node (propagating upstream external/static magnitudes)
    for _pass in range(len(sched)):
        for st in compiled_eps[0].steps_by_tick[0]:
            for sl in st.slots:
                for edge in sl.internal_edges:
                    ext_input_max[st.nid] = max(ext_input_max[st.nid], ext_input_max[sched[edge.src_nid_idx]])

    # Build clean anchor net-input vectors for tick 0 of each episode
    anchor_vecs: List[Mapping[str, Tuple[int, int]]] = []
    # Quick single forward trace on ep using unit external values to capture static external inputs per episode
    for ce in compiled_eps:
        step0_map = {}
        node_static_net: Dict[int, int] = {}
        for st in ce.steps_by_tick[0]:
            if all(not sl.internal_edges for sl in st.slots):
                # External hub or leaf reading external ports
                vals = tuple(_round_div(sl.static_xp_s - sl.static_xn_s, SCALE) for sl in st.slots)
                prog_st = gp_template.node_program(st.nid)
                step0_map[st.nid] = vals
                # Propagate identity net for external hub nodes
                if prog_st.weights:
                    w0 = prog_st.weights[st.q_before]
                    b0 = prog_st.bias[st.q_before].net
                    node_static_net[st.nid_idx] = b0 + sum(w0[j].net * vals[j] for j in range(len(vals)))
            else:
                # Downstream node reading internal hubs or other nodes
                vals = []
                for sl in st.slots:
                    v = _round_div(sl.static_xp_s - sl.static_xn_s, SCALE)
                    for e in sl.internal_edges:
                        v += node_static_net.get(e.src_nid_idx, 0)
                    vals.append(v)
                step0_map[st.nid] = tuple(vals)
        anchor_vecs.append(step0_map)

    return _CompiledShadowPlan(
        gp_template=gp_template,
        schedule=sched,
        episodes=tuple(compiled_eps),
        ext_input_max=ext_input_max,
        y_max=y_max,
        d_out=d_out,
        feeds_external=feeds_external,
        anchor_inputs=tuple(anchor_vecs),
    )


def _compiled_shadow_forward_backward(
    cplan: _CompiledShadowPlan,
    trainable_set: Set[str],
    stress_sensitive: Set[str],
    shadow_bias: Dict[Tuple[str, int], List[int]],
    shadow_weights: Dict[Tuple[str, int, int], List[int]],
    *,
    leaky_div: int = 0,
    use_ste_forward: bool = False,
    weight_caps: Optional[Mapping[str, int]] = None,
    bias_caps: Optional[Mapping[str, int]] = None,
    default_max_param: int = 8,
) -> Tuple[Dict[Tuple[str, int], List[int]], Dict[Tuple[str, int, int], List[int]], int, int]:
    """High-speed compiled shadow evaluator matching `_shadow_forward_backward_epoch` bit-for-bit when `use_ste_forward=False`."""
    gp_t = cplan.gp_template
    sched = cplan.schedule
    progs = [gp_t.node_program(nid) for nid in sched]
    num_nodes = len(sched)

    eff_b: Dict[Tuple[str, int], List[int]] = {}
    eff_w: Dict[Tuple[str, int, int], List[int]] = {}
    for k, vals in shadow_bias.items():
        if use_ste_forward:
            bcap = bias_caps.get(k[0], default_max_param) if bias_caps is not None else default_max_param
            eff_b[k] = [_clamp(_round_div(vals[0], SCALE), 0, bcap) * SCALE, _clamp(_round_div(vals[1], SCALE), 0, bcap) * SCALE]
        else:
            eff_b[k] = vals
    for k, vals in shadow_weights.items():
        if use_ste_forward:
            wcap = weight_caps.get(k[0], default_max_param) if weight_caps is not None else default_max_param
            eff_w[k] = [_clamp(_round_div(vals[0], SCALE), 0, wcap) * SCALE, _clamp(_round_div(vals[1], SCALE), 0, wcap) * SCALE]
        else:
            eff_w[k] = vals

    gb_acc: Dict[Tuple[str, int], List[int]] = {k: [0, 0] for k in shadow_bias}
    gw_acc: Dict[Tuple[str, int, int], List[int]] = {k: [0, 0] for k in shadow_weights}
    loss_s = 0
    ops = 0

    for ep in cplan.episodes:
        T = ep.num_ticks
        pub_vals: Dict[Tuple[int, int, str], Any] = {}
        z_cache: Dict[Tuple[int, int], Tuple[int, int]] = {}
        in_cache: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

        for t in range(T):
            for st in ep.steps_by_tick[t]:
                ops += st.ops_cost
                prog = progs[st.nid_idx]
                q_b = st.q_before
                if st.nid in trainable_set:
                    bp_s, bn_s = eff_b[(st.nid, q_b)]
                    w_list = [eff_w[(st.nid, q_b, j)] for j in range(len(prog.input_ports))]
                else:
                    bp_s, bn_s = prog.bias[q_b].pos * SCALE, prog.bias[q_b].neg * SCALE
                    w_list = [[prog.weights[q_b][j].pos * SCALE, prog.weights[q_b][j].neg * SCALE] for j in range(len(prog.input_ports))]

                z_p, z_n = bp_s, bn_s
                sc_in: List[Tuple[int, int]] = []
                for j, sl in enumerate(st.slots):
                    xp_s = sl.static_xp_s
                    xn_s = sl.static_xn_s
                    for edge in sl.internal_edges:
                        rv = pub_vals[(edge.src_tick, edge.src_nid_idx, edge.src_field_name)]
                        if edge.src_is_bipolar:
                            xp_s += rv.pos
                            xn_s += rv.neg
                        else:
                            if rv >= 0:
                                xp_s += rv
                            else:
                                xn_s += -rv
                    sc_in.append((xp_s, xn_s))
                    ap_s, an_s = w_list[j]
                    z_p += _round_div(ap_s * xp_s + an_s * xn_s, SCALE)
                    z_n += _round_div(ap_s * xn_s + an_s * xp_s, SCALE)

                z_cache[(t, st.nid_idx)] = (z_p, z_n)
                in_cache[(t, st.nid_idx)] = sc_in

                for rule in prog.output_fields:
                    op = rule.op
                    kf = (t, st.nid_idx, rule.field_name)
                    if op == "bipolar":
                        pub_vals[kf] = Bipolar(z_p, z_n)
                    elif op == "net" or op == "net_ge":
                        pub_vals[kf] = z_p - z_n
                    elif op == "pos":
                        pub_vals[kf] = z_p
                    elif op == "neg":
                        pub_vals[kf] = z_n
                    elif op == "linear_net":
                        pub_vals[kf] = rule.param_a * (z_p - z_n) + rule.param_b * SCALE
                    elif op == "floordiv_net":
                        if use_ste_forward:
                            pub_vals[kf] = ((_round_div(z_p - z_n, SCALE)) // rule.param_a) * SCALE
                        else:
                            pub_vals[kf] = _round_div(z_p - z_n, rule.param_a)
                    elif op == "stress":
                        pub_vals[kf] = z_p if z_p <= z_n else z_n
                    elif op == "relu_pos":
                        net_s = z_p - z_n
                        if net_s >= 0:
                            pub_vals[kf] = net_s
                        elif leaky_div > 0:
                            pub_vals[kf] = _round_div(net_s, leaky_div)
                        else:
                            pub_vals[kf] = 0
                    elif op == "abs_net":
                        st_v = z_p if z_p <= z_n else z_n
                        pub_vals[kf] = z_p + z_n - 2 * st_v
                    else:
                        pub_vals[kf] = int(rule.evaluate(Bipolar(max(0, _round_div(z_p, SCALE)), max(0, _round_div(z_n, SCALE))))) * SCALE

        g_sf: Dict[Tuple[int, int, str], int] = {}
        g_bf: Dict[Tuple[int, int, str], Tuple[int, int]] = {}
        for tg in ep.targets:
            wt = tg.wt
            if tg.internal_contribs:
                last_e = tg.internal_contribs[-1]
                pred_s = pub_vals.get((last_e.src_tick, last_e.src_nid_idx, last_e.src_field_name), 0)
            elif tg.static_pred_s is not None:
                pred_s = tg.static_pred_s
            else:
                pred_s = 0

            if tg.loss_kind == "bipolar_sq":
                tb = tg.target_value if isinstance(tg.target_value, Bipolar) else Bipolar(int(tg.target_value[0]), int(tg.target_value[1]))
                pb = pred_s if isinstance(pred_s, Bipolar) else BIPOLAR_ZERO
                dp = pb.pos - tb.pos * SCALE
                dn = pb.neg - tb.neg * SCALE
                loss_s += wt * _round_div(dp * dp + dn * dn, SCALE)
                gx_p, gx_n = wt * dp, wt * dn
                for e in tg.internal_contribs:
                    kf = (e.src_tick, e.src_nid_idx, e.src_field_name)
                    if (not e.is_scalar_to_bipolar) and e.src_is_bipolar:
                        op_v, on_v = g_bf.get(kf, (0, 0))
                        g_bf[kf] = (op_v + gx_p, on_v + gx_n)
                    else:
                        val_i = int(pub_vals[kf])
                        gs_c = gx_p if val_i > 0 else (-gx_n if val_i < 0 else (gx_p if (gx_p < 0 and gx_p <= gx_n) else (-gx_n if gx_n < 0 else 0)))
                        if gs_c != 0:
                            g_sf[kf] = g_sf.get(kf, 0) + gs_c
            elif tg.loss_kind == "net_ge_margin":
                t_i = int(tg.target_value)
                for e in tg.internal_contribs:
                    zp_c, zn_c = z_cache[(e.src_tick, e.src_nid_idx)]
                    rule_c = progs[e.src_nid_idx].output_field_map()[e.src_field_name]
                    m_s = (zp_c - zn_c) - rule_c.param_a * SCALE
                    kf = (e.src_tick, e.src_nid_idx, e.src_field_name)
                    if t_i >= 1 and m_s < 0:
                        viol_s = -m_s
                        loss_s += wt * _round_div(viol_s * viol_s, SCALE)
                        g_sf[kf] = g_sf.get(kf, 0) - wt * viol_s
                    elif t_i == 0 and m_s >= 0:
                        viol_s = m_s + (SCALE // 2)
                        loss_s += wt * _round_div(viol_s * viol_s, SCALE)
                        g_sf[kf] = g_sf.get(kf, 0) + wt * viol_s
            else:
                diff_s = int(pred_s) - int(tg.target_value) * SCALE
                loss_s += wt * _round_div(diff_s * diff_s, SCALE)
                gs = wt * diff_s
                if gs != 0:
                    for e in tg.internal_contribs:
                        kf = (e.src_tick, e.src_nid_idx, e.src_field_name)
                        if e.is_scalar_to_bipolar:
                            if e.src_is_bipolar:
                                op_v, on_v = g_bf.get(kf, (0, 0))
                                g_bf[kf] = (op_v + gs, on_v)
                            else:
                                val_i = int(pub_vals[kf])
                                gs_c = gs if val_i > 0 else (gs if (val_i == 0 and gs < 0) else 0)
                                if gs_c != 0:
                                    g_sf[kf] = g_sf.get(kf, 0) + gs_c
                        else:
                            g_sf[kf] = g_sf.get(kf, 0) + gs

        for t in range(T - 1, -1, -1):
            for st in reversed(ep.steps_by_tick[t]):
                nid_idx = st.nid_idx
                prog = progs[nid_idx]
                z_p, z_n = z_cache[(t, nid_idx)]
                poles_s = Bipolar(max(0, z_p), max(0, z_n))
                g_P = 0
                g_N = 0
                for rule in prog.output_fields:
                    kf = (t, nid_idx, rule.field_name)
                    if rule.result_kind == "bipolar":
                        gf = g_bf.get(kf)
                        if gf is not None:
                            dp, dn = _rule_adjoint(rule, poles_s, gf)
                            g_P += dp
                            g_N += dn
                    else:
                        gs = g_sf.get(kf, 0)
                        if gs != 0:
                            if rule.op == "relu_pos" and leaky_div > 0 and poles_s.pos < poles_s.neg:
                                g_leak = _round_div(gs, leaky_div)
                                dp, dn = g_leak, -g_leak
                            else:
                                dp, dn = _rule_adjoint(rule, poles_s, gs)
                            g_P += dp
                            g_N += dn
                if g_P == 0 and g_N == 0:
                    continue
                q_b = st.q_before
                if st.nid in trainable_set:
                    gb = gb_acc[(st.nid, q_b)]
                    gb[0] += g_P
                    gb[1] += g_N
                    w_list = [eff_w[(st.nid, q_b, j)] for j in range(len(prog.input_ports))]
                else:
                    w_list = [[prog.weights[q_b][j].pos * SCALE, prog.weights[q_b][j].neg * SCALE] for j in range(len(prog.input_ports))]

                sc_in = in_cache[(t, nid_idx)]
                for j, sl in enumerate(st.slots):
                    xp_s, xn_s = sc_in[j]
                    ap_s, an_s = w_list[j]
                    if st.nid in trainable_set:
                        gw = gw_acc[(st.nid, q_b, j)]
                        gw[0] += _round_div(xp_s * g_P + xn_s * g_N, SCALE)
                        gw[1] += _round_div(xn_s * g_P + xp_s * g_N, SCALE)
                    gxp = _round_div(ap_s * g_P + an_s * g_N, SCALE)
                    gxn = _round_div(an_s * g_P + ap_s * g_N, SCALE)
                    if gxp != 0 or gxn != 0:
                        for edge in sl.internal_edges:
                            kf_e = (edge.src_tick, edge.src_nid_idx, edge.src_field_name)
                            if edge.src_is_bipolar and not edge.is_scalar_to_bipolar:
                                op_v, on_v = g_bf.get(kf_e, (0, 0))
                                g_bf[kf_e] = (op_v + gxp, on_v + gxn)
                            else:
                                val_i = int(pub_vals[kf_e])
                                if val_i > 0:
                                    gs_e = gxp
                                elif val_i < 0:
                                    gs_e = -gxn
                                elif gxp < 0 and gxp <= gxn:
                                    gs_e = gxp
                                elif gxn < 0:
                                    gs_e = -gxn
                                else:
                                    gs_e = 0
                                if gs_e != 0:
                                    g_sf[kf_e] = g_sf.get(kf_e, 0) + gs_e

    return gb_acc, gw_acc, loss_s, ops


def _infer_parameter_unit_scales(
    gp0: GraphProgramV2,
    trainable_nodes: Sequence[str],
    weight_caps: Mapping[str, int],
    bias_caps: Mapping[str, int],
    cplan: Optional[_CompiledShadowPlan],
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Computes dimensionless-free natural integer Adam step scales directly from graph contracts & observed range."""
    max_w_cap = max((weight_caps[n] for n in trainable_nodes), default=8)
    max_b_cap = max((bias_caps[n] for n in trainable_nodes), default=8)
    d_out_max = 1
    d_out_map: Dict[str, int] = {}
    for nid in trainable_nodes:
        dm = 1
        for r in gp0.node_program(nid).output_fields:
            if r.op == "floordiv_net" and r.param_a > dm:
                dm = r.param_a
        d_out_map[nid] = dm
        if dm > d_out_max:
            d_out_max = dm

    if max_w_cap <= 16 and max_b_cap <= 16 and d_out_max == 1:
        return {nid: 1 for nid in trainable_nodes}, {nid: 1 for nid in trainable_nodes}

    if cplan is not None:
        ext_max = cplan.ext_input_max
        y_max = cplan.y_max
        feeds_ext = cplan.feeds_external
    else:
        ext_max = {nid: 1 for nid in trainable_nodes}
        y_max = 1
        feeds_ext = set(trainable_nodes)
        for _sn, frs, nts, ots in episodes:
            for fr in frs:
                for nid_f, smap in fr.external_inputs.items():
                    for rv in smap.values():
                        ext_max[nid_f] = max(ext_max.get(nid_f, 1), rv.pos if isinstance(rv, Bipolar) else abs(int(rv)))
            for tg in list(nts) + list(ots):
                if isinstance(tg.target_value, (int,)):
                    y_max = max(y_max, abs(int(tg.target_value)))

    x_max_all = max(ext_max.values(), default=1)
    u_w: Dict[str, int] = {}
    u_b: Dict[str, int] = {}
    for nid in trainable_nodes:
        wc = weight_caps[nid]
        bc = bias_caps[nid]
        if nid in feeds_ext:
            d_v = d_out_map.get(nid, 1)
            uw = max(1, min(wc // 4, _round_div(y_max * d_v, 16 * max(1, x_max_all))))
            ub = max(1, min(bc // 2, y_max * d_v))
        else:
            xm = ext_max.get(nid, x_max_all)
            uw = max(1, min(16, wc // 4))
            ub = max(1, min(bc // 2, uw * max(1, xm)))
        u_w[nid] = uw
        u_b[nid] = ub
    return u_w, u_b


def align_homogeneous_gauges(
    gp0: GraphProgramV2,
    trainable_nodes: Sequence[str],
    sh_b: Mapping[Tuple[str, int], Sequence[int]],
    sh_w: Mapping[Tuple[str, int, int], Sequence[int]],
    weight_caps: Mapping[str, int],
    bias_caps: Mapping[str, int],
    stress_sensitive: Set[str],
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
) -> Tuple[Dict[Tuple[str, int], Tuple[int, int]], Dict[Tuple[str, int, int], Tuple[int, int]]]:
    """Exploits positive-homogeneous `(α W_in, α b_in; W_out / α)` symmetry before rounding shadow params to integers."""
    tset = set(trainable_nodes)
    int_b: Dict[Tuple[str, int], Tuple[int, int]] = {}
    int_w: Dict[Tuple[str, int, int], Tuple[int, int]] = {}
    for (nid, q), vals in sh_b.items():
        bcap = bias_caps[nid]
        int_b[(nid, q)] = (_clamp(_round_div(vals[0], SCALE), 0, bcap), _clamp(_round_div(vals[1], SCALE), 0, bcap))
    for (nid, q, j), vals in sh_w.items():
        wcap = weight_caps[nid]
        int_w[(nid, q, j)] = (_clamp(_round_div(vals[0], SCALE), 0, wcap), _clamp(_round_div(vals[1], SCALE), 0, wcap))

    if not episodes or len(trainable_nodes) <= 1:
        return int_b, int_w

    plan, err = resolve_transport_plan(gp0, episodes[0][0].focus_map())
    if err is not None or plan is None:
        return int_b, int_w

    homog_ops = {"relu_pos", "abs_net", "stress", "net", "pos", "neg"}
    feeds_ext = {ch.source_id for ch in plan.channels if ch.dest_is_external and not ch.source_is_external}

    # Map each internal trainable node H -> list of consumer (consumer_nid, consumer_slot_idx)
    consumers_of: Dict[str, List[Tuple[str, int]]] = {nid: [] for nid in trainable_nodes}
    consumer_slot_multi: Set[Tuple[str, int]] = set()
    used_fields: Dict[str, Set[str]] = {nid: set() for nid in trainable_nodes}
    port_idx_map = {nid: {p.port_id: j for j, p in enumerate(gp0.node_program(nid).input_ports)} for nid in gp0.node_ids()}
    for ch in plan.channels:
        if ch.source_is_external or ch.dest_is_external or ch.source_id not in tset:
            continue
        for fr in ch.field_routes:
            used_fields[ch.source_id].add(fr.output_field)
            sidx = port_idx_map[ch.destination].get(fr.target_slot)
            if sidx is not None:
                key_cs = (ch.destination, sidx)
                if key_cs in consumers_of[ch.source_id]:
                    continue
                consumers_of[ch.source_id].append(key_cs)

    # Mark consumer slots that receive from multiple distinct channels
    slot_counts: Dict[Tuple[str, int], int] = {}
    for ch in plan.channels:
        if ch.dest_is_external:
            continue
        for fr in ch.field_routes:
            sidx = port_idx_map[ch.destination].get(fr.target_slot)
            if sidx is not None:
                k_sc = (ch.destination, sidx)
                slot_counts[k_sc] = slot_counts.get(k_sc, 0) + 1
    consumer_slot_multi = {k for k, cnt in slot_counts.items() if cnt > 1}

    for H in trainable_nodes:
        if H in feeds_ext or H in stress_sensitive:
            continue
        prog_h = gp0.node_program(H)
        if prog_h.num_buckets != 1:
            continue
        fmap_h = prog_h.output_field_map()
        if not used_fields[H] or not all((fn in fmap_h and fmap_h[fn].op in homog_ops) for fn in used_fields[H]):
            continue
        cons = consumers_of[H]
        if not cons:
            continue
        if not all((cn in tset and cn not in stress_sensitive and gp0.node_program(cn).num_buckets == 1 and (cn, sidx) not in consumer_slot_multi) for cn, sidx in cons):
            continue

        # Extract signed net scaled parameters V_in of H and V_out of downstream weights
        in_b_s = sh_b[(H, 0)][0] - sh_b[(H, 0)][1]
        in_w_s = [sh_w[(H, 0, j)][0] - sh_w[(H, 0, j)][1] for j in range(len(prog_h.input_ports))]
        out_w_s = [sh_w[(cn, 0, sidx)][0] - sh_w[(cn, 0, sidx)][1] for cn, sidx in cons]

        max_abs_in = max([abs(in_b_s)] + [abs(v) for v in in_w_s])
        max_abs_out = max([abs(v) for v in out_w_s])
        if max_abs_out < (SCALE // 4) or max_abs_in < (SCALE // 4):
            int_b[(H, 0)] = (0, 0)
            for j in range(len(prog_h.input_ports)):
                int_w[(H, 0, j)] = (0, 0)
            for cn, sidx in cons:
                int_w[(cn, 0, sidx)] = (0, 0)
            continue

        b_cap_h = bias_caps[H]
        w_cap_h = weight_caps[H]
        out_cap_max = max(weight_caps[cn] for cn, _s in cons)
        in_cap_max = max(b_cap_h, w_cap_h)

        alphas: Set[int] = {SCALE}
        for c_val in out_w_s:
            ac = abs(c_val)
            if ac >= (SCALE // 4):
                for m in range(1, min(out_cap_max, 8) + 1):
                    alphas.add(max(1, _round_div(ac, m)))
        for u_val in [in_b_s] + in_w_s:
            au = abs(u_val)
            if au >= (SCALE // 4):
                for m in range(1, min(in_cap_max, 8) + 1):
                    alphas.add(max(1, _round_div(m * SCALE * SCALE, au)))

        best_gauge = None
        for alpha_s in sorted(alphas):
            bs_s = _round_div(in_b_s * alpha_s, SCALE)
            ws_s = [_round_div(v * alpha_s, SCALE) for v in in_w_s]
            cs_s = [_round_div(v * SCALE, alpha_s) for v in out_w_s]

            bi = _round_div(bs_s, SCALE)
            wi = [_round_div(v, SCALE) for v in ws_s]
            ci = [_round_div(v, SCALE) for v in cs_s]

            if abs(bi) > b_cap_h or any(abs(v) > w_cap_h for v in wi):
                continue
            if any(abs(ci[idx_c]) > weight_caps[cons[idx_c][0]] for idx_c in range(len(cons))):
                continue

            dist = abs(bs_s - bi * SCALE) + sum(abs(v - vi * SCALE) for v, vi in zip(ws_s, wi)) + sum(abs(v - ci_v * SCALE) for v, ci_v in zip(cs_s, ci))
            norm1_g = abs(bi) + sum(abs(v) for v in wi) + sum(abs(v) for v in ci)
            cand_g = (dist, norm1_g, bi, wi, ci)
            if best_gauge is None or cand_g < best_gauge:
                best_gauge = cand_g

        if best_gauge is not None:
            _dist, _n1, bi, wi, ci = best_gauge
            int_b[(H, 0)] = (bi, 0) if bi >= 0 else (0, -bi)
            for j, wv in enumerate(wi):
                int_w[(H, 0, j)] = (wv, 0) if wv >= 0 else (0, -wv)
            for idx_c, (cn, sidx) in enumerate(cons):
                cv = ci[idx_c]
                int_w[(cn, 0, sidx)] = (cv, 0) if cv >= 0 else (0, -cv)

    return int_b, int_w


def prune_dead_and_redundant_nodes(
    gp_cand: GraphProgramV2,
    gp0: GraphProgramV2,
    trainable_nodes: Sequence[str],
    episodes: Sequence[Tuple[LiveSnapshotV2, Sequence[ExternalFrameV2], Sequence[SupervisionTarget], Sequence[SupervisionTarget]]],
    *,
    use_old_supervision: bool,
    stress_sensitive: Set[str],
) -> GraphProgramV2:
    """Zeroes phantom dead internal nodes and prunes redundant exact-zero hidden units cleanly."""
    if not episodes or len(trainable_nodes) <= 1:
        return gp_cand
    plan, err = resolve_transport_plan(gp_cand, episodes[0][0].focus_map())
    if err is not None or plan is None:
        return gp_cand

    tset = set(trainable_nodes)
    feeds_ext = {ch.source_id for ch in plan.channels if ch.dest_is_external and not ch.source_is_external}
    consumers_of: Dict[str, List[Tuple[str, int]]] = {nid: [] for nid in trainable_nodes}
    port_idx_map = {nid: {p.port_id: j for j, p in enumerate(gp_cand.node_program(nid).input_ports)} for nid in gp_cand.node_ids()}
    for ch in plan.channels:
        if ch.source_is_external or ch.dest_is_external or ch.source_id not in tset:
            continue
        for fr in ch.field_routes:
            sidx = port_idx_map[ch.destination].get(fr.target_slot)
            if sidx is not None and (ch.destination, sidx) not in consumers_of[ch.source_id]:
                consumers_of[ch.source_id].append((ch.destination, sidx))

    b_map = {(nid, q): (gp_cand.node_program(nid).bias[q].pos, gp_cand.node_program(nid).bias[q].neg) for nid in trainable_nodes for q in range(gp_cand.node_program(nid).num_buckets)}
    w_map = {(nid, q, j): (gp_cand.node_program(nid).weights[q][j].pos, gp_cand.node_program(nid).weights[q][j].neg) for nid in trainable_nodes for q in range(gp_cand.node_program(nid).num_buckets) for j in range(len(gp_cand.node_program(nid).input_ports))}

    def zero_hidden(H: str, bm: Dict[Tuple[str, int], Tuple[int, int]], wm: Dict[Tuple[str, int, int], Tuple[int, int]]) -> bool:
        changed = False
        if bm[(H, 0)] != (0, 0):
            bm[(H, 0)] = (0, 0)
            changed = True
        for j in range(len(gp_cand.node_program(H).input_ports)):
            if wm[(H, 0, j)] != (0, 0):
                wm[(H, 0, j)] = (0, 0)
                changed = True
        for cn, sidx in consumers_of.get(H, ()):
            if wm[(cn, 0, sidx)] != (0, 0):
                wm[(cn, 0, sidx)] = (0, 0)
                changed = True
        return changed

    # 1. Dead-node check across all replay episodes
    active_nonzero: Dict[str, bool] = {nid: False for nid in trainable_nodes}
    for snap0, frames, _nt, _ot in episodes:
        snap_v = LiveSnapshotV2(gp_cand.graph_version, snap0.tick_idx, snap0.live_step_seq, snap0.node_buckets, snap0.principal_focus, snap0.channel_buffers, snap0.draining_packets)
        tape = replay_graph_with_tape(gp_cand, snap_v, frames)
        for (_t, nid), nst in tape.node_steps.items():
            if nid in active_nonzero and not active_nonzero[nid]:
                for _fn, fv in nst.public_fields:
                    if isinstance(fv, Bipolar):
                        if fv.pos != 0 or fv.neg != 0:
                            active_nonzero[nid] = True
                            break
                    elif int(fv) != 0:
                        active_nonzero[nid] = True
                        break

    pruned_any = False
    for H in trainable_nodes:
        if H in feeds_ext or H in stress_sensitive or gp_cand.node_program(H).num_buckets != 1:
            continue
        if not consumers_of[H]:
            continue
        if not all((cn in tset and gp_cand.node_program(cn).num_buckets == 1) for cn, _s in consumers_of[H]):
            continue
        if not active_nonzero[H]:
            if zero_hidden(H, b_map, w_map):
                pruned_any = True

    cur_gp = _build_patched_gp(gp0, trainable_nodes, b_map, w_map, gp_cand.graph_version) if pruned_any else gp_cand

    # 2. Occam exact-zero redundancy pruning (drop any internal node whose removal keeps exact error == 0)
    sc_base = _eval_discrete_gp_full(cur_gp, episodes, use_old_supervision=use_old_supervision)
    if sc_base[0] == 0 and sc_base[1] == 0 and sc_base[2] == 0:
        for H in trainable_nodes:
            if H in feeds_ext or H in stress_sensitive or cur_gp.node_program(H).num_buckets != 1:
                continue
            if not consumers_of[H] or not all((cn in tset and cur_gp.node_program(cn).num_buckets == 1) for cn, _s in consumers_of[H]):
                continue
            bm_try = dict(b_map)
            wm_try = dict(w_map)
            if not zero_hidden(H, bm_try, wm_try):
                continue
            gp_try = _build_patched_gp(gp0, trainable_nodes, bm_try, wm_try, cur_gp.graph_version)
            sc_try = _eval_discrete_gp_full(gp_try, episodes, use_old_supervision=use_old_supervision)
            if sc_try[0] == 0 and sc_try[1] == 0 and sc_try[2] == 0 and sc_try[4] < sc_base[4]:
                b_map, w_map = bm_try, wm_try
                cur_gp = gp_try
                sc_base = sc_try

    return cur_gp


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
    weight_caps: Optional[Mapping[str, int]] = None,
    bias_caps: Optional[Mapping[str, int]] = None,
    enable_gauge_align: bool = True,
    enable_dead_prune: bool = True,
    enable_ste_qat: bool = True,
    use_anchor_init: bool = False,
    lr_permille: Optional[int] = None,
) -> BackpropRevisionResult:
    """Pure-integer AdamW bipolar backprop reviser with gauge quotienting, dead-node pruning, and STE-QAT."""
    tset = set(trainable_nodes)
    stress_sensitive = _extract_stress_sensitive_nodes(gp0, episodes)
    eff_w_caps = {nid: int(weight_caps[nid]) if (weight_caps is not None and nid in weight_caps) else max_param for nid in trainable_nodes}
    eff_b_caps = {nid: int(bias_caps[nid]) if (bias_caps is not None and nid in bias_caps) else max_param for nid in trainable_nodes}
    max_w_all = max(eff_w_caps.values(), default=max_param)
    max_b_all = max(eff_b_caps.values(), default=max_param)

    cplan = _compile_static_shadow_graph(gp0, episodes, use_old_supervision=use_old_supervision)
    u_w_map, u_b_map = _infer_parameter_unit_scales(gp0, trainable_nodes, eff_w_caps, eff_b_caps, cplan, episodes)
    d_out_max = max((cplan.d_out.get(n, 1) for n in trainable_nodes), default=1) if cplan is not None else max(
        (r.param_a if r.op == "floordiv_net" else 1 for n in trainable_nodes for r in gp0.node_program(n).output_fields),
        default=1,
    )
    high_res_mode = (max_w_all > 16) or (max_b_all > 16) or (d_out_max > 1)
    small_cap_multilayer = (len(trainable_nodes) > 1) and (not high_res_mode)

    new_ver = gp0.graph_version + 1
    tot_ops = 0

    best_gp = _build_patched_gp(
        gp0,
        trainable_nodes,
        {(nid, q): (gp0.node_program(nid).bias[q].pos, gp0.node_program(nid).bias[q].neg) for nid in trainable_nodes for q in range(gp0.node_program(nid).num_buckets)},
        {(nid, q, j): (gp0.node_program(nid).weights[q][j].pos, gp0.node_program(nid).weights[q][j].neg) for nid in trainable_nodes for q in range(gp0.node_program(nid).num_buckets) for j in range(len(gp0.node_program(nid).input_ports))},
        new_ver,
    )

    def _rank_score(sc_full: Tuple[int, int, int, int, int, int]) -> Tuple[int, int, int, int]:
        eff_old, new_errs, new_l1, new_l2, norm1, _ops = sc_full
        if high_res_mode:
            return (eff_old, new_l2, new_l1, norm1)
        return (eff_old, new_errs, new_l1, norm1)

    sc0_full = _eval_discrete_gp_full(best_gp, episodes, use_old_supervision=use_old_supervision)
    best_rank = _rank_score(sc0_full)
    best_metrics = (sc0_full[0], sc0_full[1], sc0_full[2])
    tot_ops += sc0_full[5]

    rng = (learner_seed * 6364136223846793005 + 17) & ((1 << 64) - 1)
    epochs_tot = 0
    P_CORR = 1000000
    use_b2_slow = (n_epochs >= 240)
    b2_num = 999 if use_b2_slow else 99
    b2_den = 1000 if use_b2_slow else 100

    def project_pair(a_s: int, b_s: int, cap_i: int, stress_keep: bool) -> List[int]:
        cap_s = cap_i * SCALE
        if stress_keep:
            return [_clamp(a_s, 0, cap_s), _clamp(b_s, 0, cap_s)]
        net_s = _clamp(a_s - b_s, -cap_s, cap_s)
        return [net_s, 0] if net_s >= 0 else [0, -net_s]

    # Mean target for optional high-res output bias initialization
    mean_y_s = 0
    if use_anchor_init and episodes:
        ys_flat = [int(tg.target_value) for _s, _f, nts, _o in episodes for tg in nts if isinstance(tg.target_value, int)]
        if ys_flat:
            mean_y_s = _round_div(sum(ys_flat) * d_out_max * SCALE, len(ys_flat))

    feeds_ext_set = cplan.feeds_external if cplan is not None else set(trainable_nodes)

    for restart_idx in range(max(1, n_restarts)):
        sh_b: Dict[Tuple[str, int], List[int]] = {}
        sh_w: Dict[Tuple[str, int, int], List[int]] = {}
        m_b: Dict[Tuple[str, int], List[int]] = {}
        v_b: Dict[Tuple[str, int], List[int]] = {}
        m_w: Dict[Tuple[str, int, int], List[int]] = {}
        v_w: Dict[Tuple[str, int, int], List[int]] = {}

        hidden_nids = [n for n in trainable_nodes if n not in feeds_ext_set]
        h_idx_map = {n: idx for idx, n in enumerate(hidden_nids)}

        for nid_i, nid in enumerate(trainable_nodes):
            prog = gp0.node_program(nid)
            is_ss = nid in stress_sensitive
            multi_n = len(trainable_nodes) > 1
            wc_i = eff_w_caps[nid]
            bc_i = eff_b_caps[nid]
            uw_i = u_w_map[nid]
            is_hidden_relu = (nid in h_idx_map) and any(r.op == "relu_pos" for r in prog.output_fields)

            for q in range(prog.num_buckets):
                b0 = prog.bias[q]
                for j in range(len(prog.input_ports)):
                    w0 = prog.weights[q][j]
                    if use_anchor_init and is_hidden_relu:
                        rng = lcg_next(rng)
                        raw_v = (((rng >> 16) % 13) - 6)
                        if raw_v == 0:
                            raw_v = 3 if ((h_idx_map[nid] + j) % 2 == 0) else -3
                        sv = _round_div(raw_v * uw_i * SCALE, 4)
                        sh_w[(nid, q, j)] = project_pair(sv, 0, wc_i, is_ss)
                    elif use_anchor_init and (nid in feeds_ext_set) and d_out_max > 1:
                        in_src_idx = j
                        sv = (u_w_map[nid] // 4 if (in_src_idx % 2 == 0) else -(u_w_map[nid] // 4)) * SCALE
                        sh_w[(nid, q, j)] = project_pair(sv, 0, wc_i, is_ss)
                    elif restart_idx == 0 and ((not multi_n) or (w0.pos != 0 or w0.neg != 0)):
                        sh_w[(nid, q, j)] = [w0.pos * SCALE, w0.neg * SCALE]
                    else:
                        rng = lcg_next(rng)
                        if multi_n:
                            nz_pool = (-2, -1, 1, 2)
                            init_sv = nz_pool[((rng >> 16) + nid_i + j + restart_idx) % 4] * uw_i * SCALE
                            sh_w[(nid, q, j)] = project_pair(init_sv, 0, wc_i, is_ss)
                        else:
                            jit_w = (((rng >> 16) % 5) - 2) * uw_i * SCALE
                            sh_w[(nid, q, j)] = project_pair(w0.pos * SCALE + jit_w, w0.neg * SCALE, wc_i, is_ss)
                    m_w[(nid, q, j)] = [0, 0]
                    v_w[(nid, q, j)] = [0, 0]

                if use_anchor_init and is_hidden_relu and cplan is not None and cplan.anchor_inputs:
                    k_h = h_idx_map[nid]
                    ep_pick = ((k_h + restart_idx * 3) * len(cplan.anchor_inputs)) // max(1, len(hidden_nids))
                    ep_pick = ep_pick % len(cplan.anchor_inputs)
                    anc = cplan.anchor_inputs[ep_pick].get(nid, ())
                    b_s = -sum((sh_w[(nid, q, j)][0] - sh_w[(nid, q, j)][1]) * anc[j] for j in range(min(len(prog.input_ports), len(anc))))
                    sh_b[(nid, q)] = project_pair(b_s, 0, bc_i, is_ss)
                elif use_anchor_init and (nid in feeds_ext_set) and d_out_max > 1 and mean_y_s != 0:
                    sh_b[(nid, q)] = project_pair(mean_y_s, 0, bc_i, is_ss)
                elif restart_idx == 0:
                    sh_b[(nid, q)] = [b0.pos * SCALE, b0.neg * SCALE]
                else:
                    rng = lcg_next(rng)
                    jit_b = (((rng >> 16) % 3) - 1) * u_b_map[nid] * SCALE
                    sh_b[(nid, q)] = project_pair(b0.pos * SCALE + jit_b, b0.neg * SCALE, bc_i, is_ss)
                m_b[(nid, q)] = [0, 0]
                v_b[(nid, q)] = [0, 0]

        b1p = P_CORR
        b2p = P_CORR
        base_lr_m = int(lr_permille) if lr_permille is not None else (50 if high_res_mode else 250)

        for ep in range(1, n_epochs + 1):
            epochs_tot += 1
            b1p = (b1p * 9) // 10
            b2p = (b2p * b2_num) // b2_den
            bc1 = max(1, P_CORR - b1p)
            bc2 = max(1, P_CORR - b2p)

            leak_div = 0
            if small_cap_multilayer:
                if ep <= n_epochs // 4:
                    leak_div = 8
                elif ep <= n_epochs // 2:
                    leak_div = 16

            use_ste = enable_ste_qat and high_res_mode and (ep > (4 * n_epochs) // 5)

            if cplan is not None:
                gb, gw, _loss_s, ep_ops = _compiled_shadow_forward_backward(
                    cplan,
                    tset,
                    stress_sensitive,
                    sh_b,
                    sh_w,
                    leaky_div=leak_div,
                    use_ste_forward=use_ste,
                    weight_caps=eff_w_caps,
                    bias_caps=eff_b_caps,
                    default_max_param=max_param,
                )
            else:
                gb, gw, _loss_s, ep_ops = _shadow_forward_backward_epoch(
                    gp0,
                    tset,
                    stress_sensitive,
                    sh_b,
                    sh_w,
                    episodes,
                    use_old_supervision=use_old_supervision,
                    leaky_div=leak_div,
                    use_ste_forward=use_ste,
                    weight_caps=eff_w_caps,
                    bias_caps=eff_b_caps,
                    default_max_param=max_param,
                )
            tot_ops += ep_ops

            if high_res_mode:
                if ep <= (2 * n_epochs) // 5:
                    lr_cur_m = base_lr_m
                elif ep <= (3 * n_epochs) // 4:
                    lr_cur_m = max(1, (base_lr_m * 2) // 5)
                else:
                    lr_cur_m = max(1, base_lr_m // 10)
            else:
                if ep <= (n_epochs // 4):
                    lr_cur_m = base_lr_m
                elif ep <= (n_epochs // 2):
                    lr_cur_m = max(1, base_lr_m // 2)
                elif ep <= (3 * n_epochs) // 4:
                    lr_cur_m = max(1, base_lr_m // 4)
                else:
                    lr_cur_m = max(1, base_lr_m // 8)

            q_pull = 1 if ((not high_res_mode) and ep >= (17 * n_epochs) // 20) else 0

            def _opt_update(val_cur: int, m_cur: int, v_cur: int, g_val: int, u_i: int, lr_m_val: int) -> Tuple[int, int, int]:
                if high_res_mode:
                    m_nxt = _round_div(9 * m_cur + g_val, 10)
                    v_nxt = _round_div(b2_num * v_cur + g_val * g_val, b2_den)
                    mh = _round_div(m_nxt * P_CORR, bc1)
                    vh = _round_div(v_nxt * P_CORR, bc2)
                    step_v = _round_div(lr_m_val * u_i * SCALE * mh, 1000 * (math.isqrt(max(0, vh)) + 8))
                else:
                    m_nxt = _round_div(7 * m_cur + 3 * g_val, 10)
                    v_nxt = _round_div(9 * v_cur + g_val * g_val, 10)
                    step_v = _round_div(lr_m_val * u_i * SCALE * m_nxt, 1000 * (math.isqrt(max(0, v_nxt)) + 64))
                return val_cur - step_v, m_nxt, v_nxt

            for k, vals in sh_b.items():
                nid = k[0]
                is_ss = nid in stress_sensitive
                bc_i = eff_b_caps[nid]
                ub_i = u_b_map[nid]
                if is_ss:
                    ss_lr = lr_cur_m if high_res_mode else max(1, lr_cur_m // 2)
                    for ip in (0, 1):
                        g = gb[k][ip]
                        if q_pull:
                            g += _round_div(vals[ip] - _round_div(vals[ip], SCALE) * SCALE, 8)
                        vals[ip], m_b[k][ip], v_b[k][ip] = _opt_update(vals[ip], m_b[k][ip], v_b[k][ip], g, ub_i, ss_lr)
                    sh_b[k] = project_pair(vals[0], vals[1], bc_i, True)
                else:
                    net_cur = vals[0] - vals[1]
                    g_net = gb[k][0] - gb[k][1]
                    if q_pull:
                        g_net += _round_div(net_cur - _round_div(net_cur, SCALE) * SCALE, 8)
                    new_net, m_b[k][0], v_b[k][0] = _opt_update(net_cur, m_b[k][0], v_b[k][0], g_net, ub_i, lr_cur_m)
                    sh_b[k] = project_pair(new_net, 0, bc_i, False)

            for k, vals in sh_w.items():
                nid = k[0]
                is_ss = nid in stress_sensitive
                wc_i = eff_w_caps[nid]
                uw_i = u_w_map[nid]
                if is_ss:
                    ss_lr = lr_cur_m if high_res_mode else max(1, lr_cur_m // 2)
                    for ip in (0, 1):
                        g = gw[k][ip]
                        if q_pull:
                            g += _round_div(vals[ip] - _round_div(vals[ip], SCALE) * SCALE, 8)
                        vals[ip], m_w[k][ip], v_w[k][ip] = _opt_update(vals[ip], m_w[k][ip], v_w[k][ip], g, uw_i, ss_lr)
                    sh_w[k] = project_pair(vals[0], vals[1], wc_i, True)
                else:
                    net_cur = vals[0] - vals[1]
                    g_net = gw[k][0] - gw[k][1]
                    if q_pull:
                        g_net += _round_div(net_cur - _round_div(net_cur, SCALE) * SCALE, 8)
                    new_net, m_w[k][0], v_w[k][0] = _opt_update(net_cur, m_w[k][0], v_w[k][0], g_net, uw_i, lr_cur_m)
                    sh_w[k] = project_pair(new_net, 0, wc_i, False)

            eval_freq = 20 if high_res_mode else (15 if len(trainable_nodes) > 1 else 5)
            if (ep % eval_freq == 0) or (ep == n_epochs):
                if enable_gauge_align and small_cap_multilayer:
                    int_b, int_w = align_homogeneous_gauges(
                        gp0, trainable_nodes, sh_b, sh_w, eff_w_caps, eff_b_caps, stress_sensitive, episodes
                    )
                else:
                    int_b = {
                        k: (_clamp(_round_div(v[0], SCALE), 0, eff_b_caps[k[0]]), _clamp(_round_div(v[1], SCALE), 0, eff_b_caps[k[0]]))
                        for k, v in sh_b.items()
                    }
                    int_w = {
                        k: (_clamp(_round_div(v[0], SCALE), 0, eff_w_caps[k[0]]), _clamp(_round_div(v[1], SCALE), 0, eff_w_caps[k[0]]))
                        for k, v in sh_w.items()
                    }
                cand_gp = _build_patched_gp(gp0, trainable_nodes, int_b, int_w, new_ver)
                if enable_dead_prune and small_cap_multilayer:
                    cand_gp = prune_dead_and_redundant_nodes(
                        cand_gp, gp0, trainable_nodes, episodes, use_old_supervision=use_old_supervision, stress_sensitive=stress_sensitive
                    )
                sc_c = _eval_discrete_gp_full(cand_gp, episodes, use_old_supervision=use_old_supervision)
                tot_ops += sc_c[5]
                rc = _rank_score(sc_c)
                if rc < best_rank:
                    best_rank = rc
                    best_metrics = (sc_c[0], sc_c[1], sc_c[2])
                    best_gp = cand_gp
                if (not high_res_mode) and best_metrics[0] == 0 and best_metrics[1] == 0 and best_metrics[2] == 0:
                    break
        if (not high_res_mode) and best_metrics[0] == 0 and best_metrics[1] == 0 and best_metrics[2] == 0:
            break

    # Local integer coordinate polish around best rounded candidate (small integer regime only)
    if allow_local_polish and (not high_res_mode) and (best_metrics[0] > 0 or best_metrics[1] > 0 or best_metrics[2] > 0):
        cur_b = {(nid, q): (best_gp.node_program(nid).bias[q].pos, best_gp.node_program(nid).bias[q].neg) for nid in trainable_nodes for q in range(best_gp.node_program(nid).num_buckets)}
        cur_w = {(nid, q, j): (best_gp.node_program(nid).weights[q][j].pos, best_gp.node_program(nid).weights[q][j].neg) for nid in trainable_nodes for q in range(best_gp.node_program(nid).num_buckets) for j in range(len(best_gp.node_program(nid).input_ports))}
        n_pol_iters = 4 if len(trainable_nodes) > 1 else 6
        for _pol in range(n_pol_iters):
            improved = False
            for k in sorted(cur_b.keys()):
                nid = k[0]
                bcap = eff_b_caps[nid]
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
                    if not (0 <= np <= bcap and 0 <= nn <= bcap) or (np, nn) == (p0, n0):
                        continue
                    cur_b[k] = (np, nn)
                    cand_p = _build_patched_gp(gp0, trainable_nodes, cur_b, cur_w, new_ver)
                    sc_p = _eval_discrete_gp_full(cand_p, episodes, use_old_supervision=use_old_supervision)
                    tot_ops += sc_p[5]
                    rp = _rank_score(sc_p)
                    if rp < best_rank:
                        best_rank = rp
                        best_metrics = (sc_p[0], sc_p[1], sc_p[2])
                        best_gp = cand_p
                        improved = True
                        p0, n0 = np, nn
                    else:
                        cur_b[k] = (p0, n0)
            for k in sorted(cur_w.keys()):
                nid = k[0]
                wcap = eff_w_caps[nid]
                deltas = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)) if (nid in stress_sensitive) else ((1, -1), (-1, 1), (1, 0), (-1, 0), (0, 1), (0, -1))
                for dp, dn in deltas:
                    p0, n0 = cur_w[k]
                    np, nn = p0 + dp, n0 + dn
                    if not (nid in stress_sensitive) and np > 0 and nn > 0:
                        net_v = np - nn
                        np, nn = (net_v, 0) if net_v >= 0 else (0, -net_v)
                    if not (0 <= np <= wcap and 0 <= nn <= wcap) or (np, nn) == (p0, n0):
                        continue
                    cur_w[k] = (np, nn)
                    cand_p = _build_patched_gp(gp0, trainable_nodes, cur_b, cur_w, new_ver)
                    sc_p = _eval_discrete_gp_full(cand_p, episodes, use_old_supervision=use_old_supervision)
                    tot_ops += sc_p[5]
                    rp = _rank_score(sc_p)
                    if rp < best_rank:
                        best_rank = rp
                        best_metrics = (sc_p[0], sc_p[1], sc_p[2])
                        best_gp = cand_p
                        improved = True
                        p0, n0 = np, nn
                    else:
                        cur_w[k] = (p0, n0)
            if not improved or (best_metrics[0] == 0 and best_metrics[1] == 0 and best_metrics[2] == 0):
                break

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
        new_train_exact_errors=best_metrics[1],
        new_train_l1_loss=best_metrics[2],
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
