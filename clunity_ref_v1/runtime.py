"""CLUnity Reference Implementation v1 — Single-Clock Runtime (`step_node`, `step_graph`).

Strictly obeys Sections 1, 2, 3, and 8 of the CLUnity Engineering Specification:
- Pure evaluation: `step_node` and `step_graph` NEVER mutate live graphs or other nodes.
- Single network clock with explicit `delay == 0` (topological DAG) and `delay == 1` (latched) edges.
- Certified intra-tick zero-tick cycle execution; uncertified zero-tick cycles strictly rejected.
- Optional certified fixed-point skip bound to `(program_digest, q, action, full_inputs_digest)`.
- Pole-wise multi-sender slot summation BEFORE computing stress τ = min(P, N) and checking caps.
- Explicit distinction between ABSENT optional ports and explicit Bipolar(0, 0).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .types_and_algebra import (
    ABSENT,
    BIPOLAR_ZERO,
    Binding,
    Bipolar,
    CertifiedZeroTickCycle,
    DeliveredMessage,
    ExternalFrame,
    FixedPointCert,
    GraphProgram,
    LiveSnapshot,
    NodeObservation,
    NodeProgram,
    PortSpec,
    ReceiverObservation,
    ReceiverSpec,
    ResourceLedger,
    canonical_sha256,
    encode_payload_val,
    require_exact_int,
    require_nonneg_int,
)


@dataclass(frozen=True)
class NodeStepResult:
    q_next: int
    poles: Bipolar
    stress: int
    optional_message: Optional[DeliveredMessage]
    used_fixed_point_skip: bool
    compute_ops: int


@dataclass(frozen=True)
class GraphStepResult:
    snapshot_next: LiveSnapshot
    deliveries: Tuple[DeliveredMessage, ...]
    node_observations: Tuple[NodeObservation, ...]
    receiver_observations: Tuple[ReceiverObservation, ...]
    compute_ops: int


def _inputs_digest(
    program: NodeProgram,
    binding: Optional[Binding],
    inputs: Mapping[str, Any],
    timed_events: Tuple[str, ...],
) -> str:
    """Canonical digest of all observation-scope inputs for replayable fixed-point checks."""
    norm_inputs: Dict[str, Any] = {}
    for p in program.input_ports:
        val = inputs.get(p.port_id, ABSENT)
        norm_inputs[p.port_id] = encode_payload_val(val)
    payload = {
        "binding": None if binding is None else binding.to_json(),
        "inputs": norm_inputs,
        "timed_events": list(timed_events),
    }
    return canonical_sha256(payload)


def _resolve_bipolar_slot_value(port: PortSpec, raw_val: Any) -> Tuple[Bipolar, Any]:
    """Returns `(contribution_to_z, raw_value_for_cond_classifier)`.

    Preserves explicit ABSENT for `InputCondSpec`, while enforcing `port.absent_behavior` for `z`.
    """
    if raw_val is ABSENT:
        if port.absent_behavior == "error":
            raise ValueError(f"Mandatory port {port.port_id!r} received ABSENT")
        if port.absent_behavior == "default_bipolar":
            return port.default_bipolar, ABSENT
        return BIPOLAR_ZERO, ABSENT

    if isinstance(raw_val, Bipolar):
        return raw_val, raw_val

    if port.kind == "scalar":
        iv = require_exact_int(raw_val, f"port[{port.port_id}]")
        bip = Bipolar(iv, 0) if iv >= 0 else Bipolar(0, -iv)
        return bip, iv

    raise TypeError(f"Port {port.port_id!r} expects Bipolar, got {type(raw_val).__name__}: {raw_val!r}")


def step_node(
    program: NodeProgram,
    binding: Optional[Binding],
    q: int,
    action: str,
    inputs: Mapping[str, Any],
    *,
    ledger: Optional[ResourceLedger] = None,
    timed_events: Tuple[str, ...] = (),
) -> NodeStepResult:
    """Pure single-node step (Section 1 & 2).

    `step_node(program, binding, q, action, inputs) -> NodeStepResult(q_next, poles, stress, optional_message)`
    """
    require_nonneg_int(q, "q")
    if not (0 <= q < program.num_buckets):
        raise ValueError(f"Bucket q={q} out of range [0, {program.num_buckets}) for {program.program_id}")
    if action not in program.actions:
        raise ValueError(f"Action {action!r} not in declared actions {program.actions} for {program.program_id}")

    # Optional replayable fixed-point skip (strictly bound to program_digest, q, action, and full inputs)
    if program.fixed_point_certs:
        prog_digest = program.semantic_digest()
        in_digest = _inputs_digest(program, binding, inputs, timed_events)
        for cert in program.fixed_point_certs:
            if (
                cert.program_digest == prog_digest
                and cert.q == q
                and cert.action == action
                and cert.expected_inputs_digest == in_digest
            ):
                opt_msg: Optional[DeliveredMessage] = None
                if binding is not None:
                    fmap = program.output_field_map()
                    total_bits = sum(fmap[fr.output_field].bit_width for fr in binding.field_routes)
                    opt_msg = DeliveredMessage(
                        sender_id=binding.sender_id,
                        receiver_id=binding.receiver_id,
                        target_port=binding.target_port,
                        delay=binding.delay,
                        fields=cert.expected_message_fields,
                        bit_width_total=total_bits,
                    )
                ops = 1  # cert match lookup
                if ledger is not None:
                    ledger.per_tick_ops += ops
                return NodeStepResult(
                    q_next=q,
                    poles=cert.expected_poles,
                    stress=cert.expected_stress,
                    optional_message=opt_msg,
                    used_fixed_point_skip=True,
                    compute_ops=ops,
                )

    # Full forward computation: z = b(q) + Σ_i W_i(q) ⊗ x_i
    ops = 0
    z = program.bias[q]
    ops += 1  # bias read
    resolved_for_cond: Dict[str, Any] = {}
    w_row = program.weights[q]
    for idx, port in enumerate(program.input_ports):
        raw_val = inputs.get(port.port_id, ABSENT)
        bip_in, cond_val = _resolve_bipolar_slot_value(port, raw_val)
        resolved_for_cond[port.port_id] = cond_val
        w = w_row[idx]
        if w != BIPOLAR_ZERO or bip_in != BIPOLAR_ZERO:
            prod = w.mul(bip_in)
            z = z.add(prod)
            ops += 2  # ⊗ + +
        else:
            ops += 1

    # Stress strictly read post-+
    stress = z.stress
    ops += 1

    # Projection π_ν(z): empty binding emits no message, still executes transition T
    optional_message: Optional[DeliveredMessage] = None
    if binding is not None:
        fmap = program.output_field_map()
        emitted_fields: List[Tuple[str, Any]] = []
        total_bits = 0
        for fr in binding.field_routes:
            if fr.output_field not in fmap:
                raise KeyError(
                    f"Binding references undeclared output field {fr.output_field!r} on {program.program_id}"
                )
            rule = fmap[fr.output_field]
            val = rule.evaluate(z)
            emitted_fields.append((fr.output_field, val))
            total_bits += rule.bit_width
            ops += rule.readout_cost
        optional_message = DeliveredMessage(
            sender_id=binding.sender_id,
            receiver_id=binding.receiver_id,
            target_port=binding.target_port,
            delay=binding.delay,
            fields=tuple(emitted_fields),
            bit_width_total=total_bits,
        )

    # State transition q' = T(q, action, [x]_~)
    cond_list: List[int] = []
    for cspec in program.input_conds:
        raw_c = resolved_for_cond.get(cspec.slot_id, inputs.get(cspec.slot_id, ABSENT))
        cond_list.append(cspec.classify(raw_c))
        ops += cspec.cond_cost
    cond_tuple = tuple(cond_list)

    if program.factored_transition is not None:
        # Stage 2: Execute separately stored internal factor tables (F, G, ...) + dep_cond_tables directly on `q`!
        ft = program.factored_transition
        pre_vals = ft.decode(q)
        next_vals: Dict[str, int] = {}
        for factor in ft.factors:
            dep_conds: List[int] = []
            for dep_name, cond_tbl in zip(factor.dep_factors, factor.dep_cond_tables):
                dep_conds.append(cond_tbl[pre_vals[dep_name]])
                ops += 1  # condition classifier lookup
            ext_conds = tuple(cond_tuple[idx] for idx in factor.ext_cond_indices)
            ft_map = factor.transition_map()
            fkey = (pre_vals[factor.factor_name], action, tuple(dep_conds), ext_conds)
            if fkey not in ft_map:
                raise KeyError(
                    f"Undefined factored transition {fkey!r} on factor {factor.factor_name!r} of {program.program_id!r}"
                )
            next_vals[factor.factor_name] = ft_map[fkey]
            ops += 1  # local factor table lookup
        q_next = ft.encode(next_vals)
    else:
        tmap = program.transition_map()
        key = (q, action, cond_tuple)
        if key not in tmap:
            raise KeyError(f"Undefined transition {key!r} on program {program.program_id!r}")
        q_next = tmap[key]
        ops += 1  # transition table lookup

    if ledger is not None:
        ledger.per_tick_ops += ops

    return NodeStepResult(
        q_next=q_next,
        poles=z,
        stress=stress,
        optional_message=optional_message,
        used_fixed_point_skip=False,
        compute_ops=ops,
    )


def certify_node_fixed_point(
    program: NodeProgram,
    binding: Optional[Binding],
    q: int,
    action: str,
    inputs: Mapping[str, Any],
    *,
    timed_events: Tuple[str, ...] = (),
) -> Optional[FixedPointCert]:
    """Constructs a replayable FixedPointCert ONLY if evaluating `step_node` truly yields `q_next == q`.

    Never grants skip based on zero stress or same inputs alone (Section 3).
    """
    # Strip existing certs before verifying ground truth
    plain_prog = NodeProgram(
        program_id=program.program_id,
        version=program.version,
        num_buckets=program.num_buckets,
        capacity_limit=program.capacity_limit,
        init_bucket=program.init_bucket,
        actions=program.actions,
        input_ports=program.input_ports,
        bias=program.bias,
        weights=program.weights,
        input_conds=program.input_conds,
        transitions=program.transitions,
        output_fields=program.output_fields,
        factored_transition=program.factored_transition,
        fixed_point_certs=(),
    )
    res = step_node(plain_prog, binding, q, action, inputs, timed_events=timed_events)
    if res.q_next != q:
        return None
    msg_fields = () if res.optional_message is None else res.optional_message.fields
    canon_inputs = tuple(
        (p.port_id, inputs[p.port_id])
        for p in plain_prog.input_ports
        if p.port_id in inputs and inputs[p.port_id] is not ABSENT
    )
    return FixedPointCert(
        program_digest=plain_prog.semantic_digest(),
        q=q,
        action=action,
        expected_inputs_digest=_inputs_digest(plain_prog, binding, inputs, timed_events),
        expected_poles=res.poles,
        expected_stress=res.stress,
        expected_message_fields=msg_fields,
        expected_inputs=canon_inputs,
        expected_timed_events=tuple(timed_events),
    )


def verify_fixed_point_cert(
    program: NodeProgram,
    binding: Optional[Binding],
    cert: FixedPointCert,
) -> Tuple[bool, str]:
    """Independently replays `step_node` without certs and verifies EVERY field of `cert`."""
    plain_prog = NodeProgram(
        program_id=program.program_id,
        version=program.version,
        num_buckets=program.num_buckets,
        capacity_limit=program.capacity_limit,
        init_bucket=program.init_bucket,
        actions=program.actions,
        input_ports=program.input_ports,
        bias=program.bias,
        weights=program.weights,
        input_conds=program.input_conds,
        transitions=program.transitions,
        output_fields=program.output_fields,
        factored_transition=program.factored_transition,
        fixed_point_certs=(),
    )
    if cert.program_digest != plain_prog.semantic_digest():
        return False, f"INVALID_FIXED_POINT_CERT_DIGEST:{program.program_id}"
    if not (0 <= cert.q < plain_prog.num_buckets):
        return False, f"INVALID_FIXED_POINT_CERT_BUCKET:{program.program_id}:{cert.q}"
    if cert.action not in plain_prog.actions:
        return False, f"INVALID_FIXED_POINT_CERT_ACTION:{program.program_id}:{cert.action}"
    in_dict = dict(cert.expected_inputs)
    recomputed_in_digest = _inputs_digest(plain_prog, binding, in_dict, cert.expected_timed_events)
    if recomputed_in_digest != cert.expected_inputs_digest:
        return False, f"INVALID_FIXED_POINT_CERT_INPUTS_DIGEST:{program.program_id}"
    try:
        res = step_node(
            plain_prog,
            binding,
            cert.q,
            cert.action,
            in_dict,
            timed_events=cert.expected_timed_events,
        )
    except Exception as exc:
        return False, f"INVALID_FIXED_POINT_CERT_REPLAY_ERROR:{program.program_id}:{exc}"
    if res.q_next != cert.q:
        return False, f"INVALID_FIXED_POINT_CERT_NOT_FIXED:{program.program_id}:{cert.q}->{res.q_next}"
    if res.poles != cert.expected_poles or res.stress != cert.expected_stress:
        return False, f"INVALID_FIXED_POINT_CERT_POLES_OR_STRESS_MISMATCH:{program.program_id}"
    actual_fields = () if res.optional_message is None else res.optional_message.fields
    if actual_fields != cert.expected_message_fields:
        return False, f"INVALID_FIXED_POINT_CERT_MESSAGE_MISMATCH:{program.program_id}"
    return True, "OK"


# ---------------------------------------------------------------------------
# Zero-Tick Topological Scheduling & Certified Cycle Detection (Section 3)
# ---------------------------------------------------------------------------

def compute_zero_tick_schedule(
    gp: GraphProgram,
) -> Tuple[List[Union[str, CertifiedZeroTickCycle]], Optional[List[str]]]:
    """Computes deterministic zero-tick evaluation schedule over nodes and certified cycle components.

    Returns `(schedule, uncertified_cycle_nodes_or_None)`.
    """
    node_set = set(gp.node_ids())
    bmap = gp.binding_map()

    # Map each node to its certified cycle component (if any)
    node_to_cyc: Dict[str, CertifiedZeroTickCycle] = {}
    for cyc in gp.certified_cycles:
        for m in cyc.member_nodes:
            if m not in node_set:
                raise ValueError(f"CertifiedZeroTickCycle references unknown node {m!r}")
            if m in node_to_cyc:
                raise ValueError(f"Node {m!r} belongs to multiple CertifiedZeroTickCycles")
            node_to_cyc[m] = cyc

    # Build contracted dependency graph: unit_id -> set of downstream unit_ids on delay==0 edges
    def unit_of(nid: str) -> str:
        return f"__cyc__:{node_to_cyc[nid].component_id}" if nid in node_to_cyc else nid

    units: Dict[str, Union[str, CertifiedZeroTickCycle]] = {}
    for nid in sorted(node_set):
        u = unit_of(nid)
        if u not in units:
            units[u] = node_to_cyc[nid] if nid in node_to_cyc else nid

    adj: Dict[str, Set[str]] = {u: set() for u in units}
    indeg: Dict[str, int] = {u: 0 for u in units}

    for nid in sorted(node_set):
        b = bmap[nid]
        if b is None or b.delay != 0:
            continue
        if b.receiver_id not in node_set:
            continue  # external receiver sink
        u_src = unit_of(nid)
        u_dst = unit_of(b.receiver_id)
        if u_src == u_dst:
            if nid not in node_to_cyc:
                # Self-loop on delay==0 without cycle certification
                return [], [nid]
            continue  # internal edge inside certified cycle
        if u_dst not in adj[u_src]:
            adj[u_src].add(u_dst)
            indeg[u_dst] += 1

    # Kahn's algorithm with lexicographic determinism
    ready = sorted([u for u, d in indeg.items() if d == 0])
    order: List[Union[str, CertifiedZeroTickCycle]] = []
    visited: Set[str] = set()
    while ready:
        cur = ready.pop(0)
        visited.add(cur)
        order.append(units[cur])
        for nxt in sorted(adj[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort()

    if len(visited) != len(units):
        remaining = sorted(u for u in units if u not in visited)
        return [], remaining

    return order, None


def _accumulate_slot_delivery(
    slot_map: Dict[str, PortSpec],
    accum: Dict[str, Any],
    target_slot: str,
    val: Any,
) -> None:
    """Accumulates one field delivery into `target_slot`: bipolar slots sum pole-wise."""
    if val is ABSENT:
        return
    if target_slot not in slot_map:
        raise KeyError(f"Delivery to undeclared slot {target_slot!r}")
    pspec = slot_map[target_slot]
    if pspec.kind == "bipolar":
        bip = val if isinstance(val, Bipolar) else (
            Bipolar(val, 0) if require_exact_int(val, target_slot) >= 0 else Bipolar(0, -val)
        )
        prev = accum.get(target_slot, ABSENT)
        accum[target_slot] = bip if prev is ABSENT else prev.add(bip)
    else:
        # Scalar/encoded field
        prev = accum.get(target_slot, ABSENT)
        if prev is ABSENT:
            accum[target_slot] = val
        else:
            # Distinct scalar contributions to same slot are rejected unless identical or tuple-packed
            raise ValueError(f"Multiple conflicting scalar deliveries to scalar slot {target_slot!r}")


def validate_external_input_value(node_id: str, pspec: PortSpec, val: Any) -> None:
    """Authoritative runtime validator for a single external input value on `node_id.pspec.port_id`."""
    if val is ABSENT:
        return
    if pspec.kind == "bipolar":
        if isinstance(val, Bipolar):
            if val.pos > pspec.max_val or val.neg > pspec.max_val:
                raise ValueError(
                    f"External input {val} exceeds bipolar port domain max_val={pspec.max_val} on {node_id}.{pspec.port_id}"
                )
        else:
            iv = require_exact_int(val, f"{node_id}.{pspec.port_id}")
            if abs(iv) > pspec.max_val:
                raise ValueError(
                    f"External input {iv} exceeds bipolar port domain max_val={pspec.max_val} on {node_id}.{pspec.port_id}"
                )
    else:
        iv = require_exact_int(val, f"{node_id}.{pspec.port_id}")
        if not (pspec.min_val <= iv <= pspec.max_val):
            raise ValueError(
                f"External input {iv} outside scalar port domain [{pspec.min_val}, {pspec.max_val}] on {node_id}.{pspec.port_id}"
            )


def legal_external_values_for_port(
    port: PortSpec,
    cond_specs_on_port: Sequence[Any],
    is_internally_wired: bool,
) -> Tuple[List[Any], bool]:
    """Single authoritative enumerator of legal external input values for `port` (shared by Gate 3 & Gate 4).

    - Exhaustively enumerates ALL legal values when finite small domain (`bipolar` `(max_val+1)^2 <= 25`,
      `scalar` `span <= 25`), returning `is_exhaustive = True`.
    - For larger domains, includes ALL basis/unit/corner vectors `(0,0),(1,0),(0,1),(1,1),(M,0),(0,M),(M,M)`
      + condition-classifier reps to catch counterexamples immediately, returning `is_exhaustive = False`.
    """
    vals: List[Any] = []
    if port.optional and not is_internally_wired:
        vals.append(ABSENT)

    if port.kind == "bipolar":
        if (port.max_val + 1) * (port.max_val + 1) <= 25:
            for p in range(port.max_val + 1):
                for n in range(port.max_val + 1):
                    vals.append(Bipolar(p, n))
            return vals, True
        u1 = min(1, port.max_val)
        cands: List[Bipolar] = [
            BIPOLAR_ZERO,
            Bipolar(u1, 0),
            Bipolar(0, u1),
            Bipolar(u1, u1),
            Bipolar(port.max_val, 0),
            Bipolar(0, port.max_val),
            Bipolar(port.max_val, port.max_val),
        ]
        for cspec in cond_specs_on_port:
            if cspec.op == "net_map":
                for k, _ in cspec.value_map:
                    if 0 <= k <= port.max_val:
                        cands.append(Bipolar(k, 0))
                    elif -port.max_val <= k < 0:
                        cands.append(Bipolar(0, -k))
            elif cspec.op == "stress_ge" and 0 <= cspec.param <= port.max_val:
                cands.append(Bipolar(cspec.param, cspec.param))
        seen: Set[Bipolar] = set()
        for c in cands:
            if c not in seen:
                seen.add(c)
                vals.append(c)
        return vals, False

    if port.max_val - port.min_val + 1 <= 25:
        vals.extend(range(port.min_val, port.max_val + 1))
        return vals, True
    scands = {port.min_val, port.max_val}
    for v in (-1, 0, 1):
        if port.min_val <= v <= port.max_val:
            scands.add(v)
    for cspec in cond_specs_on_port:
        if cspec.op == "net_map":
            for k, _ in cspec.value_map:
                if port.min_val <= k <= port.max_val:
                    scands.add(k)
    vals.extend(sorted(scands))
    return vals, False


def enumerate_legal_external_frames(
    gp: GraphProgram,
    *,
    max_frames: int = 4096,
) -> Tuple[List[ExternalFrame], bool]:
    """Single authoritative legal single-tick `(per-node actions, external_inputs)` frame generator.

    Shared by Gate 3 Hot Handoff BFS and Gate 4 CertifiedZeroTickCycle replay so runtime and commit gates
    obey the EXACT same definition of legal frames:
      1. Actions ALWAYS take the full per-node Cartesian product `Π_i actions(node_i)` (NEVER collapsed
         to broadcast-only when nodes happen to share action names!).
      2. External inputs cover EVERY port accepting external inputs at runtime (including internally-wired
         bipolar ports, skipping only internally-wired scalar ports where runtime forbids collision).
      3. Returns `(frames, is_exhaustive)` — callers MUST NOT certify equivalence or cycle convergence
         when `is_exhaustive` is `False`!
    """
    nids = sorted(gp.node_ids())
    node_set = set(nids)
    internally_wired: Set[Tuple[str, str]] = set()
    for _, b in gp.bindings:
        if b is not None and b.receiver_id in node_set:
            for fr in b.field_routes:
                internally_wired.add((b.receiver_id, fr.target_slot))

    ext_port_choices: List[Tuple[str, str, List[Any]]] = []
    all_exhaustive = True
    for nid in nids:
        prog = gp.node_program(nid)
        for port in prog.input_ports:
            is_wired = (nid, port.port_id) in internally_wired
            if is_wired and port.kind == "scalar":
                continue
            conds = [c for c in prog.input_conds if c.slot_id == port.port_id]
            vals, port_exh = legal_external_values_for_port(port, conds, is_wired)
            if not port_exh:
                all_exhaustive = False
            ext_port_choices.append((nid, port.port_id, vals))

    # Full per-node action Cartesian product (NEVER collapse to broadcast!)
    act_sets = [gp.node_program(nid).actions for nid in nids]
    total_act_combos = 1
    for aset in act_sets:
        total_act_combos *= len(aset)

    total_in_combos = 1
    for _, _, vlist in ext_port_choices:
        total_in_combos *= len(vlist)

    if total_act_combos * total_in_combos > max_frames:
        all_exhaustive = False

    frames: List[ExternalFrame] = []
    for act_combo in itertools.product(*act_sets):
        ad = dict(zip(nids, act_combo))
        if not ext_port_choices:
            frames.append(ExternalFrame(actions=ad))
            if len(frames) >= max_frames:
                return frames, False
        else:
            for in_combo in itertools.product(*[x[2] for x in ext_port_choices]):
                ext_in: Dict[str, Dict[str, Any]] = {}
                for (nid, pid, _), val in zip(ext_port_choices, in_combo):
                    if val is not ABSENT:
                        ext_in.setdefault(nid, {})[pid] = val
                frames.append(ExternalFrame(actions=ad, external_inputs=ext_in))
                if len(frames) >= max_frames:
                    return frames, False
    return frames, all_exhaustive


def _assemble_node_inputs(
    node_id: str,
    program: NodeProgram,
    external_frame: ExternalFrame,
    gp: GraphProgram,
    snapshot_delayed: Mapping[str, Optional[Dict[str, Any]]],
    current_zero_tick_msgs: Mapping[str, DeliveredMessage],
) -> Dict[str, Any]:
    """Collects external inputs + 1-tick latched incoming edges + 0-tick incoming edges."""
    slot_map = {p.port_id: p for p in program.input_ports}
    accum: Dict[str, Any] = {}

    # Identify internally-wired scalar slots (forbid external scalar collision consistently across all ticks)
    wired_scalar_slots: Set[str] = set()
    for _sid, _b in gp.bindings:
        if _b is not None and _b.receiver_id == node_id:
            for _fr in _b.field_routes:
                if _fr.target_slot in slot_map and slot_map[_fr.target_slot].kind == "scalar":
                    wired_scalar_slots.add(_fr.target_slot)

    # 1. External inputs (strictly validated against declared PortSpec legal domain!)
    ext_for_node = external_frame.external_inputs.get(node_id, {})
    for sid, val in sorted(ext_for_node.items()):
        if sid in slot_map:
            if val is not ABSENT and sid in wired_scalar_slots:
                raise ValueError(f"External scalar input forbidden on internally-wired scalar slot {node_id}.{sid}")
            validate_external_input_value(node_id, slot_map[sid], val)
            _accumulate_slot_delivery(slot_map, accum, sid, val)

    # 2. Incoming edges from other nodes
    for sender_id, binding in sorted(gp.bindings, key=lambda x: x[0]):
        if binding is None or binding.receiver_id != node_id:
            continue
        if binding.delay == 1:
            latched = snapshot_delayed.get(sender_id)
            if latched is None:
                continue  # ABSENT on this tick
            for fr in binding.field_routes:
                if fr.output_field in latched:
                    _accumulate_slot_delivery(slot_map, accum, fr.target_slot, latched[fr.output_field])
        else:
            msg = current_zero_tick_msgs.get(sender_id)
            if msg is None:
                continue
            fdict = msg.field_dict()
            for fr in binding.field_routes:
                if fr.output_field in fdict:
                    _accumulate_slot_delivery(slot_map, accum, fr.target_slot, fdict[fr.output_field])

    return accum


def _action_for_node(node_id: str, prog: NodeProgram, frame: ExternalFrame) -> str:
    if node_id in frame.actions:
        return frame.actions[node_id]
    if "*" in frame.actions:
        return frame.actions["*"]
    if len(prog.actions) == 1:
        return prog.actions[0]
    raise KeyError(f"Missing action for node {node_id!r} in ExternalFrame")


def step_graph(
    gp: GraphProgram,
    snapshot: LiveSnapshot,
    external_frame: ExternalFrame,
    *,
    ledger: Optional[ResourceLedger] = None,
) -> GraphStepResult:
    """Single network clock step (Section 1 & 3).

    `step_graph(version, snapshot, external_frame) -> GraphStepResult(snapshot_next, deliveries, observations)`
    """
    if snapshot.graph_version != gp.graph_version:
        raise ValueError(
            f"Snapshot graph_version ({snapshot.graph_version}) != GraphProgram version ({gp.graph_version})"
        )

    schedule, bad_cycle = compute_zero_tick_schedule(gp)
    if bad_cycle is not None:
        raise ValueError(f"Uncertified zero-tick cycle detected: {bad_cycle}")

    cur_buckets = snapshot.bucket_map()
    snapshot_delayed = snapshot.delayed_map()
    bmap = gp.binding_map()
    node_set = set(gp.node_ids())
    rec_map = gp.receiver_map()

    if set(cur_buckets.keys()) != node_set:
        raise ValueError("LiveSnapshot node_buckets keys do not match GraphProgram node_ids")

    staged_next_buckets: Dict[str, int] = {}
    staged_next_delayed: Dict[str, Optional[Tuple[Tuple[str, Any], ...]]] = {}
    current_zero_tick_msgs: Dict[str, DeliveredMessage] = {}
    node_obs: Dict[str, NodeObservation] = {}
    tick_deliveries: List[DeliveredMessage] = []
    total_ops = 0

    # First, publish any delay==1 deliveries arriving from `snapshot_delayed` to external receivers
    for sender_id, binding in sorted(gp.bindings, key=lambda x: x[0]):
        if binding is None or binding.delay != 1:
            continue
        latched = snapshot_delayed.get(sender_id)
        if latched is None:
            continue
        fmap = gp.node_program(sender_id).output_field_map()
        bits = sum(fmap[fr.output_field].bit_width for fr in binding.field_routes if fr.output_field in fmap)
        fields_tuple = tuple((fr.output_field, latched[fr.output_field]) for fr in binding.field_routes if fr.output_field in latched)
        dmsg = DeliveredMessage(
            sender_id=sender_id,
            receiver_id=binding.receiver_id,
            target_port=binding.target_port,
            delay=1,
            fields=fields_tuple,
            bit_width_total=bits,
        )
        if binding.receiver_id in rec_map:
            tick_deliveries.append(dmsg)
        if ledger is not None:
            ledger.cross_edge_transfers += 1
            ledger.cross_edge_bits += bits

    # Evaluate zero-tick topological schedule (using pre-step buckets; stage next buckets)
    for unit in schedule:
        if isinstance(unit, str):
            nid = unit
            prog = gp.node_program(nid)
            binding = bmap[nid]
            q_before = cur_buckets[nid]
            act = _action_for_node(nid, prog, external_frame)
            node_in = _assemble_node_inputs(nid, prog, external_frame, gp, snapshot_delayed, current_zero_tick_msgs)
            res = step_node(
                prog,
                binding,
                q_before,
                act,
                node_in,
                ledger=ledger,
                timed_events=external_frame.timed_events,
            )
            total_ops += res.compute_ops
            staged_next_buckets[nid] = res.q_next
            node_obs[nid] = NodeObservation(
                node_id=nid,
                q_before=q_before,
                q_next=res.q_next,
                poles=res.poles,
                stress=res.stress,
                used_fixed_point_skip=res.used_fixed_point_skip,
            )
            if binding is not None and res.optional_message is not None:
                if binding.delay == 0:
                    current_zero_tick_msgs[nid] = res.optional_message
                    if binding.receiver_id in rec_map:
                        tick_deliveries.append(res.optional_message)
                    if ledger is not None:
                        ledger.cross_edge_transfers += 1
                        ledger.cross_edge_bits += res.optional_message.bit_width_total
                else:
                    # Latched for tick t+1
                    staged_next_delayed[nid] = res.optional_message.fields
            elif binding is not None and binding.delay == 1:
                staged_next_delayed[nid] = None
        else:
            # Certified zero-tick cycle component
            cyc: CertifiedZeroTickCycle = unit
            if not cyc.verified_unique_convergence:
                raise ValueError(f"Cycle component {cyc.component_id!r} lacks verified convergence")
            # Initialize internal zero-tick messages from cert
            init_map = {sid: dict(fields) for sid, fields in cyc.init_edge_values}
            for sid in cyc.member_nodes:
                b = bmap[sid]
                if b is not None and b.delay == 0 and b.receiver_id in cyc.member_nodes:
                    init_f = init_map.get(sid)
                    if init_f is not None:
                        fmap = gp.node_program(sid).output_field_map()
                        bits = sum(fmap[fr.output_field].bit_width for fr in b.field_routes)
                        current_zero_tick_msgs[sid] = DeliveredMessage(
                            sender_id=sid,
                            receiver_id=b.receiver_id,
                            target_port=b.target_port,
                            delay=0,
                            fields=tuple((fr.output_field, init_f[fr.output_field]) for fr in b.field_routes),
                            bit_width_total=bits,
                        )
            converged = False
            last_res: Dict[str, NodeStepResult] = {}
            for _sub in range(cyc.max_substeps):
                prev_internal = {
                    sid: current_zero_tick_msgs[sid].fields
                    for sid in cyc.member_nodes
                    if sid in current_zero_tick_msgs
                }
                for nid in cyc.eval_order:
                    prog = gp.node_program(nid)
                    binding = bmap[nid]
                    q_before = cur_buckets[nid]
                    act = _action_for_node(nid, prog, external_frame)
                    node_in = _assemble_node_inputs(
                        nid, prog, external_frame, gp, snapshot_delayed, current_zero_tick_msgs
                    )
                    res = step_node(
                        prog,
                        binding,
                        q_before,
                        act,
                        node_in,
                        ledger=ledger,
                        timed_events=external_frame.timed_events,
                    )
                    total_ops += res.compute_ops
                    last_res[nid] = res
                    if binding is not None and binding.delay == 0 and res.optional_message is not None:
                        current_zero_tick_msgs[nid] = res.optional_message
                cur_internal = {
                    sid: current_zero_tick_msgs[sid].fields
                    for sid in cyc.member_nodes
                    if sid in current_zero_tick_msgs
                }
                if cur_internal == prev_internal:
                    converged = True
                    break
            if not converged:
                raise RuntimeError(
                    f"Certified zero-tick cycle {cyc.component_id!r} failed to converge in {cyc.max_substeps} substeps"
                )
            for nid in cyc.member_nodes:
                res = last_res[nid]
                binding = bmap[nid]
                staged_next_buckets[nid] = res.q_next
                node_obs[nid] = NodeObservation(
                    node_id=nid,
                    q_before=cur_buckets[nid],
                    q_next=res.q_next,
                    poles=res.poles,
                    stress=res.stress,
                    used_fixed_point_skip=res.used_fixed_point_skip,
                )
                if binding is not None and res.optional_message is not None:
                    if binding.delay == 0 and binding.receiver_id in rec_map:
                        tick_deliveries.append(res.optional_message)
                        if ledger is not None:
                            ledger.cross_edge_transfers += 1
                            ledger.cross_edge_bits += res.optional_message.bit_width_total
                    elif binding.delay == 1:
                        staged_next_delayed[nid] = res.optional_message.fields

    # Aggregate deliveries per external ReceiverSpec (pole-wise sum BEFORE stress cap check!)
    rec_obs_list: List[ReceiverObservation] = []
    for rid in sorted(rec_map.keys()):
        rspec = rec_map[rid]
        smap = rspec.slot_map()
        accum: Dict[str, Any] = {}
        for msg in tick_deliveries:
            if msg.receiver_id != rid:
                continue
            b = bmap[msg.sender_id]
            if b is None:
                continue
            fdict = msg.field_dict()
            for fr in b.field_routes:
                if fr.output_field in fdict:
                    _accumulate_slot_delivery(smap, accum, fr.target_slot, fdict[fr.output_field])

        slot_vals: List[Tuple[str, Any]] = []
        slot_stresses: List[Tuple[str, int]] = []
        overloads: List[str] = []
        for s in rspec.slots:
            val = accum.get(s.port_id, ABSENT)
            if val is ABSENT:
                if s.absent_behavior == "error":
                    overloads.append(f"{s.port_id}:MISSING_MANDATORY")
                elif s.absent_behavior == "default_bipolar":
                    val = s.default_bipolar
            slot_vals.append((s.port_id, val))
            if s.kind == "bipolar" and isinstance(val, Bipolar):
                st = val.stress
                slot_stresses.append((s.port_id, st))
                if s.stress_cap is not None and st > s.stress_cap:
                    overloads.append(s.port_id)
                elif s.max_pole_cap is not None and max(val.pos, val.neg) > s.max_pole_cap:
                    overloads.append(s.port_id)
        rec_obs_list.append(
            ReceiverObservation(
                receiver_id=rid,
                slot_values=tuple(slot_vals),
                slot_stresses=tuple(slot_stresses),
                overload_slots=tuple(overloads),
            )
        )

    # Atomic tick-end publication of next snapshot
    next_snap = LiveSnapshot(
        graph_version=gp.graph_version,
        tick_idx=snapshot.tick_idx + 1,
        live_step_seq=snapshot.live_step_seq + 1,
        node_buckets=tuple((nid, staged_next_buckets[nid]) for nid in sorted(node_set)),
        delayed_buffers=tuple(
            (sid, staged_next_delayed.get(sid))
            for sid in sorted(staged_next_delayed.keys())
        ),
    )

    return GraphStepResult(
        snapshot_next=next_snap,
        deliveries=tuple(tick_deliveries),
        node_observations=tuple(node_obs[nid] for nid in sorted(node_set)),
        receiver_observations=tuple(rec_obs_list),
        compute_ops=total_ops,
    )
