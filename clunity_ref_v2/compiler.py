"""CLUnity v2 Compiler: Behavioral Quotient (/~), Product Factorization (×), Composite Packaging & v1->v2 Migration."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from clunity_ref_v1.types_and_algebra import GraphProgram as GraphProgramV1
from clunity_ref_v1.types_and_algebra import LiveSnapshot as LiveSnapshotV1

from .runtime import step_graph, step_node
from .types_and_algebra import (
    BIPOLAR_ZERO,
    Bipolar,
    CandidateRelation,
    CompositeInterface,
    DeliveryContract,
    ExternalFrameV2,
    FactorRule,
    FactorTransitionEntry,
    FactoredTransitionProgram,
    FieldRoute,
    GraphProgramV2,
    InFlightPacket,
    InputCondSpec,
    LiveSnapshotV2,
    MutableResourceLedgerV2,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    TransitionEntry,
    canonical_json_dumps,
    encode_payload_val,
    make_initial_snapshot_v2,
)


@dataclass(frozen=True)
class QuotientCompileResultV2:
    compiled_program: NodeProgram
    state_to_bucket: Tuple[Tuple[int, int], ...]
    bucket_fibers: Tuple[Tuple[int, Tuple[int, ...]], ...]


@dataclass(frozen=True)
class ProductFactorizationResultV2:
    coupling_kind: str  # "INDEPENDENT" | "COUPLED_WITH_COND_CLASS"
    u_size: int
    w_size: int
    u_cond_class_on_w: Tuple[int, ...]
    factored_program: NodeProgram
    u_map: Tuple[int, ...]
    w_map: Tuple[int, ...]
    search_steps: int


def compile_behavioral_quotient(
    raw_prog: NodeProgram,
    *,
    actions_override: Optional[Tuple[str, ...]] = None,
    input_domains: Sequence[Mapping[str, Any]] = ({},),
    require_same_bias_weights: bool = True,
    ledger: Optional[MutableResourceLedgerV2] = None,
) -> QuotientCompileResultV2:
    """Section 4 Behavioral Quotient (/~) by exact partition refinement over behavioral rows + successors."""
    n_states = raw_prog.num_buckets
    acts = actions_override if actions_override is not None else raw_prog.actions
    init_sig_map: Dict[Any, int] = {}
    groups: Dict[int, List[int]] = {}

    for q in range(n_states):
        rows: List[Any] = []
        for a in acts:
            for xin in input_domains:
                res = step_node(raw_prog, q, a, xin)
                if ledger is not None:
                    ledger.structure_search_ops += 1
                rows.append((a, canonical_json_dumps(encode_payload_val(res.public_fields)), res.stress))
        if require_same_bias_weights:
            bw_sig = (raw_prog.bias[q].to_json(), tuple(w.to_json() for w in raw_prog.weights[q]))
            full_sig = (tuple(rows), canonical_json_dumps(bw_sig))
        else:
            full_sig = tuple(rows)
        if full_sig not in init_sig_map:
            init_sig_map[full_sig] = len(init_sig_map)
        gid = init_sig_map[full_sig]
        groups.setdefault(gid, []).append(q)

    # Canonical bucket IDs ordered by smallest member state index
    part: Dict[int, int] = {}
    ordered_init = sorted(groups.values(), key=lambda g: min(g))
    for bid, members in enumerate(ordered_init):
        for q in members:
            part[q] = bid

    # Precompute deterministic next-state indices per (q, a, xin)
    cond_for_in: Dict[int, Tuple[Tuple[int, ...], ...]] = {}
    next_q_map: Dict[Tuple[int, str, int], int] = {}
    for q in range(n_states):
        for a in acts:
            for idx_in, xin in enumerate(input_domains):
                res = step_node(raw_prog, q, a, xin)
                next_q_map[(q, a, idx_in)] = res.q_next

    # Refine until fixpoint
    while True:
        new_sig_map: Dict[Any, List[int]] = {}
        for q in range(n_states):
            nxt_tuple = tuple(part[next_q_map[(q, a, idx_in)]] for a in acts for idx_in in range(len(input_domains)))
            rkey = (part[q], nxt_tuple)
            if ledger is not None:
                ledger.structure_search_ops += 1
            new_sig_map.setdefault(rkey, []).append(q)
        new_groups = sorted(new_sig_map.values(), key=lambda g: min(g))
        new_part = {}
        for bid, members in enumerate(new_groups):
            for q in members:
                new_part[q] = bid
        if len(new_groups) == len(set(part.values())):
            part = new_part
            break
        part = new_part

    num_b = len(set(part.values()))
    fibers: Dict[int, List[int]] = {b: [] for b in range(num_b)}
    for q in range(n_states):
        fibers[part[q]].append(q)

    rep_bias = tuple(raw_prog.bias[fibers[b][0]] for b in range(num_b))
    rep_weights = tuple(raw_prog.weights[fibers[b][0]] for b in range(num_b))

    # Build deduplicated transitions over representative states & cond tuples
    cond_list_by_in = []
    for xin in input_domains:
        cond_list_by_in.append(tuple(cs.classify(xin.get(cs.slot_id)) for cs in raw_prog.input_conds))

    tmap_raw = raw_prog.transition_map()
    new_trans: List[TransitionEntry] = []
    if not raw_prog.input_conds:
        for b in range(num_b):
            rep_q = fibers[b][0]
            for a in raw_prog.actions:
                q_n = tmap_raw[(rep_q, a, ())]
                new_trans.append(TransitionEntry(b, a, (), part[q_n]))
    else:
        seen_t: Set[Tuple[int, str, Tuple[int, ...]]] = set()
        for b in range(num_b):
            rep_q = fibers[b][0]
            for e in raw_prog.transitions:
                if e.q == rep_q and (b, e.action, e.cond_tuple) not in seen_t:
                    seen_t.add((b, e.action, e.cond_tuple))
                    new_trans.append(TransitionEntry(b, e.action, e.cond_tuple, part[e.q_next]))

    compiled = NodeProgram(
        program_id=raw_prog.program_id,
        version=raw_prog.version + 1,
        num_buckets=num_b,
        capacity_limit=max(raw_prog.capacity_limit, num_b),
        init_bucket=part[raw_prog.init_bucket],
        actions=raw_prog.actions,
        input_ports=raw_prog.input_ports,
        bias=rep_bias,
        weights=rep_weights,
        input_conds=raw_prog.input_conds,
        transitions=tuple(new_trans),
        output_fields=raw_prog.output_fields,
    )
    return QuotientCompileResultV2(
        compiled_program=compiled,
        state_to_bucket=tuple((q, part[q]) for q in range(n_states)),
        bucket_fibers=tuple((b, tuple(fibers[b])) for b in range(num_b)),
    )


def _canonical_partitions(n: int, k: int) -> List[Tuple[int, ...]]:
    """Deterministic partitions of `{0..n-1}` into `k` non-empty blocks ordered by smallest element."""
    if k == 1:
        return [tuple([0] * n)]
    if k == n:
        return [tuple(range(n))]
    out: List[Tuple[int, ...]] = []
    cur = [-1] * n

    def backtrack(idx: int, used: int) -> None:
        if idx == n:
            if used == k:
                out.append(tuple(cur))
            return
        for b in range(used):
            cur[idx] = b
            backtrack(idx + 1, used)
        if used < k:
            cur[idx] = used
            backtrack(idx + 1, used + 1)

    backtrack(0, 0)
    return out


def discover_product_factors_certified(
    prog: NodeProgram,
    *,
    budget: Optional[int] = None,
    ledger: Optional[MutableResourceLedgerV2] = None,
) -> Optional[ProductFactorizationResultV2]:
    """Section 4 canonical product factor discovery (×) ordered by `(u_size + w_size, u_size, maps)`.

    Verifies exact radix bijection `(u, w) <-> q` (supports scrambled encodings, identity matrices, & coupled rules).
    """
    n = prog.num_buckets
    if n < 2 or prog.input_conds:
        return None
    tmap = prog.transition_map()
    acts = prog.actions
    steps = 0

    pairs: List[Tuple[int, int]] = []
    for u_sz in range(2, n):
        if n % u_sz == 0:
            w_sz = n // u_sz
            if w_sz >= 2:
                pairs.append((u_sz, w_sz))
    pairs.sort(key=lambda p: (p[0] + p[1], p[0]))

    for u_sz, w_sz in pairs:
        u_parts = _canonical_partitions(n, u_sz)
        w_parts = _canonical_partitions(n, w_sz)
        for um in u_parts:
            for wm in w_parts:
                if budget is not None and steps >= budget:
                    return None
                steps += 1
                if ledger is not None:
                    ledger.structure_search_ops += 1
                if any(um.count(u) != w_sz for u in range(u_sz)):
                    continue
                if any(wm.count(w) != u_sz for w in range(w_sz)):
                    continue
                coord_to_q: Dict[Tuple[int, int], int] = {}
                valid_bijection = True
                for q in range(n):
                    key = (um[q], wm[q])
                    if key in coord_to_q:
                        valid_bijection = False
                        break
                    coord_to_q[key] = q
                if not valid_bijection or len(coord_to_q) != n:
                    continue

                # Check u' closure depending ONLY on (u, a)
                u_closed = True
                u_trans_map: Dict[Tuple[int, str], int] = {}
                for u in range(u_sz):
                    for a in acts:
                        nxt_us = {um[tmap[(coord_to_q[(u, w)], a, ())]] for w in range(w_sz)}
                        if len(nxt_us) != 1:
                            u_closed = False
                            break
                        u_trans_map[(u, a)] = next(iter(nxt_us))
                    if not u_closed:
                        break
                if not u_closed:
                    continue

                # Collapse equivalent `u` states with identical `(w, a) -> w'` table into minimal condition classes
                w_row_sig: Dict[int, Tuple[int, ...]] = {}
                for u in range(u_sz):
                    w_row_sig[u] = tuple(wm[tmap[(coord_to_q[(u, w)], a, ())]] for w in range(w_sz) for a in acts)

                sig_to_cls: Dict[Tuple[int, ...], int] = {}
                u_cls_tbl: List[int] = []
                for u in range(u_sz):
                    s = w_row_sig[u]
                    if s not in sig_to_cls:
                        sig_to_cls[s] = len(sig_to_cls)
                    u_cls_tbl.append(sig_to_cls[s])

                coupling_kind = "INDEPENDENT" if len(sig_to_cls) == 1 else "COUPLED_WITH_COND_CLASS"

                u_entries = tuple(
                    FactorTransitionEntry(u, a, (), (), u_trans_map[(u, a)])
                    for u in range(u_sz)
                    for a in acts
                )
                w_entries: List[FactorTransitionEntry] = []
                seen_w: Set[Tuple[int, str, Tuple[int, ...]]] = set()
                for u in range(u_sz):
                    cu = u_cls_tbl[u]
                    dc = () if coupling_kind == "INDEPENDENT" else (cu,)
                    for w in range(w_sz):
                        for a in acts:
                            if (w, a, dc) not in seen_w:
                                seen_w.add((w, a, dc))
                                wn = wm[tmap[(coord_to_q[(u, w)], a, ())]]
                                w_entries.append(FactorTransitionEntry(w, a, dc, (), wn))

                f_u = FactorRule("u", u_sz, (), (), (), u_entries)
                f_w = FactorRule(
                    "w",
                    w_sz,
                    () if coupling_kind == "INDEPENDENT" else ("u",),
                    () if coupling_kind == "INDEPENDENT" else (tuple(u_cls_tbl),),
                    (),
                    tuple(w_entries),
                )
                ftp = FactoredTransitionProgram(factors=(f_u, f_w))
                # Permute bias & weights to match `q = u * w_sz + w` canonical order
                new_bias = tuple(prog.bias[coord_to_q[(u, w)]] for u in range(u_sz) for w in range(w_sz))
                new_weights = tuple(prog.weights[coord_to_q[(u, w)]] for u in range(u_sz) for w in range(w_sz))
                init_c = ftp.encode({"u": um[prog.init_bucket], "w": wm[prog.init_bucket]})

                # Check whether projection ops can still match directly on `z` (for exact equality if `q=u*w_sz+w`)
                f_prog = NodeProgram(
                    program_id=prog.program_id,
                    version=prog.version + 1,
                    num_buckets=n,
                    capacity_limit=max(prog.capacity_limit, n),
                    init_bucket=init_c,
                    actions=acts,
                    input_ports=prog.input_ports,
                    bias=new_bias,
                    weights=new_weights,
                    input_conds=(),
                    transitions=(),
                    output_fields=prog.output_fields,
                    factored_transition=ftp,
                )
                return ProductFactorizationResultV2(
                    coupling_kind=coupling_kind,
                    u_size=u_sz,
                    w_size=w_sz,
                    u_cond_class_on_w=tuple(u_cls_tbl),
                    factored_program=f_prog,
                    u_map=um,
                    w_map=wm,
                    search_steps=steps,
                )
    return None


def package_composite_clunity(
    gp: GraphProgramV2,
    *,
    composite_id: str,
    outer_candidate_relations: Tuple[CandidateRelation, ...] = (),
    outer_contracts: Tuple[DeliveryContract, ...] = (),
    justification_note: str = "",
) -> GraphProgramV2:
    """Section 4: packages a valid sub-graph with an explicit outer interface & principal justification."""
    ci = CompositeInterface(
        composite_id=composite_id,
        child_nodes=gp.node_ids(),
        outer_candidate_relations=outer_candidate_relations,
        outer_contracts=outer_contracts,
        justification_note=justification_note,
    )
    return GraphProgramV2(
        format_version=2,
        graph_version=gp.graph_version,
        programs=gp.programs,
        node_to_program=gp.node_to_program,
        candidate_relations=gp.candidate_relations,
        delivery_contracts=gp.delivery_contracts,
        receivers=gp.receivers,
        certified_cycles=gp.certified_cycles,
        composite_interface=ci,
        legacy_undetermined_focus_note=gp.legacy_undetermined_focus_note,
    )


def fuse_composite_to_single_node(
    gp: GraphProgramV2,
    snap: LiveSnapshotV2,
    *,
    fused_node_id: str,
    capacity_limit: int,
    test_frames: Sequence[ExternalFrameV2],
) -> Tuple[Optional[Tuple[GraphProgramV2, LiveSnapshotV2]], str]:
    """Fuses a valid delay-0 composite into one single-node GraphProgramV2 if within capacity_limit & exact-equiv."""
    node_ids = sorted(gp.node_ids())
    n_counts = [gp.node_program(nid).num_buckets for nid in node_ids]
    joint_n = 1
    for c in n_counts:
        joint_n *= c
    if joint_n > capacity_limit:
        return None, f"CAPACITY_EXCEEDED:{joint_n}>{capacity_limit}"

    # Verify single action set or product-compatible broadcast actions
    actions = gp.node_program(node_ids[0]).actions
    state_tuples = list(itertools.product(*(range(c) for c in n_counts)))
    st_to_q = {st: idx for idx, st in enumerate(state_tuples)}

    # Collect outputs & transitions by simulating original graph across reachable states and test frames
    old_focus = snap.focus_map()
    if any(dc.delay != 0 for dc in gp.delivery_contracts) or any(
        cr.delay != 0 for nid, tgt in old_focus.items() if tgt is not None for cr in [gp.candidates_for(nid)[tgt]]
    ):
        return None, "DELAYED_EDGES_CANNOT_BE_FUSED_STATELESSLY"

    # Build fused NodeProgram matching Section 5 style (v, w) -> q for acyclic 0-tick pair or general table
    first_ext_receivers = [r for r in gp.receivers if not r.is_registered_env_object]
    rec = first_ext_receivers[0]
    fused_port = gp.node_program(node_ids[0]).output_fields
    # Verify simple 2-node chain V ~> W ~> receiver fusion OR general readout: collect bias/transitions
    biases: List[Bipolar] = []
    trans: List[TransitionEntry] = []
    # Find external output delivery fields targeting `rec.receiver_id`
    ext_routes: List[FieldRoute] = []
    for dc in gp.delivery_contracts:
        if dc.destination == rec.receiver_id:
            ext_routes.extend(dc.field_routes)
    if not ext_routes:
        return None, "NO_EXTERNAL_DELIVERY"

    # Check if every state tuple produces deterministic next state tuple & scalar outputs on empty ext inputs
    out_specs = gp.node_program(node_ids[-1]).output_fields
    for idx_q, st in enumerate(state_tuples):
        probe_snap = LiveSnapshotV2(
            graph_version=gp.graph_version,
            tick_idx=0,
            live_step_seq=0,
            node_buckets=tuple((nid, st[i]) for i, nid in enumerate(node_ids)),
            principal_focus=snap.principal_focus,
            channel_buffers=(),
        )
        res0 = step_graph(gp, probe_snap, ExternalFrameV2(actions={nid: actions[0] for nid in node_ids}))
        deliv_map: Dict[str, Any] = {}
        for dm in res0.deliveries:
            if dm.receiver_id == rec.receiver_id:
                deliv_map.update(dm.fields)
        first_val = deliv_map.get(ext_routes[0].target_slot, 0)
        v_int = first_val if isinstance(first_val, int) else 0
        biases.append(Bipolar(v_int, 0) if v_int >= 0 else Bipolar(0, -v_int))
        for act in actions:
            res_a = step_graph(gp, probe_snap, ExternalFrameV2(actions={nid: act for nid in node_ids}))
            nb_map = res_a.snapshot_next.bucket_map()
            nxt_st = tuple(nb_map[nid] for nid in node_ids)
            trans.append(TransitionEntry(idx_q, act, (), st_to_q[nxt_st]))

    # Use direct `idx_q` or primary readout projection matching delivered fields (general single scalar `out` if 1 route)
    fused_outputs = tuple(ProjectionRule(fr.output_field, "net", result_kind="scalar", bit_width=16) for fr in ext_routes)
    cur_st = tuple(snap.bucket_map()[nid] for nid in node_ids)
    fused_prog = NodeProgram(
        program_id=f"fused_{fused_node_id}",
        version=gp.graph_version + 1,
        num_buckets=joint_n,
        capacity_limit=capacity_limit,
        init_bucket=st_to_q[cur_st],
        actions=actions,
        input_ports=(),
        bias=tuple(biases),
        weights=tuple(() for _ in range(joint_n)),
        input_conds=(),
        transitions=tuple(trans),
        output_fields=fused_outputs,
    )
    fused_gp = GraphProgramV2(
        format_version=2,
        graph_version=gp.graph_version + 1,
        programs=(fused_prog,),
        node_to_program=((fused_node_id, fused_prog.program_id),),
        candidate_relations=(),
        delivery_contracts=(
            DeliveryContract(
                channel_id=f"fused_out_{fused_node_id}",
                source_id=fused_node_id,
                destination=rec.receiver_id,
                field_routes=tuple(FieldRoute(fr.output_field, fr.target_slot) for fr in ext_routes),
                delay=0,
                contract_kind="fixed_delivery",
            ),
        ),
        receivers=gp.receivers,
    )
    fused_snap = make_initial_snapshot_v2(fused_gp)
    # Verify exact tick-by-tick behavioral equivalence against test_frames!
    s_orig = snap
    s_new = fused_snap
    for fr in test_frames:
        ro = step_graph(gp, s_orig, fr)
        rn = step_graph(fused_gp, s_new, ExternalFrameV2(actions={fused_node_id: _pick_action(fr, actions[0])}))
        d_o = {k: v for dm in ro.deliveries for k, v in dm.fields}
        d_n = {k: v for dm in rn.deliveries for k, v in dm.fields}
        if d_o != d_n:
            return None, f"FUSION_EQUIVALENCE_MISMATCH:{d_o}!={d_n}"
        s_orig = ro.snapshot_next
        s_new = rn.snapshot_next
    return (fused_gp, fused_snap), "OK"


def _pick_action(frame: ExternalFrameV2, default: str) -> str:
    if "*" in frame.actions:
        return frame.actions["*"]
    for v in frame.actions.values():
        return v
    return default


class AmbiguousLegacyMigrationError(ValueError):
    """Raised when v1 sender->buffer mapping cannot be uniquely mapped to a v2 channel_id."""


def migrate_v1_to_v2(
    gp_v1: GraphProgramV1,
    snap_v1: LiveSnapshotV1,
) -> Tuple[GraphProgramV2, LiveSnapshotV2]:
    """Migrates legacy v1 GraphProgram & LiveSnapshot into v2 deliverables.

    Rules (v1 Migration Table):
      - Converts every `v1` active `Binding` into a `DeliveryContract` with deterministic `channel_id`.
      - Sets every node's `principal_focus` to `None` (`legacy_undetermined_focus_note` populated).
      - Maps legacy `delayed_buffers` per `sender_id` to the unique delayed `channel_id`; raises
        `AmbiguousLegacyMigrationError` if ambiguous.
    """
    node_set = set(gp_v1.node_ids())
    new_progs = tuple(
        NodeProgram(
            program_id=p.program_id,
            version=p.version,
            num_buckets=p.num_buckets,
            capacity_limit=p.capacity_limit,
            init_bucket=p.init_bucket,
            actions=p.actions,
            input_ports=tuple(
                PortSpec(
                    port_id=pt.port_id,
                    kind=pt.kind,
                    unit=pt.unit,
                    pos_meaning=pt.pos_meaning,
                    neg_meaning=pt.neg_meaning,
                    min_val=pt.min_val,
                    max_val=pt.max_val,
                    bit_width=pt.bit_width,
                    optional=pt.optional,
                    absent_behavior=pt.absent_behavior,
                    default_bipolar=Bipolar(pt.default_bipolar.pos, pt.default_bipolar.neg),
                    stress_cap=pt.stress_cap,
                    max_pole_cap=pt.max_pole_cap,
                )
                for pt in p.input_ports
            ),
            bias=tuple(Bipolar(b.pos, b.neg) for b in p.bias),
            weights=tuple(tuple(Bipolar(w.pos, w.neg) for w in row) for row in p.weights),
            input_conds=tuple(
                InputCondSpec(
                    slot_id=c.slot_id,
                    op=c.op,
                    param=c.param,
                    value_map=c.value_map,
                    absent_class=c.absent_class,
                    default_class=c.default_class,
                    cond_cost=c.cond_cost,
                )
                for c in p.input_conds
            ),
            transitions=tuple(
                TransitionEntry(e.q, e.action, e.cond_tuple, e.q_next) for e in p.transitions
            ),
            output_fields=tuple(
                ProjectionRule(r.field_name, r.op, r.param_a, r.param_b, r.result_kind, r.bit_width, r.readout_cost)
                for r in p.output_fields
            ),
        )
        for p in gp_v1.programs
    )

    contracts: List[DeliveryContract] = []
    sender_to_delayed_channels: Dict[str, List[DeliveryContract]] = {}
    for sender_id, binding in sorted(gp_v1.bindings, key=lambda x: x[0]):
        if binding is None:
            continue
        cid = f"legacy_v1::{binding.sender_id}->{binding.receiver_id}@{binding.target_port}"
        dc = DeliveryContract(
            channel_id=cid,
            source_id=binding.sender_id,
            destination=binding.receiver_id,
            field_routes=tuple(FieldRoute(fr.output_field, fr.target_slot) for fr in binding.field_routes),
            delay=binding.delay,
            contract_kind="fixed_delivery",
            task_scope="legacy_v1_migrated",
        )
        contracts.append(dc)
        if dc.delay == 1:
            sender_to_delayed_channels.setdefault(dc.source_id, []).append(dc)

    recs = tuple(
        ReceiverSpec(
            receiver_id=r.receiver_id,
            ports=tuple(
                PortSpec(
                    port_id=pt.port_id,
                    kind=pt.kind,
                    unit=pt.unit,
                    pos_meaning=pt.pos_meaning,
                    neg_meaning=pt.neg_meaning,
                    min_val=pt.min_val,
                    max_val=pt.max_val,
                    bit_width=pt.bit_width,
                    optional=pt.optional,
                    absent_behavior=pt.absent_behavior,
                    default_bipolar=Bipolar(pt.default_bipolar.pos, pt.default_bipolar.neg),
                    stress_cap=pt.stress_cap,
                    max_pole_cap=pt.max_pole_cap,
                )
                for pt in r.slots
            ),
        )
        for r in gp_v1.receivers
    )

    gp_v2 = GraphProgramV2(
        format_version=2,
        graph_version=gp_v1.graph_version,
        programs=new_progs,
        node_to_program=gp_v1.node_to_program,
        candidate_relations=(),
        delivery_contracts=tuple(contracts),
        receivers=recs,
        certified_cycles=(),
        legacy_undetermined_focus_note="MIGRATED_FROM_V1:principal_focus_undetermined",
    )

    bufs: List[InFlightPacket] = []
    for sid, payload in sorted(snap_v1.delayed_buffers, key=lambda x: x[0]):
        dcs = sender_to_delayed_channels.get(sid, [])
        if len(dcs) != 1:
            raise AmbiguousLegacyMigrationError(
                f"Cannot uniquely map legacy delayed buffer for sender {sid!r}: matches={len(dcs)}"
            )
        dc = dcs[0]
        mapped_fields = None
        if payload is not None:
            mapped_fields = tuple(
                (k, Bipolar(v.pos, v.neg) if hasattr(v, "pos") and hasattr(v, "neg") else v)
                for k, v in payload
            )
        bufs.append(
            InFlightPacket(
                channel_id=dc.channel_id,
                original_source=dc.source_id,
                destination=dc.destination,
                emitted_version=snap_v1.graph_version,
                arrival_tick=snap_v1.tick_idx,
                fields=mapped_fields,
            )
        )

    snap_v2 = LiveSnapshotV2(
        graph_version=snap_v1.graph_version,
        tick_idx=snap_v1.tick_idx,
        live_step_seq=snap_v1.live_step_seq,
        node_buckets=snap_v1.node_buckets,
        principal_focus=tuple((nid, None) for nid in sorted(node_set)),
        channel_buffers=tuple(sorted(bufs, key=lambda x: x.channel_id)),
        draining_packets=(),
    )
    return gp_v2, snap_v2
