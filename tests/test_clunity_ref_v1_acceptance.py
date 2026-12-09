"""Comprehensive Acceptance Test Suite for CLUnity Reference Implementation v1 (5-Primitive Spec).

Covers all 6 core acceptance families of Section 8 + Section 5 bit-exact verification + red-team guards:
  1. Single-node vs Peer 2-node (16×2 = 32 single-step, 16×4 = 64 two-step, exact Section 5 3-tick trace,
     anti-bug checks for (3,14) & parity-only wire, upward packaging & physical fusion).
  2. Stress & Clock ((5,0)+(0,3)->3, (4,1)⊗(1,0)->1, zero-stress changing clock, certified fixed-point skip,
     empty binding state stepping, strict int-only hygiene).
  3. Behavioral Quotient, Factor Discovery & Hot Handoff (flipMachine non-merge, 4->4 concept rotation,
     scrambled 16-state canonical × + /~ discovery, ambiguous handoff rejection on v=1 w∈{0,1} -> 4 vs 5,
     disambiguation probe unlock, behavioral-equivalence handoff acceptance, forged/replayed receipt rejection).
  4. Ports & Bindings (ABSENT vs Bipolar(0,0) distinct contracts, RT-11 optional-port absence overload rejection,
     parity wire vs full-v Gate 1 rejection).
  5. Joint Commit, Anti-Half-Commit, Upstream Dependency & Stale (RT-3 solo-valid / batch-overload atomic reject,
     solo-valid / batch-uncertified-cycle atomic reject, certified zero-tick cycle convergence, RT-8 upstream
     A->B->M1 old-contract protection, Stale tick-boundary rejection with unconsumed receipts).
  6. 3-Part JSON Persistence, Provenance-Deleted Replay, Snapshot Resume (HOLD/RELEASE/1-tick delay) &
     Unified Depth-Agnostic `revise` (minimax probe selection, zero-gain Unknown, Infeasible witness,
     single-node local G repair with verified F proof reuse, capacity-forced 1->2 mitosis + child W same-code
     `revise`, SwitchOutEdge recalibration).
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

import pytest

sys.dont_write_bytecode = True

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clunity_ref_v1 import (
    ABSENT,
    BIPOLAR_ZERO,
    Binding,
    Bipolar,
    BlindBoxEnvironment,
    CandidateHypothesis,
    CertifiedZeroTickCycle,
    Committed,
    ConcreteMachineSpec,
    ContractCase,
    ExternalFrame,
    FactoredTransitionProgram,
    FieldRoute,
    FixedPointCert,
    GraphProgram,
    Infeasible,
    InputCondSpec,
    LegalProbeSpec,
    LiveGraph,
    LiveSnapshot,
    NeedProbe,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    Proposal,
    ReceiverSpec,
    Rejected,
    ResourceLedger,
    Stale,
    StructuralProvenance,
    TaskContract,
    TransitionEntry,
    Unknown,
    assert_no_floats,
    build_capacity_mitosis_proposal,
    build_local_g_rule_proposal,
    build_requotient_or_rotate_proposal,
    build_section5_peer_two_node,
    build_section5_single_node,
    build_switch_out_edge_proposal,
    canonical_json_dumps,
    canonical_sha256,
    certify_node_fixed_point,
    check_and_commit,
    compile_behavioral_quotient,
    compute_condition_classes,
    diagnose_and_revise_blind,
    discover_product_factors,
    discover_product_factors_certified,
    find_prime_cycle_obstruction,
    make_identical_blind_start_graph,
    make_initial_snapshot,
    package_subgraph,
    revise,
    step_graph,
    step_node,
    verify_factorization_obstruction_witness,
    verify_fixed_point_cert,
    verify_physical_fusion_equivalence,
)


# ===========================================================================
# Family 1: Single-Node vs Peer 2-Node (Section 5 + Section 8 Row 1)
# ===========================================================================

def test_section5_three_tick_trace_exact():
    """Exact 3-tick verification from Section 5: init (2,1), actions STEP, STEP, HOLD."""
    gp_single, _ = build_section5_single_node(init_vw=(2, 1))
    gp_peer, _ = build_section5_peer_two_node(init_vw=(2, 1))

    expected = [
        # (action, old_field, new_field, post_v, post_w)
        ("STEP", 2, 9, 3, 1),
        ("STEP", 3, 13, 0, 2),
        ("HOLD", 0, 2, 0, 2),
    ]

    s_single = make_initial_snapshot(gp_single)
    s_peer = make_initial_snapshot(gp_peer)
    ledger_s = ResourceLedger()
    ledger_p = ResourceLedger()

    for act, exp_old, exp_new, exp_v, exp_w in expected:
        rs = step_graph(gp_single, s_single, ExternalFrame(actions={"*": act}), ledger=ledger_s)
        rp = step_graph(gp_peer, s_peer, ExternalFrame(actions={"*": act}), ledger=ledger_p)

        obs_s = rs.receiver_observations[0].slot_dict()
        obs_p = rp.receiver_observations[0].slot_dict()
        assert obs_s == {"old_field": exp_old, "new_field": exp_new}
        assert obs_p == {"old_field": exp_old, "new_field": exp_new}
        # Confirm second tick did NOT mistakenly emit (3, 14)
        assert obs_p["new_field"] != 14
        # Stress is 0 throughout Section 5's unipolar encoding
        assert all(n.stress == 0 for n in rs.node_observations)
        assert all(n.stress == 0 for n in rp.node_observations)

        s_single = rs.snapshot_next
        s_peer = rp.snapshot_next
        assert s_single.bucket_map()["A"] == 4 * exp_v + exp_w
        assert s_peer.bucket_map() == {"V": exp_v, "W": exp_w}


def test_section8_single_vs_peer_exhaustive_32_single_and_64_two_step():
    """Exhaustive 16×2 = 32 single-step and 16×4 = 64 two-step bit-exact comparison."""
    gp_single, _ = build_section5_single_node()
    gp_peer, _ = build_section5_peer_two_node()
    actions = ("HOLD", "STEP")

    single_step_count = 0
    two_step_count = 0

    for v0 in range(4):
        for w0 in range(4):
            for a1 in actions:
                ss = LiveSnapshot(1, 0, 0, (("A", 4 * v0 + w0),), ())
                sp = LiveSnapshot(1, 0, 0, (("V", v0), ("W", w0)), ())
                rs1 = step_graph(gp_single, ss, ExternalFrame(actions={"*": a1}))
                rp1 = step_graph(gp_peer, sp, ExternalFrame(actions={"*": a1}))
                single_step_count += 1

                assert rs1.receiver_observations[0].slot_dict() == rp1.receiver_observations[0].slot_dict()
                q1 = rs1.snapshot_next.bucket_map()["A"]
                pb1 = rp1.snapshot_next.bucket_map()
                assert (q1 // 4, q1 % 4) == (pb1["V"], pb1["W"])

                for a2 in actions:
                    rs2 = step_graph(gp_single, rs1.snapshot_next, ExternalFrame(actions={"*": a2}))
                    rp2 = step_graph(gp_peer, rp1.snapshot_next, ExternalFrame(actions={"*": a2}))
                    two_step_count += 1

                    assert rs2.receiver_observations[0].slot_dict() == rp2.receiver_observations[0].slot_dict()
                    q2 = rs2.snapshot_next.bucket_map()["A"]
                    pb2 = rp2.snapshot_next.bucket_map()
                    assert (q2 // 4, q2 % 4) == (pb2["V"], pb2["W"])

    assert single_step_count == 32
    assert two_step_count == 64


def test_packaging_and_physical_fusion_accounting():
    """Upward packaging verifies <=1 external out-edge and retains child counts; fusion checks cap & equiv."""
    gp_single, _ = build_section5_single_node(capacity_limit=16)
    gp_peer, _ = build_section5_peer_two_node(node_capacity_limit=4)

    pkg = package_subgraph(gp_peer, ("V", "W"), "pkg_VW")
    assert pkg.exit_node_id == "W"
    assert pkg.external_binding is not None and pkg.external_binding.receiver_id == "B"
    assert pkg.physical_node_count == 2
    assert pkg.internal_edge_count == 1
    assert pkg.total_child_buckets == 8
    assert pkg.joint_product_states == 16

    corr = [({"V": v, "W": w}, {"A": 4 * v + w}) for v in range(4) for w in range(4)]
    ok, msg = verify_physical_fusion_equivalence(gp_peer, gp_single, corr, ("HOLD", "STEP"))
    assert ok and msg == "OK"

    # Capacity-4 single node cannot even be constructed for 16 distinguishable states!
    with pytest.raises(ValueError, match="capacity_limit"):
        build_section5_single_node(capacity_limit=4)


# ===========================================================================
# Family 2: Stress & Clock (Section 2, 3 & Section 8 Row 2)
# ===========================================================================

def test_confluence_and_transmission_stress_and_int_hygiene():
    """(5,0)+(0,3) -> stress 3; (4,1)⊗(1,0)=(4,1) -> stress 1; strict rejection of float/bool/neg."""
    # 1. Weight transmission stress
    w = Bipolar(4, 1)
    x = Bipolar(1, 0)
    prod = w.mul(x)
    assert prod == Bipolar(4, 1)
    assert prod.stress == 1

    # 2. Multi-source confluence stress on receiver slot
    prog_p = NodeProgram(
        program_id="p_pos",
        version=1,
        num_buckets=1,
        capacity_limit=1,
        init_bucket=0,
        actions=("TICK",),
        input_ports=(),
        bias=(Bipolar(5, 0),),
        weights=((),),
        input_conds=(),
        transitions=(TransitionEntry(0, "TICK", (), 0),),
        output_fields=(ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=16),),
    )
    prog_n = NodeProgram(
        program_id="p_neg",
        version=1,
        num_buckets=1,
        capacity_limit=1,
        init_bucket=0,
        actions=("TICK",),
        input_ports=(),
        bias=(Bipolar(0, 3),),
        weights=((),),
        input_conds=(),
        transitions=(TransitionEntry(0, "TICK", (), 0),),
        output_fields=(ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=16),),
    )
    gp = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(prog_p, prog_n),
        node_to_program=(("S1", "p_pos"), ("S2", "p_neg")),
        bindings=(
            ("S1", Binding("S1", "R", "in", (FieldRoute("sig", "bus"),), delay=0)),
            ("S2", Binding("S2", "R", "in", (FieldRoute("sig", "bus"),), delay=0)),
        ),
        receivers=(ReceiverSpec("R", (PortSpec("bus", "bipolar", stress_cap=10),)),),
    )
    res = step_graph(gp, make_initial_snapshot(gp), ExternalFrame(actions={"*": "TICK"}))
    # Each sender individually has stress 0
    assert [n.stress for n in res.node_observations] == [0, 0]
    # Post-+ confluence stress on R.bus is min(5, 3) == 3
    robs = res.receiver_observations[0]
    assert robs.slot_dict()["bus"] == Bipolar(5, 3)
    assert dict(robs.slot_stresses)["bus"] == 3

    # 3. Strict int hygiene
    with pytest.raises(TypeError):
        Bipolar(1.0, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Bipolar(True, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Bipolar(-1, 0)


def test_zero_stress_clock_ticks_and_certified_fixed_point_skip():
    """Zero-stress oscillator still ticks; empty binding still ticks; certified fixed-point skips safely."""
    clock_prog = NodeProgram(
        program_id="clk",
        version=1,
        num_buckets=2,
        capacity_limit=2,
        init_bucket=0,
        actions=("TICK", "HOLD"),
        input_ports=(),
        bias=(Bipolar(5, 0), Bipolar(0, 5)),
        weights=((), ()),
        input_conds=(),
        transitions=(
            TransitionEntry(0, "TICK", (), 1),
            TransitionEntry(1, "TICK", (), 0),
            TransitionEntry(0, "HOLD", (), 0),
            TransitionEntry(1, "HOLD", (), 1),
        ),
        output_fields=(ProjectionRule("out", "net", result_kind="scalar", bit_width=8),),
    )
    bind = Binding("CLK", "B", "p", (FieldRoute("out", "val"),), delay=0)

    # Zero-stress TICK cannot be certified as fixed point!
    assert certify_node_fixed_point(clock_prog, bind, 0, "TICK", {}) is None

    # HOLD on state 0 CAN be certified as fixed point
    cert = certify_node_fixed_point(clock_prog, bind, 0, "HOLD", {})
    assert cert is not None
    prog_with_cert = NodeProgram(
        program_id=clock_prog.program_id,
        version=clock_prog.version,
        num_buckets=clock_prog.num_buckets,
        capacity_limit=clock_prog.capacity_limit,
        init_bucket=clock_prog.init_bucket,
        actions=clock_prog.actions,
        input_ports=clock_prog.input_ports,
        bias=clock_prog.bias,
        weights=clock_prog.weights,
        input_conds=clock_prog.input_conds,
        transitions=clock_prog.transitions,
        output_fields=clock_prog.output_fields,
        fixed_point_certs=(cert,),
    )

    # TICK still flips 0 -> 1 -> 0 with stress == 0 every tick!
    r0 = step_node(prog_with_cert, bind, 0, "TICK", {})
    assert r0.stress == 0 and r0.q_next == 1 and not r0.used_fixed_point_skip
    assert r0.optional_message is not None and r0.optional_message.field_dict()["out"] == 5
    r1 = step_node(prog_with_cert, bind, 1, "TICK", {})
    assert r1.stress == 0 and r1.q_next == 0 and not r1.used_fixed_point_skip
    assert r1.optional_message is not None and r1.optional_message.field_dict()["out"] == -5

    # HOLD on q=0 uses certified skip and STILL delivers message out=5
    rh = step_node(prog_with_cert, bind, 0, "HOLD", {})
    assert rh.used_fixed_point_skip and rh.q_next == 0
    assert rh.optional_message is not None and rh.optional_message.field_dict()["out"] == 5

    # Adding a timed event invalidates the skip cert cleanly (observation scope respected!)
    rh_timed = step_node(prog_with_cert, bind, 0, "HOLD", {}, timed_events=("TIMER_ALARM",))
    assert not rh_timed.used_fixed_point_skip and rh_timed.q_next == 0

    # Empty active binding emits None while still advancing state!
    r_empty = step_node(clock_prog, None, 0, "TICK", {})
    assert r_empty.optional_message is None and r_empty.q_next == 1


# ===========================================================================
# Family 3: Behavioral Quotient, Canonical Factor Discovery & Hot Handoff
# ===========================================================================

def test_moore_quotient_rejects_flipmachine_merge_and_supports_4to4_rotation():
    """Same immediate readout with divergent next step cannot merge; 4->4 concept rotation stays in cap=4."""
    # 1. flipMachine: states 0, 1 have identical immediate obs (1, 0), but T(0)=0 vs T(1)=2 (obs (0,1))
    flip_spec = ConcreteMachineSpec(
        states=((0,), (1,), (2,)),
        actions=("TICK",),
        input_domain=((),),
        legal_actions_fn=lambda _s: ("TICK",),
        obs_row_fn=lambda s, _inp: ((1, 0),) if s[0] in (0, 1) else ((0, 1),),
        transition_fn=lambda s, _a, _inp: (0,) if s[0] == 0 else (2,),
    )
    cq = compile_behavioral_quotient(flip_spec)
    assert cq.num_buckets == 3
    assert cq.bucket_of((0,)) != cq.bucket_of((1,))

    # 2. 3-bit Phase A -> Phase B concept rotation (T24(c)): cap=4 survives 4 -> 4!
    bits3 = tuple((x1, x2, x3) for x1 in (0, 1) for x2 in (0, 1) for x3 in (0, 1))
    spec_a = ConcreteMachineSpec(
        states=bits3,
        actions=("STEP",),
        input_domain=((),),
        legal_actions_fn=lambda _s: ("STEP",),
        obs_row_fn=lambda s, _inp: (s[0],),
        transition_fn=lambda s, _a, _inp: (s[1], s[1], s[2]),  # depends on (x1, x2) -> 4 buckets
    )
    spec_b = ConcreteMachineSpec(
        states=bits3,
        actions=("STEP",),
        input_domain=((),),
        legal_actions_fn=lambda _s: ("STEP",),
        obs_row_fn=lambda s, _inp: (s[0],),
        transition_fn=lambda s, _a, _inp: (s[2], s[1], s[2]),  # depends on (x1, x3) -> 4 buckets
    )
    qa = compile_behavioral_quotient(spec_a)
    qb = compile_behavioral_quotient(spec_b)
    assert qa.num_buckets == 4 and qb.num_buckets == 4
    # Bucket partition rotated! (0,0,0) and (0,0,1) were merged in A, split in B; (0,0,0) and (0,1,0) merged in B
    assert qa.bucket_of((0, 0, 0)) == qa.bucket_of((0, 0, 1))
    assert qb.bucket_of((0, 0, 0)) != qb.bucket_of((0, 0, 1))
    assert qb.bucket_of((0, 0, 0)) == qb.bucket_of((0, 1, 0))

    # Build Phase A graph (cap=4), then rotate to Phase B via build_requotient_or_rotate_proposal!
    bind = Binding("N", "R", "p", (FieldRoute("x1", "out"),), delay=0)
    recs = (ReceiverSpec("R", (PortSpec("out", "scalar", max_val=1, bit_width=1),)),)
    out_f = (ProjectionRule("x1", "net", result_kind="scalar", bit_width=1),)
    gp_a = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(
            NodeProgram(
                program_id="prog_N_a",
                version=1,
                num_buckets=4,
                capacity_limit=4,
                init_bucket=qa.bucket_of((0, 0, 0)),
                actions=("STEP",),
                input_ports=(),
                bias=tuple(Bipolar(dict(qa.bucket_to_fiber)[b][0][0], 0) for b in range(4)),
                weights=((), (), (), ()),
                input_conds=(),
                transitions=tuple(TransitionEntry(q, a, (), qn) for (q, a, _), qn in qa.bucket_transitions),
                output_fields=out_f,
            ),
        ),
        node_to_program=(("N", "prog_N_a"),),
        bindings=(("N", bind),),
        receivers=recs,
    )
    # Cap=3 returns Infeasible
    infeas = build_requotient_or_rotate_proposal(
        base_gp=gp_a,
        base_step_seq=0,
        target_node_id="N",
        concrete_spec=spec_b,
        capacity_limit=3,
        bias_for_bucket_fn=lambda b, fib: Bipolar(fib[0][0], 0),
        output_fields=out_f,
        receiver_binding=bind,
        receivers=recs,
        new_contracts=(),
        receipt_uids=(),
    )
    assert isinstance(infeas, Infeasible)
    assert infeas.scope == "SINGLE_NODE_CAPACITY"

    # Cap=4 produces valid 4 -> 4 rotation Proposal
    rot_prop = build_requotient_or_rotate_proposal(
        base_gp=gp_a,
        base_step_seq=0,
        target_node_id="N",
        concrete_spec=spec_b,
        capacity_limit=4,
        bias_for_bucket_fn=lambda b, fib: Bipolar(fib[0][0], 0),
        output_fields=out_f,
        receiver_binding=bind,
        receivers=recs,
        new_contracts=(),
        receipt_uids=(),
    )
    assert isinstance(rot_prop, Proposal)
    assert rot_prop.candidate_graph.node_program("N").num_buckets == 4


def test_canonical_scrambled_factor_discovery_and_reuse():
    """5-primitive factor compiler discovers exact 4×4 + 2-class parity from scrambled IDs 0..15."""
    # Scramble (v, w) -> s_id = (7*(4*v + w) + 5) % 16 (coprime affine permutation)
    vw_to_id = {(v, w): (7 * (4 * v + w) + 5) % 16 for v in range(4) for w in range(4)}
    id_to_vw = {sid: vw for vw, sid in vw_to_id.items()}

    actions = ("HOLD", "STEP_V", "STEP_COUPLED")
    trans = {}
    for sid in range(16):
        v, w = id_to_vw[sid]
        trans[(sid, "HOLD")] = sid
        trans[(sid, "STEP_V")] = vw_to_id[((v + 1) % 4, w)]
        trans[(sid, "STEP_COUPLED")] = vw_to_id[(v, (w + (v % 2)) % 4)]

    ledger = ResourceLedger()
    fac = discover_product_factors(range(16), actions, trans, ledger=ledger)
    assert fac is not None
    assert fac.u_size == 4 and fac.w_size == 4
    assert fac.num_cond_classes == 2
    assert fac.coupling_kind == "COUPLED_COMPRESSED"
    assert not fac.reused_existing_u
    assert ledger.structure_search_ops > 0

    # Deterministic repeat produces identical canonical factorization
    fac2 = discover_product_factors(range(16), actions, trans)
    assert fac2 == fac

    # Supplying existing `u` partition triggers reuse immediately
    existing_u = {sid: id_to_vw[sid][0] for sid in range(16)}
    fac_reuse = discover_product_factors(range(16), actions, trans, existing_u_part=existing_u)
    assert fac_reuse is not None and fac_reuse.reused_existing_u and fac_reuse.num_cond_classes == 2


def test_hot_handoff_ambiguity_rejection_disambiguation_and_behavioral_equiv():
    """Section 7 exact example: v=1, w∈{0,1} -> HOLD delivers 4 vs 5 MUST reject until disambiguated."""
    # Start with coarse 4-bucket node remembering ONLY v (buckets 0..3; fibers {(v,0), (v,1), (v,2), (v,3)})
    actions = ("HOLD", "STEP")
    coarse_prog = NodeProgram(
        program_id="prog_coarse_v",
        version=1,
        num_buckets=4,
        capacity_limit=16,
        init_bucket=1,  # live state v=1, w unknown!
        actions=actions,
        input_ports=(),
        bias=tuple(Bipolar(v, 0) for v in range(4)),
        weights=((), (), (), ()),
        input_conds=(),
        transitions=tuple(
            TransitionEntry(v, act, (), v if act == "HOLD" else (v + 1) % 4)
            for v in range(4)
            for act in actions
        ),
        output_fields=(ProjectionRule("old_field", "net", result_kind="scalar", bit_width=2),),
    )
    rec = ReceiverSpec(
        "B",
        (
            PortSpec("old_field", "scalar", max_val=3, bit_width=2),
            PortSpec("new_field", "scalar", max_val=15, bit_width=4, optional=True),
        ),
    )
    gp_coarse = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(coarse_prog,),
        node_to_program=(("A", "prog_coarse_v"),),
        bindings=(("A", Binding("A", "B", "main_port", (FieldRoute("old_field", "old_field"),), delay=0)),),
        receivers=(rec,),
    )
    # Fiber for v=1 contains (1, 0) and (1, 1) -> mapped to 4 and 5 on HOLD!
    coarse_prov = StructuralProvenance(
        graph_version=1,
        state_to_bucket=(("A", tuple(((v, w), v) for v in range(4) for w in (0, 1))),),
        factors=(),
        contracts=(),
    )
    old_contract = TaskContract(
        contract_id="old_v_task",
        receiver_id="B",
        field_name="old_field",
        cases=tuple(
            ContractCase(f"v{v}", (("A", v),), ("HOLD", "STEP"), "B", "old_field", (v, v))
            for v in range(4)
        ),
        immutable_old=True,
    )
    lg = LiveGraph(gp_coarse, coarse_prov, contracts=(old_contract,))

    # Build refined 16-bucket single-node candidate (v, w) -> 4v + w (preserving original ReceiverSpec!)
    gp_ref_raw, prov_ref = build_section5_single_node(version=2, capacity_limit=16, init_vw=(1, 1))
    gp_ref = GraphProgram(
        format_version=gp_ref_raw.format_version,
        graph_version=gp_ref_raw.graph_version,
        programs=gp_ref_raw.programs,
        node_to_program=gp_ref_raw.node_to_program,
        bindings=gp_ref_raw.bindings,
        receivers=gp_coarse.receivers,
    )
    mig = tuple(((v, w), (("A", 4 * v + w),)) for v in range(4) for w in (0, 1))
    prop_no_disambig = Proposal(
        proposal_id="refine_without_disambig",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="REFINE_OR_ROTATE",
        candidate_graph=gp_ref,
        candidate_provenance=prov_ref,
        new_contracts=(),
        receipt_uids=(),
        state_migration_map=mig,
    )

    # 1. Without disambiguation: v=1 has compatible states (1,0)->4 and (1,1)->5 -> Gate 3 MUST reject!
    res1 = check_and_commit(lg, prop_no_disambig)
    assert isinstance(res1, Rejected)
    assert res1.gate == "GATE3_HANDOFF"
    assert res1.reason == "HANDOFF_AMBIGUOUS_DISTINGUISHABLE_SUCCESSORS"
    assert lg.graph_program.graph_version == 1  # zero mutation!

    # 2. Forged unregistered receipt MUST be rejected at PRECHECK!
    prop_forged = Proposal(
        proposal_id="forged_rcpt",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="REFINE_OR_ROTATE",
        candidate_graph=gp_ref,
        candidate_provenance=prov_ref,
        new_contracts=(),
        receipt_uids=("rcpt_forged_999",),
        state_migration_map=mig,
    )
    res_forged = check_and_commit(lg, prop_forged)
    assert isinstance(res_forged, Rejected) and res_forged.gate == "PRECHECK"

    # 3. Environment executes authenticated DISAMBIGUATION probe -> observes new_field == 5
    rcpt = lg.execute_billed_probe(
        probe_oracle_fn=lambda _req: (5, 1, 4),
        target_id="B",
        request_payload={"action": "HOLD", "field_name": "new_field", "receiver_id": "B"},
        request_kind="DISAMBIGUATION",
    )
    prop_disambig = Proposal(
        proposal_id="refine_with_disambig",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="REFINE_OR_ROTATE",
        candidate_graph=gp_ref,
        candidate_provenance=prov_ref,
        new_contracts=(),
        receipt_uids=(rcpt.receipt_uid,),
        state_migration_map=mig,
    )
    res2 = check_and_commit(lg, prop_disambig)
    assert isinstance(res2, Committed)
    assert res2.version_next == 2
    assert res2.snapshot_next.bucket_map()["A"] == 5  # exact (v=1, w=1)
    assert lg.receipt_authority.is_consumed(rcpt.receipt_uid)

    # First tick after hot handoff immediately delivers (1, 5) on HOLD!
    step_after, _ = lg.step_live(ExternalFrame(actions={"*": "HOLD"}))
    assert step_after.receiver_observations[0].slot_dict() == {"old_field": 1, "new_field": 5}

    # 4. Behavioral-equivalence handoff acceptance: if two mapped states are indistinguishable under contract, accept!
    eq_prog = NodeProgram(
        program_id="prog_equiv",
        version=2,
        num_buckets=2,
        capacity_limit=4,
        init_bucket=0,
        actions=("HOLD",),
        input_ports=(),
        bias=(Bipolar(7, 0), Bipolar(7, 0)),  # both buckets deliver identical 7 forever!
        weights=((), ()),
        input_conds=(),
        transitions=(TransitionEntry(0, "HOLD", (), 0), TransitionEntry(1, "HOLD", (), 1)),
        output_fields=(ProjectionRule("out", "net", result_kind="scalar", bit_width=8),),
    )
    eq_rec = (ReceiverSpec("R", (PortSpec("out", "scalar", max_val=10, bit_width=8),)),)
    gp_eq0 = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(
            NodeProgram(
                "p0", 1, 1, 4, 0, ("HOLD",), (), (Bipolar(7, 0),), ((),), (),
                (TransitionEntry(0, "HOLD", (), 0),),
                (ProjectionRule("out", "net", result_kind="scalar", bit_width=8),),
            ),
        ),
        node_to_program=(("A", "p0"),),
        bindings=(("A", Binding("A", "R", "p", (FieldRoute("out", "out"),), delay=0)),),
        receivers=eq_rec,
    )
    gp_eq1 = GraphProgram(
        format_version=1,
        graph_version=2,
        programs=(eq_prog,),
        node_to_program=(("A", "prog_equiv"),),
        bindings=(("A", Binding("A", "R", "p", (FieldRoute("out", "out"),), delay=0)),),
        receivers=eq_rec,
    )
    lg_eq = LiveGraph(
        gp_eq0,
        StructuralProvenance(1, (("A", (((0,), 0), ((1,), 0))),), (), ()),
    )
    prop_eq = Proposal(
        proposal_id="equiv_handoff",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="REFINE_OR_ROTATE",
        candidate_graph=gp_eq1,
        candidate_provenance=StructuralProvenance(2, (("A", (((0,), 0), ((1,), 1))),), (), ()),
        new_contracts=(),
        receipt_uids=(),
        state_migration_map=(((0,), (("A", 0),)), ((1,), (("A", 1),))),
    )
    assert isinstance(check_and_commit(lg_eq, prop_eq), Committed)


# ===========================================================================
# Family 4: Ports & Bindings (Section 2, 7 & Section 8 Row 4)
# ===========================================================================

def test_absent_vs_explicit_zero_and_optional_port_envelope_gate4():
    """ABSENT != Bipolar(0,0); Gate 4 catches default-on-absence overload (RT-11) and parity-wire bug."""
    # Optional port defaults to (500, 500) on ABSENT, while forwarding (0, 0) on explicit Bipolar(0, 0)!
    opt_port = PortSpec(
        port_id="opt_in",
        kind="bipolar",
        max_val=10,
        optional=True,
        absent_behavior="default_bipolar",
        default_bipolar=Bipolar(500, 500),
    )
    cond_pres = InputCondSpec(slot_id="opt_in", op="presence", absent_class=0)
    prog = NodeProgram(
        program_id="prog_opt",
        version=1,
        num_buckets=2,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(opt_port,),
        bias=(BIPOLAR_ZERO, BIPOLAR_ZERO),
        weights=((Bipolar(1, 0),), (Bipolar(1, 0),)),
        input_conds=(cond_pres,),
        transitions=(
            TransitionEntry(0, "STEP", (0,), 0),  # ABSENT -> stays 0
            TransitionEntry(0, "STEP", (1,), 1),  # explicit (0,0) -> advances to 1!
            TransitionEntry(1, "STEP", (0,), 0),
            TransitionEntry(1, "STEP", (1,), 1),
        ),
        output_fields=(ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),),
    )
    bind = Binding("A", "R", "in", (FieldRoute("sig", "bus"),), delay=0)

    # 1. Runtime distinguishes ABSENT from explicit Bipolar(0, 0)!
    r_abs = step_node(prog, bind, 0, "STEP", {"opt_in": ABSENT})
    r_zero = step_node(prog, bind, 0, "STEP", {"opt_in": BIPOLAR_ZERO})
    assert r_abs.poles == Bipolar(500, 500) and r_abs.q_next == 0
    assert r_zero.poles == BIPOLAR_ZERO and r_zero.q_next == 1

    # 2. Gate 4 MUST reject committing this node to a receiver with stress_cap=450 (even though max_val=10 is safe!)
    gp_safe0 = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(
            NodeProgram(
                "p_safe", 1, 1, 2, 0, ("STEP",), (), (BIPOLAR_ZERO,), ((),), (),
                (TransitionEntry(0, "STEP", (), 0),),
                (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),),
            ),
        ),
        node_to_program=(("A", "p_safe"),),
        bindings=(("A", bind),),
        receivers=(ReceiverSpec("R", (PortSpec("bus", "bipolar", stress_cap=450),)),),
    )
    gp_bad = GraphProgram(
        format_version=1,
        graph_version=2,
        programs=(prog,),
        node_to_program=(("A", "prog_opt"),),
        bindings=(("A", bind),),
        receivers=(ReceiverSpec("R", (PortSpec("bus", "bipolar", stress_cap=450),)),),
    )
    lg = LiveGraph(gp_safe0, StructuralProvenance(1, (), (), ()))
    prop_bad = Proposal(
        proposal_id="rt11_absence_overload",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="LOCAL_PARAM",
        candidate_graph=gp_bad,
        candidate_provenance=StructuralProvenance(2, (), (), ()),
        new_contracts=(),
        receipt_uids=(),
        state_migration_map=(),
    )
    res_bad = check_and_commit(lg, prop_bad)
    assert isinstance(res_bad, Rejected)
    assert res_bad.gate == "GATE4_JOINT_STRUCTURE"
    assert "JOINT_RECEIVER_STRESS_OVERLOAD" in res_bad.reason

    # 3. Parity-only wire on V -> W fails old_field contract on v=0 vs v=2 and is rejected by Gate 1!
    gp_single, prov_single = build_section5_single_node(version=1)
    old_c = TaskContract(
        contract_id="old_v_full",
        receiver_id="B",
        field_name="old_field",
        cases=tuple(
            ContractCase(f"c_{v}_{w}", (("A", 4 * v + w),), ("HOLD",), "B", "old_field", (v,))
            for v in range(4)
            for w in range(4)
        ),
        immutable_old=True,
    )
    lg_s5 = LiveGraph(gp_single, prov_single, contracts=(old_c,))
    gp_bug, prov_bug = build_section5_peer_two_node(version=2, parity_only_wire_bug=True)
    mig = tuple(((v, w), (("V", v), ("W", w))) for v in range(4) for w in range(4))
    prop_parity_bug = Proposal(
        proposal_id="parity_wire_bug",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="MITOSIS_SPLIT",
        candidate_graph=gp_bug,
        candidate_provenance=prov_bug,
        new_contracts=(),
        receipt_uids=(),
        state_migration_map=mig,
    )
    res_pbug = check_and_commit(lg_s5, prop_parity_bug)
    assert isinstance(res_pbug, Rejected) and res_pbug.gate == "GATE1_OLD_TASK"


# ===========================================================================
# Family 5: Joint Commit, Anti-Half-Commit, Upstream Dependency & Stale
# ===========================================================================

def test_joint_commit_batch_overload_cycle_upstream_and_stale():
    """Solo-valid / batch-overload & batch-cycle rejected atomically; A->B->M1 Gate 1; Stale returns cleanly."""
    # Helper 1-state constant emitter
    def const_prog(pid: str, val: Bipolar, ver: int = 1, has_in: bool = False, in_max_val: int = 50) -> NodeProgram:
        in_ports = (PortSpec("in_bus", "bipolar", max_val=in_max_val, optional=True),) if has_in else ()
        w_row = (Bipolar(1, 0),) if has_in else ()
        return NodeProgram(
            program_id=pid,
            version=ver,
            num_buckets=1,
            capacity_limit=2,
            init_bucket=0,
            actions=("TICK",),
            input_ports=in_ports,
            bias=(val,),
            weights=(w_row,),
            input_conds=(),
            transitions=(TransitionEntry(0, "TICK", (), 0),),
            output_fields=(ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),),
        )

    # --- Subtest A: Solo-valid / batch cross-message hedge overload (RT-3) ---
    p_x = const_prog("px", Bipolar(500, 0), has_in=True)
    p_y = const_prog("py", Bipolar(0, 500), has_in=True)
    recs = (
        ReceiverSpec("R1", (PortSpec("bus", "bipolar", stress_cap=600),)),
        ReceiverSpec("R2", (PortSpec("bus", "bipolar", stress_cap=600),)),
        ReceiverSpec("R_shared", (PortSpec("bus", "bipolar", stress_cap=450),)),
    )
    gp0 = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(p_x, p_y),
        node_to_program=(("X", "px"), ("Y", "py")),
        bindings=(
            ("X", Binding("X", "R1", "in", (FieldRoute("sig", "bus"),), delay=0)),
            ("Y", Binding("Y", "R2", "in", (FieldRoute("sig", "bus"),), delay=0)),
        ),
        receivers=recs,
    )
    lg = LiveGraph(gp0, StructuralProvenance(1, (), (), ()))
    rcpt1 = lg.execute_billed_probe(probe_oracle_fn=lambda _: (1, 1, 8), target_id="R_shared", request_payload={"p": "x"})
    rcpt2 = lg.execute_billed_probe(probe_oracle_fn=lambda _: (1, 1, 8), target_id="R_shared", request_payload={"p": "y"})

    prop_x = build_switch_out_edge_proposal(
        base_gp=gp0,
        base_prov=lg.provenance,
        base_step_seq=0,
        target_node_id="X",
        new_binding=Binding("X", "R_shared", "in", (FieldRoute("sig", "bus"),), delay=0),
        new_contracts=(),
        receipt_uids=(rcpt1.receipt_uid,),
    )
    prop_y = build_switch_out_edge_proposal(
        base_gp=gp0,
        base_prov=lg.provenance,
        base_step_seq=0,
        target_node_id="Y",
        new_binding=Binding("Y", "R_shared", "in", (FieldRoute("sig", "bus"),), delay=0),
        new_contracts=(),
        receipt_uids=(rcpt2.receipt_uid,),
    )

    # Merged batch overloads R_shared: (500,0) + (0,500) = (500,500), stress 500 > 450!
    res_batch_ov = check_and_commit(lg, (prop_x, prop_y))
    assert isinstance(res_batch_ov, Rejected) and res_batch_ov.gate == "GATE4_JOINT_STRUCTURE"
    # Zero half-commit: version, bindings, snapshot, AND receipts untouched!
    assert lg.graph_program.graph_version == 1
    assert lg.graph_program.binding_map()["X"].receiver_id == "R1"
    assert lg.graph_program.binding_map()["Y"].receiver_id == "R2"
    assert not lg.receipt_authority.is_consumed(rcpt1.receipt_uid)
    assert not lg.receipt_authority.is_consumed(rcpt2.receipt_uid)

    # --- Subtest B: Solo-valid / batch uncertified zero-tick cycle ---
    prop_xy = build_switch_out_edge_proposal(
        base_gp=gp0,
        base_prov=lg.provenance,
        base_step_seq=0,
        target_node_id="X",
        new_binding=Binding("X", "Y", "in", (FieldRoute("sig", "in_bus"),), delay=0),
        new_contracts=(),
        receipt_uids=(rcpt1.receipt_uid,),
    )
    prop_yx = build_switch_out_edge_proposal(
        base_gp=gp0,
        base_prov=lg.provenance,
        base_step_seq=0,
        target_node_id="Y",
        new_binding=Binding("Y", "X", "in", (FieldRoute("sig", "in_bus"),), delay=0),
        new_contracts=(),
        receipt_uids=(rcpt2.receipt_uid,),
    )
    res_cyc = check_and_commit(lg, (prop_xy, prop_yx))
    assert isinstance(res_cyc, Rejected)
    assert res_cyc.gate == "GATE4_JOINT_STRUCTURE" and "UNCERTIFIED_ZERO_TICK_CYCLE" in res_cyc.reason
    assert not lg.receipt_authority.is_consumed(rcpt1.receipt_uid)

    # --- Subtest C: Stale check after ticking live graph ---
    lg.step_live(ExternalFrame(actions={"*": "TICK"}))
    res_stale = check_and_commit(lg, prop_x)
    assert isinstance(res_stale, Stale)
    assert res_stale.expected_step_seq == 0 and res_stale.actual_step_seq == 1
    assert not lg.receipt_authority.is_consumed(rcpt1.receipt_uid)

    # --- Subtest D: Solo recovery succeeds on fresh base_step_seq=1 ---
    prop_x_fresh = build_switch_out_edge_proposal(
        base_gp=lg.graph_program,
        base_prov=lg.provenance,
        base_step_seq=1,
        target_node_id="X",
        new_binding=Binding("X", "R_shared", "in", (FieldRoute("sig", "bus"),), delay=0),
        new_contracts=(),
        receipt_uids=(rcpt1.receipt_uid,),
    )
    res_solo = check_and_commit(lg, prop_x_fresh)
    assert isinstance(res_solo, Committed) and res_solo.version_next == 2
    assert lg.receipt_authority.is_consumed(rcpt1.receipt_uid)

    # --- Subtest E: Upstream A -> B -> M1 modification caught by Gate 1 (RT-8) ---
    p_a1 = const_prog("pa", Bipolar(100, 0), ver=1, has_in=False)
    p_b1 = const_prog("pb", BIPOLAR_ZERO, ver=1, has_in=True, in_max_val=1000)
    gp_ab = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(p_a1, p_b1),
        node_to_program=(("A", "pa"), ("B", "pb")),
        bindings=(
            ("A", Binding("A", "B", "in", (FieldRoute("sig", "in_bus"),), delay=0)),
            ("B", Binding("B", "M1", "in", (FieldRoute("sig", "bus"),), delay=0)),
        ),
        receivers=(ReceiverSpec("M1", (PortSpec("bus", "bipolar", stress_cap=1000),)),),
    )
    c_m1 = TaskContract(
        contract_id="B_must_deliver_100",
        receiver_id="M1",
        field_name="bus",
        cases=(ContractCase("c0", (("A", 0), ("B", 0)), ("TICK",), "M1", "bus", (Bipolar(100, 0),)),),
        immutable_old=True,
    )
    lg_ab = LiveGraph(gp_ab, StructuralProvenance(1, (), (), ()), contracts=(c_m1,))
    # Mutate ONLY A from 100 to 300 while leaving B untouched -> Gate 1 MUST reject!
    gp_ab_bad = GraphProgram(
        format_version=1,
        graph_version=2,
        programs=(const_prog("pa", Bipolar(300, 0), ver=2, has_in=False), p_b1),
        node_to_program=(("A", "pa"), ("B", "pb")),
        bindings=gp_ab.bindings,
        receivers=gp_ab.receivers,
    )
    prop_ab_bad = Proposal(
        proposal_id="upstream_break_m1",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="LOCAL_PARAM",
        candidate_graph=gp_ab_bad,
        candidate_provenance=StructuralProvenance(2, (), (), ()),
        new_contracts=(),
        receipt_uids=(),
        state_migration_map=(),
    )
    res_ab = check_and_commit(lg_ab, prop_ab_bad)
    assert isinstance(res_ab, Rejected) and res_ab.gate == "GATE1_OLD_TASK"


def test_certified_zero_tick_cycle_converges_cleanly():
    """Explicitly certified intra-tick cycle executes deterministically within substep budget."""
    # Two nodes clamping to constant (2, 0) in 1 substep (fixed point on zero-tick cycle)
    p1 = NodeProgram(
        "c1", 1, 1, 2, 0, ("TICK",),
        (PortSpec("in", "bipolar", optional=True),),
        (Bipolar(2, 0),),
        ((BIPOLAR_ZERO,),),  # ignores feedback weight -> immediate convergence at (2, 0)
        (), (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=16),),
    )
    p2 = NodeProgram(
        "c2", 1, 1, 2, 0, ("TICK",),
        (PortSpec("in", "bipolar", optional=True),),
        (BIPOLAR_ZERO,),
        ((Bipolar(1, 0),),),  # forwards C1's (2, 0) back to C1
        (), (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=16),),
    )
    cyc = CertifiedZeroTickCycle(
        component_id="cyc_12",
        member_nodes=("C1", "C2"),
        eval_order=("C1", "C2"),
        max_substeps=4,
        init_edge_values=(("C1", (("sig", BIPOLAR_ZERO),)), ("C2", (("sig", BIPOLAR_ZERO),))),
        allowed_input_digest="const_domain",
        verified_unique_convergence=True,
    )
    gp = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(p1, p2),
        node_to_program=(("C1", "c1"), ("C2", "c2")),
        bindings=(
            ("C1", Binding("C1", "C2", "in", (FieldRoute("sig", "in"),), delay=0)),
            ("C2", Binding("C2", "C1", "in", (FieldRoute("sig", "in"),), delay=0)),
        ),
        receivers=(),
        certified_cycles=(cyc,),
    )
    res = step_graph(gp, make_initial_snapshot(gp), ExternalFrame(actions={"*": "TICK"}))
    obs = {n.node_id: n.poles for n in res.node_observations}
    assert obs == {"C1": Bipolar(2, 0), "C2": Bipolar(2, 0)}


# ===========================================================================
# Family 6: Snapshot Resume (HOLD/RELEASE/1-Tick Delay), 3-Part JSON & Unified `revise`
# ===========================================================================

def test_3part_json_provenance_deleted_resume_with_hold_release_and_delay():
    """Delete provenance_and_receipts.json, reload program+snapshot only, match continuous run bit-for-bit."""
    # Node with HOLD, CHARGE, RELEASE actions + 1-tick delayed edge to receiver B
    prog = NodeProgram(
        program_id="prog_stock",
        version=1,
        num_buckets=2,
        capacity_limit=2,
        init_bucket=0,
        actions=("HOLD", "CHARGE", "RELEASE"),
        input_ports=(),
        bias=(Bipolar(2, 0), Bipolar(5, 3)),  # bucket 0: net=2, stress=0; bucket 1: net=2, stress=3
        weights=((), ()),
        input_conds=(),
        transitions=(
            TransitionEntry(0, "HOLD", (), 0),
            TransitionEntry(0, "CHARGE", (), 1),
            TransitionEntry(0, "RELEASE", (), 0),
            TransitionEntry(1, "HOLD", (), 1),
            TransitionEntry(1, "CHARGE", (), 1),
            TransitionEntry(1, "RELEASE", (), 0),
        ),
        output_fields=(ProjectionRule("msg", "bipolar", result_kind="bipolar", bit_width=32),),
    )
    bind = Binding(
        sender_id="S",
        receiver_id="B",
        target_port="in",
        field_routes=(FieldRoute("msg", "bus"),),
        delay=1,
        initial_delayed_fields=(("msg", Bipolar(1, 0)),),
    )
    gp = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(prog,),
        node_to_program=(("S", "prog_stock"),),
        bindings=(("S", bind),),
        receivers=(ReceiverSpec("B", (PortSpec("bus", "bipolar", stress_cap=10),)),),
    )
    lg = LiveGraph(gp, StructuralProvenance(1, (("S", (((0,), 0), ((1,), 1))),), (), ()))

    # Run ticks 0 and 1: CHARGE (q: 0->1, latches (2,0)), then HOLD (q: 1->1, delivers latched (2,0), latches (5,3))
    lg.step_live(ExternalFrame(actions={"*": "CHARGE"}))
    lg.step_live(ExternalFrame(actions={"*": "HOLD"}))

    # Save 3-part deliverables at non-initial snapshot (q=1, delayed_buffer=(5,3))
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = lg.save_deliverables(tmpdir)
        # Verify zero floats in all 3 JSON files
        for p in paths.values():
            assert_no_floats(json.loads(pathlib.Path(p).read_text(encoding="utf-8")))
        # DELETE structural provenance file completely!
        os.remove(paths["provenance_and_receipts_json"])
        assert not os.path.exists(paths["provenance_and_receipts_json"])

        # Reload runtime ONLY from program.json + snapshot.json
        gp_reloaded, snap_reloaded = LiveGraph.load_runtime_only(
            paths["program_json"], paths["snapshot_json"]
        )

        # Tampering program.json breaks digest check
        bad_p = pathlib.Path(tmpdir) / "bad_program.json"
        raw_p = json.loads(pathlib.Path(paths["program_json"]).read_text(encoding="utf-8"))
        raw_p["programs"][0]["bias"][0]["p"] = 999
        bad_p.write_text(canonical_json_dumps(raw_p), encoding="utf-8")
        with pytest.raises(ValueError, match="digest mismatch"):
            LiveGraph.load_runtime_only(bad_p, paths["snapshot_json"])

        # Compare remaining sequence ("HOLD", "RELEASE", "HOLD") between continuous run & reloaded snapshot!
        tail_actions = ("HOLD", "RELEASE", "HOLD")
        for act in tail_actions:
            r_cont, _ = lg.step_live(ExternalFrame(actions={"*": act}))
            r_resumed = step_graph(gp_reloaded, snap_reloaded, ExternalFrame(actions={"*": act}))
            assert r_resumed.receiver_observations == r_cont.receiver_observations
            assert r_resumed.node_observations == r_cont.node_observations
            assert r_resumed.snapshot_next == r_cont.snapshot_next
            snap_reloaded = r_resumed.snapshot_next


def test_unified_revise_minimax_probes_local_proof_reuse_and_child_recursion():
    """Tests Section 6 minimax probe policy, Unknown/Infeasible, single-node F proof reuse,
    capacity-forced 1->2 mitosis, and child W executing the exact same `revise` function!
    """
    # --- Part A: Single-node factored local G-only repair via minimax `revise` + verified F proof reuse ---
    gp_s, prov_s = build_section5_single_node(version=1, capacity_limit=16, init_vw=(2, 1))
    old_c_s = TaskContract(
        contract_id="old_v_contract",
        receiver_id="B",
        field_name="old_field",
        cases=tuple(
            ContractCase(f"ov_{v}_{w}", (("A", 4 * v + w),), ("HOLD", "STEP"), "B", "old_field", (v, v))
            for v in range(4)
            for w in range(4)
        ),
        immutable_old=True,
        owner_factor="F",
    )
    lg_s = LiveGraph(gp_s, prov_s, contracts=(old_c_s,))

    # Suppose true new G rule is one of 3 candidates (different shift on class 1: +1, +2, +3 mod 4)
    def make_g(delta: int):
        return lambda w, act, c, d=delta: w if act == "HOLD" else (w + (d if c == 1 else 0)) % 4

    def make_new_contract_single(delta: int) -> TaskContract:
        g = make_g(delta)
        cases = []
        for v in range(4):
            for w in range(4):
                nv = (v + 1) % 4
                nw = g(w, "STEP", v % 2)
                cases.append(
                    ContractCase(f"ns_{v}_{w}", (("A", 4 * v + w),), ("STEP", "HOLD"), "B", "new_field", (4 * v + w, 4 * nv + nw))
                )
        return TaskContract(f"new_g_d{delta}", "B", "new_field", tuple(cases))

    # Candidate hypotheses & legal probes (probe p_even has 0 distinguishing power; p_odd separates all 3!)
    hyps = tuple(
        CandidateHypothesis(
            hypothesis_id=f"H_delta_{d}",
            probe_predictions=(("p_even", 1), ("p_odd", (1 + d) % 4)),
            repair_key=f"G_DELTA_{d}",
            proposal_builder=lambda ruids, d=d: build_local_g_rule_proposal(
                base_gp=lg_s.graph_program,
                base_prov=lg_s.provenance,
                base_step_seq=lg_s.snapshot.live_step_seq,
                target_node_id="A",
                new_g_step=make_g(d),
                new_u_cond_classes=(0, 1, 0, 1),
                new_contracts=(make_new_contract_single(d),),
                receipt_uids=ruids,
            ),
        )
        for d in (1, 2, 3)
    )
    probes = (
        LegalProbeSpec("p_even", "B", (("probe_id", "p_even"), ("v", 0), ("w", 1)), cost=1),
        LegalProbeSpec("p_odd", "B", (("probe_id", "p_odd"), ("v", 1), ("w", 1)), cost=2),
    )

    # 1. Zero budget -> Unknown
    r_zero_b = revise(1, lg_s.public_history, budget=1, scope_name="G_SHIFT_FAMILY", candidate_hypotheses=hyps, legal_probes=probes)
    assert isinstance(r_zero_b, Unknown) and r_zero_b.reason == "BUDGET_EXHAUSTED_WITH_REMAINING_AMBIGUITY"

    # 2. Only zero-gain probe allowed -> Unknown immediately (no infinite loop!)
    r_zgain = revise(1, lg_s.public_history, budget=10, scope_name="G_SHIFT_FAMILY", candidate_hypotheses=hyps, legal_probes=(probes[0],))
    assert isinstance(r_zgain, Unknown) and r_zgain.reason == "INDISTINGUISHABLE_UNDER_ALLOWED_PROBES"

    # 3. With budget=5, minimax selects `p_odd` (gain 2 / cost 2 = 1 > p_even gain 0)
    r_step1 = revise(1, lg_s.public_history, budget=5, scope_name="G_SHIFT_FAMILY", candidate_hypotheses=hyps, legal_probes=probes, ledger=lg_s.ledger)
    assert isinstance(r_step1, NeedProbe) and r_step1.probe_id == "p_odd"
    assert r_step1.expected_worst_case_split == 1

    # Environment returns true outcome for delta=3: (1 + 3) % 4 = 0
    lg_s.execute_billed_probe(
        probe_oracle_fn=lambda _req: (0, 1, 4),
        target_id="B",
        request_payload=dict(r_step1.probe_request),
        probe_cost_ops=r_step1.estimated_cost,
    )

    # 4. Calling `revise` again returns Proposal directly; Gate 1 verifies F proof reuse!
    r_step2 = revise(1, lg_s.public_history, budget=5, scope_name="G_SHIFT_FAMILY", candidate_hypotheses=hyps, legal_probes=probes, ledger=lg_s.ledger)
    assert isinstance(r_step2, Proposal) and r_step2.revision_kind == "LOCAL_FACTOR_RULE"
    c_res = check_and_commit(lg_s, r_step2)
    assert isinstance(c_res, Committed) and c_res.version_next == 2
    assert "old_v_contract:F" in c_res.reused_proofs_verified

    # 5. Contradictory observation outside declared family -> Infeasible(scope, witness)
    lg_bad = LiveGraph(gp_s, prov_s)
    lg_bad.execute_billed_probe(
        probe_oracle_fn=lambda _: (99, 1, 8),
        target_id="B",
        request_payload={"probe_id": "p_odd"},
        probe_cost_ops=2,
    )
    r_inf = revise(1, lg_bad.public_history, budget=5, scope_name="G_SHIFT_FAMILY", candidate_hypotheses=hyps, legal_probes=probes)
    assert isinstance(r_inf, Infeasible) and r_inf.scope == "G_SHIFT_FAMILY"

    # --- Part B: Capacity-forced 1 -> 2 mitosis (`A -> V -> W -> B`), then child `W` runs SAME `revise`! ---
    gp_root, prov_root = build_section5_single_node(version=1, capacity_limit=16, init_vw=(2, 1))
    lg_rec = LiveGraph(gp_root, prov_root, contracts=(old_c_s,))
    f_std = lambda v, act: v if act == "HOLD" else (v + 1) % 4
    g_std = lambda w, act, c: w if act == "HOLD" else (w + c) % 4

    mit_prop = build_capacity_mitosis_proposal(
        base_gp=lg_rec.graph_program,
        base_step_seq=lg_rec.snapshot.live_step_seq,
        target_node_id="A",
        m_size=4,
        node_capacity_limit=4,
        f_step=f_std,
        g_step=g_std,
        u_cond_classes=(0, 1, 0, 1),
        new_contracts=(),
        receipt_uids=(),
        split_reason="CAPACITY_FORCED",
    )
    c_mit = check_and_commit(lg_rec, mit_prop)
    assert isinstance(c_mit, Committed)
    assert lg_rec.graph_program.node_ids() == ("V", "W")
    assert lg_rec.snapshot.bucket_map() == {"V": 2, "W": 1}

    # Now child W encounters a new G shift (delta=2) and runs the EXACT SAME `revise` function!
    def make_new_contract_peer(delta: int) -> TaskContract:
        g = make_g(delta)
        cases = []
        for v in range(4):
            for w in range(4):
                nv = (v + 1) % 4
                nw = g(w, "STEP", v % 2)
                cases.append(
                    ContractCase(f"np_{v}_{w}", (("V", v), ("W", w)), ("STEP", "HOLD"), "B", "new_field", (4 * v + w, 4 * nv + nw))
                )
        return TaskContract(f"peer_g_d{delta}", "B", "new_field", tuple(cases))

    child_hyps = tuple(
        CandidateHypothesis(
            hypothesis_id=f"W_H_delta_{d}",
            probe_predictions=(("p_odd", (1 + d) % 4),),
            repair_key=f"W_G_DELTA_{d}",
            proposal_builder=lambda ruids, d=d: build_local_g_rule_proposal(
                base_gp=lg_rec.graph_program,
                base_prov=lg_rec.provenance,
                base_step_seq=lg_rec.snapshot.live_step_seq,
                target_node_id="W",
                new_g_step=make_g(d),
                new_u_cond_classes=(0, 1, 0, 1),
                new_contracts=(make_new_contract_peer(d),),
                receipt_uids=ruids,
            ),
        )
        for d in (1, 2)
    )
    v_digest_before = lg_rec.graph_program.node_program("V").semantic_digest()

    r_child1 = revise(
        lg_rec.graph_program.graph_version,
        lg_rec.public_history,
        budget=5,
        scope_name="CHILD_W_G_FAMILY",
        candidate_hypotheses=child_hyps,
        legal_probes=(probes[1],),
        ledger=lg_rec.ledger,
    )
    assert isinstance(r_child1, NeedProbe) and r_child1.probe_id == "p_odd"

    # Environment returns (1 + 2) % 4 = 3
    lg_rec.execute_billed_probe(
        probe_oracle_fn=lambda _req: (3, 1, 4),
        target_id="B",
        request_payload=dict(r_child1.probe_request),
        probe_cost_ops=r_child1.estimated_cost,
    )
    r_child2 = revise(
        lg_rec.graph_program.graph_version,
        lg_rec.public_history,
        budget=5,
        scope_name="CHILD_W_G_FAMILY",
        candidate_hypotheses=child_hyps,
        legal_probes=(probes[1],),
        ledger=lg_rec.ledger,
    )
    assert isinstance(r_child2, Proposal) and r_child2.target_nodes == ("W",)
    c_child = check_and_commit(lg_rec, r_child2)
    assert isinstance(c_child, Committed) and c_child.version_next == 3
    # Child V stayed byte-for-byte untouched!
    assert lg_rec.graph_program.node_program("V").semantic_digest() == v_digest_before
    # Old path through modified W was re-verified (NOT silently skipped!)
    assert c_child.reused_proofs_verified == ()
    # Live check from (V=2, W=1) -> STEP -> (3, 1) -> STEP -> (0, 3) (since delta=2 on odd v=3: (1+2)%4 = 3!)
    lg_rec.step_live(ExternalFrame(actions={"*": "STEP"}))
    s_check, _ = lg_rec.step_live(ExternalFrame(actions={"*": "STEP"}))
    assert s_check.snapshot_next.bucket_map() == {"V": 0, "W": 3}


# ===========================================================================
# Family 7: Spec Completeness & Red-Team Guards (Shared Program, Fake Reuse, Lying Migration, Port Domain)
# ===========================================================================

def test_shared_node_program_multi_instance_independent_live_buckets():
    """Section 1: One NodeProgram shared across multiple physical instances with independent live states."""
    shared_clk = NodeProgram(
        program_id="shared_osc",
        version=1,
        num_buckets=2,
        capacity_limit=2,
        init_bucket=0,
        actions=("TICK", "HOLD"),
        input_ports=(),
        bias=(Bipolar(10, 0), Bipolar(0, 10)),
        weights=((), ()),
        input_conds=(),
        transitions=(
            TransitionEntry(0, "TICK", (), 1),
            TransitionEntry(1, "TICK", (), 0),
            TransitionEntry(0, "HOLD", (), 0),
            TransitionEntry(1, "HOLD", (), 1),
        ),
        output_fields=(ProjectionRule("val", "net", result_kind="scalar", bit_width=8),),
    )
    gp = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(shared_clk,),  # ONLY ONE NodeProgram stored!
        node_to_program=(("U1", "shared_osc"), ("U2", "shared_osc")),
        bindings=(
            ("U1", Binding("U1", "R1", "p", (FieldRoute("val", "s"),), delay=0)),
            ("U2", Binding("U2", "R2", "p", (FieldRoute("val", "s"),), delay=0)),
        ),
        receivers=(
            ReceiverSpec("R1", (PortSpec("s", "scalar", min_val=-20, max_val=20),)),
            ReceiverSpec("R2", (PortSpec("s", "scalar", min_val=-20, max_val=20),)),
        ),
    )
    assert len(gp.programs) == 1 and len(gp.node_ids()) == 2
    snap0 = LiveSnapshot(1, 0, 0, (("U1", 0), ("U2", 1)), ())
    r1 = step_graph(gp, snap0, ExternalFrame(actions={"U1": "TICK", "U2": "HOLD"}))
    rmap = {r.receiver_id: r.slot_dict()["s"] for r in r1.receiver_observations}
    assert rmap == {"R1": 10, "R2": -10}
    assert r1.snapshot_next.bucket_map() == {"U1": 1, "U2": 1}


def test_redteam_fake_proof_reuse_and_lying_migration_and_port_domain_overflow():
    """Red-team hardening: fake F reuse rejected by Gate 1; lying migration rejected by Gate 3;
    upstream exceeding downstream port max_val rejected by Gate 4.
    """
    # 1. Sneak edit claims `reused_factor_proofs=("F",)` while silently breaking v' = (v+2)%4!
    gp_s, prov_s = build_section5_single_node(version=1, capacity_limit=16, init_vw=(2, 1))
    old_c = TaskContract(
        contract_id="old_v_guard",
        receiver_id="B",
        field_name="old_field",
        cases=tuple(
            ContractCase(f"ov_{v}_{w}", (("A", 4 * v + w),), ("STEP", "HOLD"), "B", "old_field", (v, (v + 1) % 4))
            for v in range(4)
            for w in range(4)
        ),
        immutable_old=True,
        owner_factor="F",
    )
    lg = LiveGraph(gp_s, prov_s, contracts=(old_c,))
    gp_sneak, prov_sneak = build_section5_single_node(
        version=2,
        capacity_limit=16,
        init_vw=(2, 1),
        f_step=lambda v, act: v if act == "HOLD" else (v + 2) % 4,  # BROKEN F!
    )
    # Forge provenance claiming old F digest unchanged!
    forged_prov = StructuralProvenance(2, prov_sneak.state_to_bucket, prov_s.factors, ())
    mig_id = tuple(((v, w), (("A", 4 * v + w),)) for v in range(4) for w in range(4))
    prop_sneak = Proposal(
        proposal_id="sneak_fake_f_reuse",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="LOCAL_FACTOR_RULE",
        candidate_graph=gp_sneak,
        candidate_provenance=forged_prov,
        new_contracts=(),
        receipt_uids=(),
        state_migration_map=mig_id,
        reused_factor_proofs=("F",),
    )
    res_sneak = check_and_commit(lg, prop_sneak)
    assert isinstance(res_sneak, Rejected) and res_sneak.gate == "GATE1_OLD_TASK"

    # 2. Lying migration map maps (2, 1) -> (0, 0) instead of (2, 1) -> Gate 3 MUST reject even with NO contracts!
    lg_noc = LiveGraph(gp_s, prov_s, contracts=())
    gp_peer, prov_peer = build_section5_peer_two_node(version=2, init_vw=(2, 1))
    lying_mig = tuple(((v, w), (("V", 0), ("W", 0))) for v in range(4) for w in range(4))
    prop_lying = Proposal(
        proposal_id="lying_migration",
        base_version=1,
        base_live_step_seq=0,
        target_nodes=("A",),
        revision_kind="MITOSIS_SPLIT",
        candidate_graph=gp_peer,
        candidate_provenance=prov_peer,
        new_contracts=(),
        receipt_uids=(),
        state_migration_map=lying_mig,
    )
    res_lying = check_and_commit(lg_noc, prop_lying)
    assert isinstance(res_lying, Rejected) and res_lying.gate == "GATE3_HANDOFF"
    assert "HANDOFF_MIGRATION_PROVENANCE_MISMATCH" in res_lying.reason

    # 3. Upstream emitter (500, 0) wired to downstream port with max_val=50 -> Gate 4 MUST reject!
    pa_big = NodeProgram(
        "p_big", 2, 1, 2, 0, ("TICK",), (), (Bipolar(500, 0),), ((),), (),
        (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),),
    )
    pb_small_port = NodeProgram(
        "p_dst", 2, 1, 2, 0, ("TICK",),
        (PortSpec("in_small", "bipolar", max_val=50, optional=True),),
        (BIPOLAR_ZERO,), ((Bipolar(1, 0),),), (),
        (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),),
    )
    gp_ok0 = GraphProgram(
        1, 1,
        (
            NodeProgram("p_big", 1, 1, 2, 0, ("TICK",), (), (Bipolar(10, 0),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),)),
            NodeProgram("p_dst", 1, 1, 2, 0, ("TICK",), (PortSpec("in_small", "bipolar", max_val=50, optional=True),), (BIPOLAR_ZERO,), ((Bipolar(1, 0),),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),)),
        ),
        (("A", "p_big"), ("B", "p_dst")),
        (
            ("A", Binding("A", "B", "in", (FieldRoute("sig", "in_small"),), delay=0)),
            ("B", Binding("B", "M1", "in", (FieldRoute("sig", "bus"),), delay=0)),
        ),
        (ReceiverSpec("M1", (PortSpec("bus", "bipolar", stress_cap=1000),)),),
    )
    gp_overflow = GraphProgram(
        1, 2, (pa_big, pb_small_port), gp_ok0.node_to_program, gp_ok0.bindings, gp_ok0.receivers
    )
    lg_ov = LiveGraph(gp_ok0, StructuralProvenance(1, (), (), ()))
    prop_ov = Proposal("domain_ov", 1, 0, ("A",), "LOCAL_PARAM", gp_overflow, StructuralProvenance(2, (), (), ()), (), (), ())
    res_ov = check_and_commit(lg_ov, prop_ov)
    assert isinstance(res_ov, Rejected) and res_ov.gate == "GATE4_JOINT_STRUCTURE"
    assert "UPSTREAM_EXCEEDS_PORT_DOMAIN" in res_ov.reason


# ===========================================================================
# Family 8 (Stage 1): Hardened Commit Engine & Full-State BFS Hot Handoff
# ===========================================================================

def test_stage1_all_bad_commits_rejected_atomically():
    """Stage 1 red-team suite: 9 distinct bad-commit classes MUST ALL be rejected with 0 state mutation."""
    # --- Bad Commit 1: Same-ID new_contract trying to overwrite immutable old contract ---
    gp0, prov0 = build_section5_single_node(version=1, capacity_limit=16, init_vw=(2, 1))
    old_c = TaskContract(
        contract_id="immutable_old_v",
        receiver_id="B",
        field_name="old_field",
        cases=(ContractCase("c0", (("A", 9),), ("HOLD",), "B", "old_field", (2,)),),
        immutable_old=True,
    )
    lg1 = LiveGraph(gp0, prov0, contracts=(old_c,))
    fake_overwrite_c = TaskContract(
        contract_id="immutable_old_v",  # COLLISION!
        receiver_id="B",
        field_name="old_field",
        cases=(ContractCase("fake", (("A", 9),), ("HOLD",), "B", "old_field", (0,)),),
    )
    prop1 = Proposal("overwrite_c", 1, 0, ("A",), "LOCAL_PARAM", gp0, prov0, (fake_overwrite_c,), (), ())
    r1 = check_and_commit(lg1, prop1)
    assert isinstance(r1, Rejected) and r1.gate == "GATE1_OLD_TASK"
    assert "CONTRACT_ID_COLLISION_FORBIDDEN" in r1.reason
    assert lg1.graph_program.graph_version == 1 and lg1.contracts[0] == old_c

    # --- Bad Commit 2: Tampering / weakening ReceiverSpec.stress_cap ---
    p_base = NodeProgram(
        "p_base", 1, 1, 2, 0, ("TICK",), (), (Bipolar(10, 10),), ((),), (),
        (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),),
    )
    gp_r0 = GraphProgram(
        1, 1, (p_base,), (("A", "p_base"),),
        (("A", Binding("A", "R", "in", (FieldRoute("sig", "bus"),), delay=0)),),
        (ReceiverSpec("R", (PortSpec("bus", "bipolar", stress_cap=100),)),),
    )
    gp_rtamper = GraphProgram(
        1, 2,
        (NodeProgram("p_base", 2, 1, 2, 0, ("TICK",), (), (Bipolar(500, 500),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=32),)),),
        (("A", "p_base"),),
        (("A", Binding("A", "R", "in", (FieldRoute("sig", "bus"),), delay=0)),),
        (ReceiverSpec("R", (PortSpec("bus", "bipolar", stress_cap=9999),)),),  # TAMPERED CAP!
    )
    lg2 = LiveGraph(gp_r0, StructuralProvenance(1, (), (), ()))
    r2 = check_and_commit(lg2, Proposal("tamper_rec", 1, 0, ("A",), "LOCAL_PARAM", gp_rtamper, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(r2, Rejected) and r2.gate == "PRECHECK"
    assert "RECEIVER_SPEC_TAMPERED" in r2.reason

    # --- Bad Commit 3: delay==1 edge with overloading initial_delayed_fields ---
    gp_del_bad = GraphProgram(
        1, 2, (p_base,), (("A", "p_base"),),
        (("A", Binding("A", "R", "in", (FieldRoute("sig", "bus"),), delay=1, initial_delayed_fields=(("sig", Bipolar(500, 500)),))),),
        (ReceiverSpec("R", (PortSpec("bus", "bipolar", stress_cap=100),)),),
    )
    r3 = check_and_commit(lg2, Proposal("delay_init_ov", 1, 0, ("A",), "LOCAL_PARAM", gp_del_bad, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(r3, Rejected) and r3.gate == "GATE4_JOINT_STRUCTURE"
    assert "JOINT_RECEIVER_STRESS_OVERLOAD" in r3.reason

    # --- Bad Commit 4: Forged CertifiedZeroTickCycle(verified_unique_convergence=True) that oscillates! ---
    # A outputs (1,0) if input==0 else (0,1); B forwards A -> oscillates forever without converging!
    p_inv_a = NodeProgram(
        "p_inv_a", 2, 1, 2, 0, ("TICK",),
        (PortSpec("in_b", "bipolar", max_val=2, optional=True),),
        (Bipolar(1, 0),),
        ((Bipolar(0, 1),),),  # swaps poles: (p,n) -> (1+n, p) grows unboundedly!
        (),
        (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("out_a", "bipolar", result_kind="bipolar", bit_width=16),),
    )
    p_fwd_b = NodeProgram(
        "p_fwd_b", 2, 1, 2, 0, ("TICK",),
        (PortSpec("in_a", "bipolar", max_val=2, optional=True),),
        (BIPOLAR_ZERO,),
        ((Bipolar(1, 0),),),
        (),
        (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("out_b", "bipolar", result_kind="bipolar", bit_width=16),),
    )
    forged_cert = CertifiedZeroTickCycle(
        component_id="forged_cyc",
        member_nodes=("A", "B"),
        eval_order=("A", "B"),
        max_substeps=3,
        init_edge_values=(("A", (("out_a", BIPOLAR_ZERO),)), ("B", (("out_b", BIPOLAR_ZERO),))),
        allowed_input_digest="forged",
        verified_unique_convergence=True,  # LIE!
    )
    gp_cyc_base = GraphProgram(
        1, 1,
        (
            NodeProgram("p_inv_a", 1, 1, 2, 0, ("TICK",), (), (BIPOLAR_ZERO,), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("out_a", "bipolar", result_kind="bipolar", bit_width=16),)),
            NodeProgram("p_fwd_b", 1, 1, 2, 0, ("TICK",), (), (BIPOLAR_ZERO,), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("out_b", "bipolar", result_kind="bipolar", bit_width=16),)),
        ),
        (("A", "p_inv_a"), ("B", "p_fwd_b")),
        (("A", None), ("B", None)),
        (),
    )
    gp_cyc_forged = GraphProgram(
        1, 2,
        (p_inv_a, p_fwd_b),
        (("A", "p_inv_a"), ("B", "p_fwd_b")),
        (
            ("A", Binding("A", "B", "in", (FieldRoute("out_a", "in_a"),), delay=0)),
            ("B", Binding("B", "A", "in", (FieldRoute("out_b", "in_b"),), delay=0)),
        ),
        (),
        certified_cycles=(forged_cert,),
    )
    lg4 = LiveGraph(gp_cyc_base, StructuralProvenance(1, (), (), ()))
    r4 = check_and_commit(lg4, Proposal("forged_cyc_p", 1, 0, ("A", "B"), "LOCAL_PARAM", gp_cyc_forged, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(r4, Rejected) and r4.gate == "GATE4_JOINT_STRUCTURE"
    assert "CYCLE_REPLAY_CONVERGENCE_FAILED" in r4.reason

    # --- Bad Commit 5: Multi-sender scalar slot collision ---
    p_sc = NodeProgram(
        "p_sc", 2, 1, 2, 0, ("TICK",), (), (Bipolar(5, 0),), ((),), (),
        (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("s", "net", result_kind="scalar", bit_width=8),),
    )
    gp_sc_base = GraphProgram(
        1, 1, (NodeProgram("p_sc", 1, 1, 2, 0, ("TICK",), (), (Bipolar(5, 0),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("s", "net", result_kind="scalar", bit_width=8),)),),
        (("S1", "p_sc"), ("S2", "p_sc")),
        (("S1", Binding("S1", "R", "in", (FieldRoute("s", "x"),), delay=0)), ("S2", None)),
        (ReceiverSpec("R", (PortSpec("x", "scalar", max_val=20),)),),
    )
    gp_sc_col = GraphProgram(
        1, 2, (p_sc,), (("S1", "p_sc"), ("S2", "p_sc")),
        (
            ("S1", Binding("S1", "R", "in", (FieldRoute("s", "x"),), delay=0)),
            ("S2", Binding("S2", "R", "in", (FieldRoute("s", "x"),), delay=0)),
        ),
        gp_sc_base.receivers,
    )
    lg5 = LiveGraph(gp_sc_base, StructuralProvenance(1, (), (), ()))
    r5 = check_and_commit(lg5, Proposal("sc_col", 1, 0, ("S2",), "SWITCH_OUT_EDGE", gp_sc_col, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(r5, Rejected) and r5.gate == "GATE4_JOINT_STRUCTURE"
    assert "SCALAR_SLOT_MULTI_SENDER_COLLISION" in r5.reason

    # --- Bad Commit 6: Batch proposals with conflicting definitions for the same program_id ---
    p_shared_a = NodeProgram("p_sc", 2, 1, 2, 0, ("TICK",), (), (Bipolar(6, 0),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("s", "net", result_kind="scalar", bit_width=8),))
    p_shared_b = NodeProgram("p_sc", 2, 1, 2, 0, ("TICK",), (), (Bipolar(7, 0),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("s", "net", result_kind="scalar", bit_width=8),))
    gp_b1 = GraphProgram(1, 2, (p_shared_a,), gp_sc_base.node_to_program, gp_sc_base.bindings, gp_sc_base.receivers)
    gp_b2 = GraphProgram(1, 2, (p_shared_b,), gp_sc_base.node_to_program, gp_sc_base.bindings, gp_sc_base.receivers)
    r6 = check_and_commit(
        lg5,
        [
            Proposal("bp1", 1, 0, ("S1",), "LOCAL_PARAM", gp_b1, StructuralProvenance(2, (), (), ()), (), (), ()),
            Proposal("bp2", 1, 0, ("S2",), "LOCAL_PARAM", gp_b2, StructuralProvenance(2, (), (), ()), (), (), ()),
        ],
    )
    assert isinstance(r6, Rejected) and r6.gate == "PRECHECK"
    assert "BATCH_CONFLICTING_PROGRAM_ID" in r6.reason

    # --- Bad Commit 7: Dropping/altering an in-flight pending delayed message on commit ---
    p_d1 = NodeProgram("p_d", 1, 1, 2, 0, ("TICK",), (), (Bipolar(42, 0),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("v", "net", result_kind="scalar", bit_width=8),))
    gp_d0 = GraphProgram(
        1, 1, (p_d1,), (("A", "p_d"),),
        (("A", Binding("A", "R", "in", (FieldRoute("v", "val"),), delay=1, initial_delayed_fields=(("v", 11),))),),
        (ReceiverSpec("R", (PortSpec("val", "scalar", max_val=100),)),),
    )
    lg7 = LiveGraph(gp_d0, StructuralProvenance(1, (), (), ()))
    # Step 1 tick: now pending delayed message in flight is v=42!
    lg7.step_live(ExternalFrame(actions={"*": "TICK"}))
    assert dict(lg7.snapshot.delayed_buffers)["A"] == (("v", 42),)
    p_d2 = NodeProgram("p_d", 2, 1, 2, 0, ("TICK",), (), (Bipolar(55, 0),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("v", "net", result_kind="scalar", bit_width=8),))
    gp_d2 = GraphProgram(1, 2, (p_d2,), gp_d0.node_to_program, gp_d0.bindings, gp_d0.receivers)
    # Attempt to drop/alter pending delayed message to 0 -> MUST BE REJECTED!
    r7_bad = check_and_commit(
        lg7,
        Proposal("drop_del", 1, 1, ("A",), "LOCAL_PARAM", gp_d2, StructuralProvenance(2, (), (), ()), (), (), (), delayed_migration=(("A", (("v", 0),)),)),
    )
    assert isinstance(r7_bad, Rejected) and r7_bad.gate == "GATE3_HANDOFF"
    assert "HANDOFF_PENDING_DELAYED_MESSAGE_LOST_OR_ALTERED" in r7_bad.reason
    # Preserving in-flight delayed message commits cleanly AND next tick delivers exact 42!
    r7_ok = check_and_commit(
        lg7,
        Proposal("keep_del", 1, 1, ("A",), "LOCAL_PARAM", gp_d2, StructuralProvenance(2, (), (), ()), (), (), ()),
    )
    assert isinstance(r7_ok, Committed)
    step_post, _ = lg7.step_live(ExternalFrame(actions={"*": "TICK"}))
    assert step_post.receiver_observations[0].slot_dict()["val"] == 42

    # --- Bad Commit 8: Unauthorized SWITCH_OUT_EDGE receiver migration without authenticated overload witness ---
    lg8, _ = make_identical_blind_start_graph()
    env_sw = BlindBoxEnvironment("BLIND_SWITCH_OUT_EDGE")
    # Only probe C (do NOT prove B overloaded!)
    rc_only = lg8.execute_billed_probe(
        probe_oracle_fn=env_sw.public_probe_oracle,
        target_id="C",
        request_payload={"n": 300, "p": 500, "probe_id": "p_rec_C_calib", "probe_kind": "RECEIVER_STRESS_TEST", "receiver_id": "C"},
    )
    prop8 = build_switch_out_edge_proposal(
        base_gp=lg8.graph_program,
        base_prov=lg8.provenance,
        base_step_seq=0,
        target_node_id="A",
        new_binding=Binding("A", "C", "main", (FieldRoute("old_net", "old_net"), FieldRoute("sig", "bus")), delay=0),
        recalibrated_bias=(Bipolar(350, 300), Bipolar(400, 300)),
        new_contracts=(),
        receipt_uids=(rc_only.receipt_uid,),
        receiver_switch_migrations=(("immutable_old_v_net", "B", "C", "old_net"),),
    )
    r8 = check_and_commit(lg8, prop8)
    assert isinstance(r8, Rejected) and r8.gate == "GATE1_OLD_TASK"
    assert "SWITCH_OUT_EDGE_MISSING_AUTH_INFEASIBILITY_WITNESS" in r8.reason

    # --- Bad Commit 9: Refinement fiber-narrowing attack omitting a candidate bucket ---
    lg9, _ = make_identical_blind_start_graph()
    p_ref4 = NodeProgram(
        "p_ref4", 2, 4, 4, 0, ("HOLD", "STEP"), (),
        (Bipolar(1600, 0), Bipolar(1601, 0), Bipolar(3202, 0), Bipolar(3203, 0)),
        ((), (), (), ()), (),
        tuple(TransitionEntry(q, a, (), q) for q in range(4) for a in ("HOLD", "STEP")),
        (
            ProjectionRule("old_net", "floordiv_net", param_a=16, result_kind="scalar", bit_width=12),
            ProjectionRule("new_field", "mod_net", param_a=16, result_kind="scalar", bit_width=4),
        ),
    )
    gp_ref4 = GraphProgram(
        1, 2, (p_ref4,), (("A", "p_ref4"),),
        (("A", Binding("A", "B", "main", (FieldRoute("old_net", "old_net"), FieldRoute("new_field", "new_field")), delay=0)),),
        lg9.graph_program.receivers,
    )
    prov_ref4 = StructuralProvenance(2, (("A", (((0,), 0), ((1,), 1), ((2,), 2), ((3,), 3))),), (), ())
    # Omit bucket 2 from (1,)'s refinement fiber to try bypassing disambiguation!
    narrow_ref = (((0,), ((("A", 0),), (("A", 1),))), ((1,), ((("A", 3),),)))
    r9 = check_and_commit(
        lg9,
        Proposal("narrow_attack", 1, 0, ("A",), "REFINE_OR_ROTATE", gp_ref4, prov_ref4, (), (), (), state_refinement_map=narrow_ref),
    )
    assert isinstance(r9, Rejected) and r9.gate == "GATE3_HANDOFF"
    assert "HANDOFF_REFINEMENT_INCOMPLETE_COVERAGE" in r9.reason


def test_stage1_full_state_bfs_handoff_depth3_budget_delayed_and_legal_mitosis():
    """Stage 1 hot-handoff BFS catches depth-3 divergence, budget exhaustion, delayed-buffer-only divergence,
    live-mismatch expansion, and verifies legal mitosis Tick-1 + multi-step exactness.
    """
    # --- A. Depth-3 distinguishable states (agree on Step 1 & Step 2, diverge on Step 3!) ---
    # Chain 0 -> 1 -> 2 (obs 0, 0, 1) vs Chain 3 -> 4 -> 5 (obs 0, 0, 2)
    p_d3 = NodeProgram(
        "p_d3", 2, 6, 6, 0, ("STEP",), (),
        (Bipolar(0, 0), Bipolar(0, 0), Bipolar(1, 0), Bipolar(0, 0), Bipolar(0, 0), Bipolar(2, 0)),
        tuple(() for _ in range(6)), (),
        (
            TransitionEntry(0, "STEP", (), 1),
            TransitionEntry(1, "STEP", (), 2),
            TransitionEntry(2, "STEP", (), 2),
            TransitionEntry(3, "STEP", (), 4),
            TransitionEntry(4, "STEP", (), 5),
            TransitionEntry(5, "STEP", (), 5),
        ),
        (ProjectionRule("y", "net", result_kind="scalar", bit_width=4),),
    )
    rec_y = (ReceiverSpec("R", (PortSpec("y", "scalar", max_val=10),)),)
    gp_d3_base = GraphProgram(
        1, 1,
        (NodeProgram("p0", 1, 1, 6, 0, ("STEP",), (), (Bipolar(0, 0),), ((),), (), (TransitionEntry(0, "STEP", (), 0),), (ProjectionRule("y", "net", result_kind="scalar", bit_width=4),)),),
        (("A", "p0"),), (("A", Binding("A", "R", "p", (FieldRoute("y", "y"),), delay=0)),), rec_y,
    )
    gp_d3_cand = GraphProgram(
        1, 2, (p_d3,), (("A", "p_d3"),), (("A", Binding("A", "R", "p", (FieldRoute("y", "y"),), delay=0)),), rec_y,
    )
    lg_d3 = LiveGraph(gp_d3_base, StructuralProvenance(1, (("A", (((0,), 0), ((3,), 0))),), (), ()))
    prop_d3 = Proposal(
        "d3_ambig", 1, 0, ("A",), "REFINE_OR_ROTATE", gp_d3_cand,
        StructuralProvenance(2, (("A", (((0,), 0), ((3,), 3))),), (), ()),
        (), (), (((0,), (("A", 0),)), ((3,), (("A", 3),))),
    )
    # Full BFS catches divergence at exact depth == 3!
    res_d3 = check_and_commit(lg_d3, prop_d3, handoff_equiv_budget=64)
    assert isinstance(res_d3, Rejected) and res_d3.gate == "GATE3_HANDOFF"
    assert res_d3.reason == "HANDOFF_AMBIGUOUS_DISTINGUISHABLE_SUCCESSORS"
    assert res_d3.details["distinguishing_witness"]["depth"] == 3
    # Tight budget=2 conservatively rejects with BUDGET_EXHAUSTED (waits for next observation!)
    res_b2 = check_and_commit(lg_d3, prop_d3, handoff_equiv_budget=2)
    assert isinstance(res_b2, Rejected) and res_b2.gate == "GATE3_HANDOFF"
    assert res_b2.reason == "HANDOFF_EQUIV_BUDGET_EXHAUSTED_NEED_OBSERVATION"

    # --- B. Identical node buckets A=0, differing ONLY in pending delayed_buffers -> caught by BFS! ---
    p_del = NodeProgram(
        "p_del", 2, 1, 2, 0, ("TICK",), (), (Bipolar(5, 0),), ((),), (),
        (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),),
    )
    gp_del0 = GraphProgram(
        1, 1,
        (NodeProgram("p_del", 1, 1, 2, 0, ("TICK",), (), (Bipolar(5, 0),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),)),),
        (("A", "p_del"),),
        (("A", Binding("A", "R", "p", (FieldRoute("y", "y"),), delay=1, initial_delayed_fields=None)),),
        (ReceiverSpec("R", (PortSpec("y", "scalar", max_val=50, optional=True),)),),
    )
    gp_del2 = GraphProgram(1, 2, (p_del,), gp_del0.node_to_program, gp_del0.bindings, gp_del0.receivers)
    lg_del = LiveGraph(gp_del0, StructuralProvenance(1, (("A", (((0,), 0), ((1,), 0))),), (), ()))
    prop_del_ambig = Proposal(
        "del_only_ambig", 1, 0, ("A",), "LOCAL_PARAM", gp_del2,
        StructuralProvenance(2, (("A", (((0,), 0), ((1,), 0))),), (), ()),
        (), (), (((0,), (("A", 0),)), ((1,), (("A", 0),))),
        state_delayed_migration_map=(
            ((0,), (("A", (("y", 10),)),)),
            ((1,), (("A", (("y", 20),)),)),
        ),
    )
    res_del = check_and_commit(lg_del, prop_del_ambig)
    assert isinstance(res_del, Rejected) and res_del.gate == "GATE3_HANDOFF"
    assert res_del.reason == "HANDOFF_AMBIGUOUS_DISTINGUISHABLE_SUCCESSORS"

    # --- C. Legal mitosis (A -> V -> W -> B) Tick-1 delivery + full trajectory match referee ---
    gp_s, prov_s = build_section5_single_node(version=1, capacity_limit=16, init_vw=(2, 1))
    gp_peer_ref, _ = build_section5_peer_two_node(version=1, node_capacity_limit=4, init_vw=(2, 1))
    old_c = TaskContract(
        contract_id="old_v_s5",
        receiver_id="B",
        field_name="old_field",
        cases=tuple(
            ContractCase(f"ov_{v}_{w}", (("A", 4 * v + w),), ("STEP", "HOLD"), "B", "old_field", (v, (v + 1) % 4))
            for v in range(4)
            for w in range(4)
        ),
        immutable_old=True,
    )
    lg_m = LiveGraph(gp_s, prov_s, contracts=(old_c,))
    prop_mit = build_capacity_mitosis_proposal(
        base_gp=gp_s,
        base_step_seq=0,
        target_node_id="A",
        m_size=4,
        node_capacity_limit=4,
        init_vw=(2, 1),
        f_step=lambda v, act: v if act == "HOLD" else (v + 1) % 4,
        g_step=lambda w, act, c: w if act == "HOLD" else (w + c) % 4,
        u_cond_classes=(0, 1, 0, 1),
        new_contracts=(),
        receipt_uids=(),
    )
    cres_m = check_and_commit(lg_m, prop_mit)
    assert isinstance(cres_m, Committed) and cres_m.snapshot_next.bucket_map() == {"V": 2, "W": 1}
    # Step both committed mitosis graph and fresh referee peer graph across 4 actions!
    snap_ref = make_initial_snapshot(gp_peer_ref)
    for act in ("STEP", "STEP", "HOLD", "STEP"):
        res_live, _ = lg_m.step_live(ExternalFrame(actions={"*": act}))
        res_ref = step_graph(gp_peer_ref, snap_ref, ExternalFrame(actions={"*": act}))
        assert res_live.receiver_observations[0].slot_dict() == res_ref.receiver_observations[0].slot_dict()
        assert res_live.snapshot_next.bucket_map() == res_ref.snapshot_next.bucket_map()
        snap_ref = res_ref.snapshot_next

    # --- D. Live mismatch refuses trusting old bucket fiber and requires authenticated disambiguation ---
    gp_mm, prov_mm = build_section5_single_node(version=1, capacity_limit=16, init_vw=(2, 1))
    lg_mm = LiveGraph(gp_mm, prov_mm)
    lg_mm.register_delivery_oracle(lambda _t, _f, _s: (False, {"mismatch": 1}))
    lg_mm.step_live(ExternalFrame(actions={"*": "HOLD"}))
    assert "B" in lg_mm.active_mismatch_targets
    # Even though old bucket 9 maps uniquely to (2, 1), live mismatch expands compatible set to ALL 16 states -> REJECT!
    prop_mm_no_rec = build_capacity_mitosis_proposal(
        base_gp=gp_mm,
        base_step_seq=1,
        target_node_id="A",
        m_size=4,
        node_capacity_limit=4,
        init_vw=(2, 1),
        f_step=lambda v, act: v if act == "HOLD" else (v + 1) % 4,
        g_step=lambda w, act, c: w if act == "HOLD" else (w + c) % 4,
        u_cond_classes=(0, 1, 0, 1),
        new_contracts=(),
        receipt_uids=(),
    )
    res_mm_rej = check_and_commit(lg_mm, prop_mm_no_rec)
    assert isinstance(res_mm_rej, Rejected) and res_mm_rej.gate == "GATE3_HANDOFF"
    assert res_mm_rej.reason == "HANDOFF_AMBIGUOUS_DISTINGUISHABLE_SUCCESSORS"
    # Authenticated disambiguation probe pins exact live state (0, 3) -> new_field = 3 (NOT stale bucket 9!)
    rcpt_mm = lg_mm.execute_billed_probe(
        probe_oracle_fn=lambda _req: (3, 1, 4),
        target_id="B",
        request_payload={"action": "HOLD", "field_name": "new_field", "receiver_id": "B"},
        request_kind="DISAMBIGUATION",
    )
    prop_mm_ok = build_capacity_mitosis_proposal(
        base_gp=gp_mm,
        base_step_seq=1,
        target_node_id="A",
        m_size=4,
        node_capacity_limit=4,
        init_vw=(2, 1),
        f_step=lambda v, act: v if act == "HOLD" else (v + 1) % 4,
        g_step=lambda w, act, c: w if act == "HOLD" else (w + c) % 4,
        u_cond_classes=(0, 1, 0, 1),
        new_contracts=(),
        receipt_uids=(rcpt_mm.receipt_uid,),
    )
    res_mm_ok = check_and_commit(lg_mm, prop_mm_ok)
    assert isinstance(res_mm_ok, Committed) and res_mm_ok.snapshot_next.bucket_map() == {"V": 0, "W": 3}


# ===========================================================================
# Family 9 (Stage 2): True In-Node Factored Local Repair (F, G, Cond Separate)
# ===========================================================================

def test_stage2_in_node_factored_g_only_repair_and_honest_peer_baseline():
    """Stage 2: single node stores F (8), G (16), and dep_cond_tables separately with transitions==();
    repairing G replaces ONLY G without touching F or regenerating a 16-state flat table!
    """
    gp_s, prov_s = build_section5_single_node(version=1, capacity_limit=16, init_vw=(2, 1))
    prog_a = gp_s.node_program("A")
    # Verify true Stage-2 factored representation (ZERO flat joint table!)
    assert prog_a.transitions == ()
    assert prog_a.factored_transition is not None
    assert len(prog_a.factored_transition.factor_map()["F"].local_transitions) == 8   # 4 * 2
    assert len(prog_a.factored_transition.factor_map()["G"].local_transitions) == 16  # 4 * 2 * 2
    assert prog_a.factored_transition.factor_map()["G"].dep_cond_tables == ((0, 1, 0, 1),)

    old_v_c = TaskContract(
        contract_id="old_v_factored",
        receiver_id="B",
        field_name="old_field",
        cases=tuple(
            ContractCase(f"ov_{v}_{w}", (("A", 4 * v + w),), ("STEP", "HOLD"), "B", "old_field", (v, (v + 1) % 4))
            for v in range(4)
            for w in range(4)
        ),
        immutable_old=True,
        owner_factor="F",
    )
    lg_single = LiveGraph(gp_s, prov_s, contracts=(old_v_c,))
    old_f_table = prog_a.factored_transition.factor_map()["F"]

    # New G rule: on odd v (cond==1), w' = (w + 3) % 4 instead of (w + 1) % 4; F untouched!
    new_g_step = lambda w, act, c: w if act == "HOLD" else (w + (3 if c == 1 else 0)) % 4
    new_c_single = TaskContract(
        contract_id="new_g_plus3",
        receiver_id="B",
        field_name="new_field",
        cases=tuple(
            ContractCase(
                f"ng_{v}_{w}",
                (("A", 4 * v + w),),
                ("STEP", "HOLD"),
                "B",
                "new_field",
                (4 * v + w, 4 * ((v + 1) % 4) + new_g_step(w, "STEP", v % 2)),
            )
            for v in range(4)
            for w in range(4)
        ),
    )
    prop_g_only = build_local_g_rule_proposal(
        base_gp=gp_s,
        base_prov=prov_s,
        base_step_seq=0,
        target_node_id="A",
        m_size=4,
        f_step=lambda v, act: v if act == "HOLD" else (v + 1) % 4,
        new_g_step=new_g_step,
        new_u_cond_classes=(0, 1, 0, 1),
        new_contracts=(new_c_single,),
        receipt_uids=(),
    )
    cres_s = check_and_commit(lg_single, prop_g_only)
    assert isinstance(cres_s, Committed)
    assert "old_v_factored:F" in cres_s.reused_proofs_verified

    new_prog_a = lg_single.graph_program.node_program("A")
    # ZERO flat joint table regenerated; F byte-for-byte identical; ONLY G replaced!
    assert new_prog_a.transitions == ()
    assert new_prog_a.factored_transition is not None
    assert new_prog_a.factored_transition.factor_map()["F"] == old_f_table
    assert new_prog_a.factored_transition.factor_map()["G"] != prog_a.factored_transition.factor_map()["G"]
    assert len(lg_single.graph_program.node_ids()) == 1  # still 1 physical node, 1 live bucket!

    # 3-part JSON save -> delete provenance -> reload runtime-only -> bit-exact factored execution!
    with tempfile.TemporaryDirectory() as td:
        paths = lg_single.save_deliverables(td)
        os.remove(paths["provenance_and_receipts_json"])
        gp_reloaded, snap_reloaded = LiveGraph.load_runtime_only(paths["program_json"], paths["snapshot_json"])
        assert gp_reloaded.node_program("A").transitions == ()
        assert gp_reloaded.node_program("A").factored_transition == new_prog_a.factored_transition
        r_live = step_graph(lg_single.graph_program, lg_single.snapshot, ExternalFrame(actions={"*": "STEP"}))
        r_rel = step_graph(gp_reloaded, snap_reloaded, ExternalFrame(actions={"*": "STEP"}))
        assert r_live.receiver_observations == r_rel.receiver_observations
        assert r_live.snapshot_next == r_rel.snapshot_next

    # Honest fair comparison against peer 2-node V -> W -> B on the EXACT same G repair!
    gp_p, prov_p = build_section5_peer_two_node(version=1, node_capacity_limit=4, init_vw=(2, 1))
    old_v_p = TaskContract(
        contract_id="old_v_peer",
        receiver_id="B",
        field_name="old_field",
        cases=tuple(
            ContractCase(f"ovp_{v}_{w}", (("V", v), ("W", w)), ("STEP", "HOLD"), "B", "old_field", (v, (v + 1) % 4))
            for v in range(4)
            for w in range(4)
        ),
        immutable_old=True,
        owner_factor="F",
    )
    lg_peer = LiveGraph(gp_p, prov_p, contracts=(old_v_p,))
    new_c_peer = TaskContract(
        contract_id="new_g_plus3_peer",
        receiver_id="B",
        field_name="new_field",
        cases=tuple(
            ContractCase(
                f"ngp_{v}_{w}",
                (("V", v), ("W", w)),
                ("STEP", "HOLD"),
                "B",
                "new_field",
                (4 * v + w, 4 * ((v + 1) % 4) + new_g_step(w, "STEP", v % 2)),
            )
            for v in range(4)
            for w in range(4)
        ),
    )
    prop_peer_g = build_local_g_rule_proposal(
        base_gp=gp_p,
        base_prov=prov_p,
        base_step_seq=0,
        target_node_id="W",
        m_size=4,
        f_step=lambda v, act: v if act == "HOLD" else (v + 1) % 4,
        new_g_step=new_g_step,
        new_u_cond_classes=(0, 1, 0, 1),
        new_contracts=(new_c_peer,),
        receipt_uids=(),
    )
    cres_p = check_and_commit(lg_peer, prop_peer_g)
    assert isinstance(cres_p, Committed)
    assert cres_p.reused_proofs_verified == ()  # V->W->B cannot skip old delivery path because v passes through W!

    # Bit-exact equivalence across all 16×2 = 32 single steps after repair!
    for v in range(4):
        for w in range(4):
            for act in ("HOLD", "STEP"):
                rs = step_graph(lg_single.graph_program, LiveSnapshot(2, 0, 0, (("A", 4 * v + w),), ()), ExternalFrame(actions={"*": act}))
                rp = step_graph(lg_peer.graph_program, LiveSnapshot(2, 0, 0, (("V", v), ("W", w)), ()), ExternalFrame(actions={"*": act}))
                assert rs.receiver_observations[0].slot_dict() == rp.receiver_observations[0].slot_dict()
                q_n = rs.snapshot_next.bucket_map()["A"]
                assert (q_n // 4, q_n % 4) == (rp.snapshot_next.bucket_map()["V"], rp.snapshot_next.bucket_map()["W"])

    # In-node factored single node uses strictly fewer verification_ops (reused F!) & 1/2 physical nodes vs peer!
    assert lg_single.ledger.physical_nodes == 1 and lg_peer.ledger.physical_nodes == 2
    assert lg_single.ledger.verification_ops < lg_peer.ledger.verification_ops
    assert lg_single.ledger.cross_edge_transfers < lg_peer.ledger.cross_edge_transfers


# ===========================================================================
# Family 10 (Stage 3): Identical-Start Blind Diagnosis & 4+1 Autonomous Selection
# ===========================================================================

def test_stage3_blind_diagnosis_identical_start_four_actions_plus_entangled_infeasible():
    """Stage 3: All 5 blind worlds start from byte-identical LiveGraph + Tick-0 failure receipt;
    single unified blind controller autonomously selects REFINE_BUCKET, MITOSIS_SPLIT,
    SWITCH_OUT_EDGE, UNKNOWN, and INFEASIBLE (non-decomposable over-cap), passing referee audit!
    """
    worlds = (
        ("BLIND_REFINE_BUCKET", "REFINE_BUCKET", 2, 1),
        ("BLIND_MITOSIS_SPLIT", "MITOSIS_SPLIT", 2, 2),
        ("BLIND_SWITCH_OUT_EDGE", "SWITCH_OUT_EDGE", 2, 1),
        ("BLIND_UNKNOWN", "UNKNOWN", 1, 1),
        ("BLIND_ENTANGLED_OVERCAP", "INFEASIBLE", 1, 1),
    )

    init_digests = set()
    init_snap_digests = set()
    tick0_rcpt_digests = set()

    for w_kind, exp_action, exp_ver, exp_nodes in worlds:
        env = BlindBoxEnvironment(w_kind)
        lg, _ = make_identical_blind_start_graph(delivery_oracle=env.tick0_failure_oracle)
        init_digests.add(lg.graph_program.graph_digest())
        init_snap_digests.add(canonical_sha256(lg.snapshot.to_json()))

        # Identical Tick-0 live step producing identical failure receipt
        _, rcpt0 = lg.step_live(ExternalFrame(actions={"*": "HOLD"}))
        assert rcpt0 is not None and not rcpt0.delivery_ok
        tick0_rcpt_digests.add(canonical_sha256(rcpt0.public_view()))

        # Save untouched snapshots for abstention verification
        pre_gp_digest = lg.graph_program.graph_digest()
        pre_prov_json = canonical_json_dumps(lg.provenance.to_json())
        pre_contracts_ids = [c.contract_id for c in lg.contracts]

        out = diagnose_and_revise_blind(lg, env)
        audit = env.referee_audit(lg, out.selected_action, revise_result=out.revise_result)

        assert out.selected_action == exp_action, f"{w_kind}: got {out.selected_action}"
        assert audit["cause_ok"] == 1
        assert audit["old_contract_intact"] == 1
        assert audit["tick1_ok"] == 1
        if w_kind == "BLIND_ENTANGLED_OVERCAP":
            # Honest reporting: untouched old graph cannot track entangled world after Tick 3!
            assert audit["obstruction_verified"] == 1
            assert audit["rollout_vs_true_world_ok"] == 0
            assert audit["rollout_actual_old"] == [200, 200, 100, 200]
            assert audit["rollout_expected_old"] == [200, 200, 100, 100]
        else:
            assert audit["rollout_vs_true_world_ok"] == 1
        assert audit["final_version"] == exp_ver
        assert audit["final_nodes"] == exp_nodes
        assert_no_floats(audit)

        if w_kind == "BLIND_REFINE_BUCKET":
            # In-node factored 2x2=4 <= cap=4
            p_a = lg.graph_program.node_program("A")
            assert p_a.num_buckets == 4 and p_a.transitions == () and p_a.factored_transition is not None
        elif w_kind == "BLIND_MITOSIS_SPLIT":
            # Peer V(2) -> W(4) -> B
            assert set(lg.graph_program.node_ids()) == {"V", "W"}
            assert lg.graph_program.node_program("V").num_buckets == 2
            assert lg.graph_program.node_program("W").num_buckets == 4
        elif w_kind == "BLIND_SWITCH_OUT_EDGE":
            # Active edge switched A -> C and immutable old contract migrated atomically by Gate 1!
            assert lg.graph_program.binding_map()["A"].receiver_id == "C"
            old_c_after = next(c for c in lg.contracts if c.contract_id == "immutable_old_v_net")
            assert old_c_after.receiver_id == "C" and old_c_after.immutable_old
        else:
            # Abstention worlds (UNKNOWN & ENTANGLED_OVERCAP): 0 mutations to graph, provenance, or contracts!
            assert lg.graph_program.graph_digest() == pre_gp_digest
            assert canonical_json_dumps(lg.provenance.to_json()) == pre_prov_json
            assert [c.contract_id for c in lg.contracts] == pre_contracts_ids

    # Guarantee 100% byte-identical starting state & Tick-0 failure across ALL 5 blind worlds!
    assert len(init_digests) == 1
    assert len(init_snap_digests) == 1
    assert len(tick0_rcpt_digests) == 1


# ===========================================================================
# Family 11 (Audit Hardening): Exact Regressions for All 8 Reviewer Counterexamples
# ===========================================================================

def test_audit_regressions_bfs_neg_pole_internal_ext_overload_internal_delay_cert_and_completeness():
    """Exact regressions for all 4 commit/runtime counterexamples found in independent audit."""
    # --- 1. Hot handoff BFS catches legal input `(0, 1)` distinguishing `[0,0]` vs `[0,9]`! ---
    in_port = PortSpec("x", "bipolar", max_val=1, optional=False, absent_behavior="error")
    # Condition: net == -1 (i.e. Bipolar(0, 1)) -> class 1; else class 0
    cond_neg1 = InputCondSpec("x", "net_map", value_map=((-1, 1),), default_class=0)
    # Candidate buckets: q=0 stays at 0 (output 0); q=1 jumps to q=2 (output 9) ONLY on input (0, 1)!
    p_neg = NodeProgram(
        "p_neg", 2, 3, 4, 0, ("STEP",), (in_port,),
        (Bipolar(0, 0), Bipolar(0, 0), Bipolar(9, 0)),
        ((BIPOLAR_ZERO,), (BIPOLAR_ZERO,), (BIPOLAR_ZERO,)),
        (cond_neg1,),
        (
            TransitionEntry(0, "STEP", (0,), 0),
            TransitionEntry(0, "STEP", (1,), 0),
            TransitionEntry(1, "STEP", (0,), 1),
            TransitionEntry(1, "STEP", (1,), 2),  # diverges ONLY on (0, 1) -> next tick outputs 9!
            TransitionEntry(2, "STEP", (0,), 2),
            TransitionEntry(2, "STEP", (1,), 2),
        ),
        (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),),
    )
    rec_y = (ReceiverSpec("R", (PortSpec("y", "scalar", max_val=20),)),)
    gp_n0 = GraphProgram(
        1, 1,
        (NodeProgram("p0", 1, 1, 4, 0, ("STEP",), (in_port,), (Bipolar(0, 0),), ((BIPOLAR_ZERO,),), (), (TransitionEntry(0, "STEP", (), 0),), (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),)),),
        (("A", "p0"),), (("A", Binding("A", "R", "p", (FieldRoute("y", "y"),), delay=0)),), rec_y,
    )
    gp_n2 = GraphProgram(
        1, 2, (p_neg,), (("A", "p_neg"),), (("A", Binding("A", "R", "p", (FieldRoute("y", "y"),), delay=0)),), rec_y,
    )
    lg_n = LiveGraph(gp_n0, StructuralProvenance(1, (("A", (((0,), 0), ((1,), 0))),), (), ()))
    prop_n = Proposal(
        "neg_pole_handoff", 1, 0, ("A",), "REFINE_OR_ROTATE", gp_n2,
        StructuralProvenance(2, (("A", (((0,), 0), ((1,), 1), ((2,), 2))),), (), ()),
        (), (), (((0,), (("A", 0),)), ((1,), (("A", 1),))),
    )
    res_n = check_and_commit(lg_n, prop_n)
    assert isinstance(res_n, Rejected) and res_n.gate == "GATE3_HANDOFF"
    assert res_n.reason == "HANDOFF_AMBIGUOUS_DISTINGUISHABLE_SUCCESSORS"
    assert res_n.details["distinguishing_witness"]["depth"] == 2

    # --- 1B. Non-exhaustive large port (`max_val=20`) refuses to falsely certify equivalence! ---
    big_port = PortSpec("xb", "bipolar", max_val=20, optional=True)
    p_big_eq = NodeProgram(
        "p_beq", 2, 2, 2, 0, ("STEP",), (big_port,),
        (BIPOLAR_ZERO, BIPOLAR_ZERO), ((BIPOLAR_ZERO,), (BIPOLAR_ZERO,)), (),
        (TransitionEntry(0, "STEP", (), 0), TransitionEntry(1, "STEP", (), 1)),
        (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),),
    )
    gp_b0 = GraphProgram(
        1, 1,
        (NodeProgram("p0", 1, 1, 2, 0, ("STEP",), (big_port,), (BIPOLAR_ZERO,), ((BIPOLAR_ZERO,),), (), (TransitionEntry(0, "STEP", (), 0),), (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),)),),
        (("A", "p0"),), (("A", Binding("A", "R", "p", (FieldRoute("y", "y"),), delay=0)),), rec_y,
    )
    gp_b2 = GraphProgram(
        1, 2, (p_big_eq,), (("A", "p_beq"),), (("A", Binding("A", "R", "p", (FieldRoute("y", "y"),), delay=0)),), rec_y,
    )
    lg_b = LiveGraph(gp_b0, StructuralProvenance(1, (("A", (((0,), 0), ((1,), 0))),), (), ()))
    res_b = check_and_commit(
        lg_b,
        Proposal("big_dom", 1, 0, ("A",), "REFINE_OR_ROTATE", gp_b2, StructuralProvenance(2, (("A", (((0,), 0), ((1,), 1))),), (), ()), (), (), (((0,), (("A", 0),)), ((1,), (("A", 1),)))),
    )
    assert isinstance(res_b, Rejected) and res_b.gate == "GATE3_HANDOFF"
    assert res_b.reason == "HANDOFF_EQUIV_BUDGET_EXHAUSTED_NEED_OBSERVATION"

    # --- 2. Internal (1,1) + legal external (4,4) on same bipolar slot -> stress 5 > cap 2 -> REJECTED! ---
    p_src = NodeProgram("ps", 2, 1, 2, 0, ("TICK",), (), (Bipolar(1, 1),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=16),))
    p_mid = NodeProgram("pm", 2, 1, 2, 0, ("TICK",), (PortSpec("in_bus", "bipolar", max_val=4, optional=True),), (BIPOLAR_ZERO,), ((Bipolar(1, 0),),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=16),))
    gp_ov0 = GraphProgram(
        1, 1,
        (
            NodeProgram("ps", 1, 1, 2, 0, ("TICK",), (), (BIPOLAR_ZERO,), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=16),)),
            NodeProgram("pm", 1, 1, 2, 0, ("TICK",), (PortSpec("in_bus", "bipolar", max_val=1, optional=True),), (BIPOLAR_ZERO,), ((Bipolar(1, 0),),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=16),)),
        ),
        (("A", "ps"), ("B", "pm")),
        (("A", Binding("A", "B", "in", (FieldRoute("sig", "in_bus"),), delay=0)), ("B", Binding("B", "R", "in", (FieldRoute("sig", "bus"),), delay=0))),
        (ReceiverSpec("R", (PortSpec("bus", "bipolar", stress_cap=2),)),),
    )
    gp_ov2 = GraphProgram(1, 2, (p_src, p_mid), gp_ov0.node_to_program, gp_ov0.bindings, gp_ov0.receivers)
    lg_ov = LiveGraph(gp_ov0, StructuralProvenance(1, (), (), ()))
    res_ov = check_and_commit(lg_ov, Proposal("int_plus_ext_ov", 1, 0, ("A", "B"), "LOCAL_PARAM", gp_ov2, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(res_ov, Rejected) and res_ov.gate == "GATE4_JOINT_STRUCTURE"
    assert "JOINT_RECEIVER_STRESS_OVERLOAD" in res_ov.reason
    # Runtime also rejects out-of-domain external input Bipolar(5, 0) on max_val=1 port!
    with pytest.raises(ValueError, match="exceeds bipolar port domain"):
        step_graph(gp_ov0, make_initial_snapshot(gp_ov0), ExternalFrame(actions={"*": "TICK"}, external_inputs={"B": {"in_bus": Bipolar(5, 0)}}))

    # --- 3. Internal-only delay==1 pending message altered 3 -> 9 (with ZERO external delayed edges) -> REJECTED! ---
    p_dsrc = NodeProgram("pds", 1, 1, 2, 0, ("TICK",), (), (Bipolar(3, 0),), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("v", "net", result_kind="scalar", bit_width=8),))
    p_dsink = NodeProgram("pdk", 1, 1, 2, 0, ("TICK",), (PortSpec("in_v", "scalar", max_val=20, optional=True),), (BIPOLAR_ZERO,), ((Bipolar(1, 0),),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("out", "net", result_kind="scalar", bit_width=8),))
    gp_id0 = GraphProgram(
        1, 1, (p_dsrc, p_dsink), (("A", "pds"), ("B", "pdk")),
        (
            ("A", Binding("A", "B", "in", (FieldRoute("v", "in_v"),), delay=1, initial_delayed_fields=(("v", 1),))),
            ("B", Binding("B", "R", "in", (FieldRoute("out", "y"),), delay=0)),
        ),
        (ReceiverSpec("R", (PortSpec("y", "scalar", max_val=20),)),),
    )
    lg_id = LiveGraph(gp_id0, StructuralProvenance(1, (), (), ()))
    # Tick 1 latches v=3 onto internal edge A->B (no external delay==1 edge exists!)
    lg_id.step_live(ExternalFrame(actions={"*": "TICK"}))
    assert dict(lg_id.snapshot.delayed_buffers)["A"] == (("v", 3),)
    gp_id2 = GraphProgram(1, 2, gp_id0.programs, gp_id0.node_to_program, gp_id0.bindings, gp_id0.receivers)
    res_id = check_and_commit(
        lg_id,
        Proposal("tamper_internal_delay", 1, 1, ("A",), "LOCAL_PARAM", gp_id2, StructuralProvenance(2, (), (), ()), (), (), (), delayed_migration=(("A", (("v", 9),)),)),
    )
    assert isinstance(res_id, Rejected) and res_id.gate == "GATE3_HANDOFF"
    assert "HANDOFF_INTERNAL_DELAYED_MESSAGE_LOST_OR_ALTERED" in res_id.reason

    # --- 4A. Forged FixedPointCert claiming output 0 when rule outputs 9 -> REJECTED! ---
    p_nine = NodeProgram("p9", 2, 1, 2, 0, ("HOLD",), (), (Bipolar(9, 0),), ((),), (), (TransitionEntry(0, "HOLD", (), 0),), (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),))
    b_nine = Binding("A", "R", "in", (FieldRoute("y", "y"),), delay=0)
    real_cert = certify_node_fixed_point(p_nine, b_nine, 0, "HOLD", {})
    assert real_cert is not None and real_cert.expected_message_fields == (("y", 9),)
    forged_cert = FixedPointCert(
        program_digest=real_cert.program_digest,
        q=0,
        action="HOLD",
        expected_inputs_digest=real_cert.expected_inputs_digest,
        expected_poles=BIPOLAR_ZERO,  # LIE!
        expected_stress=0,
        expected_message_fields=(("y", 0),),  # LIE: claims 0 instead of 9!
        expected_inputs=(),
        expected_timed_events=(),
    )
    p_nine_forged = NodeProgram(
        "p9", 2, 1, 2, 0, ("HOLD",), (), (Bipolar(9, 0),), ((),), (), (TransitionEntry(0, "HOLD", (), 0),),
        (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),), fixed_point_certs=(forged_cert,),
    )
    gp_c0 = GraphProgram(
        1, 1,
        (NodeProgram("p9", 1, 1, 2, 0, ("HOLD",), (), (Bipolar(9, 0),), ((),), (), (TransitionEntry(0, "HOLD", (), 0),), (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),)),),
        (("A", "p9"),), (("A", b_nine),), rec_y,
    )
    gp_c2 = GraphProgram(1, 2, (p_nine_forged,), (("A", "p9"),), (("A", b_nine),), rec_y)
    lg_c = LiveGraph(gp_c0, StructuralProvenance(1, (), (), ()))
    res_fc = check_and_commit(lg_c, Proposal("forged_fp", 1, 0, ("A",), "LOCAL_PARAM", gp_c2, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(res_fc, Rejected) and res_fc.gate == "GATE4_JOINT_STRUCTURE"
    assert "INVALID_FIXED_POINT_CERT" in res_fc.reason

    # --- 4B. Missing declared `STEP` transition -> REJECTED by Gate 4 before commit! ---
    p_incomplete = NodeProgram(
        "p_inc", 2, 1, 2, 0, ("HOLD", "STEP"), (), (Bipolar(1, 0),), ((),), (),
        (TransitionEntry(0, "HOLD", (), 0),),  # MISSING STEP!
        (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),),
    )
    gp_inc = GraphProgram(1, 2, (p_incomplete,), (("A", "p_inc"),), (("A", b_nine),), rec_y)
    res_inc = check_and_commit(lg_c, Proposal("missing_step", 1, 0, ("A",), "LOCAL_PARAM", gp_inc, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(res_inc, Rejected) and res_inc.gate == "GATE4_JOINT_STRUCTURE"
    assert "MISSING_TRANSITION" in res_inc.reason


def test_audit_regressions_identity_factor_completeness_obstruction_soundness_and_hard_budget():
    """Exact regressions for 4-state identity discovery, certified obstruction vs UNKNOWN, and hard probe budget."""
    # --- 5. 4-state identity transition (zero hints) MUST discover 2×2 INDEPENDENT factorization! ---
    id_trans = {(s, "HOLD"): s for s in range(4)}
    fac_id = discover_product_factors(range(4), ("HOLD",), id_trans)
    assert fac_id is not None
    assert fac_id.u_size == 2 and fac_id.w_size == 2
    assert fac_id.num_cond_classes == 1 and fac_id.coupling_kind == "INDEPENDENT"

    # --- 6. Budget-exhausted search reports `search_exhaustive=False` (never falsely certifies INFEASIBLE!) ---
    fac_cut = discover_product_factors_certified(range(4), ("HOLD",), id_trans, search_budget=1)
    assert fac_cut.factorization is None and not fac_cut.search_exhaustive and fac_cut.budget_exhausted

    # --- 7. Independently replayable prime-7 obstruction witness passes verifier; forged witness fails! ---
    cyc7_trans = {(s, "STEP"): ((s + 1) % 7 if s < 7 else 7) for s in range(8)}
    obs7 = find_prime_cycle_obstruction(range(8), ("STEP",), cyc7_trans, capacity_limit=4)
    assert obs7 is not None and obs7["prime_length"] == 7
    ok_obs, _ = verify_factorization_obstruction_witness(range(8), ("STEP",), cyc7_trans, obs7)
    assert ok_obs
    # Tamper cycle transition -> verifier MUST reject!
    bad_obs = dict(obs7, cycle=[0, 2, 1, 3, 4, 5, 6])
    ok_bad, _ = verify_factorization_obstruction_witness(range(8), ("STEP",), cyc7_trans, bad_obs)
    assert not ok_bad

    # --- 8. Hard total external_calls ceiling: probe_budget=11 on BLIND_REFINE_BUCKET NEVER exceeds 11! ---
    env_r = BlindBoxEnvironment("BLIND_REFINE_BUCKET")
    lg_r, _ = make_identical_blind_start_graph(delivery_oracle=env_r.tick0_failure_oracle)
    lg_r.step_live(ExternalFrame(actions={"*": "HOLD"}))
    out_b11 = diagnose_and_revise_blind(lg_r, env_r, probe_budget=11)
    assert out_b11.selected_action == "UNKNOWN"
    assert lg_r.ledger.external_calls <= 11
    assert lg_r.graph_program.graph_version == 1  # zero mutation on budget exhaustion!


# ===========================================================================
# Family 12 (Audit Round 2): Unified Legal Frames, Post-Confluence Conds,
# Dynamic Gain Calibration & Edge-by-Edge Referee Verification
# ===========================================================================

def test_audit_r2_per_node_actions_cycle_ext_input_and_post_confluence_exact_net():
    """Exact regressions for Findings 1, 2, and 3 (unified runtime & commit-gate legal definitions)."""
    # --- Finding 1: Per-node action `A=HOLD, B=STEP` distinguishes candidates agreeing on ALL broadcasts! ---
    # Node A (actions HOLD, STEP): q=0 sends 0, q=1 sends 1; STEP flips 0<->1, HOLD keeps.
    # Node B (actions HOLD, STEP): receives A's wire `a_in` (`net_map`: 0->0, 1->1).
    #   q=0: always outputs 0, stays 0 on HOLD or STEP if a_in==0; ONLY if (q=0, STEP, a_in==1) -> q=2 (outputs 9!)
    #   Wait: let's compare Candidate 1 = (A=0, B=0) vs Candidate 2 = (A=0, B=1) where:
    #   - A starts at 0 (sends 0), STEP->1 (sends 1), HOLD->0.
    #   - B: q=0 stays 0 on ALL broadcast combos; q=1 stays 1 on HOLD/HOLD and STEP/STEP when a_in==0...
    #   Even simpler & exact to reviewer's [0,0,0] vs [0,0,9]:
    #   A: 2 buckets (0->emits 0, 1->emits 1). HOLD: 0->0, 1->1. STEP: 0->1, 1->0.
    #   B: 3 buckets (0->emits 0, 1->emits 0, 2->emits 9).
    #      Input from A (`a_in`, scalar 0..1, exact_net):
    #      - On broadcast (HOLD,HOLD): A stays same, B stays same -> both (A=0,B=0) & (A=0,B=1) emit 0 forever!
    #      - On broadcast (STEP,STEP): A toggles 0->1->0, B from (0, a=0)->0, (1, a=0)->0 (Wait: both merge to B=0 on STEP when a=0!)
    #      - Wait! On per-node (A=STEP, B=HOLD) then (A=HOLD, B=STEP):
    #        Tick 1 (A=STEP, B=HOLD): A emits 0, advances to A=1; B stays 0 (cand1) or 1 (cand2), emits 0!
    #        Tick 2 (A=HOLD, B=STEP): A emits 1! B(0, STEP, a=1)->0, B(1, STEP, a=1)->2! Emits 0!
    #        Tick 3 (any): B=0 emits 0 vs B=2 emits 9 -> [0, 0, 0] vs [0, 0, 9]!!
    #      Check ALL broadcast sequences starting from (A=0, B=0) vs (A=0, B=1):
    #      - (HOLD,HOLD): stays (0,0) vs (0,1), emits 0
    #      - (STEP,STEP): A sees pre-step 0 -> emits 0 -> A becomes 1; B sees a=0, action=STEP -> BOTH B=0 and B=1 map to B=0!!
    #        So after ANY broadcast STEP, BOTH candidates collapse to identical (A=1, B=0)!!
    #      ONLY a per-node mixed action `(A=STEP, B=HOLD)` followed by `(A=HOLD, B=STEP)` separates them!!
    p_a = NodeProgram(
        "pa_pn", 2, 2, 2, 0, ("HOLD", "STEP"), (),
        (Bipolar(0, 0), Bipolar(1, 0)), ((), ()), (),
        (
            TransitionEntry(0, "HOLD", (), 0),
            TransitionEntry(0, "STEP", (), 1),
            TransitionEntry(1, "HOLD", (), 1),
            TransitionEntry(1, "STEP", (), 0),
        ),
        (ProjectionRule("a_out", "net", result_kind="scalar", bit_width=2),),
    )
    p_b = NodeProgram(
        "pb_pn", 2, 3, 3, 0, ("HOLD", "STEP"),
        (PortSpec("a_in", "scalar", min_val=0, max_val=1, optional=False, absent_behavior="error"),),
        (Bipolar(0, 0), Bipolar(0, 0), Bipolar(9, 0)),
        ((BIPOLAR_ZERO,), (BIPOLAR_ZERO,), (BIPOLAR_ZERO,)),
        (InputCondSpec("a_in", "exact_net"),),
        (
            TransitionEntry(0, "HOLD", (0,), 0),
            TransitionEntry(0, "HOLD", (1,), 0),
            TransitionEntry(0, "STEP", (0,), 0),
            TransitionEntry(0, "STEP", (1,), 0),
            TransitionEntry(1, "HOLD", (0,), 1),
            TransitionEntry(1, "HOLD", (1,), 1),
            TransitionEntry(1, "STEP", (0,), 0),  # broadcast STEP collapses B=1 to B=0!
            TransitionEntry(1, "STEP", (1,), 2),  # ONLY reachable via per-node A=STEP,B=HOLD then A=HOLD,B=STEP!
            TransitionEntry(2, "HOLD", (0,), 2),
            TransitionEntry(2, "HOLD", (1,), 2),
            TransitionEntry(2, "STEP", (0,), 2),
            TransitionEntry(2, "STEP", (1,), 2),
        ),
        (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),),
    )
    rec_pn = (ReceiverSpec("R", (PortSpec("y", "scalar", max_val=20),)),)
    gp_pn0 = GraphProgram(
        1, 1,
        (
            NodeProgram("pa_pn", 1, 1, 2, 0, ("HOLD", "STEP"), (), (Bipolar(0, 0),), ((),), (), (TransitionEntry(0, "HOLD", (), 0), TransitionEntry(0, "STEP", (), 0)), (ProjectionRule("a_out", "net", result_kind="scalar", bit_width=2),)),
            NodeProgram("pb_pn", 1, 1, 3, 0, ("HOLD", "STEP"), (PortSpec("a_in", "scalar", min_val=0, max_val=1, optional=False, absent_behavior="error"),), (Bipolar(0, 0),), ((BIPOLAR_ZERO,),), (), (TransitionEntry(0, "HOLD", (), 0), TransitionEntry(0, "STEP", (), 0)), (ProjectionRule("y", "net", result_kind="scalar", bit_width=8),)),
        ),
        (("A", "pa_pn"), ("B", "pb_pn")),
        (
            ("A", Binding("A", "B", "in", (FieldRoute("a_out", "a_in"),), delay=0)),
            ("B", Binding("B", "R", "in", (FieldRoute("y", "y"),), delay=0)),
        ),
        rec_pn,
    )
    gp_pn2 = GraphProgram(1, 2, (p_a, p_b), gp_pn0.node_to_program, gp_pn0.bindings, rec_pn)
    lg_pn = LiveGraph(
        gp_pn0,
        StructuralProvenance(1, (("A", (((0,), 0), ((1,), 0))), ("B", (((0,), 0), ((1,), 0)))), (), ()),
    )
    prop_pn = Proposal(
        "per_node_act_handoff", 1, 0, ("A", "B"), "REFINE_OR_ROTATE", gp_pn2,
        StructuralProvenance(2, (("A", (((0,), 0), ((1,), 0))), ("B", (((0,), 0), ((1,), 1)))), (), ()),
        (), (), (((0,), (("A", 0), ("B", 0))), ((1,), (("A", 0), ("B", 1)))),
    )
    res_pn = check_and_commit(lg_pn, prop_pn)
    assert isinstance(res_pn, Rejected) and res_pn.gate == "GATE3_HANDOFF"
    assert res_pn.reason == "HANDOFF_AMBIGUOUS_DISTINGUISHABLE_SUCCESSORS"
    assert res_pn.details["distinguishing_witness"]["depth"] == 3

    # --- Finding 2: Bounded zero-tick cycle converging on (0,0) but oscillating 0<->1 on legal input (1,0)! ---
    # C1: z = ext_in + fb_in -> emits `bit = net mod 2` (strictly in {0, 1}, NEVER overflows any port domain!).
    # C2: forwards `in1` (`bit` in {0, 1}) back to C1.fb_in.
    #   - On ext_in = (0, 0): 0 -> 0 -> 0 (converges in 1 substep!)
    #   - On ext_in = (1, 0): 0 -> 1 -> 0 -> 1 -> ... (pure bounded oscillation forever -> FAILS convergence!)
    pc1 = NodeProgram(
        "pc1", 2, 1, 2, 0, ("TICK",),
        (
            PortSpec("ext_in", "bipolar", max_val=1, optional=True),
            PortSpec("fb_in", "scalar", min_val=0, max_val=1, optional=True),
        ),
        (BIPOLAR_ZERO,),
        ((Bipolar(1, 0), Bipolar(1, 0)),),
        (), (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("bit", "mod_net", param_a=2, result_kind="scalar", bit_width=1),),
    )
    pc2 = NodeProgram(
        "pc2", 2, 1, 2, 0, ("TICK",),
        (PortSpec("in1", "scalar", min_val=0, max_val=1, optional=True),),
        (BIPOLAR_ZERO,),
        ((Bipolar(1, 0),),),
        (), (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("fb", "net", result_kind="scalar", bit_width=1),),
    )
    cyc_ext_osc = CertifiedZeroTickCycle(
        component_id="cyc_ext_osc",
        member_nodes=("C1", "C2"),
        eval_order=("C1", "C2"),
        max_substeps=4,
        init_edge_values=(("C1", (("bit", 0),)), ("C2", (("fb", 0),))),
        allowed_input_digest="zero_only_lie",
        verified_unique_convergence=True,
    )
    gp_cbase = GraphProgram(
        1, 1,
        (
            NodeProgram("pc1", 1, 1, 2, 0, ("TICK",), (), (BIPOLAR_ZERO,), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("bit", "mod_net", param_a=2, result_kind="scalar", bit_width=1),)),
            NodeProgram("pc2", 1, 1, 2, 0, ("TICK",), (), (BIPOLAR_ZERO,), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("fb", "net", result_kind="scalar", bit_width=1),)),
        ),
        (("C1", "pc1"), ("C2", "pc2")),
        (("C1", None), ("C2", None)),
        (),
    )
    gp_cext = GraphProgram(
        1, 2, (pc1, pc2), (("C1", "pc1"), ("C2", "pc2")),
        (
            ("C1", Binding("C1", "C2", "in", (FieldRoute("bit", "in1"),), delay=0)),
            ("C2", Binding("C2", "C1", "in", (FieldRoute("fb", "fb_in"),), delay=0)),
        ),
        (),
        certified_cycles=(cyc_ext_osc,),
    )
    # Confirm it DOES converge on zero input, yet Gate 4 MUST reject it because legal (1,0) oscillates!
    step_graph(gp_cext, make_initial_snapshot(gp_cext), ExternalFrame(actions={"*": "TICK"}))
    lg_cext = LiveGraph(gp_cbase, StructuralProvenance(1, (), (), ()))
    res_cext = check_and_commit(lg_cext, Proposal("cyc_ext_bad", 1, 0, ("C1", "C2"), "LOCAL_PARAM", gp_cext, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(res_cext, Rejected) and res_cext.gate == "GATE4_JOINT_STRUCTURE"
    assert "CYCLE_REPLAY_CONVERGENCE_FAILED" in res_cext.reason

    # --- Finding 3: Post-confluence `exact_net=2` (internal (1,0) + external (1,0) on max_val=1) -> REJECTED! ---
    p_send1 = NodeProgram(
        "ps1", 2, 1, 2, 0, ("TICK",), (), (Bipolar(1, 0),), ((),), (),
        (TransitionEntry(0, "TICK", (), 0),),
        (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=8),),
    )
    # Only defines transitions for exact_net in {-1, 0, 1}, MISSING cond=(2,) reachable after confluence!
    p_recv_miss2 = NodeProgram(
        "pr_m2", 2, 1, 2, 0, ("TICK",),
        (PortSpec("in_bus", "bipolar", max_val=1, optional=False, absent_behavior="error"),),
        (BIPOLAR_ZERO,), ((Bipolar(1, 0),),),
        (InputCondSpec("in_bus", "exact_net"),),
        (
            TransitionEntry(0, "TICK", (-1,), 0),
            TransitionEntry(0, "TICK", (0,), 0),
            TransitionEntry(0, "TICK", (1,), 0),
        ),
        (ProjectionRule("out", "net", result_kind="scalar", bit_width=8),),
    )
    gp_ex0 = GraphProgram(
        1, 1,
        (
            NodeProgram("ps1", 1, 1, 2, 0, ("TICK",), (), (BIPOLAR_ZERO,), ((),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=8),)),
            NodeProgram("pr_m2", 1, 1, 2, 0, ("TICK",), (PortSpec("in_bus", "bipolar", max_val=1, optional=False, absent_behavior="error"),), (BIPOLAR_ZERO,), ((Bipolar(1, 0),),), (), (TransitionEntry(0, "TICK", (), 0),), (ProjectionRule("out", "net", result_kind="scalar", bit_width=8),)),
        ),
        (("A", "ps1"), ("B", "pr_m2")),
        (
            ("A", Binding("A", "B", "in", (FieldRoute("sig", "in_bus"),), delay=0)),
            ("B", Binding("B", "R", "in", (FieldRoute("out", "y"),), delay=0)),
        ),
        rec_pn,
    )
    gp_ex_bad = GraphProgram(1, 2, (p_send1, p_recv_miss2), gp_ex0.node_to_program, gp_ex0.bindings, rec_pn)
    lg_ex = LiveGraph(gp_ex0, StructuralProvenance(1, (), (), ()))
    res_ex_bad = check_and_commit(lg_ex, Proposal("miss_post_conf_2", 1, 0, ("A", "B"), "LOCAL_PARAM", gp_ex_bad, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(res_ex_bad, Rejected) and res_ex_bad.gate == "GATE4_JOINT_STRUCTURE"
    assert "MISSING_TRANSITION" in res_ex_bad.reason and "cond=(2,)" in res_ex_bad.reason

    # Adding cond=(2,) commits cleanly AND succeeds at runtime with external (1, 0)!
    p_recv_ok = NodeProgram(
        "pr_m2", 2, 1, 2, 0, ("TICK",),
        (PortSpec("in_bus", "bipolar", max_val=1, optional=False, absent_behavior="error"),),
        (BIPOLAR_ZERO,), ((Bipolar(1, 0),),),
        (InputCondSpec("in_bus", "exact_net"),),
        (
            TransitionEntry(0, "TICK", (-1,), 0),
            TransitionEntry(0, "TICK", (0,), 0),
            TransitionEntry(0, "TICK", (1,), 0),
            TransitionEntry(0, "TICK", (2,), 0),
        ),
        (ProjectionRule("out", "net", result_kind="scalar", bit_width=8),),
    )
    gp_ex_ok = GraphProgram(1, 2, (p_send1, p_recv_ok), gp_ex0.node_to_program, gp_ex0.bindings, rec_pn)
    res_ex_ok = check_and_commit(lg_ex, Proposal("ok_post_conf_2", 1, 0, ("A", "B"), "LOCAL_PARAM", gp_ex_ok, StructuralProvenance(2, (), (), ()), (), (), ()))
    assert isinstance(res_ex_ok, Committed)
    sr, _ = lg_ex.step_live(ExternalFrame(actions={"*": "TICK"}, external_inputs={"B": {"in_bus": Bipolar(1, 0)}}))
    assert sr.receiver_observations[0].slot_dict()["y"] == 2


def test_audit_r2_dynamic_switch_gain4_and_referee_edge_by_edge_witness_check():
    """Exact regressions for Findings 4 (gain=4 solvable, gain=3 -> UNKNOWN) and 5 (forged cycle witness rejected)."""
    # --- Finding 4A: Candidate receiver C with uncatalogued gain gamma_c = 4 MUST solve & commit! ---
    env_g4 = BlindBoxEnvironment("BLIND_SWITCH_OUT_EDGE", gamma_c=4)
    lg_g4, _ = make_identical_blind_start_graph(delivery_oracle=env_g4.tick0_failure_oracle)
    lg_g4.step_live(ExternalFrame(actions={"*": "HOLD"}))
    out_g4 = diagnose_and_revise_blind(lg_g4, env_g4)
    assert out_g4.selected_action == "SWITCH_OUT_EDGE"
    assert out_g4.details["gamma_c"] == 4
    audit_g4 = env_g4.referee_audit(lg_g4, out_g4.selected_action, revise_result=out_g4.revise_result)
    assert audit_g4["cause_ok"] == 1
    assert audit_g4["old_contract_intact"] == 1
    assert audit_g4["tick1_ok"] == 1
    assert audit_g4["rollout_vs_true_world_ok"] == 1

    # --- Finding 4B: Non-divisible gain gamma_c = 3 returns UNKNOWN (NOT false INFEASIBLE!), 0 mutations ---
    env_g3 = BlindBoxEnvironment("BLIND_SWITCH_OUT_EDGE", gamma_c=3)
    lg_g3, _ = make_identical_blind_start_graph(delivery_oracle=env_g3.tick0_failure_oracle)
    lg_g3.step_live(ExternalFrame(actions={"*": "HOLD"}))
    out_g3 = diagnose_and_revise_blind(lg_g3, env_g3)
    assert out_g3.selected_action == "UNKNOWN"
    assert lg_g3.graph_program.graph_version == 1

    # --- Finding 5: Referee MUST verify EVERY vertex & edge of the submitted obstruction cycle! ---
    env_ent = BlindBoxEnvironment("BLIND_ENTANGLED_OVERCAP")
    lg_ent, _ = make_identical_blind_start_graph(delivery_oracle=env_ent.tick0_failure_oracle)
    lg_ent.step_live(ExternalFrame(actions={"*": "HOLD"}))
    out_ent = diagnose_and_revise_blind(lg_ent, env_ent)
    assert out_ent.selected_action == "INFEASIBLE"
    assert isinstance(out_ent.revise_result, Infeasible)

    # Real submitted witness passes edge-by-edge check
    audit_real = env_ent.referee_audit(lg_ent, "INFEASIBLE", revise_result=out_ent.revise_result)
    assert audit_real["obstruction_verified"] == 1 and audit_real["cause_ok"] == 1

    # Forged witness repeating the same state 7 times MUST fail referee verification!
    fake_repeat = Infeasible(
        scope=out_ent.revise_result.scope,
        reason=out_ent.revise_result.reason,
        witness=dict(out_ent.revise_result.witness, cycle=[0, 0, 0, 0, 0, 0, 0]),
    )
    audit_fake_rep = env_ent.referee_audit(lg_ent, "INFEASIBLE", revise_result=fake_repeat)
    assert audit_fake_rep["obstruction_verified"] == 0 and audit_fake_rep["cause_ok"] == 0

    # Forged witness with 7 distinct states in corrupted transition order MUST also fail!
    real_cyc = list(out_ent.revise_result.witness["cycle"])
    swapped_cyc = [real_cyc[0], real_cyc[2], real_cyc[1]] + real_cyc[3:]
    fake_swap = Infeasible(
        scope=out_ent.revise_result.scope,
        reason=out_ent.revise_result.reason,
        witness=dict(out_ent.revise_result.witness, cycle=swapped_cyc),
    )
    audit_fake_swap = env_ent.referee_audit(lg_ent, "INFEASIBLE", revise_result=fake_swap)
    assert audit_fake_swap["obstruction_verified"] == 0 and audit_fake_swap["cause_ok"] == 0
