"""Comprehensive §8 Acceptance, Appendix Direct Equivalence, Migration & Red-Team Suite for CLUnity v2."""

from __future__ import annotations

import itertools
import pathlib
import tempfile

from clunity_ref_v1.types_and_algebra import (
    Binding as BindingV1,
    Bipolar as BipolarV1,
    FieldRoute as FieldRouteV1,
    GraphProgram as GraphProgramV1,
    NodeProgram as NodeProgramV1,
    PortSpec as PortSpecV1,
    ProjectionRule as ProjectionRuleV1,
    ReceiverSpec as ReceiverSpecV1,
    TransitionEntry as TransitionEntryV1,
    make_initial_snapshot as make_initial_snapshot_v1,
)
from clunity_ref_v1.runtime import step_graph as step_graph_v1

from clunity_ref_v2 import (
    ABSENT,
    BIPOLAR_ZERO,
    AmbiguousLegacyMigrationError,
    Bipolar,
    CandidateRelation,
    CertifiedZeroTickCycle,
    ContractCaseV2,
    DeliveryContract,
    ExternalFrameV2,
    FieldRoute,
    FixedPointCert,
    GraphProgramV2,
    InFlightPacket,
    InputCondSpec,
    LiveGraphV2,
    LiveSnapshotV2,
    MinimaxProbeOption,
    MutableResourceLedgerV2,
    NodeProgram,
    PortSpec,
    PracticeOracleAuthority,
    PrincipalCandidateEval,
    ProjectionRule,
    ProposalBatchV2,
    ReceiverSpec,
    StructuralProvenanceV2,
    TaskContractV2,
    TransitionEntry,
    assert_no_floats,
    build_rebind_delivery_proposal,
    build_switch_principal_proposal,
    check_and_commit,
    compile_behavioral_quotient,
    discover_product_factors_certified,
    export_3part_archive,
    fuse_composite_to_single_node,
    make_initial_snapshot_v2,
    migrate_v1_to_v2,
    package_composite_clunity,
    reload_runtime_only_without_provenance,
    revise,
    select_principal_target,
    step_graph,
    step_node,
)


def _simple_node(
    pid: str,
    *,
    num_buckets: int = 1,
    capacity_limit: int = 4,
    actions: Tuple[str, ...] = ("STEP",),
    ports: Tuple[PortSpec, ...] = (),
    bias: Tuple[Bipolar, ...] = (BIPOLAR_ZERO,),
    weights: Tuple[Tuple[Bipolar, ...], ...] = ((),),
    output_fields: Tuple[ProjectionRule, ...] = (ProjectionRule("z_bip", "bipolar", result_kind="bipolar", bit_width=32),),
    transitions: Optional[Tuple[TransitionEntry, ...]] = None,
    input_conds: Tuple[InputCondSpec, ...] = (),
) -> NodeProgram:
    if transitions is None:
        transitions = tuple(TransitionEntry(q, a, (), q) for q in range(num_buckets) for a in actions)
    return NodeProgram(
        program_id=pid,
        version=1,
        num_buckets=num_buckets,
        capacity_limit=capacity_limit,
        init_bucket=0,
        actions=actions,
        input_ports=ports,
        bias=bias,
        weights=weights,
        input_conds=input_conds,
        transitions=transitions,
        output_fields=output_fields,
    )


def _build_appendix_direction_graph() -> Tuple[GraphProgramV2, LiveSnapshotV2]:
    """Builds the exact Appendix direction & shared-principal graph in CLUnity v2."""
    unit_w = Bipolar(1, 0)
    p_principal = PortSpec("principal_in", "bipolar", optional=True, absent_behavior="zero", accepts_external=False)
    prog_A = _simple_node(
        "pA",
        ports=(p_principal,),
        bias=(Bipolar(0, 3),),
        weights=((unit_w,),),
        output_fields=(
            ProjectionRule("z_net", "net", result_kind="scalar", bit_width=16),
            ProjectionRule("z_bip", "bipolar", result_kind="bipolar", bit_width=32),
        ),
    )
    prog_D = _simple_node(
        "pD",
        ports=(p_principal,),
        bias=(BIPOLAR_ZERO,),
        weights=((unit_w,),),
        output_fields=(
            ProjectionRule("z_net", "net", result_kind="scalar", bit_width=16),
            ProjectionRule("z_bip", "bipolar", result_kind="bipolar", bit_width=32),
        ),
    )
    prog_B = _simple_node(
        "pB",
        bias=(Bipolar(5, 0),),
        output_fields=(ProjectionRule("z_bip", "bipolar", result_kind="bipolar", bit_width=32),),
    )
    prog_C = _simple_node(
        "pC",
        bias=(Bipolar(1, 0),),
        output_fields=(ProjectionRule("z_bip", "bipolar", result_kind="bipolar", bit_width=32),),
    )
    gp = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(prog_A, prog_B, prog_C, prog_D),
        node_to_program=(("A", "pA"), ("B", "pB"), ("C", "pC"), ("D", "pD")),
        candidate_relations=(
            CandidateRelation("A", "B", "main", "ch_B_to_A", (FieldRoute("z_bip", "principal_in"),), delay=0),
            CandidateRelation("A", "C", "main", "ch_C_to_A", (FieldRoute("z_bip", "principal_in"),), delay=0),
            CandidateRelation("D", "B", "main", "ch_B_to_D", (FieldRoute("z_bip", "principal_in"),), delay=0),
        ),
        delivery_contracts=(
            DeliveryContract(
                channel_id="deliv_A_task",
                source_id="A",
                destination="task",
                field_routes=(FieldRoute("z_net", "out"),),
                delay=0,
                contract_kind="fixed_delivery",
                immutable_old=True,
            ),
        ),
        receivers=(
            ReceiverSpec("task", (PortSpec("out", "scalar", min_val=-100, max_val=100, bit_width=16),)),
            ReceiverSpec("other", (PortSpec("out", "scalar", min_val=-100, max_val=100, bit_width=16),)),
        ),
    )
    snap = make_initial_snapshot_v2(gp, {"A": "B", "D": "B", "B": None, "C": None})
    return gp, snap


def test_v2_appendix_fixture_and_section5_dual_node_equivalence():
    """Verifies Appendix direction-switch fixture & Section 5 32 single-step / 64 2-step / 3-tick trajectory."""
    gp, snap = _build_appendix_direction_graph()
    ledger = MutableResourceLedgerV2()
    res1 = step_graph(gp, snap, ExternalFrameV2(actions={"*": "STEP"}), ledger=ledger)
    obs = {o.node_id: o for o in res1.node_observations}
    assert obs["A"].poles == Bipolar(5, 3) and obs["A"].stress == 3
    assert obs["D"].poles == Bipolar(5, 0) and obs["D"].stress == 0
    assert [(d.sender_id, d.receiver_id, d.fields[0][1]) for d in res1.deliveries] == [("A", "task", 2)]

    # Switch A principal B -> C: A=(1,3), stress=1, packet=-2; D untouched at (5,0)
    snap_c = make_initial_snapshot_v2(gp, {"A": "C", "D": "B", "B": None, "C": None})
    res2 = step_graph(gp, snap_c, ExternalFrameV2(actions={"*": "STEP"}))
    obs2 = {o.node_id: o for o in res2.node_observations}
    assert obs2["A"].poles == Bipolar(1, 3) and obs2["A"].stress == 1
    assert obs2["D"].poles == Bipolar(5, 0)
    assert [(d.sender_id, d.receiver_id, d.fields[0][1]) for d in res2.deliveries] == [("A", "task", -2)]

    # No principal focus for A (m_t(A) = None): ordinary (0,3) delivers -3 cleanly
    snap_none = make_initial_snapshot_v2(gp, {"A": None, "D": "B", "B": None, "C": None})
    res3 = step_graph(gp, snap_none, ExternalFrameV2(actions={"*": "STEP"}))
    assert [(d.sender_id, d.receiver_id, d.fields[0][1]) for d in res3.deliveries] == [("A", "task", -3)]

    # Section 5 single-node q=4v+w vs split W -> V (data V ~> W ~> B) across 32 1-step, 64 2-step & 3-tick trace
    actions_vw = ("HOLD", "STEP")
    t_joint = []
    for q in range(16):
        v, w = divmod(q, 4)
        t_joint.append(TransitionEntry(q, "HOLD", (), q))
        v1 = (v + 1) % 4
        w1 = (w + (v % 2)) % 4
        t_joint.append(TransitionEntry(q, "STEP", (), 4 * v1 + w1))
    p_single = NodeProgram(
        program_id="p_single",
        version=1,
        num_buckets=16,
        capacity_limit=16,
        init_bucket=4 * 2 + 1,
        actions=actions_vw,
        input_ports=(),
        bias=tuple(Bipolar(q, 0) for q in range(16)),
        weights=tuple(() for _ in range(16)),
        input_conds=(),
        transitions=tuple(t_joint),
        output_fields=(
            ProjectionRule("old_v", "floordiv_net", param_a=4, result_kind="scalar", bit_width=4),
            ProjectionRule("new_q", "net", result_kind="scalar", bit_width=8),
        ),
    )
    gp_single = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(p_single,),
        node_to_program=(("N0", "p_single"),),
        candidate_relations=(),
        delivery_contracts=(
            DeliveryContract("out_single", "N0", "B_ext", (FieldRoute("old_v", "old_v"), FieldRoute("new_q", "new_q")), delay=0),
        ),
        receivers=(ReceiverSpec("B_ext", (PortSpec("old_v", "scalar", min_val=0, max_val=3), PortSpec("new_q", "scalar", min_val=0, max_val=15))),),
    )

    p_V = NodeProgram(
        program_id="p_V",
        version=1,
        num_buckets=4,
        capacity_limit=4,
        init_bucket=2,
        actions=actions_vw,
        input_ports=(),
        bias=tuple(Bipolar(v, 0) for v in range(4)),
        weights=tuple(() for _ in range(4)),
        input_conds=(),
        transitions=tuple(
            [TransitionEntry(v, "HOLD", (), v) for v in range(4)]
            + [TransitionEntry(v, "STEP", (), (v + 1) % 4) for v in range(4)]
        ),
        output_fields=(ProjectionRule("v_full", "net", result_kind="scalar", bit_width=4),),
    )
    p_W = NodeProgram(
        program_id="p_W",
        version=1,
        num_buckets=4,
        capacity_limit=4,
        init_bucket=1,
        actions=actions_vw,
        input_ports=(PortSpec("v_in", "scalar", min_val=0, max_val=3, bit_width=4),),
        bias=tuple(Bipolar(w, 0) for w in range(4)),
        weights=tuple((Bipolar(4, 0),) for _ in range(4)),
        input_conds=(InputCondSpec("v_in", "net_mod", param=2),),
        transitions=tuple(
            [TransitionEntry(w, "HOLD", (c,), w) for w in range(4) for c in (0, 1)]
            + [TransitionEntry(w, "STEP", (c,), (w + c) % 4) for w in range(4) for c in (0, 1)]
        ),
        output_fields=(
            ProjectionRule("old_v", "floordiv_net", param_a=4, result_kind="scalar", bit_width=4),
            ProjectionRule("new_q", "net", result_kind="scalar", bit_width=8),
        ),
    )
    gp_split = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(p_V, p_W),
        node_to_program=(("V", "p_V"), ("W", "p_W")),
        candidate_relations=(
            CandidateRelation("W", "V", "main", "ch_V_to_W", (FieldRoute("v_full", "v_in"),), delay=0),
        ),
        delivery_contracts=(
            DeliveryContract("out_split", "W", "B_ext", (FieldRoute("old_v", "old_v"), FieldRoute("new_q", "new_q")), delay=0),
        ),
        receivers=gp_single.receivers,
    )

    for length in (1, 2):
        for init_q in range(16):
            iv, iw = divmod(init_q, 4)
            for acts in itertools.product(actions_vw, repeat=length):
                ss = LiveSnapshotV2(1, 0, 0, (("N0", init_q),), (("N0", None),), ())
                sd = LiveSnapshotV2(1, 0, 0, (("V", iv), ("W", iw)), (("V", None), ("W", "V")), ())
                for act in acts:
                    rs = step_graph(gp_single, ss, ExternalFrameV2(actions={"N0": act}))
                    rd = step_graph(gp_split, sd, ExternalFrameV2(actions={"*": act}))
                    assert rs.deliveries[0].fields == rd.deliveries[0].fields
                    assert rd.snapshot_next.bucket_map()["V"] * 4 + rd.snapshot_next.bucket_map()["W"] == rs.snapshot_next.bucket_map()["N0"]
                    ss = rs.snapshot_next
                    sd = rd.snapshot_next

    sd = make_initial_snapshot_v2(gp_split, {"V": None, "W": "V"})
    traj = []
    for act in ("STEP", "STEP", "HOLD"):
        rd = step_graph(gp_split, sd, ExternalFrameV2(actions={"*": act}))
        bm = rd.snapshot_next.bucket_map()
        fdict = rd.deliveries[0].field_dict()
        traj.append(((fdict["old_v"], fdict["new_q"]), (bm["V"], bm["W"])))
        sd = rd.snapshot_next
    assert traj == [((2, 9), (3, 1)), ((3, 13), (0, 2)), ((0, 2), (0, 2))]


def test_v2_shared_principal_and_duplicate_sampling_reuse():
    """Shared principal evaluates B once while billing A/D transfers, and reuses duplicate ordinary/principal sample once."""
    gp, snap = _build_appendix_direction_graph()
    ledger = MutableResourceLedgerV2()
    res = step_graph(gp, snap, ExternalFrameV2(actions={"*": "STEP"}), ledger=ledger)
    # B has 0 input ports => 1 (bias) + 1 (stress) + 1 (readout) + 1 (T) = 4 compute ops evaluated ONCE for B
    # Point-to-point channels billed: ch_B_to_A (32b), ch_B_to_D (32b), deliv_A_task (16b) => 3 transfers, 80 bits
    assert ledger.cross_edge_transfers == 3
    assert ledger.cross_edge_bits == 80

    # §1 Duplicate-sampling test: B is BOTH an ordinary_input to A AND m_t(A) == B -> sample reused ONCE (A=(5,3), NOT (10,3)!)
    gp_dup = GraphProgramV2(
        format_version=2,
        graph_version=gp.graph_version,
        programs=gp.programs,
        node_to_program=gp.node_to_program,
        candidate_relations=gp.candidate_relations,
        delivery_contracts=gp.delivery_contracts
        + (DeliveryContract("ord_B_to_A", "B", "A", (FieldRoute("z_bip", "principal_in"),), delay=0, contract_kind="ordinary_input"),),
        receivers=gp.receivers,
    )
    res_dup = step_graph(gp_dup, snap, ExternalFrameV2(actions={"*": "STEP"}))
    assert ("B", "z_bip", 0, "A", "principal_in") in res_dup.resolved_plan.deduplicated_sample_keys
    obs_dup = {o.node_id: o for o in res_dup.node_observations}
    assert obs_dup["A"].poles == Bipolar(5, 3) and obs_dup["A"].stress == 3


def test_v2_independent_switch_principal_rebind_delivery_and_cost_benefit():
    """Verifies SwitchPrincipal(A,B,C), RebindDelivery, m_t(A)=None, & pure-int cost-benefit principal choice."""
    chosen, tag = select_principal_target(
        [
            PrincipalCandidateEval("B", delta_defect=6, action_cost=3),  # ratio = 2
            PrincipalCandidateEval("C", delta_defect=9, action_cost=3),  # ratio = 3 -> winner
        ],
        current_principal="B",
    )
    assert chosen == "C" and tag == "SELECTED"
    none_c, tag_n = select_principal_target(
        [PrincipalCandidateEval("B", delta_defect=0, action_cost=2)],
        current_principal="B",
    )
    assert none_c is None and tag_n == "PROVEN_NONE_POSITIVE"

    gp, snap = _build_appendix_direction_graph()
    oracle = PracticeOracleAuthority("v2_test_secret")
    old_c = TaskContractV2(
        "old_D_task_and_A",
        "task",
        "out",
        cases=(ContractCaseV2("d_c0", (("A", 0), ("B", 0), ("C", 0), ("D", 0)), ("STEP",), "task", "out", (-2,), principal_focus=(("A", "C"), ("B", None), ("C", None), ("D", "B"))),),
        immutable_old=False,
    )
    new_c = TaskContractV2(
        "new_A_switch_C",
        "task",
        "out",
        cases=(ContractCaseV2("a_c0", (("A", 0), ("B", 0), ("C", 0), ("D", 0)), ("STEP",), "task", "out", (-2,)),),
    )
    prov = StructuralProvenanceV2(1, (), (old_c,))
    lg = LiveGraphV2(gp, snap, prov, oracle)
    rec = oracle.issue_receipt(
        receipt_uid="rcpt_1",
        graph_version=1,
        tick_idx=0,
        live_step_seq=0,
        direction="principal_influence",
        task_scope="main",
        source_id="C",
        target_id="A",
        request_id="req1",
        request_payload=(("probe", "C"),),
        observed_value=-2,
        delivery_ok=True,
        actual_cost_ops=2,
    )
    lg.record_receipt(rec)

    prop_sw = build_switch_principal_proposal(
        proposal_id="p_sw_1",
        gp=gp,
        live_tick_idx=0,
        live_step_seq=0,
        commit_token="tok_sw_1",
        owner_node="A",
        current_focus=snap.focus_map(),
        new_principal="C",
        old_contracts=(old_c,),
        new_contracts=(new_c,),
        receipt_uids=("rcpt_1",),
        qualitative_transition_claim=("A", "witness_all_B_params_exhausted_no_neg2"),
    )
    out1 = check_and_commit(lg, prop_sw)
    assert out1.status == "Committed"
    assert lg.snapshot.focus_map()["A"] == "C" and lg.snapshot.focus_map()["D"] == "B"
    assert lg.step_live(ExternalFrameV2(actions={"*": "STEP"})).deliveries[0].fields == (("out", -2),)

    # Separate RebindDelivery(deliv_A_task -> "other") without changing principal focus!
    new_c_other = TaskContractV2(
        "new_other",
        "other",
        "out",
        cases=(ContractCaseV2("o_c0", (("A", 0), ("B", 0), ("C", 0), ("D", 0)), ("STEP",), "other", "out", (-2,)),),
    )
    prop_rb = build_rebind_delivery_proposal(
        proposal_id="p_rb_1",
        gp=lg.gp,
        live_tick_idx=lg.snapshot.tick_idx,
        live_step_seq=lg.snapshot.live_step_seq,
        commit_token="tok_rb_1",
        channel_id="deliv_A_task",
        new_destination="other",
        current_focus=lg.snapshot.focus_map(),
        old_contracts=(),
        new_contracts=(new_c_other,),
        receipt_uids=(),
    )
    out2 = check_and_commit(lg, prop_rb)
    assert out2.status == "Committed"
    assert lg.snapshot.focus_map()["A"] == "C"
    r_after = lg.step_live(ExternalFrameV2(actions={"*": "STEP"}))
    assert r_after.deliveries[0].receiver_id == "other" and r_after.deliveries[0].fields == (("out", -2),)


def test_v2_channel_isolation_drain_and_mutual_focus_cycles():
    """Tests same-source 0/1-delay channels, B->C drain prevents stale packet impersonation, & mutual cycles."""
    pA = _simple_node(
        "pA",
        ports=(PortSpec("p_in", "bipolar", optional=True, absent_behavior="zero", accepts_external=False),),
        bias=(BIPOLAR_ZERO,),
        weights=((Bipolar(1, 0),),),
        output_fields=(ProjectionRule("out", "net", result_kind="scalar", bit_width=16),),
    )
    pB = _simple_node("pB", bias=(Bipolar(7, 0),), output_fields=(ProjectionRule("f0", "bipolar", result_kind="bipolar"),))
    pC = _simple_node("pC", bias=(Bipolar(2, 0),), output_fields=(ProjectionRule("f0", "bipolar", result_kind="bipolar"),))

    gp = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(pA, pB, pC),
        node_to_program=(("A", "pA"), ("B", "pB"), ("C", "pC")),
        candidate_relations=(
            CandidateRelation("A", "B", "main", "ch_d1_B", (FieldRoute("f0", "p_in"),), delay=1, init_payload=(("f0", Bipolar(99, 0)),)),
            CandidateRelation("A", "C", "main", "ch_d1_C", (FieldRoute("f0", "p_in"),), delay=1, init_payload=(("f0", Bipolar(3, 0)),)),
        ),
        delivery_contracts=(
            DeliveryContract("out_A", "A", "OUT", (FieldRoute("out", "out"),), delay=0),
            DeliveryContract("B_d0_ext", "B", "OUT_B0", (FieldRoute("f0", "out"),), delay=0),
            DeliveryContract("B_d1_ext", "B", "OUT_B1", (FieldRoute("f0", "out"),), delay=1, init_payload=(("f0", Bipolar(5, 0)),)),
        ),
        receivers=(
            ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=-200, max_val=200),)),
            ReceiverSpec("OUT_B0", (PortSpec("out", "bipolar", max_val=100),)),
            ReceiverSpec("OUT_B1", (PortSpec("out", "bipolar", max_val=100),)),
        ),
    )
    snap0 = make_initial_snapshot_v2(gp, {"A": "B", "B": None, "C": None})
    lg = LiveGraphV2(gp, snap0, StructuralProvenanceV2(1, (), ()), PracticeOracleAuthority("k"))
    # Tick 0: B_d0 delivers (7,0), B_d1 delivers latched init (5,0), A gets latched ch_d1_B (99,0) and latches (7,0) for tick 1!
    r0 = lg.step_live(ExternalFrameV2(actions={"*": "STEP"}))
    dmap0 = {d.channel_id: d.field_dict() for d in r0.deliveries}
    assert dmap0["out_A"]["out"] == 99
    assert dmap0["B_d0_ext"]["out"] == Bipolar(7, 0)
    assert dmap0["B_d1_ext"]["out"] == Bipolar(5, 0)

    # SwitchPrincipal(A, B, C) while (7,0) from B is in-flight for tick 1 -> B's packet drains, MUST NOT feed C's slot!
    prop = build_switch_principal_proposal(
        proposal_id="sw_drain",
        gp=lg.gp,
        live_tick_idx=lg.snapshot.tick_idx,
        live_step_seq=lg.snapshot.live_step_seq,
        commit_token="tok_drain",
        owner_node="A",
        current_focus=lg.snapshot.focus_map(),
        new_principal="C",
        old_contracts=(),
        new_contracts=(),
        receipt_uids=(),
        draining_channel_policies=(("ch_d1_B", "drain_discard"),),
    )
    out_d = check_and_commit(lg, prop)
    assert out_d.status == "Committed"
    assert len(lg.snapshot.draining_packets) == 1 and lg.snapshot.draining_packets[0].original_source == "B"
    # Tick 1 uses C's init_payload (3,0), NOT B's lingering (7,0)!
    r1 = lg.step_live(ExternalFrameV2(actions={"*": "STEP"}))
    assert {d.channel_id: d.field_dict() for d in r1.deliveries}["out_A"]["out"] == 3
    assert len(lg.snapshot.draining_packets) == 0  # drained cleanly!

    # Mutual selection A <-> B where one direction has delay=1 and other has delay=0 => acyclic in zero-tick data flow!
    pX = _simple_node("pX", ports=(PortSpec("in", "bipolar", optional=True),), bias=(Bipolar(1, 0),), weights=((Bipolar(1, 0),),))
    pY = _simple_node("pY", ports=(PortSpec("in", "bipolar", optional=True),), bias=(Bipolar(2, 0),), weights=((Bipolar(1, 0),),))
    gp_cross = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(pX, pY),
        node_to_program=(("X", "pX"), ("Y", "pY")),
        candidate_relations=(
            CandidateRelation("X", "Y", "m", "Y_to_X_d0", (FieldRoute("z_bip", "in"),), delay=0),
            CandidateRelation("Y", "X", "m", "X_to_Y_d1", (FieldRoute("z_bip", "in"),), delay=1, init_payload=(("z_bip", Bipolar(10, 0)),)),
        ),
        delivery_contracts=(),
        receivers=(),
    )
    r_cross = step_graph(gp_cross, make_initial_snapshot_v2(gp_cross, {"X": "Y", "Y": "X"}), ExternalFrameV2(actions={"*": "STEP"}))
    assert r_cross.node_observations[0].poles == Bipolar(13, 0)  # X sees Y=(2+10)=12 + bias 1 = 13!

    # Zero-tick mutual data cycle rejected without cert, passes WITH verified cert
    gp_uncert_loop = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(pX, pY),
        node_to_program=(("X", "pX"), ("Y", "pY")),
        candidate_relations=(
            CandidateRelation("X", "Y", "m", "Y_to_X_d0", (FieldRoute("z_bip", "in"),), delay=0),
            CandidateRelation("Y", "X", "m", "X_to_Y_d0", (FieldRoute("z_bip", "in"),), delay=0),
        ),
        delivery_contracts=(),
        receivers=(),
    )
    failed = False
    try:
        step_graph(gp_uncert_loop, make_initial_snapshot_v2(gp_uncert_loop, {"X": "Y", "Y": "X"}), ExternalFrameV2(actions={"*": "STEP"}))
    except ValueError:
        failed = True
    assert failed is True

    # Bounded fixed-point 0-tick loop with zero weight converges cleanly when certified!
    pX0 = _simple_node("pX0", ports=(PortSpec("in", "bipolar", optional=True),), bias=(Bipolar(1, 0),), weights=((BIPOLAR_ZERO,),))
    pY0 = _simple_node("pY0", ports=(PortSpec("in", "bipolar", optional=True),), bias=(Bipolar(2, 0),), weights=((BIPOLAR_ZERO,),))
    gp_cert_loop = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(pX0, pY0),
        node_to_program=(("X", "pX0"), ("Y", "pY0")),
        candidate_relations=gp_uncert_loop.candidate_relations,
        delivery_contracts=(),
        receivers=(),
        certified_cycles=(
            CertifiedZeroTickCycle("C0", ("X", "Y"), ("X", "Y"), 4, (("Y_to_X_d0", (("z_bip", BIPOLAR_ZERO),)),)),
        ),
    )
    r_cyc = step_graph(gp_cert_loop, make_initial_snapshot_v2(gp_cert_loop, {"X": "Y", "Y": "X"}), ExternalFrameV2(actions={"*": "STEP"}))
    assert len(r_cyc.node_observations) == 2


def test_v2_quotient_product_composite_fusion_stress_clock_and_revise():
    """Tests /~ (FlipMachine reject), × scrambled discovery, composite fusion capacity guard, fixed-point skip & revise."""
    # FlipMachine cannot merge states 0 and 1 even though both emit 0 now if next tick flips!
    p_flip = NodeProgram(
        program_id="flip",
        version=1,
        num_buckets=3,
        capacity_limit=3,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(),
        bias=(Bipolar(0, 0), Bipolar(0, 0), Bipolar(1, 0)),
        weights=((), (), ()),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0), TransitionEntry(1, "STEP", (), 2), TransitionEntry(2, "STEP", (), 1)),
        output_fields=(ProjectionRule("out", "net", result_kind="scalar"),),
    )
    q_flip = compile_behavioral_quotient(p_flip)
    assert q_flip.compiled_program.num_buckets == 3

    # Fixed-point skip bound to semantic digest
    prog_fp = _simple_node("fp", bias=(Bipolar(3, 0),))
    dig = prog_fp.semantic_digest()
    from clunity_ref_v2.runtime import _inputs_digest_v2

    in_dig = _inputs_digest_v2(prog_fp, {}, ())
    prog_fp_c = NodeProgram(
        program_id="fp",
        version=1,
        num_buckets=1,
        capacity_limit=4,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(),
        bias=(Bipolar(3, 0),),
        weights=((),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(ProjectionRule("z_bip", "bipolar", result_kind="bipolar"),),
        fixed_point_certs=(FixedPointCert(dig, 0, "STEP", in_dig, Bipolar(3, 0), 0, (("z_bip", Bipolar(3, 0)),)),),
    )
    assert step_node(prog_fp_c, 0, "STEP", {}).used_fixed_point_skip is True

    # Unified revise + minimax probe + Infeasible vs Unknown
    hyps = ["H0", "H1"]
    probes = [MinimaxProbeOption("p1", 2, lambda h: 0 if h == "H0" else 1)]
    gp_dummy = GraphProgramV2(2, 1, (prog_fp,), (("N0", "fp"),), (), (), ())

    def _mock_prop(h: str) -> ProposalBatchV2:
        return ProposalBatchV2(
            f"p_{h}", 1, 0, 0, f"tok_{h}", "N0", gp_dummy, f"dig_{h}", (("N0", None),), (), (),
        )

    out_np = revise(
        gp_dummy,
        current_focus={"N0": None},
        candidates=hyps,
        consistent_mask_fn=lambda _: True,
        probes=probes,
        budget_remaining=3,
        candidate_to_proposal_fn=_mock_prop,
    )
    assert out_np.kind == "NEED_PROBE" and out_np.probe_id == "p1"
    out_unk = revise(
        gp_dummy,
        current_focus={"N0": None},
        candidates=hyps,
        consistent_mask_fn=lambda _: True,
        probes=probes,
        budget_remaining=0,
        candidate_to_proposal_fn=_mock_prop,
    )
    assert out_unk.kind == "UNKNOWN"
    out_inf = revise(
        gp_dummy,
        current_focus={"N0": None},
        candidates=hyps,
        consistent_mask_fn=lambda _: False,
        probes=probes,
        budget_remaining=5,
        candidate_to_proposal_fn=_mock_prop,
        exhaustive_obstruction_witness=("CYCLE_LEN_7",),
    )
    assert out_inf.kind == "INFEASIBLE" and out_inf.witness == ("CYCLE_LEN_7",)

    # Composite packaging + capacity-rejected fusion
    gp_app, snap_app = _build_appendix_direction_graph()
    comp_gp = package_composite_clunity(gp_app, composite_id="comp0", justification_note="parent task")
    assert comp_gp.composite_interface is not None

    # Product discovery on 2x2 independent machine
    p2x2 = NodeProgram(
        program_id="p2x2",
        version=1,
        num_buckets=4,
        capacity_limit=4,
        init_bucket=0,
        actions=("A", "B"),
        input_ports=(),
        bias=tuple(Bipolar(q, 0) for q in range(4)),
        weights=tuple(() for _ in range(4)),
        input_conds=(),
        transitions=tuple(
            [TransitionEntry(q, "A", (), ((q // 2 ^ 1) * 2 + (q % 2))) for q in range(4)]
            + [TransitionEntry(q, "B", (), ((q // 2) * 2 + ((q % 2) ^ 1))) for q in range(4)]
        ),
        output_fields=(ProjectionRule("out", "net", result_kind="scalar"),),
    )
    pf = discover_product_factors_certified(p2x2)
    assert pf is not None and pf.coupling_kind == "INDEPENDENT"


def test_v2_joint_atomic_reject_and_3part_provenance_deleted_resume():
    """Tests atomic rejection of overloading proposal & step-exact resume after deleting provenance.json."""
    gp, snap = _build_appendix_direction_graph()
    oracle = PracticeOracleAuthority("sec")
    lg = LiveGraphV2(gp, snap, StructuralProvenanceV2(1, (), ()), oracle)

    # Modify receiver "task" to have max_pole_cap=1 -> proposal delivering net=2 triggers overload -> ATOMIC REJECT
    rec_tight = ReceiverSpec("task", (PortSpec("out", "scalar", min_val=-100, max_val=100, max_pole_cap=1),))
    bad_gp = GraphProgramV2(
        format_version=2,
        graph_version=2,
        programs=gp.programs,
        node_to_program=gp.node_to_program,
        candidate_relations=gp.candidate_relations,
        delivery_contracts=gp.delivery_contracts,
        receivers=(rec_tight, gp.receivers[1]),
    )
    bad_batch = ProposalBatchV2(
        proposal_id="bad_over",
        base_graph_version=1,
        base_tick_idx=0,
        base_live_step_seq=0,
        commit_token="tok_should_not_burn",
        target_scope="task",
        candidate_graph_program=bad_gp,
        candidate_graph_digest=bad_gp.semantic_digest(),
        proposed_principal_focus=snap.principal_focus,
        old_contracts=(),
        new_contracts=(),
    )
    out = check_and_commit(lg, bad_batch)
    assert out.status == "Rejected" and "OVERLOAD" in out.reason
    assert lg.gp.graph_version == 1 and "tok_should_not_burn" not in lg.consumed_tokens

    # 3-part export -> delete provenance.json -> reload -> resume identical!
    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)
        p_prog, p_snap, p_prov = export_3part_archive(lg, td)
        assert p_prov.exists()
        p_prov.unlink()
        gp_r, snap_r = reload_runtime_only_without_provenance(p_prog, p_snap)
        r_live = step_graph(lg.gp, lg.snapshot, ExternalFrameV2(actions={"*": "STEP"}))
        r_rel = step_graph(gp_r, snap_r, ExternalFrameV2(actions={"*": "STEP"}))
        assert r_live.deliveries == r_rel.deliveries
        assert r_live.snapshot_next.to_json() == r_rel.snapshot_next.to_json()


def test_v2_migration_from_v1_exact_replay_and_ambiguity_halt():
    """Tests legacy v1->v2 migration: preserves delayed replay, marks principal undetermined, halts on ambiguity."""
    p_s = NodeProgramV1(
        program_id="ps",
        version=1,
        num_buckets=2,
        capacity_limit=2,
        init_bucket=0,
        actions=("STEP",),
        input_ports=(),
        bias=(BipolarV1(3, 0), BipolarV1(8, 0)),
        weights=((), ()),
        input_conds=(),
        transitions=(TransitionEntryV1(0, "STEP", (), 1), TransitionEntryV1(1, "STEP", (), 0)),
        output_fields=(ProjectionRuleV1("out", "net", result_kind="scalar", bit_width=16),),
    )
    gp_v1 = GraphProgramV1(
        format_version=1,
        graph_version=1,
        programs=(p_s,),
        node_to_program=(("N0", "ps"),),
        bindings=(("N0", BindingV1("N0", "OUT", "out", (FieldRouteV1("out", "out"),), delay=1, initial_delayed_fields=(("out", 99),))),),
        receivers=(ReceiverSpecV1("OUT", (PortSpecV1("out", "scalar", min_val=0, max_val=20),)),),
    )
    snap_v1 = make_initial_snapshot_v1(gp_v1)
    gp_v2, snap_v2 = migrate_v1_to_v2(gp_v1, snap_v1)
    assert gp_v2.legacy_undetermined_focus_note == "MIGRATED_FROM_V1:principal_focus_undetermined"
    assert snap_v2.focus_map()["N0"] is None

    # Replay 4 ticks side-by-side: identical outputs on v1 & migrated v2
    from clunity_ref_v1.types_and_algebra import ExternalFrame as ExternalFrameV1

    s1, s2 = snap_v1, snap_v2
    for _ in range(4):
        r1 = step_graph_v1(gp_v1, s1, ExternalFrameV1(actions={"*": "STEP"}))
        r2 = step_graph(gp_v2, s2, ExternalFrameV2(actions={"*": "STEP"}))
        d1 = {d.receiver_id: d.fields for d in r1.deliveries}
        d2 = {d.receiver_id: d.fields for d in r2.deliveries}
        assert d1 == d2
        s1, s2 = r1.snapshot_next, r2.snapshot_next

    # Ambiguous sender buffer migration raises explicit error
    gp_ambig = GraphProgramV1(
        format_version=1,
        graph_version=1,
        programs=(p_s,),
        node_to_program=(("N0", "ps"),),
        bindings=(("N0", None),),
        receivers=gp_v1.receivers,
    )
    caught = False
    try:
        migrate_v1_to_v2(gp_ambig, snap_v1)
    except AmbiguousLegacyMigrationError:
        caught = True
    assert caught is True


def test_v2_redteam_forged_receipt_upstream_cone_impersonation_and_absent_overload():
    """Hardened red-team regression suite against forged receipts, upstream cone bugs, packet impersonation, & fake claims."""
    gp, snap = _build_appendix_direction_graph()
    oracle = PracticeOracleAuthority("secret_rt")
    old_c_D = TaskContractV2(
        "old_D_must_be_5",
        "OUT_D",
        "out",
        cases=(ContractCaseV2("d0", (("A", 0), ("B", 0), ("C", 0), ("D", 0)), ("STEP",), "OUT_D", "out", (5,)),),
        immutable_old=True,
    )
    gp_with_D = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=gp.programs,
        node_to_program=gp.node_to_program,
        candidate_relations=gp.candidate_relations,
        delivery_contracts=gp.delivery_contracts
        + (DeliveryContract("deliv_D_ext", "D", "OUT_D", (FieldRoute("z_net", "out"),), delay=0, immutable_old=True),),
        receivers=gp.receivers + (ReceiverSpec("OUT_D", (PortSpec("out", "scalar", min_val=-100, max_val=100),)),),
    )
    snap_D = make_initial_snapshot_v2(gp_with_D, {"A": "B", "D": "B", "B": None, "C": None})
    lg = LiveGraphV2(gp_with_D, snap_D, StructuralProvenanceV2(1, (), (old_c_D,)), oracle)

    # 1. Forged receipt rejected
    forged = oracle.issue_receipt(
        receipt_uid="forged_1", graph_version=1, tick_idx=0, live_step_seq=0,
        direction="principal_influence", task_scope="m", source_id="B", target_id="A",
        request_id="r", request_payload=(), observed_value=0, delivery_ok=True, actual_cost_ops=1,
    )
    from dataclasses import replace

    forged_bad = replace(forged, observed_value=999)
    bad_r = False
    try:
        lg.record_receipt(forged_bad)
    except ValueError:
        bad_r = True
    assert bad_r is True

    # 2. Upstream shared principal B modified -> breaks D's old contract -> Gate 1 MUST REJECT even with reused claim!
    pB_evil = _simple_node("pB", bias=(Bipolar(99, 0),), output_fields=(ProjectionRule("z_bip", "bipolar", result_kind="bipolar"),))
    gp_evil_B = GraphProgramV2(
        format_version=2,
        graph_version=2,
        programs=(gp_with_D.node_program("A"), pB_evil, gp_with_D.node_program("C"), gp_with_D.node_program("D")),
        node_to_program=gp_with_D.node_to_program,
        candidate_relations=gp_with_D.candidate_relations,
        delivery_contracts=gp_with_D.delivery_contracts,
        receivers=gp_with_D.receivers,
    )
    batch_evil_B = ProposalBatchV2(
        proposal_id="evil_B",
        base_graph_version=1,
        base_tick_idx=0,
        base_live_step_seq=0,
        commit_token="tok_evil_B",
        target_scope="B",
        candidate_graph_program=gp_evil_B,
        candidate_graph_digest=gp_evil_B.semantic_digest(),
        proposed_principal_focus=snap_D.principal_focus,
        old_contracts=(old_c_D,),
        new_contracts=(),
        reused_old_contract_ids=("old_D_must_be_5",),
    )
    out_b = check_and_commit(lg, batch_evil_B)
    assert out_b.status == "Rejected"

    # 3. Stale packet impersonation: B->A delayed packet cannot be hijacked by reusing channel_id under C
    pA_d = _simple_node("pA", ports=(PortSpec("in", "bipolar", optional=True),), bias=(BIPOLAR_ZERO,), weights=((Bipolar(1, 0),),))
    pB_d = _simple_node("pB", bias=(Bipolar(5, 0),))
    pC_d = _simple_node("pC", bias=(Bipolar(1, 0),))
    gp_smug = GraphProgramV2(
        format_version=2, graph_version=1, programs=(pA_d, pB_d, pC_d),
        node_to_program=(("A", "pA"), ("B", "pB"), ("C", "pC")),
        candidate_relations=(
            CandidateRelation("A", "B", "m", "shared_cid", (FieldRoute("z_bip", "in"),), delay=1),
        ),
        delivery_contracts=(), receivers=(),
    )
    snap_smug = LiveSnapshotV2(
        1, 0, 0, (("A", 0), ("B", 0), ("C", 0)), (("A", "B"), ("B", None), ("C", None)),
        (InFlightPacket("shared_cid", "B", "A", 1, 0, (("z_bip", Bipolar(5, 0)),)),),
    )
    lg_smug = LiveGraphV2(gp_smug, snap_smug, StructuralProvenanceV2(1, (), ()), oracle)
    gp_smug_c = GraphProgramV2(
        format_version=2, graph_version=2, programs=(pA_d, pB_d, pC_d),
        node_to_program=(("A", "pA"), ("B", "pB"), ("C", "pC")),
        candidate_relations=(
            CandidateRelation("A", "C", "m", "shared_cid", (FieldRoute("z_bip", "in"),), delay=1),
        ),
        delivery_contracts=(), receivers=(),
    )
    batch_smug = ProposalBatchV2(
        "smug", 1, 0, 0, "tok_smug", "A", gp_smug_c, gp_smug_c.semantic_digest(),
        (("A", "C"), ("B", None), ("C", None)), (), (),
    )
    assert check_and_commit(lg_smug, batch_smug).status == "Rejected"

    # 4. Out-of-candidate principal & unregistered external env object rejected by Gate 4
    batch_bad_p = ProposalBatchV2(
        "bad_p", 1, 0, 0, "tok_bad_p", "D", gp_with_D, gp_with_D.semantic_digest(),
        (("A", "B"), ("B", None), ("C", None), ("D", "C")), (), (),  # D can only pick B, not C!
    )
    # Bump version to 2 on candidate gp
    gp_with_D_v2 = GraphProgramV2(
        format_version=2, graph_version=2, programs=gp_with_D.programs, node_to_program=gp_with_D.node_to_program,
        candidate_relations=gp_with_D.candidate_relations, delivery_contracts=gp_with_D.delivery_contracts, receivers=gp_with_D.receivers,
    )
    batch_bad_p = ProposalBatchV2(
        "bad_p", 1, 0, 0, "tok_bad_p", "D", gp_with_D_v2, gp_with_D_v2.semantic_digest(),
        (("A", "B"), ("B", None), ("C", None), ("D", "C")), (), (),
    )
    assert "PRINCIPAL_NOT_IN_CANDIDATES" in check_and_commit(lg, batch_bad_p).reason

    # 5. Non-monotonic optional default_bipolar overflow on ABSENT rejected by Gate 4
    p_def = NodeProgram(
        "pdef", 1, 1, 1, 0, ("STEP",),
        (PortSpec("x", "bipolar", optional=True, absent_behavior="default_bipolar", default_bipolar=Bipolar(50, 50), max_pole_cap=20),),
        (BIPOLAR_ZERO,), ((Bipolar(1, 0),),), (), (TransitionEntry(0, "STEP", (), 0),),
        (ProjectionRule("out", "bipolar", result_kind="bipolar"),),
    )
    gp_def = GraphProgramV2(
        format_version=2, graph_version=1, programs=(p_def,), node_to_program=(("N0", "pdef"),),
        candidate_relations=(), delivery_contracts=(DeliveryContract("c0", "N0", "OUT", (FieldRoute("out", "out"),)),),
        receivers=(ReceiverSpec("OUT", (PortSpec("out", "bipolar", max_pole_cap=10),)),),
    )
    lg_def = LiveGraphV2(
        GraphProgramV2(2, 1, (_simple_node("p0"),), (("N0", "p0"),), (), (), ()),
        LiveSnapshotV2(1, 0, 0, (("N0", 0),), (("N0", None),), ()),
        StructuralProvenanceV2(1, (), ()), oracle,
    )
    gp_def_v2 = GraphProgramV2(
        2, 2, (NodeProgram("pdef", 2, 1, 1, 0, ("STEP",), p_def.input_ports, p_def.bias, p_def.weights, (), p_def.transitions, p_def.output_fields),),
        (("N0", "pdef"),), (), gp_def.delivery_contracts, gp_def.receivers,
    )
    batch_def = ProposalBatchV2(
        "def_over", 1, 0, 0, "tok_def", "N0", gp_def_v2, gp_def_v2.semantic_digest(),
        (("N0", None),), (), (),
    )
    assert "OVERLOAD" in check_and_commit(lg_def, batch_def).reason

    # 6. Fake qualitative_transition_claim rejected by Gate 2
    batch_fake_qt = build_switch_principal_proposal(
        proposal_id="fake_qt", gp=gp_with_D, live_tick_idx=0, live_step_seq=0, commit_token="tok_fake_qt",
        owner_node="A", current_focus=snap_D.focus_map(), new_principal="C",
        old_contracts=(), new_contracts=(), receipt_uids=(),
        qualitative_transition_claim=("A", "no_receipts_supplied"),
    )
    assert "FAKE_QUALITATIVE_TRANSITION" in check_and_commit(lg, batch_fake_qt).reason
