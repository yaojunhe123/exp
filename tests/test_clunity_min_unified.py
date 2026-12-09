"""Comprehensive 8-test verification suite for the compressed unified `clunity_min` package."""
from __future__ import annotations

import ast
import glob
import math
import os
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pytest

from clunity_min import (
    BIPOLAR_ZERO,
    Bipolar,
    Channel,
    ContractCase,
    Frame,
    Graph,
    InFlightPacket,
    InputPort,
    LiveSystem,
    Node,
    OracleAuthority,
    PortReadout,
    Receiver,
    RevisionBudget,
    Snapshot,
    SupervisionTarget,
    TaskContract,
    UnifiedBrain,
    assert_no_floats,
    make_snapshot,
    round_div,
    step_graph,
)
from clunity_min.kernel import (
    SCALE,
    _compile_episodes,
    _forward_backward_compiled,
    run_pullback_revision,
)


def _signed_int_read(v: int) -> Bipolar:
    return Bipolar.signed(v)


def _issue_uid_seq(oracle: OracleAuthority, live: LiveSystem, start_uid: int, count: int = 1) -> Tuple[str, ...]:
    uids: List[str] = []
    for i in range(count):
        uid = f"rcpt_{start_uid}_{i}"
        rec = oracle.issue(
            uid=uid,
            version=live.graph.version,
            tick_idx=live.snapshot.tick_idx,
            live_step_seq=live.snapshot.live_step_seq,
            source_id="ENV",
            receiver_id="OUT",
            slot_name="out",
            observed_value=i,
        )
        live.record_receipt(rec)
        uids.append(uid)
    return tuple(uids)


def test_clunity_min_ast_zero_float_zero_mode_and_size_budget() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(root, "clunity_min", "*.py")))
    assert len(files) >= 6
    total_lines = 0
    banned_imports = {"numpy", "torch", "scipy", "clunity_ref_v1", "clunity_ref_v2", "native_clunity", "native_clunity_v2"}
    banned_mode_tokens = ("mode ==", "if mode", "XOR2", "XOR3", "high_res_mode", "smooth1d", "Stage ")
    for fp in files:
        src = open(fp, encoding="utf-8").read()
        total_lines += len(src.splitlines())
        tree = ast.parse(src, filename=fp)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                raise AssertionError(f"Float constant found in {fp}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "float":
                raise AssertionError(f"float identifier found in {fp}:{node.lineno}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned_imports, f"Banned import {alias.name} in {fp}"
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned_imports, f"Banned import {node.module} in {fp}"
        for tok in banned_mode_tokens:
            assert tok not in src, f"Forbidden mode/task token {tok!r} in {fp}"
    assert total_lines < 2950, f"clunity_min line budget exceeded: {total_lines} >= 2950"


def test_clunity_min_unified_readout_512_central_diff_and_midpoint_adjoint() -> None:
    # 1. Exact algebraic identity u = a*d + b*|d| + c*tau == ap*e_+ + an*e_- + at*tau
    for p in range(0, 7):
        for n in range(0, 7):
            z = Bipolar(p, n)
            d = p - n
            tau = min(p, n)
            for a in (-3, 0, 2):
                for b in (-2, 1, 3):
                    for c in (-2, 0, 4):
                        ro = PortReadout.from_abc("out", a, b, c, divisor=1)
                        assert ro.evaluate_numerator(z) == a * d + b * abs(d) + c * tau

    # 2. 512 random interior (P != N) finite-diff adjoint checks + input pole propagation
    rng = random.Random(2026)
    g = Graph(
        version=1,
        nodes=(
            Node(
                "H",
                1,
                4,
                0,
                ("STEP",),
                (InputPort("x0", -64, 64),),
                (Bipolar(2, 1),),
                ((Bipolar(3, 1),),),
                (PortReadout("h_out", "scalar", 2, 1, 3, divisor=1, learnable=True),),
            ),
            Node(
                "A",
                1,
                4,
                0,
                ("STEP",),
                (InputPort("xh", -256, 256, accepts_external=False), InputPort("x1", -64, 64)),
                (Bipolar(1, 2),),
                ((Bipolar(2, 0), Bipolar(1, 3)),),
                (PortReadout("out", "scalar", 3, -1, 2, divisor=1, learnable=True),),
            ),
        ),
        channels=(
            Channel("ch_h_a", "H", "h_out", "A", "xh", delay=0),
            Channel("ch_a_out", "A", "out", "OUT", "out", delay=0, dest_is_external=True),
        ),
        receivers=(Receiver("OUT", {"out": (-4096, 4096)}),),
    )

    def _loss_int(gr: Graph, x0v: Bipolar, x1v: Bipolar, tgt: int) -> int:
        sr = step_graph(gr, make_snapshot(gr), Frame(external_inputs={"H": {"x0": x0v}, "A": {"x1": x1v}}))
        pred = int(sr.deliveries[0].value)
        return (pred - tgt) * (pred - tgt)

    interior_checked = 0
    while interior_checked < 512:
        x0v = Bipolar(rng.randint(0, 8), rng.randint(0, 8))
        x1v = Bipolar(rng.randint(0, 8), rng.randint(0, 8))
        hb = Bipolar(rng.randint(0, 6), rng.randint(0, 6))
        hw = Bipolar(rng.randint(0, 5), rng.randint(0, 5))
        ab = Bipolar(rng.randint(0, 6), rng.randint(0, 6))
        aw0 = Bipolar(rng.randint(1, 5), rng.randint(0, 4))
        aw1 = Bipolar(rng.randint(0, 5), rng.randint(0, 5))
        gh = g.replace_node(Node("H", 1, 4, 0, ("STEP",), g.node("H").input_ports, (hb,), ((hw,),), g.node("H").outputs))
        gh = gh.replace_node(Node("A", 1, 4, 0, ("STEP",), gh.node("A").input_ports, (ab,), ((aw0, aw1),), gh.node("A").outputs))
        sr0 = step_graph(gh, make_snapshot(gh), Frame(external_inputs={"H": {"x0": x0v}, "A": {"x1": x1v}}))
        p_h, p_a = sr0.node_poles["H"], sr0.node_poles["A"]
        yh_net = gh.node("H").outputs[0].evaluate(p_h)
        if p_h.pos == p_h.neg or p_a.pos == p_a.neg or yh_net == 0:
            continue
        tgt = int(sr0.deliveries[0].value) + rng.choice([-3, 3])
        ep = (make_snapshot(gh), (Frame(external_inputs={"H": {"x0": x0v}, "A": {"x1": x1v}}),), (SupervisionTarget(0, "OUT", "out", tgt),))
        cplan = _compile_episodes(gh, (ep,))
        sh_b = {("H", 0): [hb.pos * SCALE, hb.neg * SCALE], ("A", 0): [ab.pos * SCALE, ab.neg * SCALE]}
        sh_w = {("H", 0, 0): [hw.pos * SCALE, hw.neg * SCALE], ("A", 0, 0): [aw0.pos * SCALE, aw0.neg * SCALE], ("A", 0, 1): [aw1.pos * SCALE, aw1.neg * SCALE]}
        sh_ro = {("H", "h_out"): [2 * SCALE, 1 * SCALE, 3 * SCALE], ("A", "out"): [3 * SCALE, -1 * SCALE, 2 * SCALE]}
        gb, gw, gro, _ls, _ops = _forward_backward_compiled(
            cplan, gh, {"H", "A"}, sh_b, sh_w, sh_ro, w_caps={"H": 16, "A": 16}, b_caps={"H": 16, "A": 16}
        )
        # Central diff (with d=1 so 2*(pred-tgt) vs (f(x+1)-f(x-1))/2 requires no curvature if linear; verify sign & second-order correction: dL/dx = (f(+1)-f(-1))/2 if step=1 on linear!)
        # Note: L = (y - tgt)^2 has L(y+k) - L(y-k) = 2*(y-tgt)*k + ... = 4*k*(y-tgt)/2 => EXACT central diff == 2*(y-tgt)*dy/dtheta when y is affine locally!
        for is_p, delta_b in ((0, (1, 0)), (1, (0, 1))):
            gh_p = gh.replace_node(Node("A", 1, 4, 0, ("STEP",), gh.node("A").input_ports, (Bipolar(ab.pos + delta_b[0], ab.neg + delta_b[1]),), ((aw0, aw1),), gh.node("A").outputs))
            gh_m = gh.replace_node(Node("A", 1, 4, 0, ("STEP",), gh.node("A").input_ports, (Bipolar(max(0, ab.pos - delta_b[0]), max(0, ab.neg - delta_b[1])),), ((aw0, aw1),), gh.node("A").outputs))
            if ab.pos > 0 and ab.neg > 0:
                srp = step_graph(gh_p, make_snapshot(gh_p), Frame(external_inputs={"H": {"x0": x0v}, "A": {"x1": x1v}}))
                srm = step_graph(gh_m, make_snapshot(gh_m), Frame(external_inputs={"H": {"x0": x0v}, "A": {"x1": x1v}}))
                if srp.node_poles["A"].pos > srp.node_poles["A"].neg and srm.node_poles["A"].pos > srm.node_poles["A"].neg or (srp.node_poles["A"].pos < srp.node_poles["A"].neg and srm.node_poles["A"].pos < srm.node_poles["A"].neg):
                    fd = _loss_int(gh_p, x0v, x1v, tgt) - _loss_int(gh_m, x0v, x1v, tgt)
                    assert fd * (SCALE // 4) == gb[("A", 0)][is_p]
        # Exact upstream H readout & H weight central check
        ro_a_p = PortReadout("out", "scalar", 3 + 1, -1, 2, divisor=1, learnable=True)
        ro_a_m = PortReadout("out", "scalar", 3 - 1, -1, 2, divisor=1, learnable=True)
        gh_rp = gh.replace_node(Node("A", 1, 4, 0, ("STEP",), gh.node("A").input_ports, (ab,), ((aw0, aw1),), (ro_a_p,)))
        gh_rm = gh.replace_node(Node("A", 1, 4, 0, ("STEP",), gh.node("A").input_ports, (ab,), ((aw0, aw1),), (ro_a_m,)))
        assert (_loss_int(gh_rp, x0v, x1v, tgt) - _loss_int(gh_rm, x0v, x1v, tgt)) * (SCALE // 4) == gro[("A", "out")][0]
        # Finite diff wrt H bias
        if hb.pos > 0 and abs(p_h.pos - p_h.neg) > 2:
            gh_hp = gh.replace_node(Node("H", 1, 4, 0, ("STEP",), gh.node("H").input_ports, (Bipolar(hb.pos + 1, hb.neg),), ((hw,),), gh.node("H").outputs))
            gh_hm = gh.replace_node(Node("H", 1, 4, 0, ("STEP",), gh.node("H").input_ports, (Bipolar(hb.pos - 1, hb.neg),), ((hw,),), gh.node("H").outputs))
            assert (_loss_int(gh_hp, x0v, x1v, tgt) - _loss_int(gh_hm, x0v, x1v, tgt)) * (SCALE // 4) == gb[("H", 0)][0]
        interior_checked += 1

    # 3. Exact P == N convex-midpoint adjoint check
    g_eq = Graph(
        version=1,
        nodes=(Node("A", 1, 4, 0, ("STEP",), (InputPort("x", -64, 64),), (Bipolar(3, 3),), ((Bipolar(0, 0),),), (PortReadout("out", "scalar", 4, 2, 6, divisor=1, learnable=True),)),),
        channels=(Channel("c", "A", "out", "OUT", "out", delay=0, dest_is_external=True),),
        receivers=(Receiver("OUT", {"out": (-256, 256)}),),
    )
    ep_eq = (make_snapshot(g_eq), (Frame(external_inputs={"A": {"x": 0}}),), (SupervisionTarget(0, "OUT", "out", 17),))
    cp_eq = _compile_episodes(g_eq, (ep_eq,))
    gb_e, _, _, _, _ = _forward_backward_compiled(
        cp_eq, g_eq, {"A"}, {("A", 0): [3 * SCALE, 3 * SCALE]}, {("A", 0, 0): [0, 0]}, {("A", "out"): [4 * SCALE, 2 * SCALE, 6 * SCALE]},
        w_caps={"A": 8}, b_caps={"A": 8},
    )
    # y = 6*3 = 18, tgt = 17 => half-squared-error g_u = (18 - 17)*SCALE
    # g_P = round_div(g_u * (4 + 6 - 2), 2) = 4*SCALE; g_N = round_div(g_u * (2 + 6 - 4), 2) = 2*SCALE
    assert gb_e[("A", 0)] == [4 * SCALE, 2 * SCALE]


def test_clunity_min_learnable_port_readout_stress_from_c0_xor2_relu_and_identifiability() -> None:
    brain = UnifiedBrain()
    # Part A: Learnable Stress from c=0 (same net, different tau!)
    oracle = OracleAuthority("stress_secret")
    g0 = Graph(
        version=1,
        nodes=(Node("A", 1, 4, 0, ("STEP",), (InputPort("x0", -32, 32),), (Bipolar(0, 0),), ((Bipolar(1, 0),),), (PortReadout.from_abc("out", 1, 0, 0, learnable=True),)),),
        channels=(Channel("ch_out", "A", "out", "OUT", "out", delay=0, dest_is_external=True),),
        receivers=(Receiver("OUT", {"out": (-512, 512)}),),
    )
    snap0 = make_snapshot(g0)
    live = LiveSystem(g0, snap0, oracle)
    # True target: y = 2*(P-N) + 3*min(P,N), i.e., a=2, b=0, c=3; starting from a=1, b=0, c=0
    train_pairs = [(5, 1), (7, 3), (4, 0), (1, 4), (3, 5), (6, 2), (2, 6), (8, 4)]
    unseen_pairs = [(6, 1), (8, 3), (3, 7), (9, 5), (4, 4), (0, 5)]
    eps = []
    cases = []
    for i, (p, n) in enumerate(train_pairs):
        y = 2 * (p - n) + 3 * min(p, n)
        fr = Frame(external_inputs={"A": {"x0": Bipolar(p, n)}})
        eps.append((snap0, (fr,), (SupervisionTarget(0, "OUT", "out", y),)))
        cases.append(ContractCase(f"tr_{i}", (("A", 0),), (fr,), "OUT", "out", (y,)))
    ct = TaskContract("stress_learn", "OUT", "out", tuple(cases))
    uids = _issue_uid_seq(oracle, live, 1)
    out = brain.revise_and_commit(
        live,
        target_node="A",
        episodes=tuple(eps),
        new_contract=ct,
        receipt_uids=uids,
        budget=RevisionBudget(max_param=8, n_epochs=160, n_restarts=4, learner_seed=7),
        token_prefix="stress_c0",
    )
    assert out.status == "Committed"
    assert live.graph.node("A").outputs[0].alpha_tau != 0
    for p, n in unseen_pairs:
        res = step_graph(live.graph, live.snapshot, Frame(external_inputs={"A": {"x0": Bipolar(p, n)}}))
        assert res.deliveries[0].value == 2 * (p - n) + 3 * min(p, n)

    # Part B: Identifiability control when all training data has tau=0 (should NOT invent nonzero stress coefficient? Wait: zero gradient on c keeps c=0!)
    g_id = Graph(
        version=1,
        nodes=(Node("A", 1, 4, 0, ("STEP",), (InputPort("x0", -32, 32),), (Bipolar(0, 0),), ((Bipolar(1, 0),),), (PortReadout.from_abc("out", 1, 0, 0, learnable=True),)),),
        channels=(Channel("ch_out", "A", "out", "OUT", "out", delay=0, dest_is_external=True),),
        receivers=(Receiver("OUT", {"out": (-512, 512)}),),
    )
    ep_id = tuple((make_snapshot(g_id), (Frame(external_inputs={"A": {"x0": Bipolar(p, 0) if p >= 0 else Bipolar(0, -p)}}),), (SupervisionTarget(0, "OUT", "out", 2 * p),)) for p in (-3, -1, 2, 4))
    rep_id = run_pullback_revision(g_id, ep_id, trainable_nodes=("A",), max_param=8, n_epochs=60, n_restarts=2)
    assert rep_id.obstruction.kind == "NONE"
    assert rep_id.candidate_graph.node("A").outputs[0].alpha_tau == 0

    # Part C: Single-node native XOR2 via learned |d| readout (b=1)
    g_x2 = Graph(
        version=1,
        nodes=(Node("A", 1, 4, 0, ("STEP",), (InputPort("x0", 0, 1), InputPort("x1", 0, 1)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(0, 1)),), (PortReadout("out", "scalar", 1, -1, 0, learnable=True),)),),
        channels=(Channel("ch_out", "A", "out", "OUT", "out", delay=0, dest_is_external=True),),
        receivers=(Receiver("OUT", {"out": (-16, 16)}),),
    )
    live_x2 = LiveSystem(g_x2, make_snapshot(g_x2), oracle)
    ep_x2 = []
    cs_x2 = []
    for i, (a0, a1) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        fr = Frame(external_inputs={"A": {"x0": a0, "x1": a1}})
        y = a0 ^ a1
        ep_x2.append((live_x2.snapshot, (fr,), (SupervisionTarget(0, "OUT", "out", y),)))
        cs_x2.append(ContractCase(f"x2_{i}", (("A", 0),), (fr,), "OUT", "out", (y,)))
    out_x2 = brain.revise_and_commit(
        live_x2, target_node="A", episodes=tuple(ep_x2), new_contract=TaskContract("xor2", "OUT", "out", tuple(cs_x2)),
        receipt_uids=_issue_uid_seq(oracle, live_x2, 2), budget=RevisionBudget(max_param=4, n_epochs=100, n_restarts=4), token_prefix="xor2",
    )
    assert out_x2.status == "Committed"

    # Part D: Multi-node 2-layer ReLU XOR3
    hs = tuple(
        Node(f"H{i}", 1, 4, 0, ("STEP",), (InputPort("x0", 0, 1), InputPort("x1", 0, 1), InputPort("x2", 0, 1)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(1, 0), Bipolar(1, 0)),), (PortReadout("h", "scalar", 1, 0, 0),))
        for i in range(3)
    )
    out_nd = Node("A", 1, 4, 0, ("STEP",), tuple(InputPort(f"h{i}", -64, 64, accepts_external=False) for i in range(3)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(0, 1), Bipolar(1, 0)),), (PortReadout("out", "scalar", 1, -1, 0),))
    chs = tuple(Channel(f"c{i}", f"H{i}", "h", "A", f"h{i}") for i in range(3)) + (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),)
    g_x3 = Graph(1, hs + (out_nd,), chs, (Receiver("OUT", {"out": (-64, 64)}),))
    live_x3 = LiveSystem(g_x3, make_snapshot(g_x3), oracle)
    ep_x3, cs_x3 = [], []
    for i in range(8):
        b0, b1, b2 = (i >> 2) & 1, (i >> 1) & 1, i & 1
        y = b0 ^ b1 ^ b2
        fr = Frame(external_inputs={f"H{k}": {"x0": b0, "x1": b1, "x2": b2} for k in range(3)})
        ep_x3.append((live_x3.snapshot, (fr,), (SupervisionTarget(0, "OUT", "out", y),)))
        cs_x3.append(ContractCase(f"x3_{i}", tuple((n, 0) for n in ("A", "H0", "H1", "H2")), (fr,), "OUT", "out", (y,)))
    out_x3 = brain.revise_and_commit(
        live_x3, target_node="A", trainable_nodes=("H0", "H1", "H2", "A"), episodes=tuple(ep_x3),
        new_contract=TaskContract("xor3", "OUT", "out", tuple(cs_x3)), receipt_uids=_issue_uid_seq(oracle, live_x3, 3),
        budget=RevisionBudget(max_param=6, n_epochs=160, n_restarts=6), token_prefix="xor3",
    )
    assert out_x3.status == "Committed" and out_x3.pullback_report is not None and out_x3.pullback_report.train_exact_errors == 0


def test_clunity_min_exact_equal_pole_nullspace_zero_old_violation_every_epoch() -> None:
    brain = UnifiedBrain()
    oracle = OracleAuthority("nullspace_secret")
    # Node A preserves immutable old net task `out_old = 2*x0 - x1` while learning `out_stress = stress_offset = min(P, N)`!
    ro_old = PortReadout("out_old", "scalar", 1, -1, 0, immutable_old=True)
    ro_new = PortReadout("out_new", "scalar", 0, 0, 1, learnable=False)
    g0 = Graph(
        1,
        (Node("A", 1, 4, 0, ("STEP",), (InputPort("x0"), InputPort("x1")), (Bipolar(0, 0),), ((Bipolar(2, 0), Bipolar(0, 1)),), (ro_old, ro_new)),),
        (
            Channel("ch_old", "A", "out_old", "OLD_RX", "v", delay=1, dest_is_external=True, init_value=0, immutable_old=True),
            Channel("ch_new", "A", "out_new", "NEW_RX", "tau", delay=0, dest_is_external=True),
            Channel("ch_old_ext", "A", "out_old", "OLD_EXT", "v", delay=0, dest_is_external=True),
        ),
        (Receiver("OLD_RX", {"v": (-256, 256)}), Receiver("NEW_RX", {"tau": (-256, 256)}), Receiver("OLD_EXT", {"v": (-256, 256)})),
    )
    snap0 = make_snapshot(g0)
    old_cases = []
    eps = []
    new_cases = []
    pairs = [(3, 1), (5, 2), (2, 4), (1, 1), (4, 0), (0, 3)]
    for i, (x0, x1) in enumerate(pairs):
        y_old = 2 * x0 - x1
        fr = Frame(external_inputs={"A": {"x0": x0, "x1": x1}})
        old_cases.append(ContractCase(f"old_{i}", (("A", 0),), (fr,), "OLD_EXT", "v", (y_old,)))
        # Initial bias (0, 0) + (2*x0, x1) gives stress min(2*x0, x1). Shifting bias by equal poles (3, 3) adds +3 to BOTH P and N -> old net unchanged, new tau becomes min(2*x0+3, x1+3) = min(2*x0, x1) + 3!
        y_new = min(2 * x0, x1) + 3
        new_cases.append(ContractCase(f"new_{i}", (("A", 0),), (fr,), "NEW_RX", "tau", (y_new,)))
        eps.append((snap0, (fr,), (SupervisionTarget(0, "OLD_EXT", "v", y_old, is_old=True), SupervisionTarget(0, "NEW_RX", "tau", y_new, is_old=False))))
    old_ct = TaskContract("old_net_contract", "OLD_EXT", "v", tuple(old_cases), immutable_old=True)
    new_ct = TaskContract("new_tau_contract", "NEW_RX", "tau", tuple(new_cases))

    live = LiveSystem(g0, snap0, oracle, old_contracts=(old_ct,))
    # Put an immutable delay=1 in-flight packet into live buffer before commit!
    sr_pre = live.step_live(Frame(external_inputs={"A": {"x0": 4, "x1": 2}}))
    assert len(live.snapshot.buffers) == 1 and live.snapshot.buffers[0].value == 6
    out = brain.revise_and_commit(
        live, target_node="A", episodes=tuple(eps), new_contract=new_ct, receipt_uids=_issue_uid_seq(oracle, live, 1),
        budget=RevisionBudget(max_param=8, n_epochs=100, n_restarts=2, learner_seed=3), token_prefix="eqpole",
    )
    assert out.status == "Committed"
    assert out.pullback_report is not None
    assert all(v == 0 for v in out.pullback_report.old_violations_per_epoch), f"Non-zero old violations: {out.pullback_report.old_violations_per_epoch}"
    assert live.graph.node("A").bias[0] == Bipolar(3, 3)
    # Next live step drains old packet (6) cleanly and outputs new stress!
    sr_post = live.step_live(Frame(external_inputs={"A": {"x0": 2, "x1": 1}}))
    dmap = {(d.receiver_id, d.slot_name): d.value for d in sr_post.deliveries}
    assert dmap[("OLD_RX", "v")] == 6
    assert dmap[("OLD_EXT", "v")] == 3
    assert dmap[("NEW_RX", "tau")] == min(4, 1) + 3


def test_clunity_min_smooth_1d_2d_single_optimizer_vs_float64_mlp() -> None:
    brain = UnifiedBrain()
    oracle = OracleAuthority("smooth_secret")

    def _mlp_float64_ref(train_x: List[List[float]], train_y: List[float], test_x: List[List[float]], h_dim: int = 12, steps: int = 350) -> List[float]:
        r = random.Random(17)
        nin = len(train_x[0])
        w1 = [[r.uniform(-0.3, 0.3) for _ in range(nin)] for _ in range(h_dim)]
        b1 = [r.uniform(-2.0, 2.0) for _ in range(h_dim)]
        w2 = [r.uniform(-0.5, 0.5) for _ in range(h_dim)]
        b2 = sum(train_y) / len(train_y)
        m_w1, v_w1 = [[0.0] * nin for _ in range(h_dim)], [[0.0] * nin for _ in range(h_dim)]
        m_b1, v_b1 = [0.0] * h_dim, [0.0] * h_dim
        m_w2, v_w2 = [0.0] * h_dim, [0.0] * h_dim
        m_b2, v_b2 = 0.0, 0.0
        lr = 0.08
        for ep in range(1, steps + 1):
            gw1, gb1, gw2, gb2 = [[0.0] * nin for _ in range(h_dim)], [0.0] * h_dim, [0.0] * h_dim, 0.0
            for x, y in zip(train_x, train_y):
                hs = [max(0.0, b1[i] + sum(w1[i][j] * x[j] for j in range(nin))) for i in range(h_dim)]
                pred = b2 + sum(w2[i] * hs[i] for i in range(h_dim))
                d = 2.0 * (pred - y) / len(train_x)
                gb2 += d
                for i in range(h_dim):
                    gw2[i] += d * hs[i]
                    if hs[i] > 0.0:
                        dh = d * w2[i]
                        gb1[i] += dh
                        for j in range(nin):
                            gw1[i][j] += dh * x[j]
            b1_c, b2_c = 1.0 - 0.9 ** ep, 1.0 - 0.999 ** ep
            for i in range(h_dim):
                m_b1[i] = 0.9 * m_b1[i] + 0.1 * gb1[i]; v_b1[i] = 0.999 * v_b1[i] + 0.001 * gb1[i] ** 2
                b1[i] -= lr * (m_b1[i] / b1_c) / (math.sqrt(v_b1[i] / b2_c) + 1e-8)
                m_w2[i] = 0.9 * m_w2[i] + 0.1 * gw2[i]; v_w2[i] = 0.999 * v_w2[i] + 0.001 * gw2[i] ** 2
                w2[i] -= lr * (m_w2[i] / b1_c) / (math.sqrt(v_w2[i] / b2_c) + 1e-8)
                for j in range(nin):
                    m_w1[i][j] = 0.9 * m_w1[i][j] + 0.1 * gw1[i][j]; v_w1[i][j] = 0.999 * v_w1[i][j] + 0.001 * gw1[i][j] ** 2
                    w1[i][j] -= lr * (m_w1[i][j] / b1_c) / (math.sqrt(v_w1[i][j] / b2_c) + 1e-8)
            m_b2 = 0.9 * m_b2 + 0.1 * gb2; v_b2 = 0.999 * v_b2 + 0.001 * gb2 ** 2
            b2 -= lr * (m_b2 / b1_c) / (math.sqrt(v_b2 / b2_c) + 1e-8)
        return [b2 + sum(w2[i] * max(0.0, b1[i] + sum(w1[i][j] * x[j] for j in range(nin))) for i in range(h_dim)) for x in test_x]

    # 1D smooth piecewise/harmonic curve: y(x) = round(100 + 80 * sin(x / 8) + 0.08 * x^2) over x in [-20, 20]
    def _make_smooth_graph(n_in: int, h_cnt: int = 8) -> Graph:
        in_ports = tuple(InputPort(f"x{j}", -20, 20) for j in range(n_in))
        hs = tuple(
            Node(
                f"H{i}", 1, 4, 0, ("STEP",), in_ports, (Bipolar(0, 0),),
                (tuple(Bipolar.signed(((i + j) % 3) - 1 or 1) for j in range(n_in)),),
                (PortReadout("h", "scalar", 1, 0, 0),),
            )
            for i in range(h_cnt)
        )
        out_nd = Node(
            "OUT_N", 1, 4, 0, ("STEP",),
            tuple(InputPort(f"h{i}", -8192, 8192, accepts_external=False) for i in range(h_cnt)),
            (Bipolar(0, 0),),
            (tuple(Bipolar(1, 0) if i % 2 == 0 else Bipolar(0, 1) for i in range(h_cnt)),),
            (PortReadout("y", "scalar", 1, -1, 0, divisor=64),),
        )
        chs = tuple(Channel(f"ch_{i}", f"H{i}", "h", "OUT_N", f"h{i}") for i in range(h_cnt)) + (
            Channel("ch_ext", "OUT_N", "y", "OUT", "y", dest_is_external=True),
        )
        return Graph(1, hs + (out_nd,), chs, (Receiver("OUT", {"y": (-16384, 16384)}),))

    g1 = _make_smooth_graph(1, h_cnt=10)
    live1 = LiveSystem(g1, make_snapshot(g1), oracle)
    t_nodes = tuple(f"H{i}" for i in range(10)) + ("OUT_N",)
    train_xs = [x for x in range(-20, 21, 2)]
    test_xs = [x for x in range(-19, 20, 2)]

    def _f1d(x: int) -> int:
        return 100 + int(round(80.0 * math.sin(x / 8.0) + 0.08 * x * x))

    ep1 = tuple(
        (live1.snapshot, (Frame(external_inputs={f"H{i}": {"x0": x} for i in range(10)}),), (SupervisionTarget(0, "OUT", "y", _f1d(x)),))
        for x in train_xs
    )
    cs1 = tuple(
        ContractCase(f"s1_{k}", tuple((n, 0) for n in t_nodes), (Frame(external_inputs={f"H{i}": {"x0": x} for i in range(10)}),), "OUT", "y", (_f1d(x),))
        for k, x in enumerate(train_xs)
    )
    y_rng = max(_f1d(x) for x in train_xs) - min(_f1d(x) for x in train_xs)
    out1 = brain.revise_and_commit(
        live1, target_node="OUT_N", trainable_nodes=t_nodes, episodes=ep1,
        new_contract=TaskContract("smooth1d_ct", "OUT", "y", cs1, rmse_cap=15),
        receipt_uids=_issue_uid_seq(oracle, live1, 10),
        budget=RevisionBudget(max_param=64, weight_caps={**{f"H{i}": 32 for i in range(10)}, "OUT_N": 64}, bias_caps={**{f"H{i}": 512 for i in range(10)}, "OUT_N": 16384}, n_epochs=280, n_restarts=4, rmse_cap=15, use_anchor_init=True),
        token_prefix="s1d",
    )
    assert out1.status == "Committed"
    sq_err = 0
    for x in test_xs:
        pred = int(step_graph(live1.graph, live1.snapshot, Frame(external_inputs={f"H{i}": {"x0": x} for i in range(10)})).deliveries[0].value)
        sq_err += (pred - _f1d(x)) ** 2
    norm_rmse_1d = round_div(math.isqrt(sq_err // len(test_xs)) * 1000, y_rng)
    mlp_p1 = _mlp_float64_ref([[float(x)] for x in train_xs], [float(_f1d(x)) for x in train_xs], [[float(x)] for x in test_xs])
    mlp_rmse_1d = round(math.sqrt(sum((p - float(_f1d(x))) ** 2 for p, x in zip(mlp_p1, test_xs)) / len(test_xs)) * 1000.0 / y_rng)
    assert norm_rmse_1d <= 35, f"1D smooth normalized RMSE too high: {norm_rmse_1d}/1000 (mlp={mlp_rmse_1d}/1000)"

    # 2D smooth nonlinear regression: y(x0, x1) = round(100 + 60 * sin(x0 / 4) * cos(x1 / 5) + 0.15 * x0 * x1 + 0.1 * x0^2)
    g2 = _make_smooth_graph(2, h_cnt=16)
    live2 = LiveSystem(g2, make_snapshot(g2), oracle)
    t_nodes2 = tuple(f"H{i}" for i in range(16)) + ("OUT_N",)
    train_2d = [(x0, x1) for x0 in range(-10, 11, 4) for x1 in range(-10, 11, 4)]
    test_2d = [(x0, x1) for x0 in range(-8, 9, 4) for x1 in range(-8, 9, 4)]

    def _f2d(x0: int, x1: int) -> int:
        return 100 + int(round(60.0 * math.sin(x0 / 4.0) * math.cos(x1 / 5.0) + 0.15 * x0 * x1 + 0.1 * x0 * x0))

    ep2 = tuple(
        (live2.snapshot, (Frame(external_inputs={f"H{i}": {"x0": x0, "x1": x1} for i in range(16)}),), (SupervisionTarget(0, "OUT", "y", _f2d(x0, x1)),))
        for x0, x1 in train_2d
    )
    cs2 = tuple(
        ContractCase(f"s2_{k}", tuple((n, 0) for n in t_nodes2), (Frame(external_inputs={f"H{i}": {"x0": x0, "x1": x1} for i in range(16)}),), "OUT", "y", (_f2d(x0, x1),))
        for k, (x0, x1) in enumerate(train_2d)
    )
    y_rng2 = max(_f2d(x0, x1) for x0, x1 in train_2d) - min(_f2d(x0, x1) for x0, x1 in train_2d)
    out2 = brain.revise_and_commit(
        live2, target_node="OUT_N", trainable_nodes=t_nodes2, episodes=ep2,
        new_contract=TaskContract("smooth2d_ct", "OUT", "y", cs2, rmse_cap=15),
        receipt_uids=_issue_uid_seq(oracle, live2, 11),
        budget=RevisionBudget(max_param=64, weight_caps={**{f"H{i}": 32 for i in range(16)}, "OUT_N": 64}, bias_caps={**{f"H{i}": 512 for i in range(16)}, "OUT_N": 16384}, n_epochs=400, n_restarts=5, rmse_cap=15, use_anchor_init=True),
        token_prefix="s2d",
    )
    assert out2.status == "Committed"
    sq_err2 = 0
    for x0, x1 in test_2d:
        pred2 = int(step_graph(live2.graph, live2.snapshot, Frame(external_inputs={f"H{i}": {"x0": x0, "x1": x1} for i in range(16)})).deliveries[0].value)
        sq_err2 += (pred2 - _f2d(x0, x1)) ** 2
    norm_rmse_2d = round_div(math.isqrt(sq_err2 // len(test_2d)) * 1000, y_rng2)
    mlp_p2 = _mlp_float64_ref([[float(a), float(b)] for a, b in train_2d], [float(_f2d(a, b)) for a, b in train_2d], [[float(a), float(b)] for a, b in test_2d])
    mlp_rmse_2d = round(math.sqrt(sum((p - float(_f2d(a, b))) ** 2 for p, (a, b) in zip(mlp_p2, test_2d)) / len(test_2d)) * 1000.0 / y_rng2)
    assert norm_rmse_2d <= 35, f"2D smooth normalized RMSE too high: {norm_rmse_2d}/1000 (mlp={mlp_rmse_2d}/1000)"

    # Verify strict Zero-Float hygiene of outputs
    assert_no_floats({"rmse_1d": norm_rmse_1d, "rmse_2d": norm_rmse_2d, "ops": out1.training_ops + out2.training_ops})


def test_clunity_min_autonomous_expressivity_growth_from_single_node() -> None:
    brain = UnifiedBrain()
    oracle = OracleAuthority("growth_secret")
    # Single node A fed via EXT channels (x0, x1, x2) attempts XOR3.
    # Single node has 1 hyperplane / fold (d=0), so it returns EXPRESSIVITY_INSUFFICIENT,
    # then UnifiedBrain autonomously grows A_H1..A_H4 -> A and solves XOR3!
    in_ports = (InputPort("x0", 0, 1), InputPort("x1", 0, 1), InputPort("x2", 0, 1))
    g0 = Graph(
        1,
        (Node("A", 1, 4, 0, ("STEP",), in_ports, (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(1, 0), Bipolar(1, 0)),), (PortReadout("out", "scalar", 1, -1, 0),)),),
        (
            Channel("cx0", "EXT", "x0", "A", "x0", source_is_external=True),
            Channel("cx1", "EXT", "x1", "A", "x1", source_is_external=True),
            Channel("cx2", "EXT", "x2", "A", "x2", source_is_external=True),
            Channel("co", "A", "out", "OUT", "out", dest_is_external=True),
        ),
        (Receiver("OUT", {"out": (-256, 256)}),),
    )
    live = LiveSystem(g0, make_snapshot(g0), oracle)
    eps, cases = [], []
    for i in range(8):
        b0, b1, b2 = (i >> 2) & 1, (i >> 1) & 1, i & 1
        y = b0 ^ b1 ^ b2
        fr = Frame(env_readings={"EXT": {"x0": b0, "x1": b1, "x2": b2}})
        eps.append((live.snapshot, (fr,), (SupervisionTarget(0, "OUT", "out", y),)))
        cases.append(ContractCase(f"x3_{i}", (("A", 0),), (fr,), "OUT", "out", (y,)))
    out = brain.revise_and_commit(
        live,
        target_node="A",
        episodes=tuple(eps),
        new_contract=TaskContract("grow_xor3", "OUT", "out", tuple(cases)),
        receipt_uids=_issue_uid_seq(oracle, live, 20),
        allow_expressivity_growth=True,
        budget=RevisionBudget(max_param=6, n_epochs=180, n_restarts=6, growth_branches=4, learner_seed=5),
        token_prefix="grow",
    )
    assert out.status == "Committed"
    assert out.edit_kind == "grow_branch"
    assert len(live.graph.nodes) == 5  # A + A_H1..A_H4
    for i in range(8):
        b0, b1, b2 = (i >> 2) & 1, (i >> 1) & 1, i & 1
        sr = step_graph(live.graph, live.snapshot, Frame(env_readings={"EXT": {"x0": b0, "x1": b1, "x2": b2}}))
        assert sr.deliveries[0].value == (b0 ^ b1 ^ b2)


def test_clunity_min_same_brain_rewiring_deep_m8_and_4x5_mitosis_vs_coupling() -> None:
    brain = UnifiedBrain()
    oracle = OracleAuthority("structure_secret")

    # 1. Causal Rewiring A->B => A->C while D spoofs stale data
    g_rw = Graph(
        1,
        (Node("A", 1, 4, 0, ("STEP",), (InputPort("p_in", -32, 32),), (Bipolar(0, 0),), ((Bipolar(1, 0),),), (PortReadout("out", "scalar", 1, -1, 0),), candidate_principals=("B", "C", "D")),),
        (
            Channel("ch_p", "__PRINCIPAL__", "val", "A", "p_in", principal_bound=True, source_is_external=True),
            Channel("ch_out", "A", "out", "OUT", "out", dest_is_external=True),
        ),
        (Receiver("OUT", {"out": (-128, 128)}),),
    )
    live_rw = LiveSystem(g_rw, make_snapshot(g_rw, focus={"A": "B"}), oracle)
    # Historical evidence has same B=2, D=2 on conflicting targets caused by unobserved C in {1, 3}
    fr_rw = Frame(env_readings={"B": {"val": 2}, "D": {"val": 2}})
    eps_rw = (
        (live_rw.snapshot, (fr_rw,), (SupervisionTarget(0, "OUT", "out", 2),)),
        (live_rw.snapshot, (fr_rw,), (SupervisionTarget(0, "OUT", "out", 6),)),
    )
    def _probe_src(src_id: str, v0: int, v1: int) -> Tuple[int, int]:
        # Only C truly drives outcome (y = 2*C); B and D have zero counterfactual effect!
        return (2 * v0, 2 * v1) if src_id == "C" else (2, 2)
    ct_rw = TaskContract("rw_ct", "OUT", "out", (
        ContractCase("rw0", (("A", 0),), (Frame(env_readings={"C": {"val": 1}, "B": {"val": 2}, "D": {"val": 2}}),), "OUT", "out", (2,)),
        ContractCase("rw1", (("A", 0),), (Frame(env_readings={"C": {"val": 3}, "B": {"val": 2}, "D": {"val": 2}}),), "OUT", "out", (6,)),
    ))
    # Give single-step counterfactual frames in rewired_eps inside brain using episodes matching C's two values
    eps_rw_rich = (
        (live_rw.snapshot, (Frame(env_readings={"B": {"val": 2}, "C": {"val": 1}, "D": {"val": 2}}),), (SupervisionTarget(0, "OUT", "out", 2),)),
        (live_rw.snapshot, (Frame(env_readings={"B": {"val": 2}, "C": {"val": 3}, "D": {"val": 2}}),), (SupervisionTarget(0, "OUT", "out", 6),)),
    )
    out_rw = brain.revise_and_commit(
        live_rw, target_node="A", episodes=eps_rw_rich, new_contract=ct_rw, receipt_uids=_issue_uid_seq(oracle, live_rw, 30),
        candidate_principals=("B", "C", "D"), probe_principal_fn=_probe_src,
        budget=RevisionBudget(max_param=4, n_epochs=80, n_restarts=2), token_prefix="rw",
    )
    assert out_rw.status == "Committed" and out_rw.edit_kind == "rewire_principal"
    assert live_rw.snapshot.focus_map()["A"] == "C"

    # 2. Deep m=8 state discovery (single-action cyclic needs 6-step suffix; multi-action INC/JUMP discovers 8 states within budget)
    def _m8_env(seq: Tuple[str, ...]) -> int:
        s = 0
        for a in seq:
            s = (s + (1 if a == "INC" else 2)) % 8
        return 1 if s == 7 else 0
    from clunity_min.structure import refine_quotient_suffix
    g_m8_1 = Graph(1, (Node("A", 1, 12, 0, ("INC",)),), (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-16, 16)}),))
    qo1 = refine_quotient_suffix(g_m8_1, "A", ("INC",), _m8_env, max_buckets=12, max_queries=240)
    assert qo1.ok and qo1.num_states == 8 and qo1.max_depth_used >= 6
    g_m8 = Graph(1, (Node("A", 1, 12, 0, ("INC", "JUMP")),), (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-16, 16)}),))
    qo = refine_quotient_suffix(g_m8, "A", ("INC", "JUMP"), _m8_env, max_buckets=12, max_queries=240)
    assert qo.ok and qo.num_states == 8

    # 3. 4x5 Factor-in-Node (K=24) vs Mitosis Split (K=8) using SAME UnifiedBrain
    def _prod4x5(seq: Tuple[str, ...]) -> int:
        l_s, r_s = 0, 0
        for a in seq:
            if a == "L1":
                l_s = (l_s + 1) % 4
            elif a == "R1":
                r_s = (r_s + 1) % 5
        return (10 if l_s == 3 else 0) + (2 if r_s == 4 else 0)

    def _run_4x5(cap: int, live_prefix: Tuple[str, ...], tok: str) -> Tuple[BrainOutcome, LiveSystem]:
        g_p = Graph(1, (Node("A", 1, cap, 0, ("L1", "R1")),), (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-64, 64)}),))
        live_p = LiveSystem(g_p, make_snapshot(g_p), oracle)
        case_seqs = [(), ("L1",), ("L1", "L1", "L1"), ("R1", "R1", "R1", "R1"), ("L1", "L1", "L1", "R1", "R1", "R1", "R1")]
        ct_cases = []
        for idx, sq in enumerate(case_seqs):
            full = live_prefix + sq + ("L1",)
            frs = tuple(Frame(actions={"A": act}) for act in full)
            expected = tuple(_prod4x5(full[:k]) for k in range(len(full)))
            ct_cases.append(ContractCase(f"p_{idx}", (("A", 0),), frs, "OUT", "out", expected))
        ct_p = TaskContract("prod_ct", "OUT", "out", tuple(ct_cases))
        res_b = brain.revise_and_commit(
            live_p, target_node="A", episodes=(), new_contract=ct_p, receipt_uids=_issue_uid_seq(oracle, live_p, 40 + cap),
            sequential_actions=("L1", "R1"), probe_seq_fn=_prod4x5, live_prefix=live_prefix,
            budget=RevisionBudget(max_seq_queries=300), token_prefix=tok,
        )
        return res_b, live_p

    out_k24, live_k24 = _run_4x5(24, (), "k24")
    assert out_k24.status == "Committed" and out_k24.edit_kind == "factor_in_node"
    assert live_k24.graph.node("A").factored_transition is not None
    assert len(live_k24.graph.nodes) == 1

    out_k8, live_k8 = _run_4x5(8, ("L1", "R1"), "k8")
    assert out_k8.status == "Committed" and out_k8.edit_kind == "mitosis_split"
    assert len(live_k8.graph.nodes) == 2
    # Continue stepping post-mitosis live_k8 from ("L1", "R1") -> +L1 +L1 reaches L=3 (out=10)!
    sr_m1 = live_k8.step_live(Frame(actions={"A": "L1"}))
    assert sr_m1.deliveries[0].value == _prod4x5(("L1", "R1"))
    sr_m2 = live_k8.step_live(Frame(actions={"A": "L1"}))
    assert sr_m2.deliveries[0].value == _prod4x5(("L1", "R1", "L1"))
    sr_m3 = live_k8.step_live(Frame(actions={"A": "R1"}))
    assert sr_m3.deliveries[0].value == _prod4x5(("L1", "R1", "L1", "L1"))

    # 4. Coupled 4x5 must refuse mitosis and emit COUPLED_INFEASIBLE
    def _coupled4x5(seq: Tuple[str, ...]) -> int:
        l_s, r_s = 0, 0
        for a in seq:
            if a == "L1":
                l_s = (l_s + 1) % 4
                if l_s == 2 and r_s == 2:
                    r_s = (r_s + 1) % 5  # hidden cross-coupling
            elif a == "R1":
                r_s = (r_s + 1) % 5
        return (10 if l_s == 3 else 0) + (2 if r_s == 4 else 0)
    g_c = Graph(1, (Node("A", 1, 8, 0, ("L1", "R1")),), (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-64, 64)}),))
    live_c = LiveSystem(g_c, make_snapshot(g_c), oracle)
    out_c = brain.revise_and_commit(
        live_c, target_node="A", episodes=(), new_contract=None, receipt_uids=_issue_uid_seq(oracle, live_c, 60),
        sequential_actions=("L1", "R1"), probe_seq_fn=_coupled4x5, budget=RevisionBudget(max_seq_queries=300), token_prefix="cpl",
    )
    assert out_c.status == "Infeasible" and out_c.obstruction is not None and out_c.obstruction.kind == "COUPLED_INFEASIBLE"


def test_clunity_min_ultimate_lifelong_4_regime_continuous_run() -> None:
    """Single continuous LiveSystem + UnifiedBrain progressing through 4 live regime transitions with 0 old violations."""
    brain = UnifiedBrain()
    oracle = OracleAuthority("lifelong_secret")

    # Node A runs continuous lifelong stream while preserving an immutable_old contract
    ro_old = PortReadout("out_old", "scalar", 1, -1, 0, immutable_old=True)
    ro_new = PortReadout.from_abc("out_new", 1, 0, 0, learnable=True)
    g0 = Graph(
        1,
        (Node("A", 1, 8, 0, ("STEP",), (InputPort("p_in", -32, 32), InputPort("x_ext", -32, 32)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(1, 0)),), (ro_old, ro_new), candidate_principals=("B", "C")),),
        (
            Channel("ch_p", "__PRINCIPAL__", "val", "A", "p_in", principal_bound=True, source_is_external=True),
            Channel("ch_old_d", "A", "out_old", "OLD_RX", "v", delay=1, dest_is_external=True, init_value=0, immutable_old=True),
            Channel("ch_old_ext", "A", "out_old", "OLD_EXT", "v", delay=0, dest_is_external=True, immutable_old=True),
            Channel("ch_new", "A", "out_new", "NEW_RX", "y", delay=0, dest_is_external=True),
        ),
        (Receiver("OLD_RX", {"v": (-512, 512)}), Receiver("OLD_EXT", {"v": (-512, 512)}), Receiver("NEW_RX", {"y": (-512, 512)})),
    )
    # Old contract: out_old is preserved regardless of equal-pole / new port readout changes on constant p_in=0, x_ext=x
    old_cs = tuple(
        ContractCase(f"old_{x}", (("A", 0),), (Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": x}}), Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": x}})), "OLD_RX", "v", (0, x))
        for x in (1, 2, 3)
    )
    old_ct = TaskContract("life_old", "OLD_RX", "v", old_cs, immutable_old=True)
    live = LiveSystem(g0, make_snapshot(g0, focus={"A": "B"}), oracle, old_contracts=(old_ct,))

    # Step live for 2 ticks under Regime 1 before shift
    live.step_live(Frame(env_readings={"B": {"val": 1}, "C": {"val": 2}}, external_inputs={"A": {"x_ext": 2}}))
    live.step_live(Frame(env_readings={"B": {"val": 1}, "C": {"val": 2}}, external_inputs={"A": {"x_ext": 3}}))

    # Regime 2: Causal principal shift B -> C on NEW_RX (target = 2*C + x_ext), guarding old contract at C=0
    ep_r2 = tuple(
        (live.snapshot, (Frame(env_readings={"B": {"val": 1}, "C": {"val": cv}}, external_inputs={"A": {"x_ext": xv}}),),
         (SupervisionTarget(0, "NEW_RX", "y", 2 * cv + xv),) + ((SupervisionTarget(0, "OLD_EXT", "v", xv, is_old=True),) if cv == 0 else ()))
        for cv, xv in ((0, 1), (1, 2), (2, 1), (3, 0))
    )
    ct_r2 = TaskContract("life_r2", "NEW_RX", "y", tuple(
        ContractCase(f"r2_{k}", (("A", 0),), (fr,), "NEW_RX", "y", (tgs[0].target_value,))
        for k, (_s, (fr,), tgs) in enumerate(ep_r2)
    ))
    o2 = brain.revise_and_commit(
        live, target_node="A", episodes=ep_r2, new_contract=ct_r2, receipt_uids=_issue_uid_seq(oracle, live, 100),
        candidate_principals=("B", "C"), probe_principal_fn=lambda src, a, b: (2 * a + 1, 2 * b + 1) if src == "C" else (3, 3),
        budget=RevisionBudget(max_param=4, n_epochs=120, n_restarts=3), token_prefix="life_r2",
    )
    assert o2.status == "Committed" and live.snapshot.focus_map()["A"] == "C"
    live.step_live(Frame(env_readings={"B": {"val": 9}, "C": {"val": 2}}, external_inputs={"A": {"x_ext": 3}}))

    # Regime 3: Stress-sensitive readout emerges on `out_new` starting with P,N stress while old_net remains ZERO violations
    st_pairs = [(3, 1), (4, 2), (1, 4), (2, 5)]
    ep_r3 = tuple(
        (live.snapshot, (Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": Bipolar(p, n)}}),), (SupervisionTarget(0, "NEW_RX", "y", (p - n) + 2 * min(p, n)), SupervisionTarget(0, "OLD_EXT", "v", p - n, is_old=True)))
        for p, n in st_pairs
    )
    ct_r3 = TaskContract("life_r3", "NEW_RX", "y", tuple(
        ContractCase(f"r3_{k}", (("A", 0),), (fr,), "NEW_RX", "y", (tgs[0].target_value,))
        for k, (_s, (fr,), tgs) in enumerate(ep_r3)
    ))
    o3 = brain.revise_and_commit(
        live, target_node="A", episodes=ep_r3, new_contract=ct_r3, receipt_uids=_issue_uid_seq(oracle, live, 101),
        budget=RevisionBudget(max_param=4, n_epochs=140, n_restarts=4), token_prefix="life_r3",
    )
    assert o3.status == "Committed" and o3.pullback_report is not None and o3.pullback_report.old_violations_per_epoch[-1] == 0

    # Regime 4: Post-evolution continuous stream + second equal-pole stress shift keeps delayed old packets and new task exact!
    live.step_live(Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": Bipolar(5, 2)}}))
    sr4 = live.step_live(Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": Bipolar(2, 0)}}))
    dm4 = {(d.receiver_id, d.slot_name): d.value for d in sr4.deliveries}
    assert dm4[("OLD_RX", "v")] == 3  # Previous tick net(Bipolar(5,2)) = 3 delivered on delay=1!
    assert dm4[("OLD_EXT", "v")] == 2
    assert dm4[("NEW_RX", "y")] == 2


def test_clunity_min_audit_p0_gates_drain_handoff_and_confluence() -> None:
    """Covers every P0 audit counterexample: old-contract tamper, stale receipt, drain delivery, tick-4 handoff, confluent overload & confluent bipolar backprop, missing-delivery precision reject."""
    from clunity_min import Proposal, check_and_commit
    from clunity_min.kernel import _eval_exact_graph

    oracle = OracleAuthority("p0_audit")

    # 1. Immutable old contract content digest (same contract_id & ncases, altered expected_seq and flipped immutable_old=False) + stale previous-tick receipt
    g_imm = Graph(
        1,
        (Node("A", 1, 4, 0, ("STEP",), (), (Bipolar(1, 0),), ((),), (PortReadout("out"),)),),
        (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),),
        (Receiver("OUT", {"out": (-64, 64)}),),
    )
    old_ct = TaskContract("imm_1", "OUT", "out", (ContractCase("c0", (("A", 0),), (Frame(),), "OUT", "out", (1,)),), immutable_old=True)
    live1 = LiveSystem(g_imm, make_snapshot(g_imm), oracle, old_contracts=(old_ct,))
    r_prev = oracle.issue(uid="stale_r", version=1, tick_idx=0, live_step_seq=0, source_id="E", receiver_id="OUT", slot_name="out", observed_value=1)
    live1.registered_receipts["stale_r"] = r_prev
    live1.step_live(Frame())
    uids_fresh = _issue_uid_seq(oracle, live1, 500)
    cand2 = g_imm.replace_node(Node("A", 1, 4, 0, ("STEP",), (), (Bipolar(2, 0),), ((),), (PortReadout("out"),)))
    # Stale receipt check
    p_stale = Proposal("ps", 1, "tok_s", cand2, (("A", None),), (old_ct,), (), ("stale_r",), (("A", ((0, 0),)),), "param_patch")
    assert check_and_commit(live1, p_stale).status == "Stale"
    # Tampered expected_seq=(2,) + immutable_old=False with same contract_id
    tampered_ct = TaskContract("imm_1", "OUT", "out", (ContractCase("c0", (("A", 0),), (Frame(),), "OUT", "out", (2,)),), immutable_old=False)
    p_tamp = Proposal("pt", 1, "tok_t", cand2, (("A", None),), (tampered_ct,), (), uids_fresh, (("A", ((0, 0),)),), "param_patch")
    res_tamp = check_and_commit(live1, p_tamp)
    assert res_tamp.status == "Rejected" and "IMMUTABLE_CONTRACT_TAMPERED" in res_tamp.reason

    # 2. Removed-channel delay=1 draining delivery of value=7 AND reject when destination missing
    g_dr = Graph(
        1,
        (Node("A", 1, 4, 0, ("STEP",), (), (Bipolar(7, 0),), ((),), (PortReadout("out"),)),),
        (Channel("ch_rm", "A", "out", "OUT", "out", delay=1, dest_is_external=True),),
        (Receiver("OUT", {"out": (-64, 64)}),),
    )
    live_dr = LiveSystem(g_dr, make_snapshot(g_dr), oracle)
    live_dr.step_live(Frame())  # Latches 7 into ch_rm arriving at tick=1
    assert len(live_dr.snapshot.buffers) == 1 and live_dr.snapshot.buffers[0].value == 7
    cand_no_ch = Graph(2, g_dr.nodes, (), g_dr.receivers)
    res_dr = check_and_commit(live_dr, Proposal("p_dr", 1, "tok_dr", cand_no_ch, (("A", None),), (), (), _issue_uid_seq(oracle, live_dr, 501), (("A", ((0, 0),)),), "rewire"))
    assert res_dr.status == "Committed"
    sr_dr = live_dr.step_live(Frame())
    assert sr_dr.slot_deliveries[("OUT", "out")] == 7
    # Dropping destination receiver MUST reject!
    live_dr2 = LiveSystem(g_dr, make_snapshot(g_dr), oracle)
    live_dr2.step_live(Frame())
    cand_no_rx = Graph(2, g_dr.nodes, (), ())
    res_drop = check_and_commit(live_dr2, Proposal("p_d2", 1, "tok_d2", cand_no_rx, (("A", None),), (), (), _issue_uid_seq(oracle, live_dr2, 502), (("A", ((0, 0),)),), "rewire"))
    assert res_drop.status == "Rejected" and "DROPPED_INFLIGHT_DEST" in res_drop.reason

    # 3. Tick-4 diverging hot handoff MUST be rejected (previous fixed 3-depth BFS missed this!)
    # Chain 0 -> 1 -> 2 -> 3(0) vs 4 -> 5 -> 6 -> 7(9)
    trans_div = ((0, "STEP", (), 1), (1, "STEP", (), 2), (2, "STEP", (), 3), (3, "STEP", (), 3),
                 (4, "STEP", (), 5), (5, "STEP", (), 6), (6, "STEP", (), 7), (7, "STEP", (), 7))
    biases_div = (Bipolar(0, 0), Bipolar(0, 0), Bipolar(0, 0), Bipolar(0, 0), Bipolar(0, 0), Bipolar(0, 0), Bipolar(0, 0), Bipolar(9, 0))
    g_div = Graph(1, (Node("A", 8, 8, 0, ("STEP",), (), biases_div, tuple(() for _ in range(8)), (PortReadout("out"),), (), trans_div),),
                  (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-64, 64)}),))
    live_div = LiveSystem(g_div, make_snapshot(g_div), oracle)
    live_div.compatible_buckets = {"A": (0, 4)}
    res_div = check_and_commit(live_div, Proposal("p_div", 1, "tok_div", g_div.replace_node(g_div.node("A"), 2), (("A", None),), (), (), _issue_uid_seq(oracle, live_div, 503), (("A", ((0, 0), (4, 4))),), "q"))
    assert res_div.status == "Rejected" and res_div.reason == "GATE3_AMBIGUOUS_HANDOFF"
    # True bisimilar pair (0 and 4 both loop identically with output 5) MUST commit!
    trans_bis = ((0, "STEP", (), 0), (4, "STEP", (), 4))
    g_bis = Graph(1, (Node("A", 8, 8, 0, ("STEP",), (), tuple(Bipolar(5, 0) for _ in range(8)), tuple(() for _ in range(8)), (PortReadout("out"),), (), trans_bis),),
                  (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-64, 64)}),))
    live_bis = LiveSystem(g_bis, make_snapshot(g_bis), oracle)
    live_bis.compatible_buckets = {"A": (0, 4)}
    assert check_and_commit(live_bis, Proposal("p_bis", 1, "tok_bis", g_bis.replace_node(g_bis.node("A"), 2), (("A", None),), (), (), _issue_uid_seq(oracle, live_bis, 504), (("A", ((0, 0), (4, 4))),), "q")).status == "Committed"

    # 4. Confluent overload (1 + 1 = 2 > cap 1) MUST fail Gate 4 + confluent bipolar (2,1)+(3,2)=(5,3) zero residual & gradient
    g_ov = Graph(
        1,
        (Node("A", 1, 4, 0, ("STEP",), (), (Bipolar(1, 0),), ((),), (PortReadout("o1"), PortReadout("o2"))),),
        (Channel("c1", "A", "o1", "OUT", "s", dest_is_external=True), Channel("c2", "A", "o2", "OUT", "s", dest_is_external=True)),
        (Receiver("OUT", {"s": (-1, 1)}),),
    )
    sr_ov = step_graph(g_ov, make_snapshot(g_ov), Frame())
    assert sr_ov.slot_deliveries[("OUT", "s")] == 2 and ("OUT", "s") in sr_ov.receiver_overloads
    live_ov = LiveSystem(g_ov, make_snapshot(g_ov), oracle)
    res_ov = check_and_commit(live_ov, Proposal("p_ov", 1, "tok_ov", g_ov.replace_node(g_ov.node("A"), 2), (("A", None),), (), (), _issue_uid_seq(oracle, live_ov, 505), (("A", ((0, 0),)),), "p"))
    assert res_ov.status == "Rejected" and "GATE4_RECEIVER_OVERLOAD" in res_ov.reason

    g_bip = Graph(
        1,
        (
            Node("N1", 1, 4, 0, ("STEP",), (), (Bipolar(2, 1),), ((),), (PortReadout("o", "bipolar"),)),
            Node("N2", 1, 4, 0, ("STEP",), (), (Bipolar(3, 2),), ((),), (PortReadout("o", "bipolar"),)),
        ),
        (Channel("c1", "N1", "o", "OUT", "s", dest_is_external=True), Channel("c2", "N2", "o", "OUT", "s", dest_is_external=True)),
        (Receiver("OUT", {"s": (-64, 64)}),),
    )
    ep_bip = (make_snapshot(g_bip), (Frame(),), (SupervisionTarget(0, "OUT", "s", Bipolar(5, 3)),))
    assert _eval_exact_graph(g_bip, (ep_bip,))[1] == 0
    gb_b, _, _, loss_b, _ = _forward_backward_compiled(
        _compile_episodes(g_bip, (ep_bip,)), g_bip, {"N1", "N2"},
        {("N1", 0): [2 * SCALE, 1 * SCALE], ("N2", 0): [3 * SCALE, 2 * SCALE]}, {}, {},
        w_caps={"N1": 8, "N2": 8}, b_caps={"N1": 8, "N2": 8},
    )
    assert loss_b == 0 and gb_b[("N1", 0)] == [0, 0] and gb_b[("N2", 0)] == [0, 0]

    # 5. Precision contract missing delivery MUST be rejected (not scored as 0!)
    g_miss = Graph(1, (Node("A", 1, 4, 0, ("STEP",), (), (Bipolar(1, 0),), ((),), (PortReadout("out"),)),), (), (Receiver("OUT", {"out": (-64, 64)}),))
    live_m = LiveSystem(g_miss, make_snapshot(g_miss), oracle)
    prec_ct = TaskContract("p_miss", "OUT", "out", (ContractCase("m0", (("A", 0),), (Frame(),), "OUT", "out", (0,)),), rmse_cap=5)
    res_m = check_and_commit(live_m, Proposal("pm", 1, "tok_m", g_miss.replace_node(g_miss.node("A"), 2), (("A", None),), (), (prec_ct,), _issue_uid_seq(oracle, live_m, 506), (("A", ((0, 0),)),), "p"))
    assert res_m.status == "Rejected" and "MISSING_DELIVERY" in res_m.reason


def test_clunity_min_audit_p1_structure_order_depth10_and_ker_j_old() -> None:
    """Covers P1 audit counterexamples: alphabet-order invariance on 2x2 with 3 actions, depth-10 state discovery, unmatched live_prefix UNKNOWN, and exact ker(J_old) at zero old loss."""
    from clunity_min.structure import discover_product_and_mitosis, refine_quotient_suffix

    # 1. Order invariance: 2x2 system with ("L1", "L2", "R") vs ("R", "L1", "L2") where L1 toggles, L2 sets to 1, R toggles right
    def _prod_3act(seq: Tuple[str, ...]) -> int:
        lv, rv = 0, 0
        for a in seq:
            if a == "L1":
                lv ^= 1
            elif a == "L2":
                lv = 1
            elif a == "R":
                rv ^= 1
        return 10 * lv + rv
    g_2x2 = Graph(1, (Node("A", 1, 8, 0, ("L1", "L2", "R")),), (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-64, 64)}),))
    o_a = discover_product_and_mitosis(g_2x2, "A", ("L1", "L2", "R"), _prod_3act, capacity_limit=8, max_queries=320)
    o_b = discover_product_and_mitosis(g_2x2, "A", ("R", "L1", "L2"), _prod_3act, capacity_limit=8, max_queries=320)
    assert o_a.ok and o_b.ok and o_a.edit_kind == "factor_in_node" == o_b.edit_kind

    # 2. Depth-10 state discovery (11-cycle single action)
    def _m11(seq: Tuple[str, ...]) -> int:
        return 1 if (len(seq) % 11) == 10 else 0
    g_m11 = Graph(1, (Node("A", 1, 14, 0, ("INC",)),), (Channel("co", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-16, 16)}),))
    qo11 = refine_quotient_suffix(g_m11, "A", ("INC",), _m11, max_buckets=14, max_queries=300)
    assert qo11.ok and qo11.num_states == 11 and qo11.max_depth_used >= 9

    # 3. Unmatched live_prefix MUST return UNKNOWN (not silent (0,0) migration)
    def _odd_m2x2(seq: Tuple[str, ...]) -> int:
        if seq == ("BAD",):
            return 99  # impossible signature under discovered 2x2 model
        return _prod_3act(seq)
    o_unm = discover_product_and_mitosis(g_2x2, "A", ("L1", "L2", "R"), _odd_m2x2, capacity_limit=8, max_queries=320, live_prefix=("BAD",))
    assert (not o_unm.ok) and o_unm.obstruction is not None and o_unm.obstruction.kind == "UNKNOWN" and "live_prefix_unmatched" in str(o_unm.obstruction.witness)

    # 4. General old contract ker(J_old) at ZERO initial old loss -> strictly 0 violations EVERY epoch!
    g_ker = Graph(
        1,
        (
            Node("H", 1, 4, 0, ("STEP",), (InputPort("x0", 0, 8), InputPort("x1", 0, 8)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(0, 0)),), (PortReadout("o_old", "scalar", 1, -1, 0, immutable_old=True),)),
            Node("A", 1, 4, 0, ("STEP",), (InputPort("xh", -64, 64, accepts_external=False), InputPort("x1", 0, 8)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(0, 0)),), (PortReadout("o_new", "scalar", 1, -1, 0),)),
        ),
        (
            Channel("ch_ha", "H", "o_old", "A", "xh"),
            Channel("co", "H", "o_old", "OLD_RX", "v", dest_is_external=True, immutable_old=True),
            Channel("cn", "A", "o_new", "NEW_RX", "v", dest_is_external=True),
        ),
        (Receiver("OLD_RX", {"v": (-256, 256)}), Receiver("NEW_RX", {"v": (-256, 256)})),
    )
    # Initial: H has w=(1,0) already satisfying y_old = x0 (0 loss at ep=0!), A learns xh + 3*x1 while H stays in ker(J_old) -> 0 old violations every epoch!
    s0 = make_snapshot(g_ker)
    ep_k = tuple(
        (s0, (Frame(external_inputs={"H": {"x0": x0, "x1": x1}, "A": {"x1": x1}}),), (SupervisionTarget(0, "OLD_RX", "v", x0, is_old=True), SupervisionTarget(0, "NEW_RX", "v", x0 + 3 * x1)))
        for x0, x1 in ((1, 0), (2, 1), (0, 2), (3, 1))
    )
    rep_k = run_pullback_revision(g_ker, ep_k, trainable_nodes=("H", "A"), max_param=6, n_epochs=60, n_restarts=1, learner_seed=1)
    assert rep_k.obstruction.kind == "NONE" and rep_k.train_exact_errors == 0
    assert len(rep_k.old_violations_per_epoch) >= 1 and all(v == 0 for v in rep_k.old_violations_per_epoch)


def _build_vwb_graph(v_init: int = 0, w_init: int = 0, old_init: int = 0) -> Graph:
    v_node = Node(
        "V",
        num_buckets=4,
        capacity_limit=4,
        init_bucket=v_init,
        actions=("ADV", "HOLD"),
        input_ports=(InputPort("x", 0, 8, optional=True),),
        bias=tuple(Bipolar(q, 0) for q in range(4)),
        weights=tuple((Bipolar(0, 0),) for _ in range(4)),
        outputs=(PortReadout("v_out", "scalar", 1, -1, 0, immutable_old=True),),
        transitions=tuple((q, a, (), (q + 1) % 4 if a == "ADV" else q) for q in range(4) for a in ("ADV", "HOLD")),
    )
    w_node = Node(
        "W",
        num_buckets=5,
        capacity_limit=5,
        init_bucket=w_init,
        actions=("STEP", "HOLD"),
        input_ports=(InputPort("v_in", 0, 8, accepts_external=False), InputPort("x_ext", 0, 8, optional=True), InputPort("p_in", 0, 16, optional=True)),
        bias=tuple(Bipolar(q, 0) for q in range(5)),
        weights=tuple((Bipolar(1, 0), Bipolar(0, 0), Bipolar(0, 0)) for _ in range(5)),
        outputs=(
            PortReadout("old_out", "scalar", 1, -1, 0, immutable_old=True),
            PortReadout("new_out", "scalar", 1, -1, 0, learnable=True),
        ),
        transitions=tuple((q, a, (), (q + 1) % 5 if a == "STEP" else q) for q in range(5) for a in ("STEP", "HOLD")),
    )
    chs = (
        Channel("ch_vw", "V", "v_out", "W", "v_in", delay=0),
        Channel("ch_wb_old", "W", "old_out", "B", "old_y", delay=1, dest_is_external=True, init_value=old_init, immutable_old=True),
        Channel("ch_wb_new", "W", "new_out", "B", "new_y", delay=0, dest_is_external=True),
    )
    return Graph(1, (v_node, w_node), chs, (Receiver("B", {"old_y": (-128, 128), "new_y": (-256, 256)}),))


def test_clunity_min_package_subgraph_vwb_midflight_local_repair_and_focus() -> None:
    """First acceptance chain: mid-flight V(4)->W(5)->B packaging preserves in-flight packet & 6-tick trace, supports U/W local repair, and discovers focus[U]."""
    from clunity_min import Proposal, bind_package_principal_port, check_and_commit

    g0 = _build_vwb_graph()
    oracle = OracleAuthority("pkg_vwb")
    old_cases = tuple(
        ContractCase(
            f"vw_{qv}_{qw}",
            (("V", qv), ("W", qw)),
            (
                Frame(actions={"V": "HOLD", "W": "HOLD"}, env_readings={"C1": {"val": 0}, "C2": {"val": 0}}),
                Frame(actions={"V": "HOLD", "W": "HOLD"}, env_readings={"C1": {"val": 0}, "C2": {"val": 0}}),
            ),
            "B",
            "old_y",
            (0, qv + qw),
        )
        for qv in range(4)
        for qw in range(5)
    )
    old_ct = TaskContract("old_vwb", "B", "old_y", old_cases, immutable_old=True)
    live_ref = LiveSystem(g0, make_snapshot(g0), oracle, old_contracts=(old_ct,))
    live_pkg = LiveSystem(g0, make_snapshot(g0), oracle, old_contracts=(old_ct,))
    warmup = (
        Frame(actions={"V": "ADV", "W": "STEP"}),
        Frame(actions={"V": "ADV", "W": "STEP"}),
    )
    for fr in warmup:
        live_ref.step_live(fr)
        live_pkg.step_live(fr)
    assert live_pkg.snapshot.bucket_map() == {"V": 2, "W": 2}
    assert live_pkg.snapshot.buffer_map()["ch_wb_old"].value == 2

    brain = UnifiedBrain()
    uids_pkg = _issue_uid_seq(oracle, live_pkg, 100)
    pkg_out = brain.package_subgraph(
        live_pkg,
        ("V", "W"),
        "U",
        uids_pkg,
        principal_port="p_in",
        principal_target=("W", "p_in"),
        candidate_principals=("C1", "C2"),
        contract_ids=("old_vwb",),
    )
    assert pkg_out.status == "Committed"
    assert live_pkg.snapshot.focus_map()["U"] is None
    assert live_pkg.graph.node("V").num_buckets == 4 and live_pkg.graph.node("W").num_buckets == 5

    # Exact 6-tick mid-flight equivalence (starting with ch_wb_old carrying 2 from pre-packaging state, testing both atomic and U / U/V / U/W addressing)
    trace_pairs = (
        (Frame(actions={"V": "ADV", "W": "STEP"}), Frame(actions={"V": "ADV", "W": "STEP"})),
        (Frame(actions={"V": "HOLD", "W": "STEP"}), Frame(actions={"U/V": "HOLD", "U/W": "STEP"})),
        (Frame(actions={"V": "ADV", "W": "HOLD"}), Frame(actions={"U": "HOLD", "U/V": "ADV"})),
        (Frame(actions={"V": "ADV", "W": "HOLD"}), Frame(actions={"V": "ADV", "W": "HOLD"})),
        (Frame(actions={"V": "HOLD", "W": "STEP"}), Frame(actions={"U/V": "HOLD", "U/W": "STEP"})),
        (Frame(actions={"V": "HOLD", "W": "HOLD"}), Frame(actions={"U": "HOLD"})),
    )
    for t, (fr_r, fr_p) in enumerate(trace_pairs):
        rr = live_ref.step_live(fr_r)
        rp = live_pkg.step_live(fr_p)
        if t == 0:
            assert rp.slot_deliveries[("B", "old_y")] == 2
        assert rp.slot_deliveries == rr.slot_deliveries
        assert rp.snapshot_next.buckets == rr.snapshot_next.buckets

    # Locally repair U/W new_out rule (2 * sum) while preserving V and zero violations on old_vwb
    s_cur = live_pkg.snapshot
    qv_cur, qw_cur = s_cur.bucket_map()["V"], s_cur.bucket_map()["W"]
    qv_alt = (qv_cur + 1) % 4
    s_alt = Snapshot(s_cur.version, s_cur.tick_idx, s_cur.live_step_seq, (("V", qv_alt), ("W", qw_cur)), s_cur.focus, s_cur.buffers, s_cur.draining)
    fr_hold = Frame(actions={"U": "HOLD"})
    ep_rep = (
        (s_cur, (fr_hold, fr_hold), (SupervisionTarget(0, "B", "new_y", 2 * (qv_cur + qw_cur)), SupervisionTarget(1, "B", "old_y", qv_cur + qw_cur, is_old=True))),
        (s_alt, (fr_hold, fr_hold), (SupervisionTarget(0, "B", "new_y", 2 * (qv_alt + qw_cur)), SupervisionTarget(1, "B", "old_y", qv_alt + qw_cur, is_old=True))),
    )
    ct_rep = TaskContract("rep_new", "B", "new_y", (ContractCase("rc0", s_cur.buckets, (fr_hold,), "B", "new_y", (2 * (qv_cur + qw_cur),), s_cur.focus),))
    uids_rep = _issue_uid_seq(oracle, live_pkg, 200)
    rep_out = brain.revise_and_commit(live_pkg, target_node="U/W", episodes=ep_rep, new_contract=ct_rep, receipt_uids=uids_rep, budget=RevisionBudget(max_param=4, n_epochs=100, n_restarts=2, learner_seed=1))
    assert rep_out.status == "Committed"
    assert live_pkg.graph.node("V") == g0.node("V")

    # Bad U/W edit tampering with old_out MUST be rejected by Gate 1 while U holds old_vwb
    bad_w = live_pkg.graph.node("W")
    tampered_w = Node(bad_w.node_id, bad_w.num_buckets, bad_w.capacity_limit, bad_w.init_bucket, bad_w.actions, bad_w.input_ports, bad_w.bias, bad_w.weights,
                      (PortReadout("old_out", "scalar", 2, -2, 0, immutable_old=True), bad_w.outputs[1]), bad_w.input_conds, bad_w.transitions, bad_w.factored_transition, bad_w.candidate_principals, bad_w.action_source)
    bad_prop = Proposal("bad_uw", live_pkg.graph.version, "tok_bad_uw", live_pkg.graph.replace_node(tampered_w), live_pkg.snapshot.focus, (), (), _issue_uid_seq(oracle, live_pkg, 250), (("V", ((live_pkg.snapshot.bucket_map()["V"], live_pkg.snapshot.bucket_map()["V"]),)), ("W", ((live_pkg.snapshot.bucket_map()["W"], live_pkg.snapshot.bucket_map()["W"]),))), "param_patch")
    assert check_and_commit(live_pkg, bad_prop).status == "Rejected"

    # Discover package-level principal focus["U"] = "C2" over decoy "C1" while rank-2 ker(J_old) keeps old_vwb zero-violation
    s2 = live_pkg.snapshot
    qv2, qw2 = s2.bucket_map()["V"], s2.bucket_map()["W"]
    qv2_alt = (qv2 + 1) % 4
    s2_alt = Snapshot(s2.version, s2.tick_idx, s2.live_step_seq, (("V", qv2_alt), ("W", qw2)), s2.focus, s2.buffers, s2.draining)
    fr_c0 = Frame(actions={"U": "HOLD"}, env_readings={"C1": {"val": 0}, "C2": {"val": 0}})
    ep_foc = tuple(
        (
            s2,
            (Frame(actions={"U": "HOLD"}, env_readings={"C1": {"val": 2}, "C2": {"val": cv}}),),
            (SupervisionTarget(0, "B", "new_y", 2 * (qv2 + qw2 + 3 * cv)),),
        )
        for cv in (1, 3)
    ) + (
        (s2, (fr_c0, fr_hold), (SupervisionTarget(1, "B", "old_y", qv2 + qw2, is_old=True),)),
        (s2_alt, (fr_c0, fr_hold), (SupervisionTarget(1, "B", "old_y", qv2_alt + qw2, is_old=True),)),
    )
    ct_foc = TaskContract(
        "foc_new",
        "B",
        "new_y",
        tuple(ContractCase(f"fc{i}", s2.buckets, (fr,), "B", "new_y", (tgs[0].target_value,), s2.focus) for i, (_s, (fr,), tgs) in enumerate(ep_foc[:2])),
    )
    uids_foc = _issue_uid_seq(oracle, live_pkg, 300)
    foc_out = brain.revise_and_commit(
        live_pkg,
        target_node="U",
        trainable_nodes=("U/W",),
        episodes=ep_foc,
        new_contract=ct_foc,
        receipt_uids=uids_foc,
        candidate_principals=("C1", "C2"),
        probe_principal_fn=lambda src, a, b: (2 * (3 * a), 2 * (3 * b)) if src == "C2" else (10, 10),
        budget=RevisionBudget(max_param=8, n_epochs=120, n_restarts=3, learner_seed=1),
    )
    assert foc_out.status == "Committed" and foc_out.edit_kind == "rewire_principal"
    assert live_pkg.snapshot.focus_map()["U"] == "C2"
    sr_post = live_pkg.step_live(Frame(actions={"U": "HOLD"}, env_readings={"C1": {"val": 2}, "C2": {"val": 4}}))
    assert sr_post.slot_deliveries[("B", "new_y")] == 2 * (qv2 + qw2 + 12)
    assert sr_post.slot_deliveries[("B", "old_y")] == qv2 + qw2


def test_clunity_min_package_recursive_cross_loop_and_redteam_gates() -> None:
    """Tests recursive U2=Package(U, Z), same-tick cross-boundary loop safety, and 5 packaging red-team gate attacks."""
    from clunity_min import PackageOutput, Proposal, check_and_commit, plan_package

    # 1. Recursive packaging U2 = Package(U, Z) mid-flight with old delay=1 packet + hierarchical local repair U2/U/W
    base = _build_vwb_graph()
    z_node = Node("Z", 3, 4, 0, ("STEP", "HOLD"), (InputPort("w_in", -16, 16, accepts_external=False),), (Bipolar(1, 0), Bipolar(2, 0), Bipolar(0, 0)), tuple((Bipolar(1, 0),) for _ in range(3)), (PortReadout("z_out", "scalar", 1, -1, 0, learnable=True),), transitions=tuple((q, a, (), (q + 1) % 3 if a == "STEP" else q) for q in range(3) for a in ("STEP", "HOLD")))
    chs = base.channels + (Channel("ch_wz", "W", "new_out", "Z", "w_in", delay=0), Channel("ch_zb", "Z", "z_out", "B", "z_y", delay=0, dest_is_external=True))
    g_vwz = Graph(1, base.nodes + (z_node,), chs, (Receiver("B", {"old_y": (-128, 128), "new_y": (-256, 256), "z_y": (-256, 256)}),))
    oracle = OracleAuthority("rec_pkg")
    old_ct = TaskContract("old_vwz", "B", "old_y", (ContractCase("oz", (("V", 1), ("W", 1), ("Z", 1)), (Frame(actions={"V": "HOLD", "W": "HOLD", "Z": "HOLD"}), Frame(actions={"V": "HOLD", "W": "HOLD", "Z": "HOLD"})), "B", "old_y", (0, 2)),), immutable_old=True)
    live_ref = LiveSystem(g_vwz, make_snapshot(g_vwz), oracle, old_contracts=(old_ct,))
    live_rec = LiveSystem(g_vwz, make_snapshot(g_vwz), oracle, old_contracts=(old_ct,))
    for fr in (Frame(actions={"V": "ADV", "W": "STEP", "Z": "STEP"}),):
        live_ref.step_live(fr); live_rec.step_live(fr)
    brain = UnifiedBrain()
    assert brain.package_subgraph(live_rec, ("V", "W"), "U", _issue_uid_seq(oracle, live_rec, 1)).status == "Committed"
    assert brain.package_subgraph(live_rec, ("U", "Z"), "U2", _issue_uid_seq(oracle, live_rec, 2)).status == "Committed"
    for fr_r, fr_p in (
        (Frame(actions={"V": "ADV", "W": "HOLD", "Z": "STEP"}), Frame(actions={"U2/U/V": "ADV", "U2/U/W": "HOLD", "U2/Z": "STEP"})),
        (Frame(actions={"V": "HOLD", "W": "HOLD", "Z": "HOLD"}), Frame(actions={"U2": "HOLD"})),
    ):
        assert live_rec.step_live(fr_p).slot_deliveries == live_ref.step_live(fr_r).slot_deliveries
    s_u2 = live_rec.snapshot
    bm = s_u2.bucket_map()
    assert brain.revise_and_commit(live_rec, target_node="U2/U/W", episodes=((s_u2, (Frame(actions={"U2": "HOLD"}),), (SupervisionTarget(0, "B", "new_y", 2 * (bm["V"] + bm["W"])),)),), new_contract=None, receipt_uids=_issue_uid_seq(oracle, live_rec, 3), budget=RevisionBudget(max_param=4, n_epochs=60, n_restarts=2)).status == "Committed"

    # 2. Same-tick cross-boundary loop V -> EXT_BRIDGE -> W (delay=0): closed=False with witness, yet commits and steps identically
    n_ext = Node("EXT", 1, 2, 0, ("STEP",), (InputPort("vin", -32, 32, accepts_external=False),), (Bipolar(1, 0),), ((Bipolar(1, 0),),), (PortReadout("eout"),))
    g_loop = Graph(1, base.nodes + (n_ext,), (Channel("c_ve", "V", "v_out", "EXT", "vin", delay=0), Channel("c_ew", "EXT", "eout", "W", "v_in", delay=0), Channel("c_wb", "W", "new_out", "B", "new_y", delay=0, dest_is_external=True)), (Receiver("B", {"new_y": (-128, 128)}),))
    live_lp = LiveSystem(g_loop, make_snapshot(g_loop), oracle)
    po_lp = plan_package(g_loop, live_lp.snapshot, ("V", "W"), "U_lp")
    assert po_lp.ok and (not po_lp.zero_tick_closed) and po_lp.boundary_loop_witness == ("V", "EXT", "W")
    assert brain.package_subgraph(live_lp, ("V", "W"), "U_lp", _issue_uid_seq(oracle, live_lp, 10)).status == "Committed"
    assert live_lp.step_live(Frame(actions={"V": "ADV", "W": "STEP"})).slot_deliveries == step_graph(g_loop, make_snapshot(g_loop), Frame(actions={"V": "ADV", "W": "STEP"})).slot_deliveries

    # 3. Red-team gates on edit_kind="package_subgraph" (5 attack vectors)
    live_rt = LiveSystem(base, make_snapshot(base), oracle)
    po_ok = plan_package(base, live_rt.snapshot, ("V", "W"), "U", principal_port="p_in", principal_target=("W", "p_in"), candidate_principals=("C1",))
    assert po_ok.ok and po_ok.candidate_graph is not None and po_ok.package is not None
    cg = po_ok.candidate_graph
    uid_rt = _issue_uid_seq(oracle, live_rt, 20)
    # A: hidden node bias edit
    bad_v = Node("V", 4, 4, 0, ("ADV", "HOLD"), (InputPort("x", 0, 8, optional=True),), (Bipolar(9, 0), Bipolar(1, 0), Bipolar(2, 0), Bipolar(3, 0)), tuple((Bipolar(0, 0),) for _ in range(4)), base.node("V").outputs, (), base.node("V").transitions)
    assert "GATE_PKG_NODE_MISMATCH" in check_and_commit(live_rt, Proposal("rtA", 1, "rtA", cg.replace_node(bad_v, new_version=2), po_ok.proposed_focus, (), (), uid_rt, (("V", ((0, 0),)), ("W", ((0, 0),))), "package_subgraph")).reason
    # B: hidden focus[U] pre-binding
    f_tamper = tuple((k, "C1" if k == "U" else v) for k, v in po_ok.proposed_focus)
    assert "GATE_PKG_FOCUS_DRIFT" in check_and_commit(live_rt, Proposal("rtB", 1, "rtB", cg, f_tamper, (), (), uid_rt, (("V", ((0, 0),)), ("W", ((0, 0),))), "package_subgraph")).reason
    # C: hidden output field rewire (U.new_out -> V.v_out instead of W.new_out)
    u_rewired = type(po_ok.package)("U", po_ok.package.members, po_ok.package.input_bindings, tuple(PackageOutput("new_out", "V", "v_out") if o.field_name == "new_out" else o for o in po_ok.package.output_bindings), po_ok.package.action_targets, po_ok.package.candidate_principals, po_ok.package.contract_ids)
    cg_c = Graph(2, cg.nodes, cg.channels, cg.receivers, (u_rewired,))
    assert "GATE_PKG_PLAN_MISMATCH" in check_and_commit(live_rt, Proposal("rtC", 1, "rtC", cg_c, po_ok.proposed_focus, (), (), uid_rt, (("V", ((0, 0),)), ("W", ((0, 0),))), "package_subgraph")).reason
    # D: non-identity state migration
    assert "GATE_PKG_STATE_DRIFT" in check_and_commit(live_rt, Proposal("rtD", 1, "rtD", cg, po_ok.proposed_focus, (), (), uid_rt, (("V", ((0, 1),)), ("W", ((0, 0),))), "package_subgraph")).reason
    # E: overlapping package stealing owned node V
    assert check_and_commit(live_rt, Proposal("rtE_ok", 1, "rtE_ok", cg, po_ok.proposed_focus, (), (), uid_rt, (("V", ((0, 0),)), ("W", ((0, 0),))), "package_subgraph")).status == "Committed"
    assert not plan_package(live_rt.graph, live_rt.snapshot, ("V",), "U_overlap").ok
    overlap_pkg = type(po_ok.package)("U_overlap", ("V",), (), (), ("V",), (), ())
    cg_ov = Graph(live_rt.graph.version + 1, live_rt.graph.nodes, live_rt.graph.channels, live_rt.graph.receivers, live_rt.graph.packages + (overlap_pkg,))
    f_ov = tuple(sorted(dict(live_rt.snapshot.focus_map(), U_overlap=None).items()))
    assert check_and_commit(live_rt, Proposal("rtE_bad", live_rt.graph.version, "rtE_bad", cg_ov, f_ov, (), (), _issue_uid_seq(oracle, live_rt, 21), (("V", ((2, 2),)), ("W", ((2, 2),))), "package_subgraph")).status == "Rejected"


def test_clunity_min_switching_stress_mitosis_judge_node_and_anti_ping_pong() -> None:
    """Verifies anti-ping-pong, switching-stress mitosis spawning homogeneous judge node (`A_SW` / `U_SW`) wired via `__FOCUS__`, upward packaging into `U_SYS`, and nonlinear `XOR2` regime judge."""
    from clunity_min import Proposal, check_and_commit, detect_same_visible_conflict, diagnose_and_rewire_principal

    oracle = OracleAuthority("dyn_plaw")
    g0 = Graph(
        1,
        (Node("A", 1, 4, 0, ("STEP",), (InputPort("ctx", 0, 2), InputPort("x", 0, 8), InputPort("p_in", 0, 16, optional=True)), (Bipolar(0, 0),), ((Bipolar(0, 0), Bipolar(1, 0), Bipolar(0, 0)),), (PortReadout("old_out", "scalar", 1, -1, 0, immutable_old=True), PortReadout("new_out", "scalar", 1, -1, 0, learnable=True)), candidate_principals=("B", "C")),),
        (
            Channel("ch_p", "__PRINCIPAL__", "val", "A", "p_in", delay=0, principal_bound=True, source_is_external=True),
            Channel("ch_old", "A", "old_out", "OUT_OLD", "v", delay=1, dest_is_external=True, init_value=0, immutable_old=True),
            Channel("ch_new", "A", "new_out", "OUT_NEW", "v", delay=0, dest_is_external=True),
        ),
        (Receiver("OUT_OLD", {"v": (-256, 256)}), Receiver("OUT_NEW", {"v": (-256, 256)})),
    )
    old_cases = tuple(
        ContractCase(f"oa_{ctx}_{xv}", (("A", 0),), (Frame(external_inputs={"A": {"ctx": ctx, "x": xv}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"A": {"ctx": ctx, "x": xv}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), "OUT_OLD", "v", (0, xv))
        for ctx in (0, 1)
        for xv in (1, 3)
    )
    old_ct = TaskContract("old_a", "OUT_OLD", "v", old_cases, immutable_old=True)

    # Part A: Anti-ping-pong checks + bipolar switching stress accumulation
    rw_noise = diagnose_and_rewire_principal(("B", "C"), lambda s, a, b: (10, 11) if s == "C" else (10, 10), noise_floor=2)
    assert (not rw_noise.ok) and rw_noise.obstruction is not None and rw_noise.obstruction.kind == "UNKNOWN"
    live_ap = LiveSystem(g0, make_snapshot(g0, focus={"A": "B"}), oracle, old_contracts=(old_ct,))
    assert live_ap.switching_stress("A") == Bipolar(0, 0)
    live_ap.step_live(Frame(external_inputs={"A": {"ctx": 0, "x": 4}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}))  # puts x=4 packet in-flight
    p_noise = Proposal("ap_noise", live_ap.graph.version, "tok_n", g0, (("A", "C"),), (), (), _issue_uid_seq(oracle, live_ap, 1), (("A", ((0, 0),)),), "rewire_principal", regime_sig=(0,), switch_witness={"source": "C", "delta": 1, "noise_floor": 2})
    assert "GATE_ANTIPINGPONG_NOISE_WOBBLE" in check_and_commit(live_ap, p_noise).reason

    p_bc0 = Proposal("ap_bc0", live_ap.graph.version, "tok_bc0", g0, (("A", "C"),), (), (), _issue_uid_seq(oracle, live_ap, 2), (("A", ((0, 0),)),), "rewire_principal", regime_sig=(0,), switch_witness={"source": "C", "delta": 8, "noise_floor": 2, "t": 1})
    assert check_and_commit(live_ap, p_bc0).status == "Committed"
    assert live_ap.switching_stress("A") == Bipolar(1, 0) and live_ap.switching_stress("A").stress == 0
    p_cb_bad = Proposal("ap_cb_bad", live_ap.graph.version, "tok_cb_bad", g0, (("A", "B"),), (), (), _issue_uid_seq(oracle, live_ap, 3), (("A", ((0, 0),)),), "rewire_principal", regime_sig=(0,), switch_witness=None)
    assert "GATE_ANTIPINGPONG_SAME_REGIME_NO_EVIDENCE" in check_and_commit(live_ap, p_cb_bad).reason

    p_cb1 = Proposal("ap_cb1", live_ap.graph.version, "tok_cb1", g0, (("A", "B"),), (), (), _issue_uid_seq(oracle, live_ap, 4), (("A", ((0, 0),)),), "rewire_principal", regime_sig=(1,), switch_witness={"source": "B", "delta": 8, "noise_floor": 2, "t": 2})
    assert check_and_commit(live_ap, p_cb1).status == "Committed"
    assert live_ap.switching_stress("A") == Bipolar(1, 1) and live_ap.switching_stress("A").stress == 1
    assert live_ap.snapshot.focus_map()["A"] == "B"
    assert live_ap.step_live(Frame(external_inputs={"A": {"ctx": 0, "x": 1}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})).slot_deliveries[("OUT_OLD", "v")] == 4

    # Part B: Switching-stress mitosis spawns homogeneous judge node A_SW (ctx=0 -> B, ctx=1 -> C), then packages (A_SW, A) -> U_SYS
    live_dyn = LiveSystem(g0, make_snapshot(g0, focus={"A": "B"}), oracle, old_contracts=(old_ct,))
    s0 = live_dyn.snapshot
    ep_dyn = (
        (s0, (Frame(external_inputs={"A": {"ctx": 0, "x": 1}}, env_readings={"B": {"val": 1}, "C": {"val": 2}}),), (SupervisionTarget(0, "OUT_NEW", "v", 3),)),
        (s0, (Frame(external_inputs={"A": {"ctx": 0, "x": 1}}, env_readings={"B": {"val": 3}, "C": {"val": 2}}),), (SupervisionTarget(0, "OUT_NEW", "v", 7),)),
        (s0, (Frame(external_inputs={"A": {"ctx": 1, "x": 2}}, env_readings={"B": {"val": 2}, "C": {"val": 1}}),), (SupervisionTarget(0, "OUT_NEW", "v", 4),)),
        (s0, (Frame(external_inputs={"A": {"ctx": 1, "x": 2}}, env_readings={"B": {"val": 2}, "C": {"val": 3}}),), (SupervisionTarget(0, "OUT_NEW", "v", 8),)),
        (s0, (Frame(external_inputs={"A": {"ctx": 0, "x": 2}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"A": {"ctx": 0, "x": 2}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), (SupervisionTarget(1, "OUT_OLD", "v", 2, is_old=True),)),
        (s0, (Frame(external_inputs={"A": {"ctx": 1, "x": 3}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"A": {"ctx": 1, "x": 3}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), (SupervisionTarget(1, "OUT_OLD", "v", 3, is_old=True),)),
        (s0, (Frame(external_inputs={"A": {"ctx": 0, "x": 4}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"A": {"ctx": 0, "x": 4}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), (SupervisionTarget(1, "OUT_OLD", "v", 4, is_old=True),)),
    )
    assert detect_same_visible_conflict(g0, ep_dyn, "A").kind == "SAME_VISIBLE_CONFLICT"
    ep_fixed_c = tuple((Snapshot(s.version, s.tick_idx, s.live_step_seq, s.buckets, (("A", "C"),), s.buffers, s.draining), frs, tgs) for s, frs, tgs in ep_dyn)
    assert detect_same_visible_conflict(g0, ep_fixed_c, "A").kind == "SAME_VISIBLE_CONFLICT"

    ct_dyn = TaskContract(
        "dyn_new",
        "OUT_NEW",
        "v",
        tuple(ContractCase(f"dc{i}", s0.buckets, (fr,), "OUT_NEW", "v", (tgs[0].target_value,), s0.focus) for i, (_s, (fr,), tgs) in enumerate(ep_dyn[:4])),
    )
    brain = UnifiedBrain()
    dyn_out = brain.revise_and_commit(
        live_dyn,
        target_node="A",
        episodes=ep_dyn,
        new_contract=ct_dyn,
        receipt_uids=_issue_uid_seq(oracle, live_dyn, 50),
        candidate_principals=("B", "C"),
        regime_ports=("ctx",),
        probe_regime_fn=lambda rk, src, a, b: ((2 * a, 2 * b) if ((rk == (0,) and src == "B") or (rk == (1,) and src == "C")) else (5, 5)),
        noise_floor=1,
        budget=RevisionBudget(max_param=8, n_epochs=100, n_restarts=2, learner_seed=1),
    )
    assert dyn_out.status == "Committed" and dyn_out.edit_kind == "mitosis_switch_judge"
    assert "A_SW" in live_dyn.graph.node_ids() and live_dyn.graph.node("A_SW").action_source == "A"
    assert any(c.source_id == "A_SW" and c.dest_id == "A" and c.dest_slot == "__FOCUS__" and c.delay == 0 for c in live_dyn.graph.channels)

    stream = ((0, 1, 2, 9), (1, 3, 9, 4), (0, 2, 5, 1), (1, 4, 1, 2), (0, 1, 3, 8), (1, 2, 7, 5))
    seen_foci: List[Optional[str]] = []
    for t, (ctx, x, b_v, c_v) in enumerate(stream):
        sr = live_dyn.step_live(Frame(external_inputs={"A": {"ctx": ctx, "x": x}}, env_readings={"B": {"val": b_v}, "C": {"val": c_v}}))
        seen_foci.append(sr.snapshot_next.focus_map()["A"])
        exp_new = x + 2 * (b_v if ctx == 0 else c_v)
        assert sr.slot_deliveries[("OUT_NEW", "v")] == exp_new
        if t > 0:
            p_prev = stream[t - 1][2] if stream[t - 1][0] == 0 else stream[t - 1][3]
            assert sr.slot_deliveries[("OUT_OLD", "v")] == stream[t - 1][1] + 2 * p_prev
    assert seen_foci == ["B", "C", "B", "C", "B", "C"]
    # Verify exact old_ct domain (B=0, C=0) preserves OUT_OLD == x after dynamic stream
    live_dyn.step_live(Frame(external_inputs={"A": {"ctx": 1, "x": 7}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}))
    sr_old = live_dyn.step_live(Frame(external_inputs={"A": {"ctx": 0, "x": 3}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}))
    assert sr_old.slot_deliveries[("OUT_OLD", "v")] == 7
    # Package (A_SW, A) upward into U_SYS with inherited external input sharing
    pkg_sys = brain.package_subgraph(live_dyn, ("A_SW", "A"), "U_SYS", _issue_uid_seq(oracle, live_dyn, 55), principal_port="p_in", principal_target=("A", "p_in"), candidate_principals=("B", "C"))
    assert pkg_sys.status == "Committed" and pkg_sys.edit_kind == "package_subgraph"
    sr_sys0 = live_dyn.step_live(Frame(external_inputs={"U_SYS": {"ctx": 1, "x": 4}}, env_readings={"B": {"val": 9}, "C": {"val": 5}}))
    assert sr_sys0.snapshot_next.focus_map()["A"] == "C" and sr_sys0.slot_deliveries[("OUT_NEW", "v")] == 14 and sr_sys0.slot_deliveries[("OUT_OLD", "v")] == 3
    sr_sys1 = live_dyn.step_live(Frame(external_inputs={"U_SYS": {"ctx": 0, "x": 2}}, env_readings={"B": {"val": 6}, "C": {"val": 9}}))
    assert sr_sys1.snapshot_next.focus_map()["A"] == "B" and sr_sys1.slot_deliveries[("OUT_NEW", "v")] == 14 and sr_sys1.slot_deliveries[("OUT_OLD", "v")] == 14

    # Part C: Nonlinear XOR2 regime judge node (`ctx0 ^ ctx1 == 0 -> B`, `1 -> C`)
    gx = Graph(
        1,
        (Node("AX", 1, 4, 0, ("STEP",), (InputPort("ctx0", 0, 2), InputPort("ctx1", 0, 2), InputPort("x", 0, 8), InputPort("p_in", 0, 16, optional=True)), (Bipolar(0, 0),), ((Bipolar(0, 0), Bipolar(0, 0), Bipolar(1, 0), Bipolar(0, 0)),), (PortReadout("old_out", "scalar", 1, -1, 0, immutable_old=True), PortReadout("new_out", "scalar", 1, -1, 0, learnable=True)), candidate_principals=("B", "C")),),
        (
            Channel("ch_px", "__PRINCIPAL__", "val", "AX", "p_in", delay=0, principal_bound=True, source_is_external=True),
            Channel("ch_ox", "AX", "old_out", "OUT_OLD", "v", delay=1, dest_is_external=True, init_value=0, immutable_old=True),
            Channel("ch_nx", "AX", "new_out", "OUT_NEW", "v", delay=0, dest_is_external=True),
        ),
        (Receiver("OUT_OLD", {"v": (-256, 256)}), Receiver("OUT_NEW", {"v": (-256, 256)})),
    )
    old_x = TaskContract(
        "old_ax",
        "OUT_OLD",
        "v",
        tuple(
            ContractCase(f"oax_{c0}_{c1}_{xv}", (("AX", 0),), (Frame(external_inputs={"AX": {"ctx0": c0, "ctx1": c1, "x": xv}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"AX": {"ctx0": c0, "ctx1": c1, "x": xv}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), "OUT_OLD", "v", (0, xv))
            for c0 in (0, 1)
            for c1 in (0, 1)
            for xv in (1, 3)
        ),
        immutable_old=True,
    )
    live_xor = LiveSystem(gx, make_snapshot(gx, focus={"AX": "B"}), oracle, old_contracts=(old_x,))
    sx = live_xor.snapshot
    ep_xor = tuple(
        (
            sx,
            (Frame(external_inputs={"AX": {"ctx0": c0, "ctx1": c1, "x": 1 + c0}}, env_readings={"B": {"val": pv if (c0 ^ c1) == 0 else 2}, "C": {"val": pv if (c0 ^ c1) == 1 else 2}}),),
            (SupervisionTarget(0, "OUT_NEW", "v", (1 + c0) + 2 * pv),),
        )
        for c0 in (0, 1)
        for c1 in (0, 1)
        for pv in (1, 3)
    ) + (
        (sx, (Frame(external_inputs={"AX": {"ctx0": 0, "ctx1": 0, "x": 2}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"AX": {"ctx0": 0, "ctx1": 0, "x": 2}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), (SupervisionTarget(1, "OUT_OLD", "v", 2, is_old=True),)),
        (sx, (Frame(external_inputs={"AX": {"ctx0": 1, "ctx1": 0, "x": 3}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"AX": {"ctx0": 1, "ctx1": 0, "x": 3}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), (SupervisionTarget(1, "OUT_OLD", "v", 3, is_old=True),)),
        (sx, (Frame(external_inputs={"AX": {"ctx0": 0, "ctx1": 1, "x": 4}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"AX": {"ctx0": 0, "ctx1": 1, "x": 4}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), (SupervisionTarget(1, "OUT_OLD", "v", 4, is_old=True),)),
        (sx, (Frame(external_inputs={"AX": {"ctx0": 1, "ctx1": 1, "x": 2}}, env_readings={"B": {"val": 0}, "C": {"val": 0}}), Frame(external_inputs={"AX": {"ctx0": 1, "ctx1": 1, "x": 2}}, env_readings={"B": {"val": 0}, "C": {"val": 0}})), (SupervisionTarget(1, "OUT_OLD", "v", 2, is_old=True),)),
    )
    xor_out = brain.revise_and_commit(
        live_xor,
        target_node="AX",
        episodes=ep_xor,
        new_contract=None,
        receipt_uids=_issue_uid_seq(oracle, live_xor, 58),
        candidate_principals=("B", "C"),
        regime_ports=("ctx0", "ctx1"),
        probe_regime_fn=lambda rk, src, a, b: ((2 * a, 2 * b) if (((rk[0] ^ rk[1]) == 0 and src == "B") or ((rk[0] ^ rk[1]) == 1 and src == "C")) else (5, 5)),
        noise_floor=1,
        budget=RevisionBudget(max_param=8, n_epochs=140, n_restarts=4, learner_seed=1),
    )
    assert xor_out.status == "Committed" and xor_out.edit_kind == "mitosis_switch_judge" and "AX_SW" in live_xor.graph.node_ids()
    xor_foci = []
    for c0, c1, bv, cv in ((0, 0, 5, 9), (0, 1, 9, 4), (1, 0, 8, 6), (1, 1, 3, 7)):
        srx = live_xor.step_live(Frame(external_inputs={"AX": {"ctx0": c0, "ctx1": c1, "x": 2}}, env_readings={"B": {"val": bv}, "C": {"val": cv}}))
        xor_foci.append(srx.snapshot_next.focus_map()["AX"])
        assert srx.slot_deliveries[("OUT_NEW", "v")] == 2 + 2 * (bv if (c0 ^ c1) == 0 else cv)
    assert xor_foci == ["B", "C", "C", "B"]

    # Part D: Switching-stress mitosis on recursive Package U = Package(V, W) spawns member U_SW wired to U.__FOCUS__
    g_p0 = _build_vwb_graph()
    live_pu = LiveSystem(g_p0, make_snapshot(g_p0), oracle)
    assert brain.package_subgraph(live_pu, ("V", "W"), "U", _issue_uid_seq(oracle, live_pu, 60), principal_port="p_in", principal_target=("W", "p_in"), candidate_principals=("C1", "C2")).status == "Committed"
    su = live_pu.snapshot
    ep_pu = (
        (su, (Frame(actions={"U": "HOLD"}, external_inputs={"U": {"x_ext": 0}}, env_readings={"C1": {"val": 1}, "C2": {"val": 2}}),), (SupervisionTarget(0, "B", "new_y", 2),)),
        (su, (Frame(actions={"U": "HOLD"}, external_inputs={"U": {"x_ext": 0}}, env_readings={"C1": {"val": 3}, "C2": {"val": 2}}),), (SupervisionTarget(0, "B", "new_y", 6),)),
        (su, (Frame(actions={"U": "HOLD"}, external_inputs={"U": {"x_ext": 1}}, env_readings={"C1": {"val": 2}, "C2": {"val": 1}}),), (SupervisionTarget(0, "B", "new_y", 2),)),
        (su, (Frame(actions={"U": "HOLD"}, external_inputs={"U": {"x_ext": 1}}, env_readings={"C1": {"val": 2}, "C2": {"val": 3}}),), (SupervisionTarget(0, "B", "new_y", 6),)),
    )
    pu_out = brain.revise_and_commit(
        live_pu,
        target_node="U",
        trainable_nodes=("U/W",),
        episodes=ep_pu,
        new_contract=None,
        receipt_uids=_issue_uid_seq(oracle, live_pu, 61),
        candidate_principals=("C1", "C2"),
        regime_ports=("x_ext",),
        probe_regime_fn=lambda rk, src, a, b: ((2 * a, 2 * b) if ((rk == (0,) and src == "C1") or (rk == (1,) and src == "C2")) else (5, 5)),
        noise_floor=1,
        budget=RevisionBudget(max_param=8, n_epochs=100, n_restarts=2, learner_seed=1),
    )
    assert pu_out.status == "Committed" and pu_out.edit_kind == "mitosis_switch_judge"
    assert "U_SW" in live_pu.graph.node_ids() and "U_SW" in live_pu.graph.package("U").members
    assert any(c.source_id == "U_SW" and c.dest_id == "U" and c.dest_slot == "__FOCUS__" and c.delay == 0 for c in live_pu.graph.channels)
    u_foci: List[Optional[str]] = []
    for ctx_v, c1v, c2v in ((0, 2, 9), (1, 9, 4), (0, 3, 7), (1, 8, 5)):
        sr_u = live_pu.step_live(Frame(actions={"U": "HOLD"}, external_inputs={"U": {"x_ext": ctx_v}}, env_readings={"C1": {"val": c1v}, "C2": {"val": c2v}}))
        u_foci.append(sr_u.snapshot_next.focus_map()["U"])
        assert sr_u.slot_deliveries[("B", "new_y")] == 2 * (c1v if ctx_v == 0 else c2v)
    assert u_foci == ["C1", "C2", "C1", "C2"] and live_pu.graph.node("V").num_buckets == 4 and live_pu.graph.node("W").num_buckets == 5
