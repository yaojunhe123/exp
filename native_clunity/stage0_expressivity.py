"""Stage 0: Non-Learning Mathematical Representation & Fan-Out Stress Benchmark.

Proves CLUnity's frozen 5-primitive representation capacity and `deg^+ <= 1` structural costs
via genuine `step_node`, `step_graph`, and Gate 4 verification BEFORE running any learning:
  1. Signed Bipolar MAC equivalence (`(a, b) ⊗ (p, n)` + `+` vs exact integer Σ w_i x_i + b_0).
  2. Native ReLU (`P - τ`) and Abs (`P + N - 2τ`) from internal stress `τ = min(P, N)`.
  3. Native single-node 1-bucket `XOR_2` (`|x_1 - x_2|`) exact `4/4`.
  4. `XOR_3` single-node impossibility proof over frozen R1 search space + 4-node `deg^+ <= 1`
     ReLU decomposition (`s - 2*ReLU(s-1) + 2*ReLU(s-2)`) with explicit injection count (`9` vs `3`).
  5. Real Fan-Out Stress Test comparing standard MLPs vs single-tick `deg^+ <= 1` CLUnity DAGs:
     - 2-layer single-output (`3 -> 3`),
     - 2-layer multi-output shared-feature (`4 -> 6`),
     - 3-layer multi-output shared-feature (`6 -> 14`, exposing exact exponential tree replication cost).
  6. Finite-state transitions + quotient (`/~`) and direct product (`×`) behavioral equivalence.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from clunity_ref_v1.commit_engine import _verify_gate4_joint_structure_and_envelopes
from clunity_ref_v1.compiler import (
    ConcreteMachineSpec,
    compile_behavioral_quotient,
    compile_factor_rule_table,
    discover_product_factors_certified,
)
from clunity_ref_v1.runtime import step_graph, step_node
from clunity_ref_v1.types_and_algebra import (
    BIPOLAR_ZERO,
    Binding,
    Bipolar,
    ExternalFrame,
    FactoredTransitionProgram,
    FieldRoute,
    GraphProgram,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    ResourceLedger,
    TransitionEntry,
    make_initial_snapshot,
)


def _signed_bipolar(val: int) -> Bipolar:
    return Bipolar(val, 0) if val >= 0 else Bipolar(0, -val)


def _node_const_prog(
    pid: str,
    ports: Tuple[PortSpec, ...],
    bias_val: int,
    weight_vals: Sequence[int],
    readout_rule: ProjectionRule,
) -> NodeProgram:
    return NodeProgram(
        program_id=pid,
        version=1,
        num_buckets=1,
        capacity_limit=1,
        init_bucket=0,
        actions=("STEP",),
        input_ports=ports,
        bias=(_signed_bipolar(bias_val),),
        weights=(tuple(_signed_bipolar(w) for w in weight_vals),),
        input_conds=(),
        transitions=(TransitionEntry(0, "STEP", (), 0),),
        output_fields=(readout_rule,),
    )


def _make_relu_node_prog(
    pid: str,
    in_port_names: Sequence[str],
    bias_val: int,
    weight_vals: Sequence[int],
    *,
    in_min: int = -4,
    in_max: int = 4,
) -> NodeProgram:
    ports = tuple(PortSpec(name, "scalar", min_val=in_min, max_val=in_max, bit_width=16) for name in in_port_names)
    return _node_const_prog(
        pid,
        ports,
        bias_val,
        weight_vals,
        ProjectionRule("out", "relu_pos", result_kind="scalar", bit_width=16),
    )


def verify_stage0_signed_mac() -> Dict[str, Any]:
    """1. Exact equivalence of bipolar `(a,b)⊗(p,n)` + `+` with signed integer Σ w_i x_i + b across [-3,3]^3."""
    ports = tuple(PortSpec(f"x{i}", "scalar", min_val=-3, max_val=3, bit_width=8) for i in range(3))
    weights = (-2, 3, -1)
    bias_val = 2
    prog = _node_const_prog(
        "mac3",
        ports,
        bias_val,
        weights,
        ProjectionRule("out", "net", result_kind="scalar", bit_width=16),
    )
    binding = Binding("A", "OUT", "main", (FieldRoute("out", "out"),), delay=0)
    checked = 0
    matched = 0
    for x0, x1, x2 in itertools.product(range(-3, 4), repeat=3):
        checked += 1
        res = step_node(prog, binding, 0, "STEP", {"x0": x0, "x1": x1, "x2": x2})
        got = int(res.optional_message.field_dict()["out"])  # type: ignore[union-attr]
        expected = bias_val + weights[0] * x0 + weights[1] * x1 + weights[2] * x2
        if got == expected and res.poles.net == expected:
            matched += 1
    assert matched == checked == 343
    return {"checked": checked, "exact": 1 if matched == checked else 0, "matched": matched}


def verify_stage0_relu_and_abs_from_stress() -> Dict[str, Any]:
    """2. Verifies `relu_pos == P - τ == max(0, P-N)` and `abs_net == P + N - 2τ == |P-N|` over [0,12]^2."""
    checked = 0
    relu_ok = 0
    abs_ok = 0
    relu_rule = ProjectionRule("r", "relu_pos", result_kind="scalar", bit_width=16)
    abs_rule = ProjectionRule("a", "abs_net", result_kind="scalar", bit_width=16)
    for p in range(13):
        for n in range(13):
            checked += 1
            z = Bipolar(p, n)
            tau = z.stress
            assert tau == min(p, n)
            r_val = relu_rule.evaluate(z)
            a_val = abs_rule.evaluate(z)
            assert r_val == p - tau
            assert a_val == p + n - 2 * tau
            if r_val == max(0, p - n):
                relu_ok += 1
            if a_val == abs(p - n):
                abs_ok += 1
    assert relu_ok == checked == 169 and abs_ok == checked == 169
    return {"abs_exact": 1, "checked": checked, "relu_exact": 1}


def verify_stage0_xor2_single_node() -> Dict[str, Any]:
    """3. Single 1-bucket CLUnity node computes XOR_2 via `(1,0)⊗x1 + (-1,0)⊗x2` + `abs_net` (`|x1-x2|`)."""
    ports = (
        PortSpec("x0", "scalar", min_val=0, max_val=1, bit_width=2),
        PortSpec("x1", "scalar", min_val=0, max_val=1, bit_width=2),
    )
    prog = _node_const_prog(
        "xor2_single",
        ports,
        0,
        (1, -1),
        ProjectionRule("out", "abs_net", result_kind="scalar", bit_width=4),
    )
    gp = GraphProgram(
        1,
        1,
        (prog,),
        (("N0", "xor2_single"),),
        (("N0", Binding("N0", "OUT", "main", (FieldRoute("out", "out"),), delay=0)),),
        (ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=0, max_val=1, bit_width=4),)),),
    )
    ledger = ResourceLedger()
    ok_g4, msg_g4 = _verify_gate4_joint_structure_and_envelopes(gp, ledger)
    assert ok_g4, msg_g4

    correct = 0
    for x0, x1 in itertools.product((0, 1), repeat=2):
        res = step_graph(gp, make_initial_snapshot(gp), ExternalFrame({"*": "STEP"}, {"N0": {"x0": x0, "x1": x1}}))
        got = int(res.receiver_observations[0].slot_dict()["out"])
        if got == (x0 ^ x1):
            correct += 1
    assert correct == 4
    return {"buckets": 1, "correct": correct, "nodes": 1, "total": 4}


def verify_stage0_xor3_impossibility_and_multinode() -> Dict[str, Any]:
    """4. Proves XOR_3 impossible for single node over frozen R1 space, then exact 4-node `deg^+<=1` DAG."""
    # Single-node impossibility witness over frozen R1 bounds w in [-4,4]^3, b in [-8,8], all 5 readout ops
    inputs = list(itertools.product((0, 1), repeat=3))
    targets = [x0 ^ x1 ^ x2 for x0, x1, x2 in inputs]
    single_node_found = False
    for w0 in range(-4, 5):
        for w1 in range(-4, 5):
            for w2 in range(-4, 5):
                # Compute (P, N) vectors for the 8 inputs given fixed weights and loop bias b in [-8, 8]
                # Precompute non-bias contribution per input
                pn_base: List[Tuple[int, int]] = []
                for x0, x1, x2 in inputs:
                    p = (w0 if w0 > 0 and x0 else 0) + (w1 if w1 > 0 and x1 else 0) + (w2 if w2 > 0 and x2 else 0)
                    n = (-w0 if w0 < 0 and x0 else 0) + (-w1 if w1 < 0 and x1 else 0) + (-w2 if w2 < 0 and x2 else 0)
                    pn_base.append((p, n))
                for b in range(-8, 9):
                    bp = b if b > 0 else 0
                    bn = -b if b < 0 else 0
                    nets = [p + bp - (n + bn) for p, n in pn_base]
                    stresses = [min(p + bp, n + bn) for p, n in pn_base]
                    relus = [p + bp - tau for (p, _n), tau in zip(pn_base, stresses)]
                    abss = [p + bp + n + bn - 2 * tau for (p, n), tau in zip(pn_base, stresses)]
                    if nets == targets or stresses == targets or relus == targets or abss == targets:
                        single_node_found = True
                        break
                    for th in range(-8, 9):
                        if [1 if v >= th else 0 for v in nets] == targets:
                            single_node_found = True
                            break
                    if single_node_found:
                        break
                if single_node_found:
                    break
            if single_node_found:
                break
        if single_node_found:
            break
    assert not single_node_found

    # Exact 4-node `deg^+ <= 1` ReLU construction:
    # H0 = s, H1 = ReLU(s - 1), H2 = ReLU(s - 2), Y = H0 - 2*H1 + 2*H2
    in_ports3 = tuple(PortSpec(f"x{i}", "scalar", min_val=0, max_val=1, bit_width=4) for i in range(3))
    p_h0 = _make_relu_node_prog("p_h0", ("x0", "x1", "x2"), 0, (1, 1, 1))
    p_h1 = _make_relu_node_prog("p_h1", ("x0", "x1", "x2"), -1, (1, 1, 1))
    p_h2 = _make_relu_node_prog("p_h2", ("x0", "x1", "x2"), -2, (1, 1, 1))
    y_ports = (
        PortSpec("h0", "scalar", min_val=0, max_val=100, bit_width=16),
        PortSpec("h1", "scalar", min_val=0, max_val=100, bit_width=16),
        PortSpec("h2", "scalar", min_val=0, max_val=100, bit_width=16),
    )
    p_y = _node_const_prog("p_y", y_ports, 0, (1, -2, 2), ProjectionRule("out", "net", result_kind="scalar", bit_width=16))

    gp = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(p_h0, p_h1, p_h2, p_y),
        node_to_program=(("H0", "p_h0"), ("H1", "p_h1"), ("H2", "p_h2"), ("Y", "p_y")),
        bindings=(
            ("H0", Binding("H0", "Y", "in", (FieldRoute("out", "h0"),), delay=0)),
            ("H1", Binding("H1", "Y", "in", (FieldRoute("out", "h1"),), delay=0)),
            ("H2", Binding("H2", "Y", "in", (FieldRoute("out", "h2"),), delay=0)),
            ("Y", Binding("Y", "OUT", "main", (FieldRoute("out", "out"),), delay=0)),
        ),
        receivers=(ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=0, max_val=1, bit_width=16),)),),
    )
    ledger = ResourceLedger()
    ok_g4, msg_g4 = _verify_gate4_joint_structure_and_envelopes(gp, ledger)
    assert ok_g4, msg_g4

    snap = make_initial_snapshot(gp)
    correct = 0
    for x0, x1, x2 in inputs:
        ext = {
            "H0": {"x0": x0, "x1": x1, "x2": x2},
            "H1": {"x0": x0, "x1": x1, "x2": x2},
            "H2": {"x0": x0, "x1": x1, "x2": x2},
        }
        res = step_graph(gp, snap, ExternalFrame({"*": "STEP"}, ext))
        got = int(res.receiver_observations[0].slot_dict()["out"])
        if got == (x0 ^ x1 ^ x2):
            correct += 1
    assert correct == 8
    return {
        "correct": correct,
        "external_input_injections": 9,
        "nodes": 4,
        "shared_mlp_input_reads": 3,
        "single_node_impossible_over_r1_space": 1,
        "total": 8,
    }


def _eval_std_mlp_2layer(x0: int, x1: int, h_specs: Sequence[Tuple[int, int, int]], out_specs: Sequence[Tuple[Sequence[int], int]]) -> Tuple[int, ...]:
    h_vals = [max(0, w0 * x0 + w1 * x1 + b) for (w0, w1, b) in h_specs]
    return tuple(ob + sum(ow * hv for ow, hv in zip(ow_vec, h_vals)) for (ow_vec, ob) in out_specs)


def verify_stage0_fanout_mlp_stress() -> Dict[str, Any]:
    """5. Real fan-out stress tests: single-output MLP, 2-layer multi-output MLP, 3-layer shared-feature MLP."""
    h_specs = ((1, -1, 0), (-1, 1, 1))
    single_out_spec = (((2, -1), 1),)
    multi_out_specs = (((2, -1), 1), ((-1, 3), -2))
    grid = list(itertools.product(range(-2, 3), repeat=2))

    # (a) Single-output 2-layer MLP: 3 units vs 3 CLUnity nodes
    p_h0 = _make_relu_node_prog("ph0", ("x0", "x1"), h_specs[0][2], (h_specs[0][0], h_specs[0][1]))
    p_h1 = _make_relu_node_prog("ph1", ("x0", "x1"), h_specs[1][2], (h_specs[1][0], h_specs[1][1]))
    y_ports = (
        PortSpec("h0", "scalar", min_val=0, max_val=100, bit_width=16),
        PortSpec("h1", "scalar", min_val=0, max_val=100, bit_width=16),
    )
    p_y = _node_const_prog("py", y_ports, single_out_spec[0][1], single_out_spec[0][0], ProjectionRule("out", "net", bit_width=16))
    gp_1out = GraphProgram(
        1, 1, (p_h0, p_h1, p_y),
        (("H0", "ph0"), ("H1", "ph1"), ("Y", "py")),
        (
            ("H0", Binding("H0", "Y", "in", (FieldRoute("out", "h0"),), delay=0)),
            ("H1", Binding("H1", "Y", "in", (FieldRoute("out", "h1"),), delay=0)),
            ("Y", Binding("Y", "OUT", "main", (FieldRoute("out", "out"),), delay=0)),
        ),
        (ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=-500, max_val=500, bit_width=16),)),),
    )
    ok1, m1 = _verify_gate4_joint_structure_and_envelopes(gp_1out, ResourceLedger())
    assert ok1, m1
    snap1 = make_initial_snapshot(gp_1out)
    for x0, x1 in grid:
        res = step_graph(gp_1out, snap1, ExternalFrame({"*": "STEP"}, {"H0": {"x0": x0, "x1": x1}, "H1": {"x0": x0, "x1": x1}}))
        assert int(res.receiver_observations[0].slot_dict()["out"]) == _eval_std_mlp_2layer(x0, x1, h_specs, single_out_spec)[0]

    # (b) Multi-output 2-layer shared-feature MLP: 4 units vs 6 duplicated-feature CLUnity nodes (`deg^+<=1`)
    p_y0 = _node_const_prog("py0", y_ports, multi_out_specs[0][1], multi_out_specs[0][0], ProjectionRule("y0", "net", bit_width=16))
    p_y1 = _node_const_prog("py1", y_ports, multi_out_specs[1][1], multi_out_specs[1][0], ProjectionRule("y1", "net", bit_width=16))
    gp_2out = GraphProgram(
        1, 1, (p_h0, p_h1, p_y0, p_y1),
        (("H0_a", "ph0"), ("H1_a", "ph1"), ("H0_b", "ph0"), ("H1_b", "ph1"), ("Y0", "py0"), ("Y1", "py1")),
        (
            ("H0_a", Binding("H0_a", "Y0", "in", (FieldRoute("out", "h0"),), delay=0)),
            ("H1_a", Binding("H1_a", "Y0", "in", (FieldRoute("out", "h1"),), delay=0)),
            ("H0_b", Binding("H0_b", "Y1", "in", (FieldRoute("out", "h0"),), delay=0)),
            ("H1_b", Binding("H1_b", "Y1", "in", (FieldRoute("out", "h1"),), delay=0)),
            ("Y0", Binding("Y0", "OUT", "main", (FieldRoute("y0", "y0"),), delay=0)),
            ("Y1", Binding("Y1", "OUT", "main", (FieldRoute("y1", "y1"),), delay=0)),
        ),
        (ReceiverSpec("OUT", (
            PortSpec("y0", "scalar", min_val=-500, max_val=500, bit_width=16),
            PortSpec("y1", "scalar", min_val=-500, max_val=500, bit_width=16),
        )),),
    )
    ok2, m2 = _verify_gate4_joint_structure_and_envelopes(gp_2out, ResourceLedger())
    assert ok2, m2
    snap2 = make_initial_snapshot(gp_2out)
    ledger2 = ResourceLedger()
    for x0, x1 in grid:
        ext = {nid: {"x0": x0, "x1": x1} for nid in ("H0_a", "H1_a", "H0_b", "H1_b")}
        res = step_graph(gp_2out, snap2, ExternalFrame({"*": "STEP"}, ext), ledger=ledger2)
        rmap = res.receiver_observations[0].slot_dict()
        got = (int(rmap["y0"]), int(rmap["y1"]))
        assert got == _eval_std_mlp_2layer(x0, x1, h_specs, multi_out_specs)

    # (c) 3-layer shared-feature MLP: 2 L1 -> 2 L2 -> 2 outputs (standard=6 units, CLUnity tree=14 nodes!)
    l1_specs = ((1, 1, 0), (1, -1, 1))
    l2_specs = ((1, -1, 0), (-1, 2, -1))  # applied over (l1_0, l1_1)
    l3_specs = (((1, 1), 0), ((2, -1), 1))
    p_l1_0 = _make_relu_node_prog("pl1_0", ("x0", "x1"), l1_specs[0][2], (l1_specs[0][0], l1_specs[0][1]), in_min=-2, in_max=2)
    p_l1_1 = _make_relu_node_prog("pl1_1", ("x0", "x1"), l1_specs[1][2], (l1_specs[1][0], l1_specs[1][1]), in_min=-2, in_max=2)
    l2_ports = (
        PortSpec("u0", "scalar", min_val=0, max_val=100, bit_width=16),
        PortSpec("u1", "scalar", min_val=0, max_val=100, bit_width=16),
    )
    p_l2_0 = _make_relu_node_prog("pl2_0", ("u0", "u1"), l2_specs[0][2], (l2_specs[0][0], l2_specs[0][1]), in_min=0, in_max=20)
    p_l2_1 = _make_relu_node_prog("pl2_1", ("u0", "u1"), l2_specs[1][2], (l2_specs[1][0], l2_specs[1][1]), in_min=0, in_max=20)
    p_out0 = _node_const_prog("pout0", y_ports, l3_specs[0][1], l3_specs[0][0], ProjectionRule("y0", "net", bit_width=16))
    p_out1 = _node_const_prog("pout1", y_ports, l3_specs[1][1], l3_specs[1][0], ProjectionRule("y1", "net", bit_width=16))

    n2p: List[Tuple[str, str]] = [("Y0", "pout0"), ("Y1", "pout1")]
    binds: List[Tuple[str, Binding]] = [
        ("Y0", Binding("Y0", "OUT", "main", (FieldRoute("y0", "y0"),), delay=0)),
        ("Y1", Binding("Y1", "OUT", "main", (FieldRoute("y1", "y1"),), delay=0)),
    ]
    l1_inject_nodes: List[str] = []
    for y_idx, y_name in enumerate(("Y0", "Y1")):
        for h2_idx, slot_name in enumerate(("h0", "h1")):
            h2_nid = f"L2_{y_idx}_{h2_idx}"
            n2p.append((h2_nid, f"pl2_{h2_idx}"))
            binds.append((h2_nid, Binding(h2_nid, y_name, "in", (FieldRoute("out", slot_name),), delay=0)))
            for h1_idx, u_slot in enumerate(("u0", "u1")):
                h1_nid = f"L1_{y_idx}_{h2_idx}_{h1_idx}"
                n2p.append((h1_nid, f"pl1_{h1_idx}"))
                binds.append((h1_nid, Binding(h1_nid, h2_nid, "in", (FieldRoute("out", u_slot),), delay=0)))
                l1_inject_nodes.append(h1_nid)

    gp_3layer = GraphProgram(
        1, 1, (p_l1_0, p_l1_1, p_l2_0, p_l2_1, p_out0, p_out1),
        tuple(sorted(n2p)),
        tuple(sorted(binds)),
        (ReceiverSpec("OUT", (
            PortSpec("y0", "scalar", min_val=-1000, max_val=1000, bit_width=16),
            PortSpec("y1", "scalar", min_val=-1000, max_val=1000, bit_width=16),
        )),),
    )
    ok3, m3 = _verify_gate4_joint_structure_and_envelopes(gp_3layer, ResourceLedger())
    assert ok3, m3
    snap3 = make_initial_snapshot(gp_3layer)
    ledger3 = ResourceLedger()
    for x0, x1 in grid:
        ext = {nid: {"x0": x0, "x1": x1} for nid in l1_inject_nodes}
        res = step_graph(gp_3layer, snap3, ExternalFrame({"*": "STEP"}, ext), ledger=ledger3)
        rmap = res.receiver_observations[0].slot_dict()
        got = (int(rmap["y0"]), int(rmap["y1"]))
        # Ground-truth 3-layer MLP
        a1_0 = max(0, l1_specs[0][0] * x0 + l1_specs[0][1] * x1 + l1_specs[0][2])
        a1_1 = max(0, l1_specs[1][0] * x0 + l1_specs[1][1] * x1 + l1_specs[1][2])
        a2_0 = max(0, l2_specs[0][0] * a1_0 + l2_specs[0][1] * a1_1 + l2_specs[0][2])
        a2_1 = max(0, l2_specs[1][0] * a1_0 + l2_specs[1][1] * a1_1 + l2_specs[1][2])
        exp = (
            l3_specs[0][1] + l3_specs[0][0][0] * a2_0 + l3_specs[0][0][1] * a2_1,
            l3_specs[1][1] + l3_specs[1][0][0] * a2_0 + l3_specs[1][0][1] * a2_1,
        )
        assert got == exp

    assert len(gp_1out.node_ids()) == 3
    assert len(gp_2out.node_ids()) == 6
    assert len(gp_3layer.node_ids()) == 14
    return {
        "mlp_2layer_single_out": {
            "clunity_nodes": 3,
            "exact": 1,
            "latency_ticks": 1,
            "node_overhead_permille": 1000,
            "standard_nodes": 3,
        },
        "mlp_2layer_multi_out": {
            "clunity_nodes": 6,
            "cross_edge_bits_per_tick": ledger2.cross_edge_bits // len(grid),
            "cross_edge_transfers_per_tick": ledger2.cross_edge_transfers // len(grid),
            "exact": 1,
            "extra_hidden_compute_duplications": 2,
            "latency_ticks": 1,
            "node_overhead_permille": 1500,
            "standard_nodes": 4,
        },
        "mlp_3layer_shared_features": {
            "clunity_nodes": 14,
            "cross_edge_bits_per_tick": ledger3.cross_edge_bits // len(grid),
            "cross_edge_transfers_per_tick": ledger3.cross_edge_transfers // len(grid),
            "exact": 1,
            "external_input_injections_per_tick": len(l1_inject_nodes),
            "latency_ticks": 1,
            "node_overhead_permille": (14 * 1000) // 6,
            "standard_nodes": 6,
        },
    }


def verify_stage0_quotient_and_product_fsm() -> Dict[str, Any]:
    """6. Finite-state transition + quotient (`/~`) + direct product (`×`) behavioral equivalence check."""
    # Redundant 8-state encoding of Parity x Mod3 (states 6,7 duplicate 0,1) -> quotient to 6 -> product 2x3
    actions = ("0", "1")
    def step8(s: int, a: str) -> int:
        c = s % 6 if s < 6 else (s - 6)
        v, w = c // 3, c % 3
        nv = (v ^ 1) if a == "1" else v
        nw = (w + 1) % 3 if a == "0" else w
        return 3 * nv + nw
    spec = ConcreteMachineSpec(
        states=tuple((q,) for q in range(8)),
        actions=actions,
        input_domain=((),),
        legal_actions_fn=lambda _s: actions,
        obs_row_fn=lambda s, _inp: (s[0] % 6 if s[0] < 6 else (s[0] - 6),),
        transition_fn=lambda s, a, _inp: (step8(s[0], a),),
    )
    cq = compile_behavioral_quotient(spec)
    assert cq.num_buckets == 6
    q_trans = {(b, a): bn for (b, a, _), bn in cq.bucket_transitions}
    q_obs = {b: int(obs[0]) for (b, _), obs in cq.bucket_obs}
    fres = discover_product_factors_certified(range(6), actions, q_trans)
    assert fres.factorization is not None
    fac = fres.factorization
    assert fac.u_size * fac.w_size == 6 and fac.coupling_kind == "INDEPENDENT"

    # Compile factored 1-node and check all 2-step & 3-step trajectories match step8!
    u_t = dict(fac.u_transitions)
    w_t = dict(fac.w_transitions)
    ft = FactoredTransitionProgram((
        compile_factor_rule_table(
            factor_name="F",
            domain_size=fac.u_size,
            stride=fac.w_size,
            actions=actions,
            dep_factors=(),
            dep_cond_tables=(),
            rule_fn=lambda u, a, _d: u_t[(u, a)],
        ),
        compile_factor_rule_table(
            factor_name="G",
            domain_size=fac.w_size,
            stride=1,
            actions=actions,
            dep_factors=("F",),
            dep_cond_tables=(fac.u_condition_classes,),
            rule_fn=lambda w, a, d: w_t[(w, a, d[0])],
        ),
    ))
    u_map = dict(fac.state_to_u)
    w_map = dict(fac.state_to_w)
    old2new = {q: fac.w_size * u_map[q] + w_map[q] for q in range(6)}
    new2old = {nv: ov for ov, nv in old2new.items()}
    prog = NodeProgram(
        "s0_fac", 1, 6, 6, old2new[0], actions, (),
        tuple(Bipolar(q_obs[new2old[i]], 0) for i in range(6)),
        tuple(() for _ in range(6)), (), (), (ProjectionRule("out", "net", bit_width=8),),
        factored_transition=ft,
    )
    gp = GraphProgram(
        1, 1, (prog,), (("A", "s0_fac"),),
        (("A", Binding("A", "OUT", "main", (FieldRoute("out", "out"),), delay=0)),),
        (ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=0, max_val=5, bit_width=8),)),),
    )
    seqs = [w for k in range(1, 5) for w in itertools.product(actions, repeat=k)]
    for w in seqs:
        snap = make_initial_snapshot(gp)
        s = 0
        for sym in w:
            res = step_graph(gp, snap, ExternalFrame({"*": sym}))
            assert int(res.receiver_observations[0].slot_dict()["out"]) == (s % 6 if s < 6 else s - 6)
            snap = res.snapshot_next
            s = step8(s, sym)
    return {
        "coupling_kind": fac.coupling_kind,
        "quotient_buckets": cq.num_buckets,
        "raw_states": 8,
        "sequences_verified": len(seqs),
    }


def run_stage0_suite() -> Dict[str, Any]:
    """Executes all 6 Stage-0 mathematical representation and fan-out verification benchmarks."""
    return {
        "fanout_mlp_stress": verify_stage0_fanout_mlp_stress(),
        "finite_state_quotient_and_product": verify_stage0_quotient_and_product_fsm(),
        "relu_and_abs_from_stress": verify_stage0_relu_and_abs_from_stress(),
        "signed_bipolar_mac": verify_stage0_signed_mac(),
        "xor2_single_node": verify_stage0_xor2_single_node(),
        "xor3_impossibility_and_multinode": verify_stage0_xor3_impossibility_and_multinode(),
    }
