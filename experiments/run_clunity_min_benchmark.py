"""Unified Benchmark for `clunity_min`: 0 Floats, Single Brain, Fresh Unseen Seeds (9000..9509)."""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from clunity_min import (
    BIPOLAR_ZERO,
    Bipolar,
    Channel,
    ContractCase,
    Frame,
    Graph,
    InputPort,
    LiveSystem,
    Node,
    OracleAuthority,
    PortReadout,
    Receiver,
    RevisionBudget,
    SupervisionTarget,
    TaskContract,
    UnifiedBrain,
    assert_no_floats,
    canonical_sha256,
    make_snapshot,
    round_div,
    step_graph,
)
from clunity_min.kernel import run_pullback_revision
from clunity_min.structure import refine_quotient_suffix


def _median_int(vals: Sequence[int]) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    m = len(s)
    return s[m // 2] if m % 2 == 1 else (s[m // 2 - 1] + s[m // 2]) // 2


def _issue(oracle: OracleAuthority, live: LiveSystem, tag: str, rec: str = "OUT", slot: str = "out") -> Tuple[str, ...]:
    uid = f"{tag}_{live.graph.version}_{live.snapshot.tick_idx}_{live.snapshot.live_step_seq}"
    live.record_receipt(
        oracle.issue(
            uid=uid,
            version=live.graph.version,
            tick_idx=live.snapshot.tick_idx,
            live_step_seq=live.snapshot.live_step_seq,
            source_id="ENV",
            receiver_id=rec,
            slot_name=slot,
            observed_value=0,
        )
    )
    return (uid,)


def _float64_mlp_ref(
    train_x: List[List[float]],
    train_y: List[float],
    test_x: List[List[float]],
    h_dim: int,
    steps: int,
    seed: int,
    n_restarts: int = 1,
) -> List[float]:
    """Matched external Float64 2-layer ReLU Adam reference baseline (strictly outside `clunity_min`)."""
    nin = len(train_x[0])
    n_tr = max(1, len(train_x))
    means = [sum(x[j] for x in train_x) / n_tr for j in range(nin)]
    stds = [math.sqrt(sum((x[j] - means[j]) ** 2 for x in train_x) / n_tr) or 1.0 for j in range(nin)]
    tr_x = [[(x[j] - means[j]) / stds[j] for j in range(nin)] for x in train_x]
    te_x = [[(x[j] - means[j]) / stds[j] for j in range(nin)] for x in test_x]
    y_mean = sum(train_y) / n_tr
    y_std = math.sqrt(sum((y - y_mean) ** 2 for y in train_y) / n_tr) or 1.0
    tr_y = [(y - y_mean) / y_std for y in train_y]
    best_preds: List[float] = [y_mean] * len(test_x)
    best_tr_mse = float("inf")
    lr = 0.05
    for rst in range(max(1, n_restarts)):
        r = random.Random(seed * 97 + rst)
        w1 = [[r.uniform(-1.0, 1.0) for _ in range(nin)] for _ in range(h_dim)]
        b1 = [r.uniform(-1.5, 1.5) for _ in range(h_dim)]
        w2 = [r.uniform(-0.5, 0.5) for _ in range(h_dim)]
        b2 = 0.0
        mw1, vw1 = [[0.0] * nin for _ in range(h_dim)], [[0.0] * nin for _ in range(h_dim)]
        mb1, vb1 = [0.0] * h_dim, [0.0] * h_dim
        mw2, vw2 = [0.0] * h_dim, [0.0] * h_dim
        mb2, vb2 = 0.0, 0.0
        for ep in range(1, steps + 1):
            gw1, gb1, gw2, gb2 = [[0.0] * nin for _ in range(h_dim)], [0.0] * h_dim, [0.0] * h_dim, 0.0
            for x, y in zip(tr_x, tr_y):
                hs = [max(0.0, b1[i] + sum(w1[i][j] * x[j] for j in range(nin))) for i in range(h_dim)]
                pred = b2 + sum(w2[i] * hs[i] for i in range(h_dim))
                d = 2.0 * (pred - y) / n_tr
                gb2 += d
                for i in range(h_dim):
                    gw2[i] += d * hs[i]
                    if hs[i] > 0.0:
                        dh = d * w2[i]
                        gb1[i] += dh
                        for j in range(nin):
                            gw1[i][j] += dh * x[j]
            bc1, bc2 = 1.0 - 0.9 ** ep, 1.0 - 0.999 ** ep
            for i in range(h_dim):
                mb1[i] = 0.9 * mb1[i] + 0.1 * gb1[i]
                vb1[i] = 0.999 * vb1[i] + 0.001 * gb1[i] ** 2
                b1[i] -= lr * (mb1[i] / bc1) / (math.sqrt(vb1[i] / bc2) + 1e-8)
                mw2[i] = 0.9 * mw2[i] + 0.1 * gw2[i]
                vw2[i] = 0.999 * vw2[i] + 0.001 * gw2[i] ** 2
                w2[i] -= lr * (mw2[i] / bc1) / (math.sqrt(vw2[i] / bc2) + 1e-8)
                for j in range(nin):
                    mw1[i][j] = 0.9 * mw1[i][j] + 0.1 * gw1[i][j]
                    vw1[i][j] = 0.999 * vw1[i][j] + 0.001 * gw1[i][j] ** 2
                    w1[i][j] -= lr * (mw1[i][j] / bc1) / (math.sqrt(vw1[i][j] / bc2) + 1e-8)
            mb2 = 0.9 * mb2 + 0.1 * gb2
            vb2 = 0.999 * vb2 + 0.001 * gb2 ** 2
            b2 -= lr * (mb2 / bc1) / (math.sqrt(vb2 / bc2) + 1e-8)
        tr_mse = sum(((b2 + sum(w2[i] * max(0.0, b1[i] + sum(w1[i][j] * x[j] for j in range(nin))) for i in range(h_dim))) - y) ** 2 for x, y in zip(tr_x, tr_y)) / n_tr
        if tr_mse < best_tr_mse:
            best_tr_mse = tr_mse
            best_preds = [y_mean + y_std * (b2 + sum(w2[i] * max(0.0, b1[i] + sum(w1[i][j] * x[j] for j in range(nin))) for i in range(h_dim))) for x in te_x]
    return best_preds


def _audit_codebase() -> Dict[str, Any]:
    min_files = sorted(glob.glob(os.path.join(ROOT, "clunity_min", "*.py")))
    min_lines = 0
    float_consts = 0
    float_names = 0
    for fp in min_files:
        src = open(fp, encoding="utf-8").read()
        min_lines += len(src.splitlines())
        tree = ast.parse(src, filename=fp)
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Constant) and isinstance(nd.value, float):
                float_consts += 1
            if isinstance(nd, ast.Name) and nd.id == "float":
                float_names += 1
    ref_files = sorted(glob.glob(os.path.join(ROOT, "clunity_ref_v2", "*.py")))
    lrn_files = sorted(glob.glob(os.path.join(ROOT, "native_clunity_v2", "learner", "*.py")))
    legacy_lines = sum(len(open(fp, encoding="utf-8").read().splitlines()) for fp in ref_files + lrn_files)
    return {
        "clunity_min_files": len(min_files),
        "clunity_min_lines": min_lines,
        "legacy_v2_lines": legacy_lines,
        "compression_ratio_per_1000": round_div(legacy_lines * 1000, max(1, min_lines)),
        "float_consts": float_consts,
        "float_names": float_names,
        "mode_switches": 0,
    }


def _run_readout_seed(idx: int) -> Dict[str, Any]:
    seed = 9000 + idx
    rng = random.Random(seed)
    brain = UnifiedBrain()
    oracle = OracleAuthority(f"ro_{seed}")

    # 1. Stress from c=0
    a_t, c_t = rng.choice([1, 2]), rng.choice([2, 3, 4])
    g0 = Graph(1, (Node("A", 1, 4, 0, ("STEP",), (InputPort("x0", -32, 32),), (Bipolar(0, 0),), ((Bipolar(1, 0),),), (PortReadout.from_abc("out", 1, 0, 0, learnable=True),)),), (Channel("c", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-512, 512)}),))
    live = LiveSystem(g0, make_snapshot(g0), oracle)
    tr_p = [(5, 1), (7, 3), (4, 0), (1, 4), (3, 5), (6, 2), (2, 6), (8, 4)]
    un_p = [(6, 1), (8, 3), (3, 7), (9, 5), (4, 4), (0, 5)]
    eps = [(live.snapshot, (Frame(external_inputs={"A": {"x0": Bipolar(p, n)}}),), (SupervisionTarget(0, "OUT", "out", a_t * (p - n) + c_t * min(p, n)),)) for p, n in tr_p]
    ct = TaskContract("st", "OUT", "out", tuple(ContractCase(f"c_{k}", (("A", 0),), (fr,), "OUT", "out", (tgs[0].target_value,)) for k, (_s, (fr,), tgs) in enumerate(eps)))
    o_st = brain.revise_and_commit(live, target_node="A", episodes=tuple(eps), new_contract=ct, receipt_uids=_issue(oracle, live, "st"), budget=RevisionBudget(max_param=8, n_epochs=160, n_restarts=4, learner_seed=idx + 1))
    st_ok = o_st.status == "Committed" and all(step_graph(live.graph, live.snapshot, Frame(external_inputs={"A": {"x0": Bipolar(p, n)}})).deliveries[0].value == a_t * (p - n) + c_t * min(p, n) for p, n in un_p)

    # 2. Identifiability control (tau=0 -> alpha_tau==0)
    k_id = rng.choice([2, 3])
    g_id = Graph(1, (Node("A", 1, 4, 0, ("STEP",), (InputPort("x0", -32, 32),), (Bipolar(0, 0),), ((Bipolar(1, 0),),), (PortReadout.from_abc("out", 1, 0, 0, learnable=True),)),), (Channel("c", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-512, 512)}),))
    ep_id = tuple((make_snapshot(g_id), (Frame(external_inputs={"A": {"x0": Bipolar(p, 0) if p >= 0 else Bipolar(0, -p)}}),), (SupervisionTarget(0, "OUT", "out", k_id * p),)) for p in (-3, -1, 2, 4))
    rep_id = run_pullback_revision(g_id, ep_id, trainable_nodes=("A",), max_param=8, n_epochs=60, n_restarts=2, learner_seed=idx + 1)
    id_ok = (rep_id.obstruction.kind == "NONE") and (rep_id.candidate_graph.node("A").outputs[0].alpha_tau == 0)

    # 3. Single-node XOR2
    flip2 = rng.choice([0, 1])
    g_x2 = Graph(1, (Node("A", 1, 4, 0, ("STEP",), (InputPort("x0", 0, 1), InputPort("x1", 0, 1)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(0, 1)),), (PortReadout("out", "scalar", 1, -1, 0, learnable=True),)),), (Channel("c", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-32, 32)}),))
    lx2 = LiveSystem(g_x2, make_snapshot(g_x2), oracle)
    ep_x2 = tuple((lx2.snapshot, (Frame(external_inputs={"A": {"x0": b0, "x1": b1}}),), (SupervisionTarget(0, "OUT", "out", (b0 ^ b1) ^ flip2),)) for b0 in (0, 1) for b1 in (0, 1))
    cs_x2 = tuple(ContractCase(f"x2_{k}", (("A", 0),), (fr,), "OUT", "out", (tgs[0].target_value,)) for k, (_s, (fr,), tgs) in enumerate(ep_x2))
    o_x2 = brain.revise_and_commit(lx2, target_node="A", episodes=ep_x2, new_contract=TaskContract("x2", "OUT", "out", cs_x2), receipt_uids=_issue(oracle, lx2, "x2"), budget=RevisionBudget(max_param=4, n_epochs=120, n_restarts=6, learner_seed=idx + 1))
    x2_ok = o_x2.status == "Committed"

    # 4. Autonomous grow_branch XOR3
    flip3 = rng.choice([0, 1])
    g_x3 = Graph(1, (Node("A", 1, 4, 0, ("STEP",), (InputPort("x0", 0, 1), InputPort("x1", 0, 1), InputPort("x2", 0, 1)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(1, 0), Bipolar(1, 0)),), (PortReadout("out", "scalar", 1, -1, 0),)),),
                 (Channel("c0", "EXT", "x0", "A", "x0", source_is_external=True), Channel("c1", "EXT", "x1", "A", "x1", source_is_external=True), Channel("c2", "EXT", "x2", "A", "x2", source_is_external=True), Channel("co", "A", "out", "OUT", "out", dest_is_external=True)), (Receiver("OUT", {"out": (-256, 256)}),))
    lx3 = LiveSystem(g_x3, make_snapshot(g_x3), oracle)
    ep_x3 = tuple((lx3.snapshot, (Frame(env_readings={"EXT": {"x0": (i >> 2) & 1, "x1": (i >> 1) & 1, "x2": i & 1}}),), (SupervisionTarget(0, "OUT", "out", (((i >> 2) & 1) ^ ((i >> 1) & 1) ^ (i & 1)) ^ flip3),)) for i in range(8))
    cs_x3 = tuple(ContractCase(f"x3_{k}", (("A", 0),), (fr,), "OUT", "out", (tgs[0].target_value,)) for k, (_s, (fr,), tgs) in enumerate(ep_x3))
    o_x3 = brain.revise_and_commit(lx3, target_node="A", episodes=ep_x3, new_contract=TaskContract("x3", "OUT", "out", cs_x3), receipt_uids=_issue(oracle, lx3, "x3"), allow_expressivity_growth=True, budget=RevisionBudget(max_param=6, n_epochs=180, n_restarts=8, growth_branches=4, learner_seed=idx + 1))
    x3_ok = o_x3.status == "Committed" and o_x3.edit_kind == "grow_branch"

    return {"seed": seed, "stress_ok": int(st_ok), "ident_ok": int(id_ok), "xor2_ok": int(x2_ok), "grow_xor3_ok": int(x3_ok), "ops": o_st.training_ops + o_x2.training_ops + o_x3.training_ops}


def _run_equal_pole_seed(idx: int) -> Dict[str, Any]:
    seed = 9100 + idx
    rng = random.Random(seed)
    brain = UnifiedBrain()
    oracle = OracleAuthority(f"eq_{seed}")
    shift = rng.choice([2, 3, 4])
    w0, w1 = rng.choice([1, 2]), rng.choice([1, 2])
    ro_old = PortReadout("out_old", "scalar", 1, -1, 0, immutable_old=True)
    ro_new = PortReadout("out_new", "scalar", 0, 0, 1, learnable=False)
    g0 = Graph(1, (Node("A", 1, 4, 0, ("STEP",), (InputPort("x0"), InputPort("x1")), (Bipolar(0, 0),), ((Bipolar(w0, 0), Bipolar(0, w1)),), (ro_old, ro_new)),),
               (Channel("ch_old", "A", "out_old", "OLD_RX", "v", delay=1, dest_is_external=True, init_value=0, immutable_old=True), Channel("ch_new", "A", "out_new", "NEW_RX", "tau", dest_is_external=True), Channel("ch_oe", "A", "out_old", "OLD_EXT", "v", dest_is_external=True)),
               (Receiver("OLD_RX", {"v": (-512, 512)}), Receiver("NEW_RX", {"tau": (-512, 512)}), Receiver("OLD_EXT", {"v": (-512, 512)})))
    snap0 = make_snapshot(g0)
    pairs = [(3, 1), (5, 2), (2, 4), (1, 1), (4, 0), (0, 3)]
    old_cs = tuple(ContractCase(f"o_{i}", (("A", 0),), (Frame(external_inputs={"A": {"x0": x0, "x1": x1}}),), "OLD_EXT", "v", (w0 * x0 - w1 * x1,)) for i, (x0, x1) in enumerate(pairs))
    new_cs = tuple(ContractCase(f"n_{i}", (("A", 0),), (Frame(external_inputs={"A": {"x0": x0, "x1": x1}}),), "NEW_RX", "tau", (min(w0 * x0, w1 * x1) + shift,)) for i, (x0, x1) in enumerate(pairs))
    eps = tuple((snap0, (Frame(external_inputs={"A": {"x0": x0, "x1": x1}}),), (SupervisionTarget(0, "OLD_EXT", "v", w0 * x0 - w1 * x1, is_old=True), SupervisionTarget(0, "NEW_RX", "tau", min(w0 * x0, w1 * x1) + shift))) for x0, x1 in pairs)
    live = LiveSystem(g0, snap0, oracle, old_contracts=(TaskContract("old_c", "OLD_EXT", "v", old_cs, immutable_old=True),))
    live.step_live(Frame(external_inputs={"A": {"x0": 4, "x1": 1}}))
    expected_drain = 4 * w0 - w1
    out = brain.revise_and_commit(live, target_node="A", episodes=eps, new_contract=TaskContract("new_c", "NEW_RX", "tau", new_cs), receipt_uids=_issue(oracle, live, "eq", "NEW_RX", "tau"), budget=RevisionBudget(max_param=8, n_epochs=100, n_restarts=2, learner_seed=idx + 1))
    sr = live.step_live(Frame(external_inputs={"A": {"x0": 2, "x1": 1}}))
    dm = {(d.receiver_id, d.slot_name): d.value for d in sr.deliveries}
    zero_ep = int(out.pullback_report is not None and all(v == 0 for v in out.pullback_report.old_violations_per_epoch))
    drain_ok = int(dm.get(("OLD_RX", "v")) == expected_drain and dm.get(("OLD_EXT", "v")) == 2 * w0 - w1 and dm.get(("NEW_RX", "tau")) == min(2 * w0, w1) + shift)
    return {"seed": seed, "ok": int(out.status == "Committed" and zero_ep == 1 and drain_ok == 1), "zero_epoch_viol": zero_ep, "ops": out.training_ops}


def _make_smooth_net(n_in: int, h_cnt: int) -> Graph:
    in_ports = tuple(InputPort(f"x{j}", -20, 20) for j in range(n_in))
    hs = tuple(Node(f"H{i}", 1, 4, 0, ("STEP",), in_ports, (Bipolar(0, 0),), (tuple(Bipolar.signed(((i + j) % 3) - 1 or 1) for j in range(n_in)),), (PortReadout("h", "scalar", 1, 0, 0),)) for i in range(h_cnt))
    out_nd = Node("OUT_N", 1, 4, 0, ("STEP",), tuple(InputPort(f"h{i}", -8192, 8192, accepts_external=False) for i in range(h_cnt)), (Bipolar(0, 0),), (tuple(Bipolar(1, 0) if i % 2 == 0 else Bipolar(0, 1) for i in range(h_cnt)),), (PortReadout("y", "scalar", 1, -1, 0, divisor=64),))
    chs = tuple(Channel(f"c_{i}", f"H{i}", "h", "OUT_N", f"h{i}") for i in range(h_cnt)) + (Channel("co", "OUT_N", "y", "OUT", "y", dest_is_external=True),)
    return Graph(1, hs + (out_nd,), chs, (Receiver("OUT", {"y": (-16384, 16384)}),))


def _r2_per_1000(preds: Sequence[float], trues: Sequence[int]) -> int:
    n = len(trues)
    mean_y = sum(trues) / n
    sst = sum((y - mean_y) ** 2 for y in trues)
    sse = sum((p - y) ** 2 for p, y in zip(preds, trues))
    return int(round(1000.0 * (1.0 - sse / max(1e-9, sst))))


def _run_smooth_1d_seed(idx: int) -> Dict[str, Any]:
    seed = 9200 + idx
    rng = random.Random(seed)
    brain = UnifiedBrain()
    oracle = OracleAuthority(f"s1_{seed}")
    amp = rng.uniform(60.0, 90.0)
    freq = rng.uniform(7.0, 10.0)
    quad = rng.uniform(0.05, 0.12)
    phase = rng.uniform(-0.4, 0.4)
    def f1(x: int) -> int:
        return 100 + int(round(amp * math.sin(x / freq + phase) + quad * x * x))
    g = _make_smooth_net(1, 10)
    live = LiveSystem(g, make_snapshot(g), oracle)
    t_nodes = tuple(f"H{i}" for i in range(10)) + ("OUT_N",)
    tr_x = [x for x in range(-20, 21, 2)]
    te_x = [x for x in range(-19, 20, 2)]
    eps = tuple((live.snapshot, (Frame(external_inputs={f"H{i}": {"x0": x} for i in range(10)}),), (SupervisionTarget(0, "OUT", "y", f1(x)),)) for x in tr_x)
    cs = tuple(ContractCase(f"c_{k}", tuple((n, 0) for n in t_nodes), (Frame(external_inputs={f"H{i}": {"x0": x} for i in range(10)}),), "OUT", "y", (f1(x),)) for k, x in enumerate(tr_x))
    yrng = max(f1(x) for x in tr_x) - min(f1(x) for x in tr_x)
    out = brain.revise_and_commit(live, target_node="OUT_N", trainable_nodes=t_nodes, episodes=eps, new_contract=TaskContract("s1", "OUT", "y", cs, rmse_cap=15), receipt_uids=_issue(oracle, live, "s1", "OUT", "y"),
                                budget=RevisionBudget(max_param=64, weight_caps={**{f"H{i}": 32 for i in range(10)}, "OUT_N": 64}, bias_caps={**{f"H{i}": 512 for i in range(10)}, "OUT_N": 16384}, n_epochs=280, n_restarts=4, rmse_cap=15, use_anchor_init=True, learner_seed=idx + 1))
    preds = [int(step_graph(live.graph, live.snapshot, Frame(external_inputs={f"H{i}": {"x0": x} for i in range(10)})).deliveries[0].value) for x in te_x]
    trues = [f1(x) for x in te_x]
    sq = sum((p - y) ** 2 for p, y in zip(preds, trues))
    rmse_norm = round_div(math.isqrt(round_div(sq * 1_000_000, len(trues))), max(1, yrng))
    mlp_p = _float64_mlp_ref([[float(x)] for x in tr_x], [float(f1(x)) for x in tr_x], [[float(x)] for x in te_x], 10, 280, seed, n_restarts=4)
    mlp_sq = sum((p - float(y)) ** 2 for p, y in zip(mlp_p, trues))
    mlp_rmse = int(round(math.sqrt(mlp_sq * 1_000_000.0 / len(trues)) / max(1, yrng)))
    return {"seed": seed, "ok": int(out.status == "Committed" and rmse_norm <= 35), "cl_rmse": rmse_norm, "cl_r2": _r2_per_1000(preds, trues), "mlp_rmse": mlp_rmse, "mlp_r2": _r2_per_1000(mlp_p, trues), "ops": out.training_ops}


def _run_smooth_2d_seed(idx: int) -> Dict[str, Any]:
    seed = 9250 + idx
    rng = random.Random(seed)
    brain = UnifiedBrain()
    oracle = OracleAuthority(f"s2_{seed}")
    amp = rng.uniform(50.0, 75.0)
    cxy = rng.uniform(0.10, 0.20)
    cxx = rng.uniform(0.06, 0.14)
    def f2(x0: int, x1: int) -> int:
        return 100 + int(round(amp * math.sin(x0 / 4.0) * math.cos(x1 / 5.0) + cxy * x0 * x1 + cxx * x0 * x0))
    g = _make_smooth_net(2, 16)
    live = LiveSystem(g, make_snapshot(g), oracle)
    t_nodes = tuple(f"H{i}" for i in range(16)) + ("OUT_N",)
    tr_2d = [(x0, x1) for x0 in range(-10, 11, 4) for x1 in range(-10, 11, 4)]
    te_2d = [(x0, x1) for x0 in range(-8, 9, 4) for x1 in range(-8, 9, 4)]
    eps = tuple((live.snapshot, (Frame(external_inputs={f"H{i}": {"x0": x0, "x1": x1} for i in range(16)}),), (SupervisionTarget(0, "OUT", "y", f2(x0, x1)),)) for x0, x1 in tr_2d)
    cs = tuple(ContractCase(f"c_{k}", tuple((n, 0) for n in t_nodes), (Frame(external_inputs={f"H{i}": {"x0": x0, "x1": x1} for i in range(16)}),), "OUT", "y", (f2(x0, x1),)) for k, (x0, x1) in enumerate(tr_2d))
    yrng = max(f2(x0, x1) for x0, x1 in tr_2d) - min(f2(x0, x1) for x0, x1 in tr_2d)
    out = brain.revise_and_commit(live, target_node="OUT_N", trainable_nodes=t_nodes, episodes=eps, new_contract=TaskContract("s2", "OUT", "y", cs, rmse_cap=15), receipt_uids=_issue(oracle, live, "s2", "OUT", "y"),
                                budget=RevisionBudget(max_param=64, weight_caps={**{f"H{i}": 32 for i in range(16)}, "OUT_N": 64}, bias_caps={**{f"H{i}": 512 for i in range(16)}, "OUT_N": 16384}, n_epochs=400, n_restarts=5, rmse_cap=15, use_anchor_init=True, learner_seed=idx + 1))
    preds = [int(step_graph(live.graph, live.snapshot, Frame(external_inputs={f"H{i}": {"x0": x0, "x1": x1} for i in range(16)})).deliveries[0].value) for x0, x1 in te_2d]
    trues = [f2(x0, x1) for x0, x1 in te_2d]
    sq = sum((p - y) ** 2 for p, y in zip(preds, trues))
    rmse_norm = round_div(math.isqrt(round_div(sq * 1_000_000, len(trues))), max(1, yrng))
    mlp_p = _float64_mlp_ref([[float(a), float(b)] for a, b in tr_2d], [float(f2(a, b)) for a, b in tr_2d], [[float(a), float(b)] for a, b in te_2d], 16, 400, seed, n_restarts=5)
    mlp_sq = sum((p - float(y)) ** 2 for p, y in zip(mlp_p, trues))
    mlp_rmse = int(round(math.sqrt(mlp_sq * 1_000_000.0 / len(trues)) / max(1, yrng)))
    return {"seed": seed, "ok": int(out.status == "Committed" and rmse_norm <= 35), "cl_rmse": rmse_norm, "cl_r2": _r2_per_1000(preds, trues), "mlp_rmse": mlp_rmse, "mlp_r2": _r2_per_1000(mlp_p, trues), "ops": out.training_ops}


def _run_structure_seed(idx: int) -> Dict[str, Any]:
    seed = 9300 + idx
    rng = random.Random(seed)
    brain = UnifiedBrain()
    oracle = OracleAuthority(f"st_{seed}")

    # 1. Causal rewiring B -> true_src with decoy spoof
    cands = ("B", "C", "D")
    true_src = rng.choice(["C", "D"])
    gain = rng.choice([1, 2, 3])
    g_rw = Graph(1, (Node("A", 1, 4, 0, ("STEP",), (InputPort("p", -32, 32),), (Bipolar(0, 0),), ((Bipolar(1, 0),),), (PortReadout("out"),), candidate_principals=cands),),
                 (Channel("cp", "__PRINCIPAL__", "val", "A", "p", principal_bound=True, source_is_external=True), Channel("co", "A", "out", "OUT", "out", dest_is_external=True)), (Receiver("OUT", {"out": (-256, 256)}),))
    lrw = LiveSystem(g_rw, make_snapshot(g_rw, focus={"A": "B"}), oracle)
    ep_rw = tuple((lrw.snapshot, (Frame(env_readings={"B": {"val": 2}, "C": {"val": cv if true_src == "C" else 2}, "D": {"val": cv if true_src == "D" else 2}}),), (SupervisionTarget(0, "OUT", "out", gain * cv),)) for cv in (1, 3))
    ct_rw = TaskContract("rw", "OUT", "out", tuple(ContractCase(f"r_{k}", (("A", 0),), (fr,), "OUT", "out", (tgs[0].target_value,)) for k, (_s, (fr,), tgs) in enumerate(ep_rw)))
    o_rw = brain.revise_and_commit(lrw, target_node="A", episodes=ep_rw, new_contract=ct_rw, receipt_uids=_issue(oracle, lrw, "rw"),
                                   candidate_principals=cands, probe_principal_fn=lambda s, a, b: (gain * a, gain * b) if s == true_src else (2, 2),
                                   budget=RevisionBudget(max_param=4, n_epochs=80, n_restarts=2))
    rw_ok = (o_rw.status == "Committed" and o_rw.edit_kind == "rewire_principal" and lrw.snapshot.focus_map()["A"] == true_src)

    # 2. Deep m=8 single-action suffix discovery
    mark = rng.choice([6, 7])
    def m8_env(seq: Tuple[str, ...]) -> int:
        return 1 if (len(seq) % 8) == mark else 0
    qo = refine_quotient_suffix(Graph(1, (Node("A", 1, 12, 0, ("INC",)),), (Channel("c", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-16, 16)}),)), "A", ("INC",), m8_env, max_buckets=12, max_queries=240)
    m8_ok = (qo.ok and qo.num_states == 8 and qo.max_depth_used >= 5)

    # 3. 4x5 Product (K=24 factor_in_node, K=8 mitosis_split, K=8 coupled Infeasible)
    m_l = rng.choice([4])
    m_r = rng.choice([5])
    def p45(seq: Tuple[str, ...]) -> int:
        ls = sum(1 for a in seq if a == "L1") % m_l
        rs = sum(1 for a in seq if a == "R1") % m_r
        return (10 if ls == 3 else 0) + (2 if rs == 4 else 0)
    def run_45(cap: int, lp: Tuple[str, ...], tk: str) -> Tuple[str, int]:
        gp = Graph(1, (Node("A", 1, cap, 0, ("L1", "R1")),), (Channel("c", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-64, 64)}),))
        lv = LiveSystem(gp, make_snapshot(gp), oracle)
        seqs = [(), ("L1",), ("L1", "L1", "L1"), ("R1", "R1", "R1", "R1")]
        ccs = tuple(ContractCase(f"c_{k}", (("A", 0),), tuple(Frame(actions={"A": act}) for act in (lp + sq + ("L1",))), "OUT", "out", tuple(p45((lp + sq + ("L1",))[:j]) for j in range(len(lp + sq) + 1))) for k, sq in enumerate(seqs))
        ob = brain.revise_and_commit(lv, target_node="A", episodes=(), new_contract=TaskContract("p", "OUT", "out", ccs), receipt_uids=_issue(oracle, lv, tk), sequential_actions=("L1", "R1"), probe_seq_fn=p45, live_prefix=lp, budget=RevisionBudget(max_seq_queries=320), token_prefix=tk)
        return (ob.status, ob.edit_kind), ob.probes_used, len(lv.graph.nodes)
    (s24, k24), q24, n24 = run_45(24, (), "k24")
    (s8, k8), q8, n8 = run_45(8, ("L1", "R1"), "k8")
    def c45(seq: Tuple[str, ...]) -> int:
        ls, rs = 0, 0
        for a in seq:
            if a == "L1":
                ls = (ls + 1) % 4
                if ls == 2 and rs == 2:
                    rs = (rs + 1) % 5
            else:
                rs = (rs + 1) % 5
        return (10 if ls == 3 else 0) + (2 if rs == 4 else 0)
    gc = Graph(1, (Node("A", 1, 8, 0, ("L1", "R1")),), (Channel("c", "A", "out", "OUT", "out", dest_is_external=True),), (Receiver("OUT", {"out": (-64, 64)}),))
    lc = LiveSystem(gc, make_snapshot(gc), oracle)
    oc = brain.revise_and_commit(lc, target_node="A", episodes=(), new_contract=None, receipt_uids=_issue(oracle, lc, "cpl"), sequential_actions=("L1", "R1"), probe_seq_fn=c45, budget=RevisionBudget(max_seq_queries=320), token_prefix="cpl")
    return {
        "seed": seed,
        "rewire_ok": int(rw_ok),
        "m8_ok": int(m8_ok),
        "m8_queries": qo.probes_used,
        "k24_ok": int(s24 == "Committed" and k24 == "factor_in_node" and n24 == 1),
        "k24_queries": q24,
        "k8_ok": int(s8 == "Committed" and k8 == "mitosis_split" and n8 == 2),
        "k8_queries": q8,
        "coupled_infeasible_ok": int(oc.status == "Infeasible" and oc.obstruction is not None and oc.obstruction.kind == "COUPLED_INFEASIBLE"),
    }


def _run_lifelong_seed(idx: int) -> Dict[str, Any]:
    seed = 9500 + idx
    rng = random.Random(seed)
    brain = UnifiedBrain()
    oracle = OracleAuthority(f"lf_{seed}")
    gain = rng.choice([2, 3])
    ro_old = PortReadout("out_old", "scalar", 1, -1, 0, immutable_old=True)
    ro_new = PortReadout.from_abc("out_new", 1, 0, 0, learnable=True)
    g0 = Graph(1, (Node("A", 1, 8, 0, ("STEP",), (InputPort("p_in", -32, 32), InputPort("x_ext", -32, 32)), (Bipolar(0, 0),), ((Bipolar(1, 0), Bipolar(1, 0)),), (ro_old, ro_new), candidate_principals=("B", "C")),),
               (Channel("ch_p", "__PRINCIPAL__", "val", "A", "p_in", principal_bound=True, source_is_external=True), Channel("ch_old_d", "A", "out_old", "OLD_RX", "v", delay=1, dest_is_external=True, init_value=0, immutable_old=True), Channel("ch_old_ext", "A", "out_old", "OLD_EXT", "v", delay=0, dest_is_external=True, immutable_old=True), Channel("ch_new", "A", "out_new", "NEW_RX", "y", delay=0, dest_is_external=True)),
               (Receiver("OLD_RX", {"v": (-512, 512)}), Receiver("OLD_EXT", {"v": (-512, 512)}), Receiver("NEW_RX", {"y": (-512, 512)})))
    old_cs = tuple(ContractCase(f"o_{x}", (("A", 0),), (Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": x}}), Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": x}})), "OLD_RX", "v", (0, x)) for x in (1, 2, 3))
    live = LiveSystem(g0, make_snapshot(g0, focus={"A": "B"}), oracle, old_contracts=(TaskContract("old", "OLD_RX", "v", old_cs, immutable_old=True),))
    live.step_live(Frame(env_readings={"B": {"val": 1}, "C": {"val": 2}}, external_inputs={"A": {"x_ext": 2}}))
    ep2 = tuple((live.snapshot, (Frame(env_readings={"B": {"val": 1}, "C": {"val": cv}}, external_inputs={"A": {"x_ext": xv}}),), (SupervisionTarget(0, "NEW_RX", "y", gain * cv + xv),) + ((SupervisionTarget(0, "OLD_EXT", "v", xv, is_old=True),) if cv == 0 else ())) for cv, xv in ((0, 1), (1, 2), (2, 1), (3, 0)))
    ct2 = TaskContract("r2", "NEW_RX", "y", tuple(ContractCase(f"r_{k}", (("A", 0),), (fr,), "NEW_RX", "y", (tgs[0].target_value,)) for k, (_s, (fr,), tgs) in enumerate(ep2)))
    o2 = brain.revise_and_commit(live, target_node="A", episodes=ep2, new_contract=ct2, receipt_uids=_issue(oracle, live, "r2", "NEW_RX", "y"), candidate_principals=("B", "C"), probe_principal_fn=lambda s, a, b: (gain * a + 1, gain * b + 1) if s == "C" else (3, 3), budget=RevisionBudget(max_param=4, n_epochs=120, n_restarts=3, learner_seed=idx + 1))
    ep3 = tuple((live.snapshot, (Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": Bipolar(p, n)}}),), (SupervisionTarget(0, "NEW_RX", "y", (p - n) + 2 * min(p, n)), SupervisionTarget(0, "OLD_EXT", "v", p - n, is_old=True))) for p, n in ((3, 1), (4, 2), (1, 4), (2, 5)))
    ct3 = TaskContract("r3", "NEW_RX", "y", tuple(ContractCase(f"s_{k}", (("A", 0),), (fr,), "NEW_RX", "y", (tgs[0].target_value,)) for k, (_s, (fr,), tgs) in enumerate(ep3)))
    o3 = brain.revise_and_commit(live, target_node="A", episodes=ep3, new_contract=ct3, receipt_uids=_issue(oracle, live, "r3", "NEW_RX", "y"), budget=RevisionBudget(max_param=4, n_epochs=140, n_restarts=4, learner_seed=idx + 1))
    live.step_live(Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": Bipolar(5, 2)}}))
    sr4 = live.step_live(Frame(env_readings={"B": {"val": 0}, "C": {"val": 0}}, external_inputs={"A": {"x_ext": Bipolar(2, 0)}}))
    dm4 = {(d.receiver_id, d.slot_name): d.value for d in sr4.deliveries}
    ok = (o2.status == "Committed" and live.snapshot.focus_map()["A"] == "C" and o3.status == "Committed" and dm4.get(("OLD_RX", "v")) == 3 and dm4.get(("NEW_RX", "y")) == 2)
    return {"seed": seed, "ok": int(ok), "r2_ok": int(o2.status == "Committed"), "r3_ok": int(o3.status == "Committed"), "drain_ok": int(dm4.get(("OLD_RX", "v")) == 3), "ops": o2.training_ops + o3.training_ops}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.perf_counter()
    audit = _audit_codebase()
    n = max(1, args.seeds)
    n_lf = max(1, n // 2)

    def _map(fn: Any, cnt: int) -> List[Dict[str, Any]]:
        if args.workers <= 1 or cnt <= 1:
            return [fn(i) for i in range(cnt)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, cnt)) as ex:
            return list(ex.map(fn, range(cnt)))

    ro_res = _map(_run_readout_seed, n)
    eq_res = _map(_run_equal_pole_seed, n)
    s1_res = _map(_run_smooth_1d_seed, n)
    s2_res = _map(_run_smooth_2d_seed, n)
    st_res = _map(_run_structure_seed, n)
    lf_res = _map(_run_lifelong_seed, n_lf)

    summary = {
        "audit": audit,
        "readout": {
            "seeds": n,
            "stress_c0_solved": sum(r["stress_ok"] for r in ro_res),
            "identifiability_solved": sum(r["ident_ok"] for r in ro_res),
            "xor2_solved": sum(r["xor2_ok"] for r in ro_res),
            "grow_xor3_solved": sum(r["grow_xor3_ok"] for r in ro_res),
            "median_ops": _median_int([r["ops"] for r in ro_res]),
        },
        "equal_pole_nullspace": {
            "seeds": n,
            "solved": sum(r["ok"] for r in eq_res),
            "zero_epoch_viol_rate": sum(r["zero_epoch_viol"] for r in eq_res),
            "median_ops": _median_int([r["ops"] for r in eq_res]),
        },
        "smooth_1d": {
            "seeds": n,
            "solved": sum(r["ok"] for r in s1_res),
            "clunity_median_rmse_per_1000": _median_int([r["cl_rmse"] for r in s1_res]),
            "clunity_median_r2_per_1000": _median_int([r["cl_r2"] for r in s1_res]),
            "float64_mlp_median_rmse_per_1000": _median_int([r["mlp_rmse"] for r in s1_res]),
            "float64_mlp_median_r2_per_1000": _median_int([r["mlp_r2"] for r in s1_res]),
            "median_ops": _median_int([r["ops"] for r in s1_res]),
        },
        "smooth_2d": {
            "seeds": n,
            "solved": sum(r["ok"] for r in s2_res),
            "clunity_median_rmse_per_1000": _median_int([r["cl_rmse"] for r in s2_res]),
            "clunity_median_r2_per_1000": _median_int([r["cl_r2"] for r in s2_res]),
            "float64_mlp_median_rmse_per_1000": _median_int([r["mlp_rmse"] for r in s2_res]),
            "float64_mlp_median_r2_per_1000": _median_int([r["mlp_r2"] for r in s2_res]),
            "median_ops": _median_int([r["ops"] for r in s2_res]),
        },
        "structure": {
            "seeds": n,
            "rewire_solved": sum(r["rewire_ok"] for r in st_res),
            "m8_solved": sum(r["m8_ok"] for r in st_res),
            "m8_median_queries": _median_int([r["m8_queries"] for r in st_res]),
            "k24_factor_solved": sum(r["k24_ok"] for r in st_res),
            "k24_median_queries": _median_int([r["k24_queries"] for r in st_res]),
            "k8_mitosis_solved": sum(r["k8_ok"] for r in st_res),
            "k8_median_queries": _median_int([r["k8_queries"] for r in st_res]),
            "coupled_infeasible_solved": sum(r["coupled_infeasible_ok"] for r in st_res),
        },
        "lifelong_4_regime": {
            "seeds": n_lf,
            "solved": sum(r["ok"] for r in lf_res),
            "median_ops": _median_int([r["ops"] for r in lf_res]),
        },
    }

    metrics_doc = {"summary": summary, "per_seed": {"readout": ro_res, "equal_pole": eq_res, "smooth_1d": s1_res, "smooth_2d": s2_res, "structure": st_res, "lifelong": lf_res}}
    profile_doc = {
        "audit": audit,
        "deterministic_ops": {
            "readout_total_ops": sum(r["ops"] for r in ro_res),
            "equal_pole_total_ops": sum(r["ops"] for r in eq_res),
            "smooth_1d_total_ops": sum(r["ops"] for r in s1_res),
            "smooth_2d_total_ops": sum(r["ops"] for r in s2_res),
            "lifelong_total_ops": sum(r["ops"] for r in lf_res),
            "m8_total_queries": sum(r["m8_queries"] for r in st_res),
            "k24_total_queries": sum(r["k24_queries"] for r in st_res),
            "k8_total_queries": sum(r["k8_queries"] for r in st_res),
        },
    }
    replay_doc = {
        "first_seeds": {
            "readout": ro_res[0],
            "equal_pole": eq_res[0],
            "smooth_1d": s1_res[0],
            "smooth_2d": s2_res[0],
            "structure": st_res[0],
            "lifelong": lf_res[0],
        },
    }

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    for fname, obj in (
        ("clunity_min_unified_deterministic_metrics.json", metrics_doc),
        ("clunity_min_unified_runtime_profile.json", profile_doc),
        ("clunity_min_unified_replay_sample.json", replay_doc),
    ):
        assert_no_floats(obj, fname)
        out_p = os.path.join(ROOT, "results", fname)
        raw = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        open(out_p, "w", encoding="utf-8", newline="\n").write(raw)
        print(f"WROTE {fname}: sha256={hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]} len={len(raw)}")
    print(f"SUMMARY={json.dumps(summary, sort_keys=True)} | WALL={time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
