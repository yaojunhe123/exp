"""Executable Acceptance Runner for CLUnity Reference Implementation v1 (5-Primitive Spec).

Runs all Section 5 & Section 8 checks, exports the 3-part canonical integer JSON deliverables
(`program.json`, `snapshot.json`, `provenance_and_receipts.json`), verifies provenance-deleted
replay, and writes deterministic zero-float report `results/ref_v1_acceptance_report.json`.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.dont_write_bytecode = True

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clunity_ref_v1 import (
    Bipolar,
    BlindBoxEnvironment,
    Committed,
    ContractCase,
    ExternalFrame,
    LiveGraph,
    LiveSnapshot,
    ResourceLedger,
    TaskContract,
    assert_no_floats,
    build_local_g_rule_proposal,
    build_section5_peer_two_node,
    build_section5_single_node,
    canonical_json_dumps,
    canonical_sha256,
    check_and_commit,
    diagnose_and_revise_blind,
    discover_product_factors,
    make_identical_blind_start_graph,
    make_initial_snapshot,
    package_subgraph,
    step_graph,
    verify_physical_fusion_equivalence,
)


def main() -> int:
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Section 5 exact 3-tick trace & exhaustive 32+64 single vs peer comparison
    gp_single, prov_single = build_section5_single_node(version=1, capacity_limit=16, init_vw=(2, 1))
    gp_peer, prov_peer = build_section5_peer_two_node(version=1, node_capacity_limit=4, init_vw=(2, 1))

    s_s = make_initial_snapshot(gp_single)
    s_p = make_initial_snapshot(gp_peer)
    led_s = ResourceLedger()
    led_p = ResourceLedger()
    led_s.snapshot_graph_footprint(gp_single)
    led_p.snapshot_graph_footprint(gp_peer)

    trace_rows = []
    for tick_i, act in enumerate(("STEP", "STEP", "HOLD"), start=1):
        v_pre, w_pre = s_p.bucket_map()["V"], s_p.bucket_map()["W"]
        rs = step_graph(gp_single, s_s, ExternalFrame(actions={"*": act}), ledger=led_s)
        rp = step_graph(gp_peer, s_p, ExternalFrame(actions={"*": act}), ledger=led_p)
        obs_s = rs.receiver_observations[0].slot_dict()
        obs_p = rp.receiver_observations[0].slot_dict()
        assert obs_s == obs_p
        s_s = rs.snapshot_next
        s_p = rp.snapshot_next
        v_post, w_post = s_p.bucket_map()["V"], s_p.bucket_map()["W"]
        assert s_s.bucket_map()["A"] == 4 * v_post + w_post
        trace_rows.append(
            {
                "action": act,
                "post_vw": [v_post, w_post],
                "pre_vw": [v_pre, w_pre],
                "received_new_field": obs_p["new_field"],
                "received_old_field": obs_p["old_field"],
                "single_eq_peer": 1,
                "stress_single": [n.stress for n in rs.node_observations],
                "stress_peer": [n.stress for n in rp.node_observations],
                "tick": tick_i,
            }
        )

    # Exhaustive 32 single-step + 64 two-step verification
    corr = [({"V": v, "W": w}, {"A": 4 * v + w}) for v in range(4) for w in range(4)]
    led_ver = ResourceLedger()
    fusion_ok, fusion_msg = verify_physical_fusion_equivalence(gp_peer, gp_single, corr, ("HOLD", "STEP"), ledger=led_ver)
    assert fusion_ok, fusion_msg

    # Package peer subgraph
    pkg = package_subgraph(gp_peer, ("V", "W"), "pkg_VW")

    # 2. Scrambled 16-state unknown factor & condition-class discovery
    vw_to_id = {(v, w): (7 * (4 * v + w) + 5) % 16 for v in range(4) for w in range(4)}
    id_to_vw = {sid: vw for vw, sid in vw_to_id.items()}
    trans = {}
    for sid in range(16):
        v, w = id_to_vw[sid]
        trans[(sid, "HOLD")] = sid
        trans[(sid, "STEP_V")] = vw_to_id[((v + 1) % 4, w)]
        trans[(sid, "STEP_COUPLED")] = vw_to_id[(v, (w + (v % 2)) % 4)]
    led_disc = ResourceLedger()
    fac = discover_product_factors(range(16), ("HOLD", "STEP_V", "STEP_COUPLED"), trans, ledger=led_disc)
    assert fac is not None and fac.u_size == 4 and fac.w_size == 4 and fac.num_cond_classes == 2

    # 3. Export 3-part deliverables for both single & peer deployments and verify runtime-only reload
    lg_single = LiveGraph(gp_single, prov_single)
    lg_peer = LiveGraph(gp_peer, prov_peer)
    d_single = lg_single.save_deliverables(results_dir / "deliverables_single")
    d_peer = lg_peer.save_deliverables(results_dir / "deliverables_peer")
    gp_s_re, snap_s_re = LiveGraph.load_runtime_only(d_single["program_json"], d_single["snapshot_json"])
    gp_p_re, snap_p_re = LiveGraph.load_runtime_only(d_peer["program_json"], d_peer["snapshot_json"])
    assert gp_s_re.graph_digest() == gp_single.graph_digest()
    assert gp_p_re.graph_digest() == gp_peer.graph_digest()

    # 4. Stage 2: In-Node Factored Local G-Only Repair vs Peer V->W->B Honest Comparison
    new_g_step = lambda w, act, c: w if act == "HOLD" else (w + (3 if c == 1 else 0)) % 4
    old_v_s = TaskContract(
        contract_id="old_v_stage2",
        receiver_id="B",
        field_name="old_field",
        cases=tuple(
            ContractCase(f"ovs_{v}_{w}", (("A", 4 * v + w),), ("STEP", "HOLD"), "B", "old_field", (v, (v + 1) % 4))
            for v in range(4)
            for w in range(4)
        ),
        immutable_old=True,
        owner_factor="F",
    )
    lg_s2_single = LiveGraph(gp_single, prov_single, contracts=(old_v_s,))
    old_f_tbl = gp_single.node_program("A").factored_transition.factor_map()["F"]  # type: ignore[union-attr]
    new_c_s2_single = TaskContract(
        contract_id="new_g_stage2_single",
        receiver_id="B",
        field_name="new_field",
        cases=tuple(
            ContractCase(
                f"ngs_{v}_{w}",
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
    prop_s2_single = build_local_g_rule_proposal(
        base_gp=gp_single,
        base_prov=prov_single,
        base_step_seq=0,
        target_node_id="A",
        m_size=4,
        f_step=lambda v, act: v if act == "HOLD" else (v + 1) % 4,
        new_g_step=new_g_step,
        new_u_cond_classes=(0, 1, 0, 1),
        new_contracts=(new_c_s2_single,),
        receipt_uids=(),
    )
    cres_s2_single = check_and_commit(lg_s2_single, prop_s2_single)
    assert isinstance(cres_s2_single, Committed)
    new_pa = lg_s2_single.graph_program.node_program("A")
    assert new_pa.transitions == () and new_pa.factored_transition is not None
    assert new_pa.factored_transition.factor_map()["F"] == old_f_tbl

    old_v_p = TaskContract(
        contract_id="old_v_stage2_peer",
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
    lg_s2_peer = LiveGraph(gp_peer, prov_peer, contracts=(old_v_p,))
    new_c_s2_peer = TaskContract(
        contract_id="new_g_stage2_peer",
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
    prop_s2_peer = build_local_g_rule_proposal(
        base_gp=gp_peer,
        base_prov=prov_peer,
        base_step_seq=0,
        target_node_id="W",
        m_size=4,
        f_step=lambda v, act: v if act == "HOLD" else (v + 1) % 4,
        new_g_step=new_g_step,
        new_u_cond_classes=(0, 1, 0, 1),
        new_contracts=(new_c_s2_peer,),
        receipt_uids=(),
    )
    cres_s2_peer = check_and_commit(lg_s2_peer, prop_s2_peer)
    assert isinstance(cres_s2_peer, Committed)

    # Separately meter post-commit 32-tick steady-state runtime (all 16 states × 2 actions) on clean ledgers!
    run_led_single = ResourceLedger()
    run_led_peer = ResourceLedger()
    run_led_single.snapshot_graph_footprint(lg_s2_single.graph_program)
    run_led_peer.snapshot_graph_footprint(lg_s2_peer.graph_program)
    for v in range(4):
        for w in range(4):
            for act in ("HOLD", "STEP"):
                rs = step_graph(
                    lg_s2_single.graph_program,
                    LiveSnapshot(2, 0, 0, (("A", 4 * v + w),), ()),
                    ExternalFrame(actions={"*": act}),
                    ledger=run_led_single,
                )
                rp = step_graph(
                    lg_s2_peer.graph_program,
                    LiveSnapshot(2, 0, 0, (("V", v), ("W", w)), ()),
                    ExternalFrame(actions={"*": act}),
                    ledger=run_led_peer,
                )
                assert rs.receiver_observations[0].slot_dict() == rp.receiver_observations[0].slot_dict()
                q_n = rs.snapshot_next.bucket_map()["A"]
                assert (q_n // 4, q_n % 4) == (rp.snapshot_next.bucket_map()["V"], rp.snapshot_next.bucket_map()["W"])

    stage2_comparison = {
        "in_node_factored_single": {
            "commit_verification_ledger": lg_s2_single.ledger.to_json(),
            "f_byte_identical": 1,
            "f_entries": len(new_pa.factored_transition.factor_map()["F"].local_transitions),
            "flat_joint_transitions": len(new_pa.transitions),
            "g_entries": len(new_pa.factored_transition.factor_map()["G"].local_transitions),
            "post_commit_32tick_runtime_ledger": run_led_single.to_json(),
            "reused_proofs_verified": list(cres_s2_single.reused_proofs_verified),
        },
        "peer_two_node_split": {
            "commit_verification_ledger": lg_s2_peer.ledger.to_json(),
            "post_commit_32tick_runtime_ledger": run_led_peer.to_json(),
            "reused_proofs_verified": list(cres_s2_peer.reused_proofs_verified),
        },
    }

    # 5. Stage 3: Identical-Start Blind Diagnosis Across All 4 (+1 Adversarial) Blind-Box Worlds
    blind_worlds = (
        "BLIND_REFINE_BUCKET",
        "BLIND_MITOSIS_SPLIT",
        "BLIND_SWITCH_OUT_EDGE",
        "BLIND_UNKNOWN",
        "BLIND_ENTANGLED_OVERCAP",
    )
    blind_init_digests = set()
    blind_tick0_digests = set()
    blind_audits = []
    for w_kind in blind_worlds:
        env = BlindBoxEnvironment(w_kind)
        lg_b, _ = make_identical_blind_start_graph(delivery_oracle=env.tick0_failure_oracle)
        blind_init_digests.add(lg_b.graph_program.graph_digest())
        _, rcpt0 = lg_b.step_live(ExternalFrame(actions={"*": "HOLD"}))
        assert rcpt0 is not None
        blind_tick0_digests.add(canonical_sha256(rcpt0.public_view()))
        out_b = diagnose_and_revise_blind(lg_b, env)
        audit_b = env.referee_audit(lg_b, out_b.selected_action, revise_result=out_b.revise_result)
        assert audit_b["cause_ok"] == 1
        assert audit_b["old_contract_intact"] == 1
        assert audit_b["tick1_ok"] == 1
        if w_kind == "BLIND_ENTANGLED_OVERCAP":
            assert audit_b["obstruction_verified"] == 1
            assert audit_b["rollout_vs_true_world_ok"] == 0
        else:
            assert audit_b["rollout_vs_true_world_ok"] == 1
        blind_audits.append(audit_b)
    assert len(blind_init_digests) == 1
    assert len(blind_tick0_digests) == 1

    report = {
        "deliverable_digests": {
            "peer_graph_digest": gp_peer.graph_digest(),
            "peer_snapshot_digest": snap_p_re.to_json()["snapshot_digest"],
            "single_graph_digest": gp_single.graph_digest(),
            "single_snapshot_digest": snap_s_re.to_json()["snapshot_digest"],
        },
        "exhaustive_32_64_fusion_ok": 1 if fusion_ok else 0,
        "factor_discovery_scrambled_16": {
            "coupling_kind": fac.coupling_kind,
            "num_cond_classes": fac.num_cond_classes,
            "search_steps": fac.search_steps,
            "u_condition_classes": list(fac.u_condition_classes),
            "u_size": fac.u_size,
            "w_size": fac.w_size,
        },
        "ledger_peer_3tick": led_p.to_json(),
        "ledger_single_3tick": led_s.to_json(),
        "package_vw": {
            "exit_node_id": pkg.exit_node_id,
            "internal_edge_count": pkg.internal_edge_count,
            "joint_product_states": pkg.joint_product_states,
            "physical_node_count": pkg.physical_node_count,
            "total_child_buckets": pkg.total_child_buckets,
        },
        "section5_3tick_trace": trace_rows,
        "spec_version": "CLUnity_Ref_v1_5Prim_Stage1_3",
        "stage2_factored_local_repair_vs_peer": stage2_comparison,
        "stage3_blind_diagnosis_audits": {
            "identical_start_graph_digest": next(iter(blind_init_digests)),
            "identical_tick0_receipt_digest": next(iter(blind_tick0_digests)),
            "worlds": blind_audits,
        },
    }
    assert_no_floats(report)
    out_path = results_dir / "ref_v1_acceptance_report.json"
    out_text = canonical_json_dumps(report)
    out_path.write_text(out_text, encoding="utf-8")

    sha = canonical_sha256(report)
    print(f"ACCEPTANCE_REPORT_OK=True | SHA256={sha[:12]} | FLOATS=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
