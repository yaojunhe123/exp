"""Phase 2 Zero-Leak AST, Deep Hidden-State (m=4,5,8), 4x5 Product Factorization, Mitosis & Red-Team Commit Gate Tests."""

from __future__ import annotations

import ast
import pathlib

from clunity_ref_v2 import ExternalFrameV2, GraphProgramV2, NodeProgram, TransitionEntry, assert_no_floats
from native_clunity_v2.envs import (
    ALL_V2_STAGES,
    compute_exact_max_distinguishing_depth,
    evaluate_product_referee,
    generate_deep_hidden_state_task_v2,
    generate_product_mitosis_4x5_task_v2,
    run_isolated_deep_state_episode,
    run_isolated_product_mitosis_episode,
    validate_and_commit_phase2_proposal,
)
from native_clunity_v2.envs.phase2_product_mitosis import (
    ProductMitosisTaskV2,
    _build_initial_product_live_graph,
    _sim_candidate_sequence,
)
from native_clunity_v2.learner.r3_online_factor import discover_and_certify_product_factors, recover_compatible_live_states

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_phase2_ast_zero_leak_and_no_stage_names():
    """Verifies learner/ imports zero forbidden modules, zero L*/RPNI, and zero Phase 1/2 stage names."""
    learner_dir = REPO_ROOT / "native_clunity_v2" / "learner"
    forbidden_tokens = (
        "blackbox_learner",
        "native_clunity.",
        "native_clunity_v2.envs",
        "clunity_ref_v1",
        "commit_engine",
        "compiler",
        "reviser",
    )
    forbidden_stages = tuple(ALL_V2_STAGES) + (
        "stage6_online_principal_drift",
        "stage5b_decoupled_stress",
        "stage7_equal_net_stress_capability",
        "stage8_deep_hidden_state",
        "stage9_product_mitosis_4x5",
        "stage9b_hidden_coupling_4x5",
    )
    forbidden_algos = ("rpni", "l_star", "lstar", "hankel", "equivalence_oracle")
    for pyf in sorted(learner_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        lower_src = src.lower()
        tree = ast.parse(src, filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert all(ft not in alias.name for ft in forbidden_tokens)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert all(ft not in node.module for ft in forbidden_tokens)
            elif isinstance(node, ast.Name):
                low_id = node.id.lower()
                tokens = set(low_id.split("_"))
                assert not (tokens & {"rpni", "lstar", "hankel"}) and low_id not in forbidden_algos
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                low_name = node.name.lower()
                tokens = set(low_name.split("_"))
                assert not (tokens & {"rpni", "lstar", "hankel"}) and low_name not in forbidden_algos
        for st_name in forbidden_stages:
            assert st_name not in src


def test_phase2_deep_hidden_state_m4_m5_m8_and_cap4_ablation():
    """Verifies exact depth m-2: Cap4 solves m=4,5 & hits depth wall on m=8; Adaptive solves m=4,5,8 with depth=6."""
    for seed_base, m_val, expected_depth in ((4000, 4, 2), (4001, 5, 3), (4002, 8, 6)):
        task = generate_deep_hidden_state_task_v2(seed_base, forced_m=m_val)
        assert task.task_summary["true_max_distinguishing_depth"] == expected_depth
        n_r, n_p, max_d = compute_exact_max_distinguishing_depth(
            list(range(m_val)),
            task.seq_init_state,
            task.seq_alphabet,
            task.seq_trans or {},
            task.seq_state_out or {},
        )
        assert (n_r, n_p, max_d) == (m_val, m_val * (m_val - 1) // 2, expected_depth)

        cap4_res = run_isolated_deep_state_episode(
            task,
            group_name="ActiveSuffix_Cap4",
            mode="deep_suffix_seq",
            max_buckets=16,
            max_suffix_len=4,
            learner_seed=910000 + seed_base,
            eval_seed=920000 + seed_base,
        )
        cap4 = cap4_res.deterministic_record
        assert_no_floats(cap4)
        if m_val in (4, 5):
            assert cap4["exact_match"] == 1
        else:
            assert cap4["exact_match"] == 0
            assert cap4["learner_max_witness_suffix_depth"] <= 4

        adp_res = run_isolated_deep_state_episode(
            task,
            group_name="ActiveSuffix_Adaptive",
            mode="deep_suffix_seq",
            max_buckets=16,
            max_suffix_len=None,
            learner_seed=910000 + seed_base,
            eval_seed=920000 + seed_base,
            include_replay_bundle=(m_val == 8),
        )
        adp = adp_res.deterministic_record
        assert_no_floats(adp)
        assert adp["exact_match"] == 1
        assert adp["host_gate4_ok"] == 1
        assert adp["num_buckets_final"] == m_val
        if m_val == 8:
            assert adp["learner_max_witness_suffix_depth"] == 6
            assert_no_floats(adp_res.replay_bundle)


def test_phase2_4x5_in_node_k24_vs_capacity_mitosis_k8_and_in_flight_packet():
    """Tests 4x5: K=24 learns in-node FactoredTransitionProgram without split; K=8 proves wall & commits 2-node mitosis."""
    for seed in (5000, 5001):
        task = generate_product_mitosis_4x5_task_v2(seed, coupled=False)
        assert task.task_summary["reachable_states"] == 20
        assert task.task_summary["distinguishable_pairs"] == 190

        # K=24: Factored_InNode & Factored_Mitosis both learn in-node factorization with 1 physical node!
        for grp, allow_mit in (("Factored_InNode_K24", False), ("Factored_Mitosis_K24", True)):
            res24 = run_isolated_product_mitosis_episode(
                task,
                group_name=grp,
                max_buckets=24,
                allow_product_factor=True,
                allow_mitosis=allow_mit,
                learner_seed=930000 + seed,
                eval_seed=940000 + seed,
                include_replay_bundle=(grp == "Factored_Mitosis_K24" and seed == 5000),
            )
            r24 = res24.deterministic_record
            assert_no_floats(r24)
            assert r24["exact_match"] == 1
            assert r24["num_nodes_final"] == 1
            assert r24["uses_factored_transition"] == 1
            assert r24["mitosis_triggered"] == 0
            assert r24["first_post_commit_mix_ok"] == 1
            assert r24["in_flight_old_pkt_preserved"] == 1
            assert r24["in_flight_old_pkt_delivered"] == 1
            assert r24["post_commit_steady_loss"] == 0
            assert r24["post_commit_pipe_violations"] == 0
            assert r24["referee_exact_match"] == 1
            assert r24["joint_states_explored_at_factor_discovery"] < 20
            if res24.replay_bundle is not None:
                assert_no_floats(res24.replay_bundle)

        # K=8: Flat_K8 and Factored_InNode_K8 hit capacity wall; Factored_Mitosis_K8 commits 2-node mitosis!
        f8 = run_isolated_product_mitosis_episode(
            task,
            group_name="Flat_K8",
            max_buckets=8,
            allow_product_factor=False,
            allow_mitosis=False,
            learner_seed=930000 + seed,
            eval_seed=940000 + seed,
        ).deterministic_record
        assert f8["exact_match"] == 0
        assert f8["outcome_status"] == "CAPACITY_WALL_FLAT"
        assert f8["host_commits_committed"] == 0

        fi8 = run_isolated_product_mitosis_episode(
            task,
            group_name="Factored_InNode_K8",
            max_buckets=8,
            allow_product_factor=True,
            allow_mitosis=False,
            learner_seed=930000 + seed,
            eval_seed=940000 + seed,
        ).deterministic_record
        assert fi8["exact_match"] == 0
        assert fi8["outcome_status"] == "CAPACITY_WALL_NO_MITOSIS"
        assert fi8["host_commits_committed"] == 0

        res_m8 = run_isolated_product_mitosis_episode(
            task,
            group_name="Factored_Mitosis_K8",
            max_buckets=8,
            allow_product_factor=True,
            allow_mitosis=True,
            learner_seed=930000 + seed,
            eval_seed=940000 + seed,
            include_replay_bundle=(seed == 5000),
        )
        m8 = res_m8.deterministic_record
        assert_no_floats(m8)
        assert m8["exact_match"] == 1
        assert m8["num_nodes_final"] == 2
        assert m8["mitosis_triggered"] == 1
        assert m8["uses_factored_transition"] == 0
        assert m8["capacity_wall_witness_present"] == 1
        assert m8["handoff_wait_unknown_count"] >= 1
        assert m8["first_post_commit_mix_ok"] == 1
        assert m8["in_flight_old_pkt_preserved"] == 1
        assert m8["in_flight_old_pkt_delivered"] == 1
        assert m8["post_commit_steady_loss"] == 0
        assert m8["post_commit_pipe_violations"] == 0
        assert m8["referee_exact_match"] == 1
        assert m8["joint_states_explored_at_factor_discovery"] < 20


def test_phase2_hidden_coupling_negative_control_full_and_tight_budget():
    """Hidden unseen-cell coupling MUST trigger COUPLING_DETECTED (full budget) or Unknown abstention (tight budget), NEVER false independence."""
    for seed in (6000, 6001):
        task_full = generate_product_mitosis_4x5_task_v2(seed, coupled=True, max_queries=220)
        for grp, max_b, allow_mit in (("Factored_InNode_K24", 24, False), ("Factored_Mitosis_K8", 8, True)):
            rec = run_isolated_product_mitosis_episode(
                task_full,
                group_name=grp,
                max_buckets=max_b,
                allow_product_factor=True,
                allow_mitosis=allow_mit,
                learner_seed=950000 + seed,
                eval_seed=960000 + seed,
                include_replay_bundle=(grp == "Factored_InNode_K24" and seed == 6000),
            ).deterministic_record
            assert_no_floats(rec)
            assert rec["coupling_detected"] == 1
            assert rec["false_independence_commit"] == 0
            assert rec["outcome_status"] == "COUPLING_DETECTED"
            assert rec["host_commits_committed"] == 0

        # Tight budget (before all 80 cross-interventions complete): MUST abstain Unknown, NEVER certify prematurely!
        task_tight = generate_product_mitosis_4x5_task_v2(seed, coupled=True, max_queries=75)
        rec_t = run_isolated_product_mitosis_episode(
            task_tight,
            group_name="TightBudget_Mitosis_K8",
            max_buckets=8,
            allow_product_factor=True,
            allow_mitosis=True,
            learner_seed=950000 + seed,
            eval_seed=960000 + seed,
        ).deterministic_record
        assert_no_floats(rec_t)
        assert rec_t["false_independence_commit"] == 0
        assert rec_t["learner_unknown_count"] >= 1
        assert rec_t["outcome_status"] == "UNKNOWN_INCOMPLETE_CROSS_INTERVENTION"
        assert rec_t["host_commits_committed"] == 0


def test_phase2_redteam_commit_gate_all_six_attack_vectors():
    """Directly attacks `validate_and_commit_phase2_proposal` across all 6 red-team bypasses."""
    task = generate_product_mitosis_4x5_task_v2(5000, coupled=False, max_queries=220)
    gp0_24, _ = _build_initial_product_live_graph(task, max_buckets=24)

    # First collect a genuine certified discovery on an offline copy to produce realistic candidate programs/certs
    probe_db: Dict[Tuple[str, ...], Tuple[int, ...]] = {}

    def q_fn(seq: Tuple[str, ...]) -> Tuple[int, ...]:
        outs = task.run_probe_seq(seq)
        probe_db[seq] = outs
        return outs

    # Need a probe_db for K=24 and K=8
    out_24 = discover_and_certify_product_factors(
        task.alpha,
        q_fn,
        base_gp=gp0_24,
        node_capacity=24,
        max_ep_len=task.max_ep_len,
        allow_mitosis=False,
        query_counter_fn=lambda: (len(probe_db), sum(len(s) + 1 for s in probe_db)),
        rng_seed=1,
    )
    assert out_24.candidate_gp is not None
    gp_k24 = out_24.candidate_gp

    gp0_8, _ = _build_initial_product_live_graph(task, max_buckets=8)
    out_8 = discover_and_certify_product_factors(
        task.alpha,
        q_fn,
        base_gp=gp0_8,
        node_capacity=8,
        max_ep_len=task.max_ep_len,
        allow_mitosis=True,
        query_counter_fn=lambda: (len(probe_db), sum(len(s) + 1 for s in probe_db)),
        rng_seed=1,
    )
    assert out_8.candidate_gp is not None
    gp_k8 = out_8.candidate_gp

    def make_live_env_with_subset(max_b: int, seqs: Sequence[Tuple[str, ...]], ticks_run: int):
        gp0_x, lg_x = _build_initial_product_live_graph(task, max_buckets=max_b)
        pmap: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}
        l_hist: List[Tuple[str, int]] = []
        s_tr = task.live_init_state
        for t in range(ticks_run):
            act = task.live_actions[t]
            y = int(task.state_out[s_tr])
            lg_x.step_live(ExternalFrameV2(actions={"N0": act}))
            l_hist.append((act, y))
            s_tr = task.trans[(s_tr, act)]
        uids = []
        for idx_s, sq in enumerate(seqs):
            outs = probe_db[sq]
            uid = f"rt_pr_{idx_s}"
            rec = lg_x.oracle.issue_receipt(
                receipt_uid=uid,
                graph_version=lg_x.gp.graph_version,
                tick_idx=lg_x.snapshot.tick_idx,
                live_step_seq=lg_x.snapshot.live_step_seq,
                direction="probe",
                task_scope="mix_deliver",
                source_id="N0",
                target_id="OUT",
                request_id=f"r_{idx_s}",
                request_payload=(("seq", ",".join(sq)),),
                observed_value=outs[-1],
                delivery_ok=True,
                actual_cost_ops=1,
            )
            lg_x.record_receipt(rec)
            pmap[uid] = (sq, outs)
            uids.append(uid)
        return gp0_x, lg_x, pmap, uids, l_hist

    all_seqs = sorted(probe_db.keys(), key=lambda x: (len(x), x))

    # Attack 1: Incomplete cross-intervention receipts (only half of probes registered)
    gp0_a1, lg_a1, pmap_a1, uids_a1, hist_a1 = make_live_env_with_subset(24, all_seqs[:20], 14)
    compat_24, uniq_24 = recover_compatible_live_states(gp_k24, {"N0": None}, hist_a1)
    assert uniq_24 and len(compat_24) == 1
    out_a1 = validate_and_commit_phase2_proposal(
        live_graph=lg_a1, gp0=gp0_a1, cand_gp=gp_k24,
        proposed_focus={"N0": None}, proposed_live_buckets={"N0": compat_24[0][0]},
        factor_cert_meta=out_24.factor_cert_meta, capacity_wall_witness={},
        evidence_receipt_uids=uids_a1, probe_receipt_map=pmap_a1, live_history=hist_a1,
        commit_token="rt_a1", proposal_id="rt_a1", max_buckets=24,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_a1.status == "Rejected" and "INSUFFICIENT_CROSS_INTERVENTION_EVIDENCE" in out_a1.reason

    # Attack 2: Unnecessary physical mitosis at K=24 (20 <= 24) even with all receipts!
    gp0_a2, lg_a2, pmap_a2, uids_a2, hist_a2 = make_live_env_with_subset(24, all_seqs, 14)
    compat_8, uniq_8 = recover_compatible_live_states(gp_k8, {"N0": "N0_L", "N0_L": None}, hist_a2)
    assert uniq_8 and len(compat_8) == 1
    # Adjust gp_k8 capacity_limit to 24 as an adversary proposing unnecessary split at K=24
    out_a2 = validate_and_commit_phase2_proposal(
        live_graph=lg_a2, gp0=gp0_a2, cand_gp=gp_k8,
        proposed_focus={"N0": "N0_L", "N0_L": None},
        proposed_live_buckets={"N0": compat_8[0][0], "N0_L": compat_8[0][1]},
        factor_cert_meta=out_8.factor_cert_meta, capacity_wall_witness=out_8.capacity_wall_witness,
        evidence_receipt_uids=uids_a2, probe_receipt_map=pmap_a2, live_history=hist_a2,
        commit_token="rt_a2", proposal_id="rt_a2", max_buckets=24,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_a2.status == "Rejected" and "CAPACITY_WALL_NOT_PROVEN" in out_a2.reason

    # Attack 3: Physical mitosis at K=8 with missing/invalid capacity_wall_witness
    gp0_a3, lg_a3, pmap_a3, uids_a3, hist_a3 = make_live_env_with_subset(8, all_seqs, 14)
    out_a3 = validate_and_commit_phase2_proposal(
        live_graph=lg_a3, gp0=gp0_a3, cand_gp=gp_k8,
        proposed_focus={"N0": "N0_L", "N0_L": None},
        proposed_live_buckets={"N0": compat_8[0][0], "N0_L": compat_8[0][1]},
        factor_cert_meta=out_8.factor_cert_meta, capacity_wall_witness={},
        evidence_receipt_uids=uids_a3, probe_receipt_map=pmap_a3, live_history=hist_a3,
        commit_token="rt_a3", proposal_id="rt_a3", max_buckets=8,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_a3.status == "Rejected" and "INVALID_CAPACITY_WALL_WITNESS" in out_a3.reason

    # Attack 4: Premature ambiguous hot-handoff commit at tick 1 (|C_1| > 1 spanning multiple Moore classes)
    gp0_a4, lg_a4, pmap_a4, uids_a4, hist_a4 = make_live_env_with_subset(8, all_seqs, 1)
    compat_ambig, uniq_ambig = recover_compatible_live_states(gp_k8, {"N0": "N0_L", "N0_L": None}, hist_a4)
    assert not uniq_ambig and len(compat_ambig) > 1
    out_a4 = validate_and_commit_phase2_proposal(
        live_graph=lg_a4, gp0=gp0_a4, cand_gp=gp_k8,
        proposed_focus={"N0": "N0_L", "N0_L": None},
        proposed_live_buckets={"N0": compat_ambig[0][0], "N0_L": compat_ambig[0][1]},
        factor_cert_meta=out_8.factor_cert_meta, capacity_wall_witness=out_8.capacity_wall_witness,
        evidence_receipt_uids=uids_a4, probe_receipt_map=pmap_a4, live_history=hist_a4,
        commit_token="rt_a4", proposal_id="rt_a4", max_buckets=8,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_a4.status == "Rejected" and out_a4.reason == "AMBIGUOUS_HANDOFF_DISTINGUISHABLE_FUTURE_OUTPUTS"

    # Attack 5: Inconsistent handoff bucket index at unique state
    wrong_bR = (compat_8[0][0] + 1) % 5
    out_a5 = validate_and_commit_phase2_proposal(
        live_graph=lg_a3, gp0=gp0_a3, cand_gp=gp_k8,
        proposed_focus={"N0": "N0_L", "N0_L": None},
        proposed_live_buckets={"N0": wrong_bR, "N0_L": compat_8[0][1]},
        factor_cert_meta=out_8.factor_cert_meta, capacity_wall_witness=out_8.capacity_wall_witness,
        evidence_receipt_uids=uids_a3, probe_receipt_map=pmap_a3, live_history=hist_a3,
        commit_token="rt_a5", proposal_id="rt_a5", max_buckets=8,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_a5.status == "Rejected" and out_a5.reason == "HANDOFF_STATE_INCONSISTENT_WITH_LIVE_HISTORY"

    # Attack 6: On coupled=True, register a genuine coupling counterexample receipt, then propose independent model omitting it!
    task_c = generate_product_mitosis_4x5_task_v2(6000, coupled=True, max_queries=220)
    gp0_c, lg_c = _build_initial_product_live_graph(task_c, max_buckets=24)
    qL_c, qR_c, a_c = task_c.coupling_cell  # type: ignore[misc]
    # Register receipts matching uncoupled subset plus ONE coupling receipt from true machine
    # Use out_24 meta/program built from uncoupled task_c probes up to first mismatch
    pmap_c: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}
    uids_c_partial: List[str] = []
    # Run 1 tick to build minimal live history
    hist_c: List[Tuple[str, int]] = []
    s_tc = task_c.live_init_state
    for t in range(14):
        act = task_c.live_actions[t]
        lg_c.step_live(ExternalFrameV2(actions={"N0": act}))
        hist_c.append((act, int(task_c.state_out[s_tc])))
        s_tc = task_c.trans[(s_tc, act)]
    # Discover uncoupled factors on partial cache (skipping coupled seq) and register honest coupled witness in lg_c!
    probe_c_ok: Dict[Tuple[str, ...], Tuple[int, ...]] = {}
    for sq in all_seqs[:20]:
        outs_c = task_c.run_probe_seq(sq)
        probe_c_ok[sq] = outs_c
    # Also find actual coupling witness sequence directly on task_c
    out_c_disc = discover_and_certify_product_factors(
        task_c.alpha,
        task_c.run_probe_seq,
        base_gp=gp0_c,
        node_capacity=24,
        max_ep_len=task_c.max_ep_len,
        allow_mitosis=False,
        query_counter_fn=lambda: (0, 0),
        rng_seed=1,
    )
    assert out_c_disc.status == "COUPLING_DETECTED"
    coupled_seq = tuple(out_c_disc.coupling_witness["seq"])
    coupled_outs = task_c.run_probe_seq(coupled_seq)
    rec_coupl = lg_c.oracle.issue_receipt(
        receipt_uid="rcpt_coupling_witness",
        graph_version=lg_c.gp.graph_version,
        tick_idx=lg_c.snapshot.tick_idx,
        live_step_seq=lg_c.snapshot.live_step_seq,
        direction="probe",
        task_scope="mix_deliver",
        source_id="N0",
        target_id="OUT",
        request_id="coupl",
        request_payload=(),
        observed_value=coupled_outs[-1],
        delivery_ok=True,
        actual_cost_ops=1,
    )
    lg_c.record_receipt(rec_coupl)
    pmap_c["rcpt_coupling_witness"] = (coupled_seq, coupled_outs)

    # Now propose an independent factored program (built pretending uncoupled) OMITTING rcpt_coupling_witness!
    # Reconstruct the uncoupled version of task_c to build a plausible independent program:
    task_c_indep = generate_product_mitosis_4x5_task_v2(6000, coupled=False, max_queries=220)
    out_c_fake = discover_and_certify_product_factors(
        task_c_indep.alpha,
        task_c_indep.run_probe_seq,
        base_gp=gp0_c,
        node_capacity=24,
        max_ep_len=task_c_indep.max_ep_len,
        allow_mitosis=False,
        query_counter_fn=lambda: (0, 0),
        rng_seed=1,
    )
    assert out_c_fake.candidate_gp is not None
    # Note out_c_fake may predict wrong or right on coupled_seq depending on task seed parity vs action roles;
    # ensure our registered coupled witness genuinely disagrees with out_c_fake.candidate_gp:
    from native_clunity_v2.envs.phase2_product_mitosis import _sim_candidate_sequence

    if _sim_candidate_sequence(out_c_fake.candidate_gp, {"N0": None}, coupled_seq) == coupled_outs:
        # Extend by 1 step so marked output exposes the coupled transition divergence
        coupled_seq = coupled_seq + (task_c.alpha[0],)
        coupled_outs = task_c.run_probe_seq(coupled_seq)
        rec_coupl2 = lg_c.oracle.issue_receipt(
            receipt_uid="rcpt_coupling_witness_2",
            graph_version=lg_c.gp.graph_version,
            tick_idx=lg_c.snapshot.tick_idx,
            live_step_seq=lg_c.snapshot.live_step_seq,
            direction="probe",
            task_scope="mix_deliver",
            source_id="N0",
            target_id="OUT",
            request_id="coupl2",
            request_payload=(),
            observed_value=coupled_outs[-1],
            delivery_ok=True,
            actual_cost_ops=1,
        )
        lg_c.record_receipt(rec_coupl2)
        pmap_c["rcpt_coupling_witness_2"] = (coupled_seq, coupled_outs)

    out_a6 = validate_and_commit_phase2_proposal(
        live_graph=lg_c, gp0=gp0_c, cand_gp=out_c_fake.candidate_gp,
        proposed_focus={"N0": None}, proposed_live_buckets={"N0": 0},
        factor_cert_meta=out_c_fake.factor_cert_meta, capacity_wall_witness={},
        evidence_receipt_uids=(),  # Adversary omits rcpt_coupling_witness!
        probe_receipt_map=pmap_c, live_history=hist_c,
        commit_token="rt_a6", proposal_id="rt_a6", max_buckets=24,
        allow_product_factor=True, allow_mitosis=False,
    )
    assert out_a6.status == "Rejected" and out_a6.reason == "COUPLING_CONTRADICTS_INDEPENDENCE"


def test_phase2_redteam_p0_duplicate_prefix_aliasing_and_hidden_coupling_k8():
    """Reproduces P0 exploit at K=8: aliased u_prefs/v_prefs with partial real coverage + hidden coupling MUST reject."""
    task_base = generate_product_mitosis_4x5_task_v2(5000, coupled=False, max_queries=220)
    probe_db: Dict[Tuple[str, ...], Tuple[int, ...]] = {}

    def q_fn(seq: Tuple[str, ...]) -> Tuple[int, ...]:
        outs = task_base.run_probe_seq(seq)
        probe_db[seq] = outs
        return outs

    gp0_8, _ = _build_initial_product_live_graph(task_base, max_buckets=8)
    out_8 = discover_and_certify_product_factors(
        task_base.alpha,
        q_fn,
        base_gp=gp0_8,
        node_capacity=8,
        max_ep_len=task_base.max_ep_len,
        allow_mitosis=True,
        query_counter_fn=lambda: (len(probe_db), sum(len(s) + 1 for s in probe_db)),
        rng_seed=1,
    )
    assert out_8.candidate_gp is not None
    gp_k8 = out_8.candidate_gp
    focus_k8 = {"N0": "N0_L", "N0_L": None}
    meta = dict(out_8.factor_cert_meta)
    u_prefs = [tuple(str(x) for x in u) for u in meta["u_prefixes"]]
    v_prefs = [tuple(str(x) for x in v) for v in meta["v_prefixes"]]
    sep_L = [tuple(str(x) for x in w) for w in meta["sep_L"]]
    sep_R = [tuple(str(x) for x in w) for w in meta["sep_R"]]
    aL = tuple(str(x) for x in meta["alpha_L"])
    aR = tuple(str(x) for x in meta["alpha_R"])

    # Pick a target cell (i_hit, j_hit, a_hit) avoided by capacity-wall prefixes+witnesses
    wall_prefs = [tuple(str(x) for x in p) for p in out_8.capacity_wall_witness["prefixes"]]
    wall_seqs = [wall_prefs[ia] + tuple(str(x) for x in w) for ia, _ib, w, _y1, _y2 in out_8.capacity_wall_witness["witnesses"]] + [
        wall_prefs[ib] + tuple(str(x) for x in w) for _ia, ib, w, _y1, _y2 in out_8.capacity_wall_witness["witnesses"]
    ]

    def trace_true_edges(task_obj: ProductMitosisTaskV2, seq: Tuple[str, ...]) -> Set[Tuple[Tuple[int, int], str]]:
        s = task_obj.reset_state
        seen: Set[Tuple[Tuple[int, int], str]] = set()
        for a in seq:
            seen.add((s, a))
            s = task_obj.trans[(s, a)]
        return seen

    wall_edges: Set[Tuple[Tuple[int, int], str]] = set()
    for ws in wall_seqs:
        wall_edges |= trace_true_edges(task_base, ws)

    def end_true_state(seq: Tuple[str, ...]) -> Tuple[int, int]:
        s = task_base.reset_state
        for a in seq:
            s = task_base.trans[(s, a)]
        return s

    chosen_hit: Optional[Tuple[int, int, str, Tuple[int, int]]] = None
    for i_c in range(len(u_prefs) - 1, -1, -1):
        for j_c in range(len(v_prefs) - 1, -1, -1):
            st_c = end_true_state(u_prefs[i_c] + v_prefs[j_c])
            for a_c in aL:
                if (st_c, a_c) not in wall_edges:
                    chosen_hit = (i_c, j_c, a_c, st_c)
                    break
            if chosen_hit is not None:
                break
        if chosen_hit is not None:
            break
    assert chosen_hit is not None
    i_hit, j_hit, a_hit, s_hit = chosen_hit

    # Construct single-cell coupled twin mutating R on (s_hit, a_hit)
    bad_trans = dict(task_base.trans)
    sl_nxt, sr_nxt = bad_trans[(s_hit, a_hit)]
    bad_trans[(s_hit, a_hit)] = (sl_nxt, (sr_nxt + 1) % task_base.n_R)
    task_coupled_twin = ProductMitosisTaskV2(
        stage_id=task_base.stage_id,
        seed=task_base.seed,
        coupled=True,
        alpha=task_base.alpha,
        n_L=task_base.n_L,
        n_R=task_base.n_R,
        reset_state=task_base.reset_state,
        live_init_state=task_base.live_init_state,
        trans=bad_trans,
        state_out=task_base.state_out,
        live_actions=task_base.live_actions,
        max_queries=task_base.max_queries,
        max_ep_len=task_base.max_ep_len,
        coupling_cell=(s_hit[0], s_hit[1], a_hit),
        task_summary=dict(task_base.task_summary),
    )

    ref_bad = evaluate_product_referee(gp_k8, focus_k8, task_coupled_twin, eval_seed=945000)
    assert ref_bad["referee_exact_match"] == 0 and ref_bad["referee_seq_correct"] < ref_bad["referee_seq_total"]

    # Register ONLY receipts consistent with task_coupled_twin that omit prefixes routed via u_prefs[i_hit]
    safe_seqs = [
        sq
        for sq in sorted(probe_db.keys(), key=lambda x: (len(x), x))
        if (not u_prefs[i_hit] or sq[: len(u_prefs[i_hit])] != u_prefs[i_hit])
        and task_coupled_twin.run_probe_seq(sq) == _sim_candidate_sequence(gp_k8, focus_k8, sq)
    ]

    def has_prefix_cov(seqs: Sequence[Tuple[str, ...]], targ: Tuple[str, ...]) -> bool:
        L = len(targ)
        return any(len(s) >= L and s[:L] == targ for s in seqs)

    real_covered = sum(
        1
        for i in range(len(u_prefs))
        for j in range(len(v_prefs))
        for a in task_base.alpha
        if any(
            has_prefix_cov(safe_seqs, u_prefs[i] + v_prefs[j] + (a,) + suf)
            for suf in (sep_L[0], sep_L[1], sep_L[2], sep_L[3])
        )
    )
    assert real_covered < 80

    gp0_exp, lg_exp = _build_initial_product_live_graph(task_coupled_twin, max_buckets=8)
    pmap_exp: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}
    uids_exp: List[str] = []
    for idx_s, sq in enumerate(safe_seqs):
        outs_s = task_coupled_twin.run_probe_seq(sq)
        uid = f"p0_pr_{idx_s}"
        rec = lg_exp.oracle.issue_receipt(
            receipt_uid=uid,
            graph_version=lg_exp.gp.graph_version,
            tick_idx=lg_exp.snapshot.tick_idx,
            live_step_seq=lg_exp.snapshot.live_step_seq,
            direction="probe",
            task_scope="mix_deliver",
            source_id="N0",
            target_id="OUT",
            request_id=f"p0_{idx_s}",
            request_payload=(),
            observed_value=outs_s[-1],
            delivery_ok=True,
            actual_cost_ops=1,
        )
        lg_exp.record_receipt(rec)
        pmap_exp[uid] = (sq, outs_s)
        uids_exp.append(uid)

    hist_exp: List[Tuple[str, int]] = []
    s_tr = task_base.live_init_state
    for t in range(14):
        act = task_base.live_actions[t]
        lg_exp.step_live(ExternalFrameV2(actions={"N0": act}))
        hist_exp.append((act, int(task_base.state_out[s_tr])))
        s_tr = task_base.trans[(s_tr, act)]
    compat_exp, uniq_exp = recover_compatible_live_states(gp_k8, focus_k8, hist_exp)
    assert uniq_exp and len(compat_exp) == 1

    # Adversary aliases u_prefs[i_hit] to u_prefs[0] (or another index) to recycle receipts across uncovered cells
    alias_idx = 0 if i_hit != 0 else 1
    forged_u = [list(u) for u in meta["u_prefixes"]]
    forged_u[i_hit] = list(forged_u[alias_idx])
    forged_meta = dict(meta)
    forged_meta["u_prefixes"] = forged_u

    out_alias = validate_and_commit_phase2_proposal(
        live_graph=lg_exp,
        gp0=gp0_exp,
        cand_gp=gp_k8,
        proposed_focus=focus_k8,
        proposed_live_buckets={"N0": compat_exp[0][0], "N0_L": compat_exp[0][1]},
        factor_cert_meta=forged_meta,
        capacity_wall_witness=out_8.capacity_wall_witness,
        evidence_receipt_uids=uids_exp,
        probe_receipt_map=pmap_exp,
        live_history=hist_exp,
        commit_token="rt_p0_alias",
        proposal_id="rt_p0_alias",
        max_buckets=8,
        allow_product_factor=True,
        allow_mitosis=True,
    )
    assert out_alias.status == "Rejected"
    assert "INVALID_FACTOR_PREFIX_STATE_MAPPING" in out_alias.reason
    assert lg_exp.gp.node_ids() == ("N0",)

    # Additional Gate C1 checks on full genuine task_base receipts:
    all_seqs = sorted(probe_db.keys(), key=lambda x: (len(x), x))
    gp0_ok, lg_ok = _build_initial_product_live_graph(task_base, max_buckets=8)
    pmap_ok: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}
    uids_ok: List[str] = []
    for idx_s, sq in enumerate(all_seqs):
        outs_s = probe_db[sq]
        uid = f"p0_ok_{idx_s}"
        rec = lg_ok.oracle.issue_receipt(
            receipt_uid=uid,
            graph_version=lg_ok.gp.graph_version,
            tick_idx=lg_ok.snapshot.tick_idx,
            live_step_seq=lg_ok.snapshot.live_step_seq,
            direction="probe",
            task_scope="mix_deliver",
            source_id="N0",
            target_id="OUT",
            request_id=f"ok_{idx_s}",
            request_payload=(),
            observed_value=outs_s[-1],
            delivery_ok=True,
            actual_cost_ops=1,
        )
        lg_ok.record_receipt(rec)
        pmap_ok[uid] = (sq, outs_s)
        uids_ok.append(uid)
    for t in range(14):
        lg_ok.step_live(ExternalFrameV2(actions={"N0": task_base.live_actions[t]}))

    # 1. Permuted v_prefixes -> REJECTED
    perm_meta = dict(meta)
    perm_v = [list(v) for v in meta["v_prefixes"]]
    perm_v[1], perm_v[2] = perm_v[2], perm_v[1]
    perm_meta["v_prefixes"] = perm_v
    out_perm = validate_and_commit_phase2_proposal(
        live_graph=lg_ok, gp0=gp0_ok, cand_gp=gp_k8,
        proposed_focus=focus_k8,
        proposed_live_buckets={"N0": compat_exp[0][0], "N0_L": compat_exp[0][1]},
        factor_cert_meta=perm_meta, capacity_wall_witness=out_8.capacity_wall_witness,
        evidence_receipt_uids=uids_ok, probe_receipt_map=pmap_ok, live_history=hist_exp,
        commit_token="rt_p0_perm", proposal_id="rt_p0_perm", max_buckets=8,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_perm.status == "Rejected" and "INVALID_FACTOR_PREFIX_STATE_MAPPING" in out_perm.reason

    # 2. Cross-axis action smuggling inside u_prefixes -> REJECTED
    smug_meta = dict(meta)
    smug_u = [list(u) for u in meta["u_prefixes"]]
    smug_u[1] = smug_u[1] + [aR[0]]
    smug_meta["u_prefixes"] = smug_u
    out_smug = validate_and_commit_phase2_proposal(
        live_graph=lg_ok, gp0=gp0_ok, cand_gp=gp_k8,
        proposed_focus=focus_k8,
        proposed_live_buckets={"N0": compat_exp[0][0], "N0_L": compat_exp[0][1]},
        factor_cert_meta=smug_meta, capacity_wall_witness=out_8.capacity_wall_witness,
        evidence_receipt_uids=uids_ok, probe_receipt_map=pmap_ok, live_history=hist_exp,
        commit_token="rt_p0_smug", proposal_id="rt_p0_smug", max_buckets=8,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_smug.status == "Rejected" and "INVALID_FACTOR_PREFIX_SCOPE" in out_smug.reason

    # 3. Non-independent split candidate program (aL mutates N0), even on matching probe subset -> REJECTED by Gate C1
    prog_R_orig = gp_k8.node_program("N0")
    mut_trans = [
        TransitionEntry(
            te.q,
            te.action,
            te.cond_tuple,
            ((te.q_next + 1) % prog_R_orig.num_buckets) if (te.q == 0 and te.action == aL[0]) else te.q_next,
        )
        for te in prog_R_orig.transitions
    ]
    prog_R_bad = NodeProgram(
        program_id=prog_R_orig.program_id,
        version=prog_R_orig.version,
        num_buckets=prog_R_orig.num_buckets,
        capacity_limit=prog_R_orig.capacity_limit,
        init_bucket=prog_R_orig.init_bucket,
        actions=prog_R_orig.actions,
        input_ports=prog_R_orig.input_ports,
        bias=prog_R_orig.bias,
        weights=prog_R_orig.weights,
        input_conds=prog_R_orig.input_conds,
        transitions=tuple(mut_trans),
        output_fields=prog_R_orig.output_fields,
    )
    gp_k8_non_indep = GraphProgramV2(
        format_version=gp_k8.format_version,
        graph_version=gp_k8.graph_version,
        programs=(prog_R_bad, gp_k8.node_program("N0_L")),
        node_to_program=gp_k8.node_to_program,
        candidate_relations=gp_k8.candidate_relations,
        delivery_contracts=gp_k8.delivery_contracts,
        receivers=gp_k8.receivers,
    )
    gp0_ni, lg_ni = _build_initial_product_live_graph(task_base, max_buckets=8)
    pmap_ni: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}
    uids_ni: List[str] = []
    for idx_s, sq in enumerate(all_seqs):
        outs_s = probe_db[sq]
        if _sim_candidate_sequence(gp_k8_non_indep, focus_k8, sq) != outs_s:
            continue
        uid = f"p0_ni_{idx_s}"
        rec = lg_ni.oracle.issue_receipt(
            receipt_uid=uid,
            graph_version=lg_ni.gp.graph_version,
            tick_idx=lg_ni.snapshot.tick_idx,
            live_step_seq=lg_ni.snapshot.live_step_seq,
            direction="probe",
            task_scope="mix_deliver",
            source_id="N0",
            target_id="OUT",
            request_id=f"ni_{idx_s}",
            request_payload=(),
            observed_value=outs_s[-1],
            delivery_ok=True,
            actual_cost_ops=1,
        )
        lg_ni.record_receipt(rec)
        pmap_ni[uid] = (sq, outs_s)
        uids_ni.append(uid)
    out_non_indep = validate_and_commit_phase2_proposal(
        live_graph=lg_ni, gp0=gp0_ni, cand_gp=gp_k8_non_indep,
        proposed_focus=focus_k8,
        proposed_live_buckets={"N0": compat_exp[0][0], "N0_L": compat_exp[0][1]},
        factor_cert_meta=meta, capacity_wall_witness=out_8.capacity_wall_witness,
        evidence_receipt_uids=uids_ni, probe_receipt_map=pmap_ni, live_history=hist_exp,
        commit_token="rt_p0_ni", proposal_id="rt_p0_ni", max_buckets=8,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_non_indep.status == "Rejected" and "INVALID_PRODUCT_STRUCTURE" in out_non_indep.reason

    # 4. Positive control: full un-aliased certificates commit cleanly
    out_good = validate_and_commit_phase2_proposal(
        live_graph=lg_ok, gp0=gp0_ok, cand_gp=gp_k8,
        proposed_focus=focus_k8,
        proposed_live_buckets={"N0": compat_exp[0][0], "N0_L": compat_exp[0][1]},
        factor_cert_meta=meta, capacity_wall_witness=out_8.capacity_wall_witness,
        evidence_receipt_uids=uids_ok, probe_receipt_map=pmap_ok, live_history=hist_exp,
        commit_token="rt_p0_good", proposal_id="rt_p0_good", max_buckets=8,
        allow_product_factor=True, allow_mitosis=True,
    )
    assert out_good.status == "Committed" and lg_ok.gp.node_ids() == ("N0", "N0_L")


def test_phase2_handoff_ledger_distinguishes_packet_preservation_from_old_task_accuracy():
    """Verifies P1 ledger separates packet transport preservation (delivered==1) from pre-commit output truth."""
    task_5000 = generate_product_mitosis_4x5_task_v2(5000, coupled=False)
    r5000 = run_isolated_product_mitosis_episode(
        task_5000,
        group_name="Factored_Mitosis_K8",
        max_buckets=8,
        allow_product_factor=True,
        allow_mitosis=True,
        learner_seed=935000,
        eval_seed=945000,
    ).deterministic_record
    assert_no_floats(r5000)
    assert r5000["exact_match"] == 1
    assert r5000["in_flight_old_pkt_preserved"] == 1
    assert r5000["in_flight_old_pkt_delivered"] == 1
    assert r5000["first_commit_in_flight_pkt_value"] == 0
    assert r5000["first_commit_prev_true_y"] == 1
    assert r5000["first_post_commit_old_pipe_task_ok"] == 0
    assert r5000["first_post_commit_mix_ok"] == 1
    assert r5000["post_commit_pipe_violations"] == 0

    task_5001 = generate_product_mitosis_4x5_task_v2(5001, coupled=False)
    r5001 = run_isolated_product_mitosis_episode(
        task_5001,
        group_name="Factored_Mitosis_K8",
        max_buckets=8,
        allow_product_factor=True,
        allow_mitosis=True,
        learner_seed=935001,
        eval_seed=945001,
    ).deterministic_record
    assert_no_floats(r5001)
    assert r5001["exact_match"] == 1
    assert r5001["in_flight_old_pkt_preserved"] == 1
    assert r5001["in_flight_old_pkt_delivered"] == 1
    assert r5001["first_commit_in_flight_pkt_value"] == 0
    assert r5001["first_commit_prev_true_y"] == 0
    assert r5001["first_post_commit_old_pipe_task_ok"] == 1
    assert r5001["first_post_commit_mix_ok"] == 1
    assert r5001["post_commit_pipe_violations"] == 0
