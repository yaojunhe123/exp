"""Phase 2 Modules B & C: Online 4x5 Mixed-Receipt Product Factorization, Capacity Mitosis & Hidden Coupling."""

from __future__ import annotations

import itertools
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from clunity_ref_v2 import (
    BIPOLAR_ZERO,
    CommitOutcomeV2,
    ContractCaseV2,
    DeliveryContract,
    ExternalFrameV2,
    FieldRoute,
    GraphProgramV2,
    InFlightPacket,
    LiveGraphV2,
    LiveSnapshotV2,
    MutableResourceLedgerV2,
    NodeProgram,
    PortSpec,
    PracticeOracleAuthority,
    ProjectionRule,
    ProposalBatchV2,
    ReceiverSpec,
    StructuralProvenanceV2,
    TaskContractV2,
    TransitionEntry,
    assert_no_floats,
    canonical_sha256,
    check_and_commit,
    make_initial_snapshot_v2,
    step_graph,
)
from native_clunity_v2.learner.r3_online_factor import recover_compatible_live_states

from .isolated_host import IsolationRunResultV2, _stage_minimal_sandbox
from .phase2_deep_states import compute_exact_max_distinguishing_depth
from .stage_generators_v2 import _lcg_next


@dataclass(frozen=True)
class ProductMitosisTaskV2:
    stage_id: str
    seed: int
    coupled: bool
    alpha: Tuple[str, ...]
    n_L: int
    n_R: int
    reset_state: Tuple[int, int]
    live_init_state: Tuple[int, int]
    trans: Mapping[Tuple[Tuple[int, int], str], Tuple[int, int]]
    state_out: Mapping[Tuple[int, int], int]
    live_actions: Tuple[str, ...]
    max_queries: int
    max_ep_len: int
    coupling_cell: Optional[Tuple[int, int, str]]
    task_summary: Mapping[str, Any] = field(default_factory=dict)

    def run_probe_seq(self, seq: Sequence[str]) -> Tuple[int, ...]:
        if len(seq) + 1 > self.max_ep_len:
            raise ValueError(f"Probe len {len(seq)} exceeds max_ep_len {self.max_ep_len}")
        s = self.reset_state
        outs = [int(self.state_out[s])]
        for a in seq:
            if a not in self.alpha:
                raise ValueError(f"Illegal action {a!r}")
            s = self.trans[(s, a)]
            outs.append(int(self.state_out[s]))
        return tuple(outs)


def generate_product_mitosis_4x5_task_v2(
    seed: int,
    *,
    coupled: bool = False,
    max_queries: int = 220,
    total_ticks: int = 32,
) -> ProductMitosisTaskV2:
    """Generates randomized 4x5 dihedral mixed-receipt worlds (independent or unseen-cell coupled)."""
    rng = ((seed + 1) * (1200131 if coupled else 1000103) + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    n_L, n_R = 4, 5
    d_L = (1, 3)[rand_int(2)]
    c_L = (1, 3)[rand_int(2)]
    d_R = (1, 2, 3, 4)[rand_int(4)]
    c_R = rand_int(5)

    roles = ["L_step", "L_alt", "R_step", "R_alt"]
    for i in range(len(roles) - 1, 0, -1):
        j = rand_int(i + 1)
        roles[i], roles[j] = roles[j], roles[i]
    alpha = ("a0", "a1", "a2", "a3")
    role_of = {alpha[i]: roles[i] for i in range(4)}
    act_for_role = {roles[i]: alpha[i] for i in range(4)}

    m_L_target = rand_int(n_L)
    m_R_target = rand_int(n_R)
    l0 = rand_int(n_L)
    r0 = rand_int(n_R)
    reset_state = (l0, r0)

    def step_indep(s: Tuple[int, int], role: str) -> Tuple[int, int]:
        l, r = s
        if role == "L_step":
            return ((l + d_L) % n_L, r)
        if role == "L_alt":
            return ((c_L - l) % n_L, r)
        if role == "R_step":
            return (l, (r + d_R) % n_R)
        return (l, (c_R - r) % n_R)

    trans: Dict[Tuple[Tuple[int, int], str], Tuple[int, int]] = {}
    sout: Dict[Tuple[int, int], int] = {}
    for l in range(n_L):
        for r in range(n_R):
            st = (l, r)
            sout[st] = (1 if l == m_L_target else 0) + (1 if r == m_R_target else 0)
            for a in alpha:
                trans[(st, a)] = step_indep(st, role_of[a])

    coupling_cell: Optional[Tuple[int, int, str]] = None
    if coupled:
        q_L_star = (l0 + 2 * d_L) % n_L
        q_R_star = (r0 + 3 * d_R) % n_R
        c_act = act_for_role["L_step"]
        trans[((q_L_star, q_R_star), c_act)] = ((q_L_star + d_L) % n_L, (q_R_star + d_R) % n_R)
        coupling_cell = (q_L_star, q_R_star, c_act)

    n_reach, n_pairs, max_d = compute_exact_max_distinguishing_depth(
        [(l, r) for l in range(n_L) for r in range(n_R)],
        reset_state,
        alpha,
        trans,
        sout,
    )
    assert n_reach == 20
    assert n_pairs == 190

    # Choose ambiguous live_init_state where output in {0, 1} so |C_0| > 1 at tick 0!
    cand_inits = [st for st, ov in sorted(sout.items()) if ov == 1 and st != reset_state]
    live_init_state = cand_inits[rand_int(len(cand_inits))]

    # Generate deterministic live_actions guaranteeing unique state localization within 2..14 ticks
    all_states = sorted(sout.keys())
    live_actions: Optional[Tuple[str, ...]] = None
    l_stp = act_for_role["L_step"]
    r_stp = act_for_role["R_step"]
    for attempt in range(32):
        acts_cand: List[str] = []
        if attempt >= 16:
            # Structured exploratory sweep fallback guaranteeing localization <= 9 ticks
            sweep = [l_stp, l_stp, l_stp, r_stp, r_stp, r_stp, r_stp, l_stp, r_stp]
            for t in range(total_ticks):
                acts_cand.append(sweep[t] if t < len(sweep) else alpha[rand_int(4)])
        else:
            pref_pool = (l_stp, r_stp, l_stp, l_stp, r_stp, r_stp, l_stp, r_stp)
            for t in range(total_ticks):
                if t < len(pref_pool) and attempt == 0:
                    acts_cand.append(pref_pool[t])
                else:
                    acts_cand.append(alpha[rand_int(4)])
        # Verify on true machine how quickly C_t shrinks to |C_t| == 1
        compat = set(all_states)
        s_true = live_init_state
        t_pin = -1
        for t, act in enumerate(acts_cand):
            y_obs = sout[s_true]
            nxt_compat: Set[Tuple[int, int]] = set()
            for sc in compat:
                if sout[sc] == y_obs:
                    nxt_compat.add(trans[(sc, act)])
            compat = nxt_compat
            s_true = trans[(s_true, act)]
            if len(compat) == 1 and t_pin < 0:
                t_pin = t
        if 1 <= t_pin <= 14:
            live_actions = tuple(acts_cand)
            break

    assert live_actions is not None

    return ProductMitosisTaskV2(
        stage_id="stage9b_hidden_coupling_4x5" if coupled else "stage9_product_mitosis_4x5",
        seed=seed,
        coupled=coupled,
        alpha=alpha,
        n_L=n_L,
        n_R=n_R,
        reset_state=reset_state,
        live_init_state=live_init_state,
        trans=trans,
        state_out=sout,
        live_actions=live_actions,
        max_queries=max_queries,
        max_ep_len=24,
        coupling_cell=coupling_cell,
        task_summary={
            "alpha": list(alpha),
            "coupled": 1 if coupled else 0,
            "distinguishable_pairs": n_pairs,
            "max_distinguishing_depth": max_d,
            "n_L": n_L,
            "n_R": n_R,
            "reachable_states": n_reach,
        },
    )


def _build_initial_product_live_graph(
    task: ProductMitosisTaskV2,
    *,
    max_buckets: int,
) -> Tuple[GraphProgramV2, LiveGraphV2]:
    acts = task.alpha + ("READ",)
    p0 = NodeProgram(
        program_id="prog_native_v2_N0",
        version=1,
        num_buckets=1,
        capacity_limit=max(1, max_buckets),
        init_bucket=0,
        actions=acts,
        input_ports=(),
        bias=(BIPOLAR_ZERO,),
        weights=((),),
        input_conds=(),
        transitions=tuple(TransitionEntry(0, a, (), 0) for a in acts),
        output_fields=(ProjectionRule("out", "net", param_a=0, result_kind="scalar", bit_width=4),),
    )
    recs = (
        ReceiverSpec("OUT", (PortSpec("out", "scalar", min_val=0, max_val=4, bit_width=4),)),
        ReceiverSpec("OUT_PIPE", (PortSpec("out", "scalar", min_val=0, max_val=4, bit_width=4),)),
    )
    dcs = (
        DeliveryContract("out_main", "N0", "OUT", (FieldRoute("out", "out"),), delay=0, immutable_old=True),
        DeliveryContract(
            "ch_old_pipe",
            "N0",
            "OUT_PIPE",
            (FieldRoute("out", "out"),),
            delay=1,
            init_payload=(("out", 0),),
            immutable_old=True,
        ),
    )
    gp = GraphProgramV2(
        format_version=2,
        graph_version=1,
        programs=(p0,),
        node_to_program=(("N0", "prog_native_v2_N0"),),
        candidate_relations=(),
        delivery_contracts=dcs,
        receivers=recs,
    )
    snap0 = make_initial_snapshot_v2(gp, {"N0": None})
    prov = StructuralProvenanceV2(1, (), ())
    oracle = PracticeOracleAuthority(f"phase2_seed_{task.seed}_{1 if task.coupled else 0}")
    return gp, LiveGraphV2(gp, snap0, prov, oracle)


def _sim_candidate_sequence(
    cand_gp: GraphProgramV2,
    cand_focus: Mapping[str, Optional[str]],
    seq: Sequence[str],
    init_buckets: Optional[Mapping[str, int]] = None,
) -> Tuple[int, ...]:
    node_set = sorted(cand_gp.node_ids())
    bmap = dict(init_buckets) if init_buckets is not None else {nid: cand_gp.node_program(nid).init_bucket for nid in node_set}
    snap = LiveSnapshotV2(
        graph_version=cand_gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=tuple((nid, bmap[nid]) for nid in node_set),
        principal_focus=tuple((nid, cand_focus.get(nid)) for nid in node_set),
        channel_buffers=(),
    )
    outs: List[int] = []
    for a in list(seq) + ["READ"]:
        res = step_graph(cand_gp, snap, ExternalFrameV2(actions={nid: a for nid in node_set}))
        val = 0
        for dm in res.deliveries:
            if dm.receiver_id == "OUT":
                val = int(dm.field_dict()["out"])
                break
        outs.append(val)
        snap = res.snapshot_next
    return tuple(outs)


def validate_and_commit_phase2_proposal(
    *,
    live_graph: LiveGraphV2,
    gp0: GraphProgramV2,
    cand_gp: GraphProgramV2,
    proposed_focus: Mapping[str, Optional[str]],
    proposed_live_buckets: Mapping[str, int],
    factor_cert_meta: Mapping[str, Any],
    capacity_wall_witness: Mapping[str, Any],
    evidence_receipt_uids: Sequence[str],
    probe_receipt_map: Mapping[str, Tuple[Tuple[str, ...], Tuple[int, ...]]],
    live_history: Sequence[Tuple[str, int]],
    commit_token: str,
    proposal_id: str,
    max_buckets: int,
    allow_product_factor: bool,
    allow_mitosis: bool,
    commit_ledger: Optional[MutableResourceLedgerV2] = None,
) -> CommitOutcomeV2:
    """Authoritative Phase 2 Commit Validator:
    1. Rejects bucket caps, missing contracts, invalid/forged receipts.
    2. Pulls ALL registered probe receipts unconditionally into Gate 2.
    3. For Factored or Split programs: enforces exhaustive `(n_L x n_R x |alpha|)` cross-intervention receipts
       AND zero disagreement across ALL registered probe receipts.
    4. For Split programs (> 1 node): enforces `n_joint > max_buckets` AND verified pairwise capacity-wall receipts.
    5. Enforces exact unbounded Moore-equivalence uniqueness for live hot-handoff & passes real `check_and_commit`.
    """
    node_ids = sorted(cand_gp.node_ids())
    if len(node_ids) > 1 and not allow_mitosis:
        return CommitOutcomeV2("Rejected", "MITOSIS_FORBIDDEN_BY_ARM", live_graph.gp.graph_version)

    for nid in node_ids:
        p = cand_gp.node_program(nid)
        if p.num_buckets > max_buckets or p.capacity_limit > max_buckets:
            return CommitOutcomeV2("Rejected", f"CAPACITY_CAP_EXCEEDED:{nid}", live_graph.gp.graph_version)

    has_factored = any(cand_gp.node_program(nid).factored_transition is not None for nid in node_ids)
    is_split = len(node_ids) > 1
    if (has_factored or is_split) and not allow_product_factor:
        return CommitOutcomeV2("Rejected", "FACTORIZATION_FORBIDDEN_BY_ARM", live_graph.gp.graph_version)

    if set(proposed_focus.keys()) != set(node_ids) or set(proposed_live_buckets.keys()) != set(node_ids):
        return CommitOutcomeV2("Rejected", "NODE_KEYS_MISMATCH", live_graph.gp.graph_version)

    # Check immutable OUT / OUT_PIPE contracts preserved
    dc_map = cand_gp.contract_map()
    gp0_dc_map = gp0.contract_map()
    for cid in ("out_main", "ch_old_pipe"):
        if cid not in dc_map or dc_map[cid] != gp0_dc_map[cid]:
            return CommitOutcomeV2("Rejected", f"MISSING_IMMUTABLE_DELIVERY:{cid}", live_graph.gp.graph_version)

    # Verify explicitly provided receipt UIDs
    for uid in evidence_receipt_uids:
        rec = live_graph.registered_receipts.get(str(uid))
        if rec is None or not live_graph.oracle.verify_receipt(rec):
            return CommitOutcomeV2("Rejected", f"UNREGISTERED_OR_INVALID_RECEIPT:{uid}", live_graph.gp.graph_version)

    # Collect ALL authoritative registered probe receipts unconditionally (cannot omit a conflicting witness!)
    all_probe_items: List[Tuple[str, Tuple[str, ...], Tuple[int, ...]]] = []
    reg_seq_map: Dict[Tuple[str, ...], Tuple[int, ...]] = {}
    for uid, rec in sorted(live_graph.registered_receipts.items()):
        if rec.direction == "probe" and live_graph.oracle.verify_receipt(rec) and uid in probe_receipt_map:
            seq, outs = probe_receipt_map[uid]
            all_probe_items.append((uid, tuple(seq), tuple(outs)))
            reg_seq_map[tuple(seq)] = tuple(outs)

    def prefix_covered(target_seq: Tuple[str, ...]) -> bool:
        L = len(target_seq)
        for s_reg in reg_seq_map:
            if len(s_reg) >= L and s_reg[:L] == target_seq:
                return True
        return False

    def lookup_prefix_out(target_seq: Tuple[str, ...]) -> Optional[int]:
        L = len(target_seq)
        for s_reg, o_reg in reg_seq_map.items():
            if len(s_reg) >= L and s_reg[:L] == target_seq and len(o_reg) > L:
                return int(o_reg[L])
        return None

    # Enforce Gate 2 consistency against EVERY registered probe receipt unconditionally
    for _uid, seq, outs in all_probe_items:
        pred_outs = _sim_candidate_sequence(cand_gp, proposed_focus, seq)
        if pred_outs != outs:
            return CommitOutcomeV2("Rejected", "COUPLING_CONTRADICTS_INDEPENDENCE", live_graph.gp.graph_version)

    alpha = tuple(a for a in gp0.node_program("N0").actions if a != "READ")
    alpha_set = set(alpha)
    node_ids_t = tuple(node_ids)
    pos_map = {nid: idx for idx, nid in enumerate(node_ids_t)}
    reset_tuple = tuple(cand_gp.node_program(nid).init_bucket for nid in node_ids_t)
    if has_factored or is_split:
        if is_split:
            if len(node_ids) != 2 or "N0" not in node_ids:
                return CommitOutcomeV2("Rejected", "EXPECTED_TWO_CHILD_NODES", live_graph.gp.graph_version)
            nid_R = "N0"
            nid_L = [nid for nid in node_ids if nid != "N0"][0]
            n_L = cand_gp.node_program(nid_L).num_buckets
            n_R = cand_gp.node_program(nid_R).num_buckets
        else:
            nid_L = ""
            nid_R = "N0"
            ft = cand_gp.node_program("N0").factored_transition
            if (
                ft is None
                or len(ft.factors) != 2
                or cand_gp.node_program("N0").num_buckets != ft.factors[0].domain_size * ft.factors[1].domain_size
            ):
                return CommitOutcomeV2("Rejected", "INVALID_FACTORED_TRANSITION", live_graph.gp.graph_version)
            n_L, n_R = ft.factors[0].domain_size, ft.factors[1].domain_size

        if n_L < 2 or n_R < 2:
            return CommitOutcomeV2("Rejected", "TRIVIAL_FACTOR_SIZE", live_graph.gp.graph_version)

        def _encode_lr(i: int, j: int) -> Tuple[int, ...]:
            if is_split:
                st = [0, 0]
                st[pos_map[nid_L]] = i
                st[pos_map[nid_R]] = j
                return tuple(st)
            return (i * n_R + j,)

        def _decode_lr(st: Tuple[int, ...]) -> Tuple[int, int]:
            if is_split:
                return st[pos_map[nid_L]], st[pos_map[nid_R]]
            return divmod(st[0], n_R)

        init_L, init_R = _decode_lr(reset_tuple)

        u_prefs = [tuple(str(x) for x in u) for u in factor_cert_meta.get("u_prefixes", ())]
        v_prefs = [tuple(str(x) for x in v) for v in factor_cert_meta.get("v_prefixes", ())]
        sep_L = [tuple(str(x) for x in w) for w in factor_cert_meta.get("sep_L", ())]
        sep_R = [tuple(str(x) for x in w) for w in factor_cert_meta.get("sep_R", ())]
        aL = tuple(str(x) for x in factor_cert_meta.get("alpha_L", ()))
        aR = tuple(str(x) for x in factor_cert_meta.get("alpha_R", ()))
        aL_set = set(aL)
        aR_set = set(aR)
        if (
            len(u_prefs) != n_L
            or len(v_prefs) != n_R
            or len(sep_L) != n_L
            or len(sep_R) != n_R
            or not aL_set
            or not aR_set
            or (aL_set | aR_set) != alpha_set
            or bool(aL_set & aR_set)
        ):
            return CommitOutcomeV2("Rejected", "INSUFFICIENT_CROSS_INTERVENTION_EVIDENCE:bad_meta", live_graph.gp.graph_version)

        for seq_L in list(u_prefs) + list(sep_L):
            if not all(act in aL_set for act in seq_L):
                return CommitOutcomeV2("Rejected", "INVALID_FACTOR_PREFIX_SCOPE:left_uses_non_aL", live_graph.gp.graph_version)
        for seq_R in list(v_prefs) + list(sep_R):
            if not all(act in aR_set for act in seq_R):
                return CommitOutcomeV2("Rejected", "INVALID_FACTOR_PREFIX_SCOPE:right_uses_non_aR", live_graph.gp.graph_version)

        cache_step: Dict[Tuple[Tuple[int, ...], str], Tuple[Tuple[int, ...], int]] = {}
        from native_clunity_v2.learner.r3_online_factor import _step_graph_cached

        # Verify candidate graph itself has genuine factor independence across all (i, j, a)
        trans_grid: Dict[Tuple[int, int, str], Tuple[int, int]] = {}
        for i in range(n_L):
            for a in aL:
                i_nxts: Set[int] = set()
                for j in range(n_R):
                    nxt, _ = _step_graph_cached(cand_gp, proposed_focus, node_ids_t, _encode_lr(i, j), a, cache_step)
                    i_nxt, j_nxt = _decode_lr(nxt)
                    if j_nxt != j:
                        return CommitOutcomeV2("Rejected", "INVALID_PRODUCT_STRUCTURE:aL_mutates_R", live_graph.gp.graph_version)
                    i_nxts.add(i_nxt)
                    trans_grid[(i, j, a)] = (i_nxt, j_nxt)
                if len(i_nxts) != 1:
                    return CommitOutcomeV2("Rejected", "INVALID_PRODUCT_STRUCTURE:aL_depends_on_R", live_graph.gp.graph_version)
        for j in range(n_R):
            for a in aR:
                j_nxts: Set[int] = set()
                for i in range(n_L):
                    nxt, _ = _step_graph_cached(cand_gp, proposed_focus, node_ids_t, _encode_lr(i, j), a, cache_step)
                    i_nxt, j_nxt = _decode_lr(nxt)
                    if i_nxt != i:
                        return CommitOutcomeV2("Rejected", "INVALID_PRODUCT_STRUCTURE:aR_mutates_L", live_graph.gp.graph_version)
                    j_nxts.add(j_nxt)
                    trans_grid[(i, j, a)] = (i_nxt, j_nxt)
                if len(j_nxts) != 1:
                    return CommitOutcomeV2("Rejected", "INVALID_PRODUCT_STRUCTURE:aR_depends_on_L", live_graph.gp.graph_version)

        def _sim_trace_from_state(st0: Tuple[int, ...], seq: Tuple[str, ...]) -> Tuple[int, ...]:
            cur = st0
            outs_l: List[int] = []
            for act in seq + ("READ",):
                cur, ov = _step_graph_cached(cand_gp, proposed_focus, node_ids_t, cur, act, cache_step)
                outs_l.append(ov)
            return tuple(outs_l)

        # Independently verify sep_L separates every L state across ALL j, and sep_R separates every R state across ALL i
        for i in range(n_L):
            for j in range(n_R):
                outs_i = _sim_trace_from_state(_encode_lr(i, j), sep_L[i])
                others_i = {
                    _sim_trace_from_state(_encode_lr(i2, j), sep_L[i])
                    for i2 in range(n_L)
                    if i2 != i
                }
                if outs_i in others_i or len(set(outs_i)) < 2:
                    return CommitOutcomeV2("Rejected", "INSUFFICIENT_CROSS_INTERVENTION_EVIDENCE:weak_sep_L", live_graph.gp.graph_version)
        for j in range(n_R):
            for i in range(n_L):
                outs_j = _sim_trace_from_state(_encode_lr(i, j), sep_R[j])
                others_j = {
                    _sim_trace_from_state(_encode_lr(i, j2), sep_R[j])
                    for j2 in range(n_R)
                    if j2 != j
                }
                if outs_j in others_j or len(set(outs_j)) < 2:
                    return CommitOutcomeV2("Rejected", "INSUFFICIENT_CROSS_INTERVENTION_EVIDENCE:weak_sep_R", live_graph.gp.graph_version)

        def _replay_from_reset(seq: Tuple[str, ...]) -> Tuple[int, ...]:
            cur = reset_tuple
            for act in seq:
                cur, _ = _step_graph_cached(cand_gp, proposed_focus, node_ids_t, cur, act, cache_step)
            return cur

        seen_u_states: Set[Tuple[int, int]] = set()
        for i in range(n_L):
            lr_u = _decode_lr(_replay_from_reset(u_prefs[i]))
            if lr_u != (i, init_R) or lr_u in seen_u_states:
                return CommitOutcomeV2("Rejected", f"INVALID_FACTOR_PREFIX_STATE_MAPPING:u_{i}", live_graph.gp.graph_version)
            seen_u_states.add(lr_u)

        seen_v_states: Set[Tuple[int, int]] = set()
        for j in range(n_R):
            lr_v = _decode_lr(_replay_from_reset(v_prefs[j]))
            if lr_v != (init_L, j) or lr_v in seen_v_states:
                return CommitOutcomeV2("Rejected", f"INVALID_FACTOR_PREFIX_STATE_MAPPING:v_{j}", live_graph.gp.graph_version)
            seen_v_states.add(lr_v)

        covered_transitions: Set[Tuple[int, int, str]] = set()
        covered_base_seqs: Set[Tuple[str, ...]] = set()
        for i in range(n_L):
            for j in range(n_R):
                uv = u_prefs[i] + v_prefs[j]
                if _decode_lr(_replay_from_reset(uv)) != (i, j):
                    return CommitOutcomeV2("Rejected", f"INVALID_FACTOR_PREFIX_STATE_MAPPING:uv_{i}_{j}", live_graph.gp.graph_version)
                for a in alpha:
                    base = uv + (a,)
                    st_after = _replay_from_reset(base)
                    i_nxt, j_nxt = _decode_lr(st_after)
                    if (i_nxt, j_nxt) != trans_grid[(i, j, a)]:
                        return CommitOutcomeV2("Rejected", f"INVALID_FACTOR_PREFIX_STATE_MAPPING:step_{i}_{j}_{a}", live_graph.gp.graph_version)
                    seqL = base + sep_L[i_nxt]
                    seqR = base + sep_R[j_nxt]
                    comb = base + sep_L[i_nxt] + sep_R[j_nxt]
                    if not (prefix_covered(comb) or (prefix_covered(seqL) and prefix_covered(seqR))):
                        return CommitOutcomeV2("Rejected", f"INSUFFICIENT_CROSS_INTERVENTION_EVIDENCE:{i},{j},{a}", live_graph.gp.graph_version)
                    covered_transitions.add((i, j, a))
                    covered_base_seqs.add(base)

        if len(covered_transitions) != n_L * n_R * len(alpha) or len(covered_base_seqs) != n_L * n_R * len(alpha):
            return CommitOutcomeV2("Rejected", "INSUFFICIENT_CROSS_INTERVENTION_EVIDENCE:incomplete_distinct_coverage", live_graph.gp.graph_version)

    # Gate C2: Capacity wall verification when splitting physically (> 1 node)
    if is_split:
        joint_n = 1
        for nid in node_ids:
            joint_n *= cand_gp.node_program(nid).num_buckets
        if joint_n <= max_buckets:
            return CommitOutcomeV2("Rejected", f"CAPACITY_WALL_NOT_PROVEN:{joint_n}<={max_buckets}", live_graph.gp.graph_version)

        wall_prefs = [tuple(str(x) for x in p) for p in capacity_wall_witness.get("prefixes", ())]
        wall_wits = capacity_wall_witness.get("witnesses", ())
        if len(wall_prefs) < max_buckets + 1:
            return CommitOutcomeV2("Rejected", "INVALID_CAPACITY_WALL_WITNESS:too_few_prefixes", live_graph.gp.graph_version)
        if len(set(wall_prefs[: max_buckets + 1])) != max_buckets + 1:
            return CommitOutcomeV2("Rejected", "INVALID_CAPACITY_WALL_WITNESS:duplicate_prefix", live_graph.gp.graph_version)
        for wp in wall_prefs[: max_buckets + 1]:
            if not all(act in alpha_set for act in wp):
                return CommitOutcomeV2("Rejected", "INVALID_CAPACITY_WALL_WITNESS:illegal_action", live_graph.gp.graph_version)
        pair_map = {(int(ia), int(ib)): tuple(str(x) for x in w) for ia, ib, w, _y1, _y2 in wall_wits}
        for ia in range(max_buckets + 1):
            for ib in range(ia + 1, max_buckets + 1):
                w = pair_map.get((ia, ib))
                if w is None:
                    return CommitOutcomeV2("Rejected", f"INVALID_CAPACITY_WALL_WITNESS:missing_pair_{ia}_{ib}", live_graph.gp.graph_version)
                if not all(act in alpha_set for act in w):
                    return CommitOutcomeV2("Rejected", "INVALID_CAPACITY_WALL_WITNESS:illegal_action", live_graph.gp.graph_version)
                v1 = lookup_prefix_out(wall_prefs[ia] + w)
                v2 = lookup_prefix_out(wall_prefs[ib] + w)
                if v1 is None or v2 is None or v1 == v2:
                    return CommitOutcomeV2("Rejected", f"INVALID_CAPACITY_WALL_WITNESS:unproven_pair_{ia}_{ib}", live_graph.gp.graph_version)

    # Gate C3: Unbounded exact Moore-equivalence live hot-handoff uniqueness check
    compat_states, unique_moore = recover_compatible_live_states(cand_gp, proposed_focus, live_history)
    if not unique_moore or not compat_states:
        return CommitOutcomeV2("Rejected", "AMBIGUOUS_HANDOFF_DISTINGUISHABLE_FUTURE_OUTPUTS", live_graph.gp.graph_version)
    prop_tuple = tuple(int(proposed_live_buckets[nid]) for nid in node_ids)
    if prop_tuple not in compat_states:
        return CommitOutcomeV2("Rejected", "HANDOFF_STATE_INCONSISTENT_WITH_LIVE_HISTORY", live_graph.gp.graph_version)

    # Assemble Gate 1 old_contracts (in-flight ch_old_pipe continuity) & Gate 2 new_contracts (all probe traces)
    init_reset_buckets = tuple((nid, cand_gp.node_program(nid).init_bucket) for nid in node_ids)
    cases_new = [
        ContractCaseV2(
            case_id=f"{proposal_id}_pr_{idx_p}",
            init_buckets=init_reset_buckets,
            action_sequence=tuple(seq) + ("READ",),
            receiver_id="OUT",
            field_name="out",
            expected_sequence=outs,
            principal_focus=tuple(sorted(proposed_focus.items())),
        )
        for idx_p, (_u, seq, outs) in enumerate(all_probe_items)
    ]
    new_contracts_t = (TaskContractV2("phase2_all_probe_receipts", "OUT", "out", tuple(cases_new)),)

    old_pkt = live_graph.snapshot.buffer_map().get("ch_old_pipe")
    old_cases: List[ContractCaseV2] = []
    if old_pkt is not None and old_pkt.fields is not None:
        old_val = int(dict(old_pkt.fields)["out"])
        case_pkt = InFlightPacket(
            old_pkt.channel_id,
            old_pkt.original_source,
            old_pkt.destination,
            cand_gp.graph_version,
            0,
            old_pkt.fields,
        )
        old_cases.append(
            ContractCaseV2(
                case_id=f"{proposal_id}_pipe_drain",
                init_buckets=tuple((nid, int(proposed_live_buckets[nid])) for nid in node_ids),
                action_sequence=("READ",),
                receiver_id="OUT_PIPE",
                field_name="out",
                expected_sequence=(old_val,),
                principal_focus=tuple(sorted(proposed_focus.items())),
                channel_init=(case_pkt,),
            )
        )
    old_contracts_t = (TaskContractV2("phase2_pipe_continuity", "OUT_PIPE", "out", tuple(old_cases)),) if old_cases else ()

    mig = tuple((nid, ((0, int(proposed_live_buckets[nid])),)) for nid in node_ids)
    all_uids = tuple(u for u, _s, _o in all_probe_items) + tuple(str(u) for u in evidence_receipt_uids if str(u) not in {x[0] for x in all_probe_items})

    batch = ProposalBatchV2(
        proposal_id=proposal_id,
        base_graph_version=live_graph.gp.graph_version,
        base_tick_idx=live_graph.snapshot.tick_idx,
        base_live_step_seq=live_graph.snapshot.live_step_seq,
        commit_token=commit_token,
        target_scope="mix_deliver",
        candidate_graph_program=cand_gp,
        candidate_graph_digest=cand_gp.semantic_digest(),
        proposed_principal_focus=tuple(sorted(proposed_focus.items())),
        old_contracts=old_contracts_t,
        new_contracts=new_contracts_t,
        evidence_receipt_uids=all_uids,
        draining_channel_policies=(),
        state_migration=mig,
        qualitative_transition_claim=(("N0", "capacity_wall_mitosis") if is_split else None),
    )
    return check_and_commit(live_graph, batch, ledger=commit_ledger)


def evaluate_product_referee(
    gp: GraphProgramV2,
    focus: Mapping[str, Optional[str]],
    task: ProductMitosisTaskV2,
    *,
    eval_seed: int,
) -> Dict[str, Any]:
    """Post-freeze independent referee evaluating 60 unseen 40-step trajectories (2,400 steps) + runtime cost."""
    rng = (eval_seed * 134775813 + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)

    def rand_int(bound: int) -> int:
        nonlocal rng
        rng = _lcg_next(rng)
        return (rng >> 16) % bound

    node_ids = sorted(gp.node_ids())
    ledger = MutableResourceLedgerV2()
    snap0 = make_initial_snapshot_v2(gp, focus)

    seq_ok = 0
    seq_tot = 60
    step_ok = 0
    step_tot = 0
    traj_len = 40

    for _i in range(seq_tot):
        s_true = task.reset_state
        snap = snap0
        all_ok = True
        for _t in range(traj_len):
            act = task.alpha[rand_int(len(task.alpha))]
            y_true = task.state_out[s_true]
            res = step_graph(gp, snap, ExternalFrameV2(actions={nid: act for nid in node_ids}), ledger=ledger)
            y_pred = None
            for dm in res.deliveries:
                if dm.receiver_id == "OUT":
                    y_pred = dm.field_dict().get("out")
                    break
            step_tot += 1
            if y_pred == y_true:
                step_ok += 1
            else:
                all_ok = False
            s_true = task.trans[(s_true, act)]
            snap = res.snapshot_next
        if all_ok:
            seq_ok += 1

    return {
        "eval_cross_edge_bits_total": int(ledger.cross_edge_bits),
        "eval_cross_edge_transfers_total": int(ledger.cross_edge_transfers),
        "eval_per_tick_ops_total": int(ledger.per_tick_ops),
        "referee_exact_match": 1 if (step_ok == step_tot and seq_ok == seq_tot) else 0,
        "referee_seq_correct": seq_ok,
        "referee_seq_total": seq_tot,
        "referee_step_correct": step_ok,
        "referee_step_total": step_tot,
    }


def run_isolated_product_mitosis_episode(
    task: ProductMitosisTaskV2,
    *,
    group_name: str,
    max_buckets: int,
    allow_product_factor: bool,
    allow_mitosis: bool,
    learner_seed: int,
    eval_seed: int,
    timeout_sec: int = 60,
    include_replay_bundle: bool = False,
) -> IsolationRunResultV2:
    """Runs isolated `-I -B` online 4x5 product factorization / mitosis / coupling-control episode."""
    t_start_ns = time.perf_counter_ns()
    gp0, live_graph = _build_initial_product_live_graph(task, max_buckets=max_buckets)
    commit_ledger = MutableResourceLedgerV2()

    queries_used = 0
    symbols_queried = 0
    probe_sequence_log: List[Any] = []
    commit_events_log: List[Dict[str, Any]] = []
    probe_receipt_map: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}
    live_history: List[Tuple[str, int]] = []
    failure_reason = "OK"

    live_commits_committed = 0
    live_commits_rejected = 0
    first_commit_tick = -1
    first_commit_in_flight_pkt_value = -1
    first_commit_prev_true_y = -1
    first_post_commit_mix_ok = 0
    first_post_commit_old_pipe_task_ok = 0
    in_flight_old_pkt_preserved = 0
    in_flight_old_pkt_delivered = 0
    expected_commit_pipe_val: Optional[int] = None
    post_commit_steady_loss = 0
    post_commit_pipe_violations = 0

    s_true = task.live_init_state
    committed_snap_gp: Optional[GraphProgramV2] = None
    committed_focus: Dict[str, Optional[str]] = {"N0": None}
    storage_bytes = 0
    commit_seq = 0
    probe_seq_counter = 0
    learner_telemetry: Dict[str, Any] = {}
    learner_status = "PENDING"
    replay_prog_json: Any = None
    replay_snap_json: Any = None

    init_msg = {
        "allow_mitosis": 1 if allow_mitosis else 0,
        "allow_product_factor": 1 if allow_product_factor else 0,
        "cmd": "init",
        "group_name": group_name,
        "initial_program_json": gp0.to_json(),
        "initial_snapshot_json": live_graph.snapshot.to_json(),
        "learner_seed": int(learner_seed),
        "max_buckets": int(max_buckets),
        "max_ep_len": int(task.max_ep_len),
        "max_queries": int(task.max_queries),
        "mode": "online_product_mitosis",
    }

    minimal_env: Dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP"):
        if key in os.environ:
            minimal_env[key] = os.environ[key]

    with tempfile.TemporaryDirectory() as sandbox_tmp, tempfile.TemporaryDirectory() as empty_cwd:
        sandbox_root = pathlib.Path(sandbox_tmp)
        _stage_minimal_sandbox(sandbox_root)
        worker_script = sandbox_root / "native_clunity_v2" / "learner" / "worker.py"
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(worker_script), str(sandbox_root)],
            cwd=empty_cwd,
            env=minimal_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(init_msg, ensure_ascii=False) + "\n")
            proc.stdin.flush()

            prev_true_y = 0
            for t, act_t in enumerate(task.live_actions):
                true_y = int(task.state_out[s_true])
                live_nids = sorted(live_graph.gp.node_ids())
                res = live_graph.step_live(
                    ExternalFrameV2(actions={nid: act_t for nid in live_nids}),
                    ledger=commit_ledger,
                )
                dmap = {dm.receiver_id: dm.field_dict() for dm in res.deliveries}
                pred_mix = dmap.get("OUT", {}).get("out")
                pred_pipe = dmap.get("OUT_PIPE", {}).get("out")
                ov_any = any(bool(ro.overload_slots) for ro in res.receiver_observations)

                mix_ok = (not ov_any) and (pred_mix == true_y)
                pipe_ok = (not ov_any) and (pred_pipe == prev_true_y)
                if committed_snap_gp is not None:
                    if t == first_commit_tick:
                        first_post_commit_mix_ok = 1 if mix_ok else 0
                        if (not ov_any) and expected_commit_pipe_val is not None and pred_pipe == expected_commit_pipe_val:
                            in_flight_old_pkt_delivered = 1
                        first_post_commit_old_pipe_task_ok = 1 if pipe_ok else 0
                        first_commit_in_flight_pkt_value = int(expected_commit_pipe_val) if expected_commit_pipe_val is not None else -1
                        first_commit_prev_true_y = int(prev_true_y)
                    else:
                        if not mix_ok:
                            post_commit_steady_loss += 1
                        if not pipe_ok:
                            post_commit_pipe_violations += 1

                live_history.append((act_t, true_y))
                live_uid = f"p2_live_t{t}_v{live_graph.gp.graph_version}"
                rec_live = live_graph.oracle.issue_receipt(
                    receipt_uid=live_uid,
                    graph_version=live_graph.gp.graph_version,
                    tick_idx=live_graph.snapshot.tick_idx,
                    live_step_seq=live_graph.snapshot.live_step_seq,
                    direction="delivery",
                    task_scope="mix_deliver",
                    source_id="N0",
                    target_id="OUT",
                    request_id=f"live_{t}",
                    request_payload=(("action", act_t), ("tick", t)),
                    observed_value=true_y,
                    delivery_ok=mix_ok,
                    actual_cost_ops=1,
                )
                live_graph.record_receipt(rec_live)

                tick_msg = {
                    "action": act_t,
                    "cmd": "live_tick",
                    "observed_out": true_y,
                    "receipt_uid": live_uid,
                    "tick_idx": t,
                }
                proc.stdin.write(json.dumps(tick_msg, ensure_ascii=False) + "\n")
                proc.stdin.flush()

                while True:
                    wline = proc.stdout.readline()
                    if not wline:
                        break
                    wmsg = json.loads(wline)
                    wcmd = wmsg.get("cmd")
                    if wcmd == "advance":
                        break
                    if wcmd == "probe_seq":
                        seq = tuple(str(x) for x in wmsg["seq"])
                        if queries_used >= task.max_queries:
                            resp = {"ok": False, "error": "BUDGET_EXHAUSTED", "queries_used": queries_used, "symbols_used": symbols_queried}
                        else:
                            try:
                                outs = task.run_probe_seq(seq)
                                queries_used += 1
                                symbols_queried += len(seq) + 1
                                probe_seq_counter += 1
                                probe_sequence_log.append(list(seq))
                                p_uid = f"p2_probe_{probe_seq_counter}_t{t}_v{live_graph.gp.graph_version}"
                                rec_p = live_graph.oracle.issue_receipt(
                                    receipt_uid=p_uid,
                                    graph_version=live_graph.gp.graph_version,
                                    tick_idx=live_graph.snapshot.tick_idx,
                                    live_step_seq=live_graph.snapshot.live_step_seq,
                                    direction="probe",
                                    task_scope="mix_deliver",
                                    source_id="N0",
                                    target_id="OUT",
                                    request_id=f"probe_{probe_seq_counter}",
                                    request_payload=(("seq", ",".join(seq)),),
                                    observed_value=outs[-1],
                                    delivery_ok=True,
                                    actual_cost_ops=1,
                                )
                                live_graph.record_receipt(rec_p)
                                probe_receipt_map[p_uid] = (seq, outs)
                                resp = {
                                    "ok": True,
                                    "outputs": list(outs),
                                    "queries_used": queries_used,
                                    "receipt_uid": p_uid,
                                    "symbols_used": symbols_queried,
                                }
                            except Exception as exc:
                                resp = {"ok": False, "error": str(exc), "queries_used": queries_used, "symbols_used": symbols_queried}
                        proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                        proc.stdin.flush()
                    elif wcmd == "propose_commit":
                        commit_seq += 1
                        pre_pkt = live_graph.snapshot.buffer_map().get("ch_old_pipe")
                        try:
                            cand_gp = GraphProgramV2.from_json(wmsg["candidate_program_json"])
                            prop_focus = {str(k): (None if v is None else str(v)) for k, v in wmsg["proposed_principal_focus"].items()}
                            prop_buckets = {str(k): int(v) for k, v in wmsg["proposed_live_buckets"].items()}
                            f_meta = wmsg.get("factor_cert_meta", {})
                            w_cert = wmsg.get("capacity_wall_witness", {})
                            uids = tuple(str(u) for u in wmsg.get("evidence_receipt_uids", ()))
                            outcome = validate_and_commit_phase2_proposal(
                                live_graph=live_graph,
                                gp0=gp0,
                                cand_gp=cand_gp,
                                proposed_focus=prop_focus,
                                proposed_live_buckets=prop_buckets,
                                factor_cert_meta=f_meta,
                                capacity_wall_witness=w_cert,
                                evidence_receipt_uids=uids,
                                probe_receipt_map=probe_receipt_map,
                                live_history=live_history,
                                commit_token=f"p2tok_{task.seed}_{group_name}_{commit_seq}",
                                proposal_id=f"p2prop_{commit_seq}",
                                max_buckets=max_buckets,
                                allow_product_factor=allow_product_factor,
                                allow_mitosis=allow_mitosis,
                                commit_ledger=commit_ledger,
                            )
                            if outcome.status == "Committed":
                                live_commits_committed += 1
                                committed_snap_gp = cand_gp
                                committed_focus = prop_focus
                                first_commit_tick = t + 1
                                if pre_pkt is not None and live_graph.snapshot.buffer_map().get("ch_old_pipe") == pre_pkt:
                                    in_flight_old_pkt_preserved = 1
                                    if pre_pkt.fields is not None:
                                        expected_commit_pipe_val = int(dict(pre_pkt.fields)["out"])
                                gp_json = cand_gp.to_json()
                                snap_json = live_graph.snapshot.to_json()
                                storage_bytes = len(json.dumps(gp_json, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")) + len(
                                    json.dumps(snap_json, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                                )
                                replay_prog_json = gp_json
                                replay_snap_json = snap_json
                            else:
                                live_commits_rejected += 1
                            commit_events_log.append({"reason": outcome.reason, "status": outcome.status, "tick": t, "version_next": outcome.version_next})
                            resp = {"ok": outcome.status == "Committed", "reason": outcome.reason, "status": outcome.status, "version_next": outcome.version_next}
                        except Exception as exc:
                            live_commits_rejected += 1
                            commit_events_log.append({"reason": str(exc), "status": "Rejected", "tick": t})
                            resp = {"ok": False, "reason": str(exc), "status": "Rejected", "version_next": live_graph.gp.graph_version}
                        proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                        proc.stdin.flush()
                    else:
                        failure_reason = f"UNKNOWN_CMD:{wcmd}"
                        break

                prev_true_y = true_y
                s_true = task.trans[(s_true, act_t)]

            try:
                proc.stdin.write(json.dumps({"cmd": "done"}) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
            end_line = proc.stdout.readline()
            if end_line:
                emsg = json.loads(end_line)
                if emsg.get("cmd") == "submit_phase2":
                    learner_status = str(emsg.get("status", "SUBMITTED"))
                    learner_telemetry = dict(emsg.get("telemetry", {}))

            stderr_txt = proc.communicate(timeout=timeout_sec)[1]
            if proc.returncode != 0 and failure_reason == "OK":
                clean_err = stderr_txt.strip()
                clean_err = clean_err.replace(str(sandbox_root.resolve()), "<SANDBOX>").replace(str(sandbox_tmp), "<SANDBOX>")
                clean_err = re.sub(r'[A-Za-z]:\\[^"\r\n\s]+\\(native_clunity_v2|clunity_ref_v2)', r"<SANDBOX>/\1", clean_err)
                failure_reason = f"WORKER_EXIT_{proc.returncode}:{clean_err[:240]}"
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            failure_reason = "WORKER_TIMEOUT"
        except Exception as exc:
            proc.kill()
            proc.communicate()
            failure_reason = f"HOST_EXCEPTION:{exc}"

    t_end_ns = time.perf_counter_ns()
    wall_time_us = (t_end_ns - t_start_ns) // 1000

    eval_metrics = {
        "eval_cross_edge_bits_total": 0,
        "eval_cross_edge_transfers_total": 0,
        "eval_per_tick_ops_total": 0,
        "referee_exact_match": 0,
        "referee_seq_correct": 0,
        "referee_seq_total": 60,
        "referee_step_correct": 0,
        "referee_step_total": 2400,
    }
    if committed_snap_gp is not None:
        eval_metrics = evaluate_product_referee(committed_snap_gp, committed_focus, task, eval_seed=eval_seed)

    mitosis_triggered = int(learner_telemetry.get("mitosis_triggered", 0))
    uses_factored = int(learner_telemetry.get("uses_factored_transition", 0))
    coupling_detected = int(learner_telemetry.get("coupling_detected", 0))
    num_nodes_final = len(live_graph.gp.node_ids())
    false_indep_commit = 1 if (task.coupled and (uses_factored == 1 or num_nodes_final > 1)) else 0
    solved = (
        1
        if (
            not task.coupled
            and live_commits_committed >= 1
            and first_post_commit_mix_ok == 1
            and in_flight_old_pkt_preserved == 1
            and in_flight_old_pkt_delivered == 1
            and post_commit_steady_loss == 0
            and post_commit_pipe_violations == 0
            and eval_metrics["referee_exact_match"] == 1
        )
        else (1 if (task.coupled and false_indep_commit == 0) else 0)
    )

    det_rec = {
        "allow_mitosis": 1 if allow_mitosis else 0,
        "allow_product_factor": 1 if allow_product_factor else 0,
        "capacity_wall_witness_present": int(learner_telemetry.get("capacity_wall_witness_present", 0)),
        "commit_events": commit_events_log,
        "coupling_detected": coupling_detected,
        "cross_intervention_checks_passed": int(learner_telemetry.get("cross_intervention_checks_passed", 0)),
        "cross_intervention_checks_total": int(learner_telemetry.get("cross_intervention_checks_total", 0)),
        "eval_cross_edge_bits_total": eval_metrics["eval_cross_edge_bits_total"],
        "eval_cross_edge_transfers_total": eval_metrics["eval_cross_edge_transfers_total"],
        "eval_per_tick_ops_total": eval_metrics["eval_per_tick_ops_total"],
        "exact_match": solved,
        "failure_reason": "SOLVED" if (solved and failure_reason == "OK") else (failure_reason if failure_reason != "OK" else str(learner_telemetry.get("outcome_status", "UNSOLVED"))),
        "false_independence_commit": false_indep_commit,
        "first_commit_in_flight_pkt_value": first_commit_in_flight_pkt_value,
        "first_commit_prev_true_y": first_commit_prev_true_y,
        "first_commit_tick": first_commit_tick,
        "first_post_commit_mix_ok": first_post_commit_mix_ok,
        "first_post_commit_old_pipe_task_ok": first_post_commit_old_pipe_task_ok,
        "group_name": group_name,
        "handoff_wait_unknown_count": int(learner_telemetry.get("handoff_wait_unknown_count", 0)),
        "host_commits_committed": live_commits_committed,
        "host_commits_rejected": live_commits_rejected,
        "host_probe_sequence_digest": canonical_sha256(probe_sequence_log),
        "host_queries_used": queries_used,
        "host_storage_bytes": storage_bytes,
        "host_symbols_queried": symbols_queried,
        "host_verification_ops": int(commit_ledger.verification_ops),
        "in_flight_old_pkt_delivered": in_flight_old_pkt_delivered,
        "in_flight_old_pkt_preserved": in_flight_old_pkt_preserved,
        "joint_states_explored_at_factor_discovery": int(learner_telemetry.get("joint_states_explored_at_factor_discovery", 0)),
        "learner_reported_search_ops": int(learner_telemetry.get("reported_search_ops", 0)),
        "learner_status": learner_status,
        "learner_unknown_count": int(learner_telemetry.get("unknown_count", 0)),
        "max_buckets": int(max_buckets),
        "mitosis_triggered": mitosis_triggered,
        "num_nodes_final": num_nodes_final,
        "outcome_status": str(learner_telemetry.get("outcome_status", "NONE")),
        "post_commit_pipe_violations": post_commit_pipe_violations,
        "post_commit_steady_loss": post_commit_steady_loss,
        "queries_at_factor_discovery": int(learner_telemetry.get("queries_at_factor_discovery", 0)),
        "referee_exact_match": eval_metrics["referee_exact_match"],
        "referee_seq_correct": eval_metrics["referee_seq_correct"],
        "referee_seq_total": eval_metrics["referee_seq_total"],
        "referee_step_correct": eval_metrics["referee_step_correct"],
        "referee_step_total": eval_metrics["referee_step_total"],
        "seed": int(task.seed),
        "stage_id": task.stage_id,
        "symbols_at_factor_discovery": int(learner_telemetry.get("symbols_at_factor_discovery", 0)),
        "task_summary": dict(task.task_summary),
        "uses_factored_transition": uses_factored,
    }
    assert_no_floats(det_rec)

    replay = None
    if include_replay_bundle:
        replay = {
            "commit_events": commit_events_log,
            "coupling_witness": learner_telemetry.get("coupling_witness", {}),
            "group_name": group_name,
            "program_json": replay_prog_json,
            "seed": int(task.seed),
            "snapshot_json": replay_snap_json,
            "stage_id": task.stage_id,
            "task_summary": dict(task.task_summary),
        }
        assert_no_floats(replay)

    return IsolationRunResultV2(deterministic_record=det_rec, wall_time_us=int(wall_time_us), replay_bundle=replay)
