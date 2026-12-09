"""CLUnity Reference Implementation v1 — Stage 3 Unified Blind Diagnosis & Autonomous Structure Selection.

Implements strictly encapsulated identical-start blind-box worlds and one unified blind controller
(`diagnose_and_revise_blind`) driven strictly by public receipts, billed probes, `revise`,
`compile_behavioral_quotient`, `discover_product_factors`, and `check_and_commit`:

All 4 (+1 adversarial) blind-box worlds start from the EXACT SAME initial `LiveGraph`:
  - 1 physical node `A` (`num_buckets=2`, `capacity_limit=4`, `init_bucket=1`, `A -> B`, receivers `(B, C)`),
  - Same initial emission `(900, 700)` (`old_net=200`, `stress=700`),
  - Same Tick-0 failure `PracticeRecord` (`delivery_ok=False`, `failure_code="INITIAL_DELIVERY_FAILURE"`).

From that identical start, the single controller autonomously diagnoses and selects:
  1. `BLIND_REFINE_BUCKET`     -> `REFINE_BUCKET`   (in-node factored 2×2=4 <= cap=4, 1 physical node)
  2. `BLIND_MITOSIS_SPLIT`     -> `MITOSIS_SPLIT`   (2×4=8 > cap=4 & decomposable -> peer V(2)->W(4)->B)
  3. `BLIND_SWITCH_OUT_EDGE`   -> `SWITCH_OUT_EDGE` (B infeasible on all legal fixed-edge params -> A->C recalibrated)
  4. `BLIND_UNKNOWN`           -> `UNKNOWN`         (masked/insufficient evidence -> 0 mutations, old task intact)
  5. `BLIND_ENTANGLED_OVERCAP` -> `INFEASIBLE`      (8 > cap=4 but non-decomposable -> refuses blind split, 0 mutations)

Private ground-truth fields (`__*`) are NEVER read by the controller; `referee_audit(...)` verifies
true cause, old-task preservation, immediate Tick-1 delivery, multi-step rollout, and full ledger at the end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .commit_engine import LiveGraph, _run_contract_case, check_and_commit
from .compiler import (
    ConcreteMachineSpec,
    FactorSearchResult,
    compile_behavioral_quotient,
    compile_factor_rule_table,
    discover_product_factors,
    discover_product_factors_certified,
    find_prime_cycle_obstruction,
    verify_factorization_obstruction_witness,
)
from .reviser import (
    CandidateHypothesis,
    LegalProbeSpec,
    build_switch_out_edge_proposal,
    revise,
)
from .runtime import step_graph
from .types_and_algebra import (
    ABSENT,
    BIPOLAR_ZERO,
    Binding,
    Bipolar,
    Committed,
    ContractCase,
    ExternalFrame,
    FactorDependency,
    FactoredTransitionProgram,
    FieldRoute,
    GraphProgram,
    Infeasible,
    InputCondSpec,
    LiveSnapshot,
    NeedProbe,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    Proposal,
    ReceiverSpec,
    Rejected,
    ResourceLedger,
    StructuralProvenance,
    TaskContract,
    TransitionEntry,
    Unknown,
    canonical_sha256,
)


# ---------------------------------------------------------------------------
# Identical Initial Graph Constructor Shared by ALL Blind-Box Worlds
# ---------------------------------------------------------------------------

def make_identical_blind_start_graph(
    *,
    delivery_oracle: Optional[Callable[[int, ExternalFrame, Dict[str, Dict[str, Any]]], Tuple[bool, Any]]] = None,
) -> Tuple[LiveGraph, TaskContract]:
    """Constructs the 100% identical initial `LiveGraph` for ALL blind-box worlds.

    Node `A`: 2 coarse buckets (`v in {0, 1}`), `capacity_limit = 4`, `init_bucket = 1` (`v = 1`).
    Active edge: `A -> B` carrying `old_net` (`100` for v=0, `200` for v=1) and bipolar `bus`.
    Receivers `B` and `C` both declared with wide syntactic limits (true physical stress caps are hidden!).
    """
    actions = ("HOLD", "STEP")
    prog_a = NodeProgram(
        program_id="prog_A_coarse2",
        version=1,
        num_buckets=2,
        capacity_limit=4,
        init_bucket=1,  # live v = 1
        actions=actions,
        input_ports=(),
        bias=(Bipolar(100, 0), Bipolar(900, 700)),  # v=0: net=100, stress=0; v=1: net=200, stress=700
        weights=((), ()),
        input_conds=(),
        transitions=(
            TransitionEntry(0, "HOLD", (), 0),
            TransitionEntry(0, "STEP", (), 1),
            TransitionEntry(1, "HOLD", (), 1),
            TransitionEntry(1, "STEP", (), 0),
        ),
        output_fields=(
            ProjectionRule("old_net", "net", result_kind="scalar", bit_width=12),
            ProjectionRule("sig", "bipolar", result_kind="bipolar", bit_width=24),
            ProjectionRule("new_field", "net", result_kind="scalar", bit_width=12),
        ),
    )
    rec_b = ReceiverSpec(
        receiver_id="B",
        slots=(
            PortSpec("old_net", "scalar", min_val=-10_000, max_val=10_000, bit_width=12),
            PortSpec("bus", "bipolar", max_val=10_000, bit_width=24, optional=True),
            PortSpec("new_field", "scalar", min_val=-10_000, max_val=10_000, bit_width=12, optional=True),
        ),
    )
    rec_c = ReceiverSpec(
        receiver_id="C",
        slots=(
            PortSpec("old_net", "scalar", min_val=-10_000, max_val=10_000, bit_width=12),
            PortSpec("bus", "bipolar", max_val=10_000, bit_width=24, optional=True),
            PortSpec("new_field", "scalar", min_val=-10_000, max_val=10_000, bit_width=12, optional=True),
        ),
    )
    gp = GraphProgram(
        format_version=1,
        graph_version=1,
        programs=(prog_a,),
        node_to_program=(("A", "prog_A_coarse2"),),
        bindings=(
            (
                "A",
                Binding(
                    sender_id="A",
                    receiver_id="B",
                    target_port="main",
                    field_routes=(
                        FieldRoute("old_net", "old_net"),
                        FieldRoute("sig", "bus"),
                    ),
                    delay=0,
                ),
            ),
        ),
        receivers=(rec_b, rec_c),
    )
    # Initial provenance knows coarse v in {0, 1}
    prov = StructuralProvenance(
        graph_version=1,
        state_to_bucket=(("A", (((0,), 0), ((1,), 1))),),
        factors=(),
        contracts=(),
    )
    old_contract = TaskContract(
        contract_id="immutable_old_v_net",
        receiver_id="B",
        field_name="old_net",
        cases=(
            ContractCase("old_v0", (("A", 0),), ("HOLD", "STEP"), "B", "old_net", (100, 100)),
            ContractCase("old_v1", (("A", 1),), ("HOLD", "STEP"), "B", "old_net", (200, 200)),
        ),
        immutable_old=True,
    )
    lg = LiveGraph(gp, prov, contracts=(old_contract,))
    if delivery_oracle is not None:
        lg.register_delivery_oracle(delivery_oracle)
    return lg, old_contract


# ---------------------------------------------------------------------------
# Encapsulated Blind-Box Environment (Strict Public / Private Separation)
# ---------------------------------------------------------------------------

class BlindBoxEnvironment:
    """Strictly encapsulated environment with private ground truth (`__*`) and public billed probes."""

    def __init__(self, world_kind: str, *, gamma_c: Optional[int] = None) -> None:
        valid = (
            "BLIND_REFINE_BUCKET",
            "BLIND_MITOSIS_SPLIT",
            "BLIND_SWITCH_OUT_EDGE",
            "BLIND_UNKNOWN",
            "BLIND_ENTANGLED_OVERCAP",
        )
        if world_kind not in valid:
            raise ValueError(f"Invalid world_kind: {world_kind!r}")
        self.__world_kind = world_kind
        self.__actions = ("HOLD", "STEP")

        if world_kind == "BLIND_REFINE_BUCKET":
            # B can handle required stock; 2 x 2 = 4 distinguishable states <= cap=4
            self.__tau_b = 800
            self.__tau_c = 800
            self.__gamma_c = 1 if gamma_c is None else int(gamma_c)
            self.__v_size = 2
            self.__w_size = 2
            self.__live_vw = (1, 1)  # live state at tick 0 (v=1 matches initial coarse bucket 1!)
            self.__masked = False
            self.__entangled = False
        elif world_kind == "BLIND_MITOSIS_SPLIT":
            # B feasible; 2 x 4 = 8 distinguishable states > cap=4, decomposable into V(2)->W(4)->B
            self.__tau_b = 800
            self.__tau_c = 800
            self.__gamma_c = 1 if gamma_c is None else int(gamma_c)
            self.__v_size = 2
            self.__w_size = 4
            self.__live_vw = (1, 2)  # live v=1, w=2 -> new_field = 4*1 + 2 = 6
            self.__masked = False
            self.__entangled = False
        elif world_kind == "BLIND_SWITCH_OUT_EDGE":
            # B's true stress cap is 100 < required stock 300 -> UNSAT on B; C has cap 800 & arbitrary gain!
            self.__tau_b = 100
            self.__tau_c = 800
            self.__gamma_c = 2 if gamma_c is None else int(gamma_c)
            self.__v_size = 2
            self.__w_size = 1
            self.__live_vw = (1, 0)
            self.__masked = False
            self.__entangled = False
        elif world_kind == "BLIND_UNKNOWN":
            # Probes masked -> insufficient evidence to distinguish Refine vs Mitosis vs SwitchEdge
            self.__tau_b = 800
            self.__tau_c = 800
            self.__gamma_c = 1
            self.__v_size = 2
            self.__w_size = 2
            self.__live_vw = (1, 1)
            self.__masked = True
            self.__entangled = False
        else:  # BLIND_ENTANGLED_OVERCAP
            # B feasible; 8 states > cap=4, but v' and w' mutually entangled (no closed 2x4 factor!)
            self.__tau_b = 800
            self.__tau_c = 800
            self.__gamma_c = 1
            self.__v_size = 2
            self.__w_size = 4
            self.__live_vw = (1, 2)
            self.__masked = False
            self.__entangled = True

        # Deterministic scrambled public IDs for transition probes (hiding (v, w) coordinates!)
        n_states = self.__v_size * self.__w_size
        step_mul = 3 if n_states == 8 else 1
        self.__vw_to_sid: Dict[Tuple[int, int], int] = {}
        self.__sid_to_vw: Dict[int, Tuple[int, int]] = {}
        for idx, (v, w) in enumerate((v, w) for v in range(self.__v_size) for w in range(self.__w_size)):
            sid = (idx * step_mul + 1) % n_states
            self.__vw_to_sid[(v, w)] = sid
            self.__sid_to_vw[sid] = (v, w)

        self.__cur_vw: Tuple[int, int] = self.__live_vw

    def __step_true(self, vw: Tuple[int, int], act: str) -> Tuple[int, int]:
        v, w = vw
        if act == "HOLD":
            return (v, w)
        if self.__entangled:
            # Provably non-factorizable 8-state machine: 7-cycle (0->1->2->3->4->5->6->0) + 1 fixed point (7->7).
            # Theorem: Any uniform k-class quotient (k in {2, 4}) must map the 7-cycle into orbits of length
            # dividing 7; since k < 7, the entire 7-cycle must collapse into 1 class of size >= 7 > 4 -> impossible!
            idx = 4 * v + w
            nxt_idx = (idx + 1) % 7 if idx < 7 else 7
            return (nxt_idx // 4, nxt_idx % 4)
        nv = 1 - v
        if self.__w_size == 1:
            return (nv, 0)
        nw = (w + (1 if v == 1 else 0)) % self.__w_size
        return (nv, nw)

    def __expected_old_net(self, v: int) -> int:
        return 100 if v == 0 else 200

    def __expected_new_field(self, vw: Tuple[int, int]) -> int:
        v, w = vw
        if self.__world_kind == "BLIND_SWITCH_OUT_EDGE":
            return self.__expected_old_net(v)
        return self.__w_size * v + w

    # --- Public Environment Callbacks (Zero Ground-Truth Leakage) ---

    def tick0_failure_oracle(
        self,
        _tick_idx: int,
        _frame: ExternalFrame,
        _rec_slots: Dict[str, Dict[str, Any]],
    ) -> Tuple[bool, Any]:
        """Identical Tick-0 failure signature across ALL blind-box worlds!"""
        return False, {"failure_code": "INITIAL_DELIVERY_FAILURE", "old_ok": 1}

    def public_probe_oracle(self, req: Mapping[str, Any]) -> Tuple[Any, int, int]:
        """Public billed probe endpoint."""
        if self.__masked:
            return "MASKED", 1, 8

        kind = str(req.get("probe_kind", ""))
        if kind == "RECEIVER_STRESS_TEST":
            target = str(req["receiver_id"])
            p = int(req["p"])
            n = int(req["n"])
            stress = min(p, n)
            if target == "B":
                ov = 1 if stress > self.__tau_b else 0
                return {"obs_net": p - n, "overload": ov}, 2, 16
            if target == "C":
                ov = 1 if stress > self.__tau_c else 0
                return {"obs_net": self.__gamma_c * (p - n), "overload": ov}, 2, 16
            raise ValueError(f"Unknown receiver {target!r}")

        if kind == "STATE_COUNT_PROBE":
            return len(self.__sid_to_vw), 1, 8

        if kind == "STATE_STEP_PROBE":
            sid = int(req["sid"])
            act = str(req["action"])
            vw = self.__sid_to_vw[sid]
            nxt_vw = self.__step_true(vw, act)
            nxt_sid = self.__vw_to_sid[nxt_vw]
            return {
                "new_field": self.__expected_new_field(vw),
                "next_sid": nxt_sid,
                "old_net": self.__expected_old_net(vw[0]),
            }, 3, 24

        if kind == "DISAMBIGUATION":
            return self.__expected_new_field(self.__cur_vw), 1, 8

        raise ValueError(f"Unknown probe_kind: {kind!r}")

    # --- Private Referee Audit (Invoked ONLY After Controller Finishes!) ---

    def referee_audit(
        self,
        lg: LiveGraph,
        selected_action: str,
        *,
        revise_result: Any = None,
    ) -> Dict[str, Any]:
        """Independent read-only referee audit separating:
        - `cause_ok`: exact diagnosis action (+ independent witness verification when `INFEASIBLE`);
        - `old_contract_intact`: untouched/migrated immutable old contract cases pass on `lg.graph_program`;
        - `tick1_ok`: immediate Tick-1 delivery against true environment;
        - `rollout_vs_true_world_ok`: honest 4-tick rollout against true environment (NEVER fudged!).
        """
        expected_map = {
            "BLIND_REFINE_BUCKET": "REFINE_BUCKET",
            "BLIND_MITOSIS_SPLIT": "MITOSIS_SPLIT",
            "BLIND_SWITCH_OUT_EDGE": "SWITCH_OUT_EDGE",
            "BLIND_UNKNOWN": "UNKNOWN",
            "BLIND_ENTANGLED_OVERCAP": "INFEASIBLE",
        }
        exp_action = expected_map[self.__world_kind]

        # Independently replay & verify EVERY EDGE of the exact submitted obstruction witness against true_trans!
        obstruction_verified: Optional[int] = None
        if selected_action == "INFEASIBLE":
            if isinstance(revise_result, Infeasible) and isinstance(revise_result.witness, Mapping):
                n_true = len(self.__sid_to_vw)
                true_trans: Dict[Tuple[int, str], int] = {}
                for sid in range(n_true):
                    vw = self.__sid_to_vw[sid]
                    for act in self.__actions:
                        true_trans[(sid, act)] = self.__vw_to_sid[self.__step_true(vw, act)]
                actual_cap = lg.graph_program.node_program(lg.graph_program.node_ids()[0]).capacity_limit
                w = revise_result.witness
                ok_edge_replay, _ = verify_factorization_obstruction_witness(
                    range(n_true), self.__actions, true_trans, w
                )
                cap_matches = isinstance(w.get("capacity_limit"), int) and not isinstance(w.get("capacity_limit"), bool) and w.get("capacity_limit") == actual_cap
                obstruction_verified = 1 if (ok_edge_replay and cap_matches) else 0
            else:
                obstruction_verified = 0

        cause_ok = (selected_action == exp_action) and (
            obstruction_verified == 1 if exp_action == "INFEASIBLE" else True
        )

        # Read-only check that all immutable old contracts on `lg` pass cleanly
        audit_ledger = ResourceLedger()
        old_contract_intact = all(
            _run_contract_case(lg.graph_program, cs, audit_ledger)[0]
            for c in lg.contracts
            if c.immutable_old
            for cs in c.cases
        )

        # Honest multi-step rollout against the TRUE environment (zero fudging, zero mutation!)
        snap = lg.snapshot
        gp = lg.graph_program
        cur_vw = self.__cur_vw
        rollout_actions = ("HOLD", "STEP", "STEP", "HOLD")
        tick1_ok = True
        rollout_vs_true_world_ok = True
        rollout_old_vs_true_world_ok = True
        rollout_actual_old: List[Any] = []
        rollout_expected_old: List[int] = []

        for t_i, act in enumerate(rollout_actions):
            res = step_graph(gp, snap, ExternalFrame(actions={"*": act}))
            rmap = {r.receiver_id: r.slot_dict() for r in res.receiver_observations}
            exp_old = self.__expected_old_net(cur_vw[0])
            exp_new = self.__expected_new_field(cur_vw)
            rollout_expected_old.append(exp_old)

            if self.__world_kind == "BLIND_SWITCH_OUT_EDGE":
                c_slots = rmap.get("C", {})
                bus_c = c_slots.get("bus", ABSENT)
                if not isinstance(bus_c, Bipolar):
                    rollout_actual_old.append(None)
                    o_ok = False
                    step_ok = False
                else:
                    eff_net = self.__gamma_c * bus_c.net
                    eff_stress = bus_c.stress
                    rollout_actual_old.append(eff_net)
                    o_ok = eff_net == exp_old
                    step_ok = o_ok and (300 <= eff_stress <= self.__tau_c)
            elif self.__world_kind in ("BLIND_UNKNOWN", "BLIND_ENTANGLED_OVERCAP"):
                # Abstention worlds: compare untouched graph's ACTUAL old_net against true world honestly!
                b_slots = rmap.get("B", {})
                act_old = b_slots.get("old_net")
                rollout_actual_old.append(act_old)
                o_ok = act_old == exp_old
                step_ok = o_ok and gp.graph_version == 1 and len(gp.node_ids()) == 1
            else:
                b_slots = rmap.get("B", {})
                act_old = b_slots.get("old_net")
                rollout_actual_old.append(act_old)
                o_ok = act_old == exp_old
                step_ok = o_ok and (b_slots.get("new_field") == exp_new)

            if not o_ok:
                rollout_old_vs_true_world_ok = False
            if not step_ok:
                rollout_vs_true_world_ok = False
                if t_i == 0:
                    tick1_ok = False

            snap = res.snapshot_next
            cur_vw = self.__step_true(cur_vw, act)

        return {
            "cause_ok": 1 if cause_ok else 0,
            "expected_action": exp_action,
            "final_nodes": len(gp.node_ids()),
            "final_version": gp.graph_version,
            "ledger": lg.ledger.to_json(),
            "obstruction_verified": obstruction_verified,
            "old_contract_intact": 1 if old_contract_intact else 0,
            "rollout_actual_old": rollout_actual_old,
            "rollout_expected_old": rollout_expected_old,
            "rollout_old_vs_true_world_ok": 1 if rollout_old_vs_true_world_ok else 0,
            "rollout_vs_true_world_ok": 1 if rollout_vs_true_world_ok else 0,
            "selected_action": selected_action,
            "tick1_ok": 1 if tick1_ok else 0,
            "world_kind": self.__world_kind,
        }


# ---------------------------------------------------------------------------
# Unified Blind-Diagnosis Controller (`diagnose_and_revise_blind`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BlindDiagnosisOutcome:
    selected_action: str  # "REFINE_BUCKET" | "MITOSIS_SPLIT" | "SWITCH_OUT_EDGE" | "UNKNOWN" | "INFEASIBLE"
    commit_result: Any
    revise_result: Any
    details: Dict[str, Any]


def diagnose_and_revise_blind(
    lg: LiveGraph,
    env: BlindBoxEnvironment,
    *,
    probe_budget: int = 80,
) -> BlindDiagnosisOutcome:
    """Single blind controller driving `revise` + billed probes + 5-primitive compiler + `check_and_commit`.

    ZERO access to private `env.__*` attributes; interacts exclusively via `lg.execute_billed_probe`
    and `lg.public_history`.
    """
    base_ver = lg.graph_program.graph_version
    cap_limit = lg.graph_program.node_program("A").capacity_limit
    actions = ("HOLD", "STEP")

    # ------------------------------------------------------------------
    # Phase 1: Use unified `revise` to test whether Receiver B is feasible
    # ------------------------------------------------------------------
    p_rec_b = LegalProbeSpec(
        probe_id="p_rec_B_min_stock",
        target_id="B",
        request_payload=(
            ("n", 300),
            ("p", 500),
            ("probe_id", "p_rec_B_min_stock"),
            ("probe_kind", "RECEIVER_STRESS_TEST"),
            ("receiver_id", "B"),
        ),
        cost=1,
    )
    h_b_ok = CandidateHypothesis(
        hypothesis_id="H_B_FEASIBLE",
        probe_predictions=(("p_rec_B_min_stock", {"obs_net": 200, "overload": 0}),),
        repair_key="B_FEASIBLE",
        proposal_builder=lambda _ruids: Proposal(
            "sentinel_b_ok", base_ver, lg.snapshot.live_step_seq, ("A",), "LOCAL_PARAM",
            lg.graph_program, lg.provenance, (), (), (),
        ),
    )
    h_b_unsat = CandidateHypothesis(
        hypothesis_id="H_B_UNSAT",
        probe_predictions=(("p_rec_B_min_stock", {"obs_net": 200, "overload": 1}),),
        repair_key="B_UNSAT_NEED_SWITCH",
        proposal_builder=None,
        infeasible_witness={"receiver": "B", "min_legal_stock_stress": 300, "overload": 1},
    )
    h_b_masked = CandidateHypothesis(
        hypothesis_id="H_B_MASKED_AMBIG_A",
        probe_predictions=(("p_rec_B_min_stock", "MASKED"),),
        repair_key="MASKED_BRANCH_A",
    )
    h_b_masked2 = CandidateHypothesis(
        hypothesis_id="H_B_MASKED_AMBIG_B",
        probe_predictions=(("p_rec_B_min_stock", "MASKED"),),
        repair_key="MASKED_BRANCH_B",
    )
    phase1_hyps = (h_b_ok, h_b_unsat, h_b_masked, h_b_masked2)

    r1 = revise(
        base_ver,
        lg.public_history,
        probe_budget,
        scope_name="PHASE1_RECEIVER_B_FEASIBILITY",
        candidate_hypotheses=phase1_hyps,
        legal_probes=(p_rec_b,),
        ledger=lg.ledger,
    )
    b_probe_uid: Optional[str] = None
    if isinstance(r1, NeedProbe):
        if lg.ledger.external_calls + 1 > probe_budget:
            return BlindDiagnosisOutcome(
                "UNKNOWN", None, Unknown("PROBE_BUDGET_EXHAUSTED", 2, lg.ledger.external_calls), {"phase": "PHASE1"}
            )
        b_rcpt = lg.execute_billed_probe(
            probe_oracle_fn=env.public_probe_oracle,
            target_id=r1.target_id,
            request_payload=dict(r1.probe_request),
            probe_cost_ops=r1.estimated_cost,
        )
        b_probe_uid = b_rcpt.receipt_uid
        r1 = revise(
            base_ver,
            lg.public_history,
            probe_budget,
            scope_name="PHASE1_RECEIVER_B_FEASIBILITY",
            candidate_hypotheses=phase1_hyps,
            legal_probes=(p_rec_b,),
            ledger=lg.ledger,
        )

    if isinstance(r1, Unknown):
        return BlindDiagnosisOutcome("UNKNOWN", None, r1, {"phase": "PHASE1", "reason": r1.reason})

    # --- Branch 1: Receiver B provably overloaded (authenticated witness) -> probe candidate C dynamically! ---
    if isinstance(r1, Infeasible):
        if r1.witness.get("details", {}).get("overload") != 1:
            return BlindDiagnosisOutcome(
                "UNKNOWN",
                None,
                Unknown("UNCATALOGUED_PHASE1_OBSERVATION_NO_OVERLOAD_WITNESS", 2, lg.ledger.external_calls),
                {"phase": "PHASE1", "refuted_scope": r1.scope},
            )
        if lg.ledger.external_calls + 1 > probe_budget:
            return BlindDiagnosisOutcome(
                "UNKNOWN", None, Unknown("PROBE_BUDGET_EXHAUSTED", 2, lg.ledger.external_calls), {"phase": "PHASE1B"}
            )
        calib_p, calib_n = 500, 300
        calib_raw_net = calib_p - calib_n
        c_rcpt = lg.execute_billed_probe(
            probe_oracle_fn=env.public_probe_oracle,
            target_id="C",
            request_payload={
                "n": calib_n,
                "p": calib_p,
                "probe_id": "p_rec_C_calib",
                "probe_kind": "RECEIVER_STRESS_TEST",
                "receiver_id": "C",
            },
            probe_cost_ops=1,
        )
        obs_c = c_rcpt.observed_value
        if obs_c == "MASKED" or not isinstance(obs_c, Mapping):
            return BlindDiagnosisOutcome(
                "UNKNOWN", None, Unknown("MASKED_OR_UNPARSED_RECEIVER_C", 2, lg.ledger.external_calls), {"phase": "PHASE1B"}
            )
        if obs_c.get("overload") == 1:
            infeas_c = Infeasible(
                scope="ALL_DECLARED_RECEIVERS_OVERLOADED",
                reason="CANDIDATE_RECEIVER_C_OVERLOADED",
                witness={
                    "b_receipt_uid": b_probe_uid,
                    "c_receipt_uid": c_rcpt.receipt_uid,
                    "kind": "RECEIVER_OVERLOAD_WITNESS",
                    "min_required_stress": calib_n,
                    "overload": 1,
                    "receiver": "C",
                },
            )
            return BlindDiagnosisOutcome("INFEASIBLE", None, infeas_c, {"phase": "PHASE1B"})

        if obs_c.get("overload") != 0 or "obs_net" not in obs_c:
            return BlindDiagnosisOutcome(
                "UNKNOWN", None, Unknown("UNRECOGNIZED_RECEIVER_C_RESPONSE", 2, lg.ledger.external_calls), {"phase": "PHASE1B"}
            )

        # Solve dynamically for ANY exact positive integer receiver gain gamma_c (NO hardcoded {1, 2} list!)
        obs_net_c = int(obs_c["obs_net"])
        if obs_net_c <= 0 or obs_net_c % calib_raw_net != 0:
            return BlindDiagnosisOutcome(
                "UNKNOWN",
                None,
                Unknown("NON_INTEGER_RECEIVER_GAIN_OUTSIDE_LINEAR_FAMILY", 2, lg.ledger.external_calls),
                {"obs_net": obs_net_c, "phase": "PHASE1B"},
            )
        gamma_c = obs_net_c // calib_raw_net
        # Verify exact integer divisibility for all old-contract targets (100, 200); if not divisible -> UNKNOWN!
        old_targets = [
            ev
            for c in lg.contracts
            if c.immutable_old
            for cs in c.cases
            for ev in cs.expected_sequence
        ]
        if any(not (isinstance(ev, int) and not isinstance(ev, bool) and ev % gamma_c == 0) for ev in old_targets):
            return BlindDiagnosisOutcome(
                "UNKNOWN",
                None,
                Unknown("OLD_TARGETS_NOT_DIVISIBLE_BY_LINEAR_GAIN", 2, lg.ledger.external_calls),
                {"gamma_c": gamma_c, "phase": "PHASE1B"},
            )

        n0 = 100 // gamma_c
        n1 = 200 // gamma_c
        new_bias = (Bipolar(300 + n0, 300), Bipolar(300 + n1, 300))
        new_bind = Binding(
            sender_id="A",
            receiver_id="C",
            target_port="main",
            field_routes=(
                FieldRoute("old_net", "old_net"),
                FieldRoute("sig", "bus"),
            ),
            delay=0,
        )
        new_c = TaskContract(
            contract_id=f"c_recalibrated_g{gamma_c}",
            receiver_id="C",
            field_name="bus",
            cases=(
                ContractCase("c_v0", (("A", 0),), ("HOLD", "STEP"), "C", "bus", (new_bias[0], new_bias[0])),
                ContractCase("c_v1", (("A", 1),), ("HOLD", "STEP"), "C", "bus", (new_bias[1], new_bias[1])),
            ),
        )
        combined_ruids: List[str] = []
        if b_probe_uid is not None:
            combined_ruids.append(b_probe_uid)
        if c_rcpt.receipt_uid not in combined_ruids:
            combined_ruids.append(c_rcpt.receipt_uid)
        rc = build_switch_out_edge_proposal(
            base_gp=lg.graph_program,
            base_prov=lg.provenance,
            base_step_seq=lg.snapshot.live_step_seq,
            target_node_id="A",
            new_binding=new_bind,
            recalibrated_bias=new_bias,
            new_contracts=(new_c,),
            receipt_uids=tuple(combined_ruids),
            receiver_switch_migrations=(("immutable_old_v_net", "B", "C", "old_net"),),
        )
        # Zero controller-side mutation of lg.contracts! Gate 1 verifies both auth receipts & migrates atomically.
        cres = check_and_commit(lg, rc)
        if not isinstance(cres, Committed):
            return BlindDiagnosisOutcome("UNKNOWN", cres, rc, {"phase": "PHASE1B_COMMIT_FAILED"})
        return BlindDiagnosisOutcome("SWITCH_OUT_EDGE", cres, rc, {"gamma_c": gamma_c, "receiver_switched_to": "C"})

    # ------------------------------------------------------------------
    # Phase 2: Receiver B is feasible -> Probe public states & run Moore `/~`
    # ------------------------------------------------------------------
    spent_so_far = lg.ledger.external_calls
    if spent_so_far + 1 > probe_budget:
        return BlindDiagnosisOutcome("UNKNOWN", None, Unknown("BUDGET_EXHAUSTED", 2, spent_so_far), {"phase": "PHASE2"})

    cnt_rcpt = lg.execute_billed_probe(
        probe_oracle_fn=env.public_probe_oracle,
        target_id="B",
        request_payload={"probe_id": "p_state_count", "probe_kind": "STATE_COUNT_PROBE"},
        probe_cost_ops=1,
    )
    if cnt_rcpt.observed_value == "MASKED":
        return BlindDiagnosisOutcome("UNKNOWN", None, Unknown("MASKED_STATE_COUNT", 2, lg.ledger.external_calls), {"phase": "PHASE2"})

    n_raw = int(cnt_rcpt.observed_value)
    if lg.ledger.external_calls + n_raw * len(actions) > probe_budget:
        return BlindDiagnosisOutcome(
            "UNKNOWN", None, Unknown("BUDGET_EXHAUSTED_IN_STATE_PROBING", n_raw, lg.ledger.external_calls), {"phase": "PHASE2"}
        )

    obs_by_sid: Dict[int, Tuple[int, int]] = {}
    trans_by_sid: Dict[Tuple[int, str], int] = {}
    for sid in range(n_raw):
        for act in actions:
            if lg.ledger.external_calls + 1 > probe_budget:
                return BlindDiagnosisOutcome(
                    "UNKNOWN", None, Unknown("BUDGET_EXHAUSTED_IN_STATE_PROBING", n_raw, lg.ledger.external_calls), {"phase": "PHASE2"}
                )
            pr = lg.execute_billed_probe(
                probe_oracle_fn=env.public_probe_oracle,
                target_id="B",
                request_payload={"action": act, "probe_id": f"p_step_{sid}_{act}", "probe_kind": "STATE_STEP_PROBE", "sid": sid},
                probe_cost_ops=1,
            )
            if pr.observed_value == "MASKED":
                return BlindDiagnosisOutcome("UNKNOWN", None, Unknown("MASKED_TRANSITION", n_raw, lg.ledger.external_calls), {"phase": "PHASE2"})
            d = pr.observed_value
            obs_by_sid[sid] = (int(d["old_net"]), int(d["new_field"]))
            trans_by_sid[(sid, act)] = int(d["next_sid"])

    # Run Moore right-congruence (`/~`) on probed public machine!
    spec = ConcreteMachineSpec(
        states=tuple((sid,) for sid in range(n_raw)),
        actions=actions,
        input_domain=((),),
        legal_actions_fn=lambda _s: actions,
        obs_row_fn=lambda s, _inp: obs_by_sid[s[0]],
        transition_fn=lambda s, a, _inp: (trans_by_sid[(s[0], a)],),
    )
    cq = compile_behavioral_quotient(spec, ledger=lg.ledger)
    # Build quotient-level transition table over buckets 0..cq.num_buckets-1
    q_trans: Dict[Tuple[int, str], int] = {(q, a): qn for (q, a, _), qn in cq.bucket_transitions}
    q_obs: Dict[int, Tuple[int, int]] = {q: obs for (q, _), obs in cq.bucket_obs}
    # Existing coarse v partition from old_net (100 -> 0, 200 -> 1)
    old_v_part: Dict[int, int] = {q: (0 if q_obs[q][0] == 100 else 1) for q in range(cq.num_buckets)}

    # Discover canonical `×` factorization (preferring reuse of old_v_part & validating public readout per Section 4!)
    def _public_affine_readout_ok(
        u_part: Mapping[int, int],
        w_part: Mapping[int, int],
        u_size: int,
        w_size: int,
    ) -> bool:
        uw_q = {(u_part[q], w_part[q]): q for q in range(cq.num_buckets)}
        if len(uw_q) != u_size * w_size:
            return False
        base_o = q_obs[uw_q[(0, 0)]][0]
        slope_o = (q_obs[uw_q[(1, 0)]][0] - base_o) if u_size > 1 else 0
        base_n = [q_obs[uw_q[(0, w)]][1] for w in range(w_size)]
        slope_n = (q_obs[uw_q[(1, 0)]][1] - base_n[0]) if u_size > 1 else 0
        if base_o < 0 or slope_o < 0 or slope_n < 0:
            return False
        return all(
            0 <= q_obs[uw_q[(u, w)]][1] < 16
            and q_obs[uw_q[(u, w)]][0] == base_o + slope_o * u
            and q_obs[uw_q[(u, w)]][1] == base_n[w] + slope_n * u
            for u in range(u_size)
            for w in range(w_size)
        )

    fac_res: FactorSearchResult = discover_product_factors_certified(
        range(cq.num_buckets),
        actions,
        q_trans,
        existing_u_part=old_v_part,
        readout_validator=_public_affine_readout_ok,
        max_factor_size=cap_limit,
        ledger=lg.ledger,
    )
    fac = fac_res.factorization

    # If over capacity and no valid factorization found: check for an INDEPENDENTLY VERIFIABLE obstruction witness
    # expressed in the PUBLIC probed state IDs `sid` (0..n_raw-1) so any independent referee can replay every edge!
    # Without a verified witness, ALWAYS return `UNKNOWN` (never `INFEASIBLE`!).
    if cq.num_buckets > cap_limit and (fac is None or fac.u_size > cap_limit or fac.w_size > cap_limit):
        obs_witness = find_prime_cycle_obstruction(range(n_raw), actions, trans_by_sid, cap_limit)
        if obs_witness is not None:
            ok_obs, obs_msg = verify_factorization_obstruction_witness(
                range(n_raw), actions, trans_by_sid, obs_witness
            )
            if ok_obs:
                infeas = Infeasible(
                    scope="OVERCAP_NON_DECOMPOSABLE",
                    reason=obs_msg,
                    witness=obs_witness,
                )
                return BlindDiagnosisOutcome("INFEASIBLE", None, infeas, {"phase": "PHASE2B_CERTIFIED_OBSTRUCTION"})
        return BlindDiagnosisOutcome(
            "UNKNOWN",
            None,
            Unknown(
                "FACTORIZATION_NOT_FOUND_NO_CERTIFIED_OBSTRUCTION",
                cq.num_buckets,
                lg.ledger.external_calls,
            ),
            {"phase": "PHASE2B_INCONCLUSIVE", "search_exhaustive": 1 if fac_res.search_exhaustive else 0},
        )

    # Strictly enforce hard total external_calls ceiling BEFORE executing DISAMBIGUATION probe!
    if lg.ledger.external_calls + 1 > probe_budget:
        return BlindDiagnosisOutcome(
            "UNKNOWN", None, Unknown("PROBE_BUDGET_EXHAUSTED_BEFORE_HANDOFF", cq.num_buckets, lg.ledger.external_calls), {"phase": "PHASE2_HANDOFF"}
        )

    # Disambiguate live handoff state via authenticated DISAMBIGUATION probe
    disambig_rcpt = lg.execute_billed_probe(
        probe_oracle_fn=env.public_probe_oracle,
        target_id="B",
        request_payload={"action": "HOLD", "field_name": "new_field", "probe_kind": "DISAMBIGUATION", "receiver_id": "B"},
        request_kind="DISAMBIGUATION",
        probe_cost_ops=1,
    )
    if disambig_rcpt.observed_value == "MASKED":
        return BlindDiagnosisOutcome("UNKNOWN", None, Unknown("MASKED_HANDOFF", cq.num_buckets, lg.ledger.external_calls), {"phase": "PHASE2_HANDOFF"})

    # Zero pre-commit mutation of `lg.provenance`! Coarse-to-fine fibers are passed via `state_refinement_map`
    # and enforced by Gate 1 (every fine state preserves old task) + Gate 3 (full coverage + auth disambiguation).

    # ------------------------------------------------------------------
    # Branch 2A: Minimal quotient fits inside single-node capacity -> REFINE_BUCKET (in-node factored!)
    # ------------------------------------------------------------------
    if cq.num_buckets <= cap_limit:
        ver_next = lg.graph_program.graph_version + 1
        if fac is not None and fac.u_size * fac.w_size == cq.num_buckets:
            # Compile separately stored F, G, dep_cond_tables inside single node A (Stage 2!)
            u_map = dict(fac.state_to_u)
            w_map = dict(fac.state_to_w)
            u_t = dict(fac.u_transitions)
            w_t = dict(fac.w_transitions)
            oldq_to_newq = {q: fac.w_size * u_map[q] + w_map[q] for q in range(cq.num_buckets)}
            newq_to_oldq = {nq: oq for oq, nq in oldq_to_newq.items()}
            factor_f = compile_factor_rule_table(
                factor_name="F",
                domain_size=fac.u_size,
                stride=fac.w_size,
                actions=actions,
                dep_factors=(),
                dep_cond_tables=(),
                rule_fn=lambda u, a, _dc: u_t[(u, a)],
            )
            factor_g = compile_factor_rule_table(
                factor_name="G",
                domain_size=fac.w_size,
                stride=1,
                actions=actions,
                dep_factors=("F",),
                dep_cond_tables=(fac.u_condition_classes,),
                rule_fn=lambda w, a, dc: w_t[(w, a, dc[0])],
            )
            bias_packed = tuple(
                Bipolar(q_obs[newq_to_oldq[nq]][0] * 16 + q_obs[newq_to_oldq[nq]][1], 0)
                for nq in range(cq.num_buckets)
            )
            prog_ref = NodeProgram(
                program_id="prog_A_refined_factored",
                version=ver_next,
                num_buckets=cq.num_buckets,
                capacity_limit=cap_limit,
                init_bucket=0,
                actions=actions,
                input_ports=(),
                bias=bias_packed,
                weights=tuple(() for _ in range(cq.num_buckets)),
                input_conds=(),
                transitions=(),
                output_fields=(
                    ProjectionRule("old_net", "floordiv_net", param_a=16, result_kind="scalar", bit_width=12),
                    ProjectionRule("new_field", "mod_net", param_a=16, result_kind="scalar", bit_width=4),
                ),
                factored_transition=FactoredTransitionProgram(factors=(factor_f, factor_g)),
            )
            ref_fibers = tuple(
                (
                    (coarse_v,),
                    tuple((("A", oldq_to_newq[q]),) for q in range(cq.num_buckets) if old_v_part[q] == coarse_v),
                )
                for coarse_v in (0, 1)
            )
            cand_s2b = tuple(((q,), oldq_to_newq[q]) for q in range(cq.num_buckets))
            cand_factors = (
                FactorDependency("F", fac.u_size, (), (), factor_f.rule_digest()),
                FactorDependency("G", fac.w_size, ("F",), (("F", fac.u_condition_classes),), factor_g.rule_digest()),
            )
        else:
            # Flat refined single node
            bias_packed = tuple(Bipolar(q_obs[q][0] * 16 + q_obs[q][1], 0) for q in range(cq.num_buckets))
            prog_ref = NodeProgram(
                program_id="prog_A_refined_flat",
                version=ver_next,
                num_buckets=cq.num_buckets,
                capacity_limit=cap_limit,
                init_bucket=0,
                actions=actions,
                input_ports=(),
                bias=bias_packed,
                weights=tuple(() for _ in range(cq.num_buckets)),
                input_conds=(),
                transitions=tuple(TransitionEntry(q, a, (), q_trans[(q, a)]) for q in range(cq.num_buckets) for a in actions),
                output_fields=(
                    ProjectionRule("old_net", "floordiv_net", param_a=16, result_kind="scalar", bit_width=12),
                    ProjectionRule("new_field", "mod_net", param_a=16, result_kind="scalar", bit_width=4),
                ),
            )
            ref_fibers = tuple(
                (
                    (coarse_v,),
                    tuple((("A", q),) for q in range(cq.num_buckets) if old_v_part[q] == coarse_v),
                )
                for coarse_v in (0, 1)
            )
            cand_s2b = tuple(((q,), q) for q in range(cq.num_buckets))
            cand_factors = ()

        cand_bind = Binding(
            sender_id="A",
            receiver_id="B",
            target_port="main",
            field_routes=(
                FieldRoute("old_net", "old_net"),
                FieldRoute("new_field", "new_field"),
            ),
            delay=0,
        )
        cand_gp = GraphProgram(
            format_version=1,
            graph_version=ver_next,
            programs=(prog_ref,),
            node_to_program=(("A", prog_ref.program_id),),
            bindings=(("A", cand_bind),),
            receivers=lg.graph_program.receivers,
        )
        new_c = TaskContract(
            contract_id="refined_new_task",
            receiver_id="B",
            field_name="new_field",
            cases=tuple(
                ContractCase(
                    f"rn_{q}_{a}",
                    (("A", dict(cand_s2b)[(q,)]),),
                    (a, "HOLD"),
                    "B",
                    "new_field",
                    (q_obs[q][1], q_obs[q_trans[(q, a)]][1]),
                )
                for q in range(cq.num_buckets)
                for a in actions
            ),
        )
        prop_ref = Proposal(
            proposal_id=f"blind_refine_v{ver_next}",
            base_version=base_ver,
            base_live_step_seq=lg.snapshot.live_step_seq,
            target_nodes=("A",),
            revision_kind="REFINE_OR_ROTATE",
            candidate_graph=cand_gp,
            candidate_provenance=StructuralProvenance(ver_next, (("A", cand_s2b),), cand_factors, (new_c,)),
            new_contracts=(new_c,),
            receipt_uids=(disambig_rcpt.receipt_uid,),
            state_migration_map=(),
            state_refinement_map=ref_fibers,
        )
        cres = check_and_commit(lg, prop_ref)
        if not isinstance(cres, Committed):
            return BlindDiagnosisOutcome("UNKNOWN", cres, prop_ref, {"phase": "PHASE2A_COMMIT_REJECTED"})
        return BlindDiagnosisOutcome("REFINE_BUCKET", cres, prop_ref, {"num_buckets": cq.num_buckets})

    # ------------------------------------------------------------------
    # Branch 2B: Minimal quotient > cap_limit -> Verified MITOSIS_SPLIT (`fac` already checked above!)
    # ------------------------------------------------------------------
    assert fac is not None and fac.u_size <= cap_limit and fac.w_size <= cap_limit

    # Build peer 2-node deployment `V (u_size <= cap) -> W (w_size <= cap) -> B`!
    ver_next = lg.graph_program.graph_version + 1
    u_map = dict(fac.state_to_u)
    w_map = dict(fac.state_to_w)
    u_t = dict(fac.u_transitions)
    w_t = dict(fac.w_transitions)

    # Synthesize W's bias & weights DIRECTLY from publicly observed `q_obs` (100% invariant to `w` permutation!)
    uw_to_q = {(u_map[q], w_map[q]): q for q in range(cq.num_buckets)}
    base_old = q_obs[uw_to_q[(0, 0)]][0]
    slope_old = (q_obs[uw_to_q[(1, 0)]][0] - base_old) if fac.u_size > 1 else 0
    base_nf = [q_obs[uw_to_q[(0, w)]][1] for w in range(fac.w_size)]
    slope_nf = (q_obs[uw_to_q[(1, 0)]][1] - base_nf[0]) if fac.u_size > 1 else 0

    # Verify exact affine readout across ALL (u, w) before committing! (If not linear -> UNKNOWN, never INFEASIBLE!)
    readout_affine_ok = (
        base_old >= 0
        and slope_old >= 0
        and slope_nf >= 0
        and all(
            0 <= q_obs[uw_to_q[(u, w)]][1] < 16
            and q_obs[uw_to_q[(u, w)]][0] == base_old + slope_old * u
            and q_obs[uw_to_q[(u, w)]][1] == base_nf[w] + slope_nf * u
            for u in range(fac.u_size)
            for w in range(fac.w_size)
        )
    )
    if not readout_affine_ok:
        return BlindDiagnosisOutcome(
            "UNKNOWN",
            None,
            Unknown("MITOSIS_READOUT_NOT_SYNTHESIZED_BY_LINEAR_WIRE", cq.num_buckets, lg.ledger.external_calls),
            {"phase": "PHASE2B_READOUT"},
        )

    prog_v = NodeProgram(
        program_id="prog_V_blind",
        version=ver_next,
        num_buckets=fac.u_size,
        capacity_limit=cap_limit,
        init_bucket=0,
        actions=actions,
        input_ports=(),
        bias=tuple(Bipolar(u, 0) for u in range(fac.u_size)),
        weights=tuple(() for _ in range(fac.u_size)),
        input_conds=(),
        transitions=tuple(TransitionEntry(u, a, (), u_t[(u, a)]) for u in range(fac.u_size) for a in actions),
        output_fields=(ProjectionRule("v_wire", "bipolar", result_kind="bipolar", bit_width=2),),
    )

    v_in_port = PortSpec("v_in", "bipolar", max_val=fac.u_size - 1, bit_width=2, optional=False, absent_behavior="error")
    v_cond = InputCondSpec(
        slot_id="v_in",
        op="net_map",
        value_map=tuple((u, fac.u_condition_classes[u]) for u in range(fac.u_size)),
        absent_class=-1,
        default_class=0,
        cond_cost=1,
    )
    unique_cls = sorted(set(fac.u_condition_classes))
    prog_w = NodeProgram(
        program_id="prog_W_blind",
        version=ver_next,
        num_buckets=fac.w_size,
        capacity_limit=cap_limit,
        init_bucket=0,
        actions=actions,
        input_ports=(v_in_port,),
        bias=tuple(Bipolar(base_old * 16 + base_nf[w], 0) for w in range(fac.w_size)),
        weights=tuple((Bipolar(slope_old * 16 + slope_nf, 0),) for _ in range(fac.w_size)),
        input_conds=(v_cond,),
        transitions=tuple(
            TransitionEntry(w, a, (c,), w_t[(w, a, c)])
            for w in range(fac.w_size)
            for a in actions
            for c in unique_cls
        ),
        output_fields=(
            ProjectionRule("old_net", "floordiv_net", param_a=16, result_kind="scalar", bit_width=12),
            ProjectionRule("new_field", "mod_net", param_a=16, result_kind="scalar", bit_width=4),
        ),
    )
    cand_gp = GraphProgram(
        format_version=1,
        graph_version=ver_next,
        programs=(prog_v, prog_w),
        node_to_program=(("V", "prog_V_blind"), ("W", "prog_W_blind")),
        bindings=(
            ("V", Binding("V", "W", "coord", (FieldRoute("v_wire", "v_in"),), delay=0)),
            (
                "W",
                Binding(
                    "W",
                    "B",
                    "main",
                    (FieldRoute("old_net", "old_net"), FieldRoute("new_field", "new_field")),
                    delay=0,
                ),
            ),
        ),
        receivers=lg.graph_program.receivers,
    )
    ref_fibers_mit = tuple(
        (
            (coarse_v,),
            tuple(
                (("V", u_map[q]), ("W", w_map[q]))
                for q in range(cq.num_buckets)
                if old_v_part[q] == coarse_v
            ),
        )
        for coarse_v in (0, 1)
    )
    cand_prov = StructuralProvenance(
        graph_version=ver_next,
        state_to_bucket=(
            ("V", tuple(((q,), u_map[q]) for q in range(cq.num_buckets))),
            ("W", tuple(((q,), w_map[q]) for q in range(cq.num_buckets))),
        ),
        factors=(
            FactorDependency("F", fac.u_size, (), ()),
            FactorDependency("G", fac.w_size, ("F",), (("F", fac.u_condition_classes),)),
        ),
        contracts=(),
    )
    new_c = TaskContract(
        contract_id="mitosis_new_task",
        receiver_id="B",
        field_name="new_field",
        cases=tuple(
            ContractCase(
                f"mn_{q}_{a}",
                (("V", u_map[q]), ("W", w_map[q])),
                (a, "HOLD"),
                "B",
                "new_field",
                (q_obs[q][1], q_obs[q_trans[(q, a)]][1]),
            )
            for q in range(cq.num_buckets)
            for a in actions
        ),
    )
    prop_mit = Proposal(
        proposal_id=f"blind_mitosis_v{ver_next}",
        base_version=base_ver,
        base_live_step_seq=lg.snapshot.live_step_seq,
        target_nodes=("A",),
        revision_kind="MITOSIS_SPLIT",
        candidate_graph=cand_gp,
        candidate_provenance=cand_prov,
        new_contracts=(new_c,),
        receipt_uids=(disambig_rcpt.receipt_uid,),
        state_migration_map=(),
        state_refinement_map=ref_fibers_mit,
        split_reason="CAPACITY_FORCED",
    )
    cres = check_and_commit(lg, prop_mit)
    if not isinstance(cres, Committed):
        return BlindDiagnosisOutcome("UNKNOWN", cres, prop_mit, {"phase": "PHASE2B_COMMIT_REJECTED"})
    return BlindDiagnosisOutcome(
        "MITOSIS_SPLIT",
        cres,
        prop_mit,
        {"u_size": fac.u_size, "w_size": fac.w_size, "num_cond_classes": fac.num_cond_classes},
    )
