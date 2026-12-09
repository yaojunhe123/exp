"""Executable Acceptance Report Runner for CLUnity v2 Engineering Specification."""

from __future__ import annotations

import pathlib
import sys
import tempfile

sys.dont_write_bytecode = True

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clunity_ref_v2 import (
    BIPOLAR_ZERO,
    Bipolar,
    CandidateRelation,
    DeliveryContract,
    ExternalFrameV2,
    FieldRoute,
    GraphProgramV2,
    MutableResourceLedgerV2,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    assert_no_floats,
    canonical_json_dumps,
    canonical_sha256,
    export_3part_archive,
    make_initial_snapshot_v2,
    reload_runtime_only_without_provenance,
    step_graph,
)
from tests.test_clunity_ref_v2_acceptance import (
    _build_appendix_direction_graph,
    test_v2_appendix_fixture_and_section5_dual_node_equivalence,
    test_v2_channel_isolation_drain_and_mutual_focus_cycles,
    test_v2_independent_switch_principal_rebind_delivery_and_cost_benefit,
    test_v2_joint_atomic_reject_and_3part_provenance_deleted_resume,
    test_v2_migration_from_v1_exact_replay_and_ambiguity_halt,
    test_v2_quotient_product_composite_fusion_stress_clock_and_revise,
    test_v2_redteam_forged_receipt_upstream_cone_impersonation_and_absent_overload,
    test_v2_shared_principal_and_duplicate_sampling_reuse,
)


def main() -> int:
    tests = [
        ("appendix_and_section5_dual_node", test_v2_appendix_fixture_and_section5_dual_node_equivalence),
        ("shared_principal_and_duplicate_reuse", test_v2_shared_principal_and_duplicate_sampling_reuse),
        ("switch_principal_rebind_delivery_and_cost_benefit", test_v2_independent_switch_principal_rebind_delivery_and_cost_benefit),
        ("channel_isolation_drain_and_mutual_cycles", test_v2_channel_isolation_drain_and_mutual_focus_cycles),
        ("quotient_product_fusion_stress_clock_revise", test_v2_quotient_product_composite_fusion_stress_clock_and_revise),
        ("joint_atomic_reject_and_3part_resume", test_v2_joint_atomic_reject_and_3part_provenance_deleted_resume),
        ("v1_to_v2_migration_and_ambiguity", test_v2_migration_from_v1_exact_replay_and_ambiguity_halt),
        ("redteam_security_and_contract_isolation", test_v2_redteam_forged_receipt_upstream_cone_impersonation_and_absent_overload),
    ]
    results = {}
    for name, fn in tests:
        fn()
        results[name] = 1

    # Shared-principal transport accounting snapshot from Appendix graph
    gp_app, snap_app = _build_appendix_direction_graph()
    ledger = MutableResourceLedgerV2()
    res = step_graph(gp_app, snap_app, ExternalFrameV2(actions={"*": "STEP"}), ledger=ledger)
    report = {
        "appendix_shared_principal_ledger": ledger.snapshot().to_json(),
        "appendix_tick1_A_poles": res.node_observations[0].poles.to_json(),
        "appendix_tick1_A_stress": res.node_observations[0].stress,
        "format_version": 2,
        "spec_version": "CLUnity_v2_Reference_Spec",
        "suite_checks": results,
    }
    assert_no_floats(report)
    out_path = ROOT_DIR / "results" / "ref_v2_acceptance_report.json"
    out_path.write_text(canonical_json_dumps(report), encoding="utf-8")
    sha = canonical_sha256(report)
    print(f"REF_V2_ACCEPTANCE_OK=True | CHECKS={len(results)} | REPORT_SHA256={sha[:12]} | FLOATS=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
