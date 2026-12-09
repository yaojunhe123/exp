"""Black-box Phase 1.1 Environments & Minimal-Package Sandbox Isolation Host (Invisible to Child Worker)."""

from .isolated_host import IsolationRunResultV2, run_isolated_phase1_1_learner
from .online_drift_stage6 import (
    OnlinePrincipalDriftTask,
    generate_online_drift_task_v2,
    run_isolated_online_drift_episode,
    validate_and_commit_online_proposal,
)
from .phase2_deep_states import (
    compute_exact_max_distinguishing_depth,
    generate_deep_hidden_state_task_v2,
    run_isolated_deep_state_episode,
)
from .phase2_product_mitosis import (
    ProductMitosisTaskV2,
    evaluate_product_referee,
    generate_product_mitosis_4x5_task_v2,
    run_isolated_product_mitosis_episode,
    validate_and_commit_phase2_proposal,
)
from .phase3_backprop_benchmark import (
    Phase3SharedStressTask,
    Phase3SixPortTask,
    Phase3SmoothContinuousTask,
    Phase3TwoLayerNonlinearTask,
    generate_phase3_2layer_nonlinear_task,
    generate_phase3_6port_task,
    generate_phase3_shared_stress_task,
    generate_phase3_smooth_continuous_task,
    run_isolated_phase3_2layer_episode,
    run_isolated_phase3_6port_episode,
    run_isolated_phase3_shared_stress_episode,
    run_isolated_phase3_smooth_continuous_episode,
    validate_and_commit_phase3_param_patch,
)
from .stage_generators_v2 import ALL_V2_STAGES, NativeEnvTaskV2, generate_stage5b_decoupled_v2, generate_stage_task_v2
from .stress_capability_stage7 import (
    StressCapabilityTask,
    generate_stress_capability_task_v2,
    run_isolated_stress_capability_episode,
    validate_and_commit_stress_proposal,
)

__all__ = [
    "ALL_V2_STAGES",
    "IsolationRunResultV2",
    "NativeEnvTaskV2",
    "OnlinePrincipalDriftTask",
    "Phase3SharedStressTask",
    "Phase3SixPortTask",
    "Phase3SmoothContinuousTask",
    "Phase3TwoLayerNonlinearTask",
    "ProductMitosisTaskV2",
    "StressCapabilityTask",
    "compute_exact_max_distinguishing_depth",
    "evaluate_product_referee",
    "generate_deep_hidden_state_task_v2",
    "generate_online_drift_task_v2",
    "generate_phase3_2layer_nonlinear_task",
    "generate_phase3_6port_task",
    "generate_phase3_shared_stress_task",
    "generate_phase3_smooth_continuous_task",
    "generate_product_mitosis_4x5_task_v2",
    "generate_stage5b_decoupled_v2",
    "generate_stage_task_v2",
    "generate_stress_capability_task_v2",
    "run_isolated_deep_state_episode",
    "run_isolated_online_drift_episode",
    "run_isolated_phase1_1_learner",
    "run_isolated_phase3_2layer_episode",
    "run_isolated_phase3_6port_episode",
    "run_isolated_phase3_shared_stress_episode",
    "run_isolated_phase3_smooth_continuous_episode",
    "run_isolated_product_mitosis_episode",
    "run_isolated_stress_capability_episode",
    "validate_and_commit_online_proposal",
    "validate_and_commit_phase2_proposal",
    "validate_and_commit_phase3_param_patch",
    "validate_and_commit_stress_proposal",
]
