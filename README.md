# CLUnity Reference Implementation v1 & Hardened Benchmark Suite 1 (Rev-2)

Deterministic, zero-float pure-integer reference implementation of the CLUnity 5-primitive architecture (`⊗`, `+`, `π`, `×`, `/~`), hardened 4-gate `check_and_commit` engine, blind diagnosis, and zero-cheat black-box Benchmark Suite 1.

## Repository Layout

- `clunity_ref_v1/`
  - `types_and_algebra.py` — Pure integer bipolar algebra `Bipolar(p, n)`, canonical JSON & SHA-256 digests, single-source-of-truth specs (`NodeProgram`, `LiveSnapshot`, `Binding`, `StructuralProvenance`, `PracticeRecord`).
  - `runtime.py` — Pure forward execution (`step_node`, `step_graph`, zero-tick schedule, certified cycles, fixed-point skip).
  - `compiler.py` — Quotient minimization (`compile_behavioral_quotient`), certified product factorization (`discover_product_factors_certified`), cycle obstructions.
  - `reviser.py` — Minimax query revision (`revise`, `select_minimax_probe`, proof-reuse & mitosis/switch proposal builders).
  - `commit_engine.py` — `LiveGraph`, `check_and_commit` (4-gate verification, BFS pair-state hot handoff, 3-part JSON deliverables + provenance-deleted reload).
  - `blind_diagnosis.py` — Blind diagnosis & independent referee across 5 scenarios (`REQUOTIENT`, `MITOSIS_SPLIT`, `SWITCH_OUT_EDGE`, `UNKNOWN`, `ENTANGLED_INFEASIBLE`).
  - `blackbox_learner.py` — Zero-hint `L*` + Rivest-Schapire + bounded W-method black-box learner, cost-gated factorization, `SuffixKGramBaseline`, `repair_factored_g_blackbox`, and `run_blackbox_compositional_drift_experiment`.
  - `benchmarks/suite1_envs.py` — Strict `__*`-encapsulated `BlackBoxSequenceOracle`, `BlackBoxMultiChannelOracle`, stateful `LiveDriftWorld`, Tomita 1-7, Chomsky Regular 4, `DeepLock-6` negative control, DP class-balanced full-prefix evaluator.
  - `benchmarks/dot_machines/` — Local LearnLib-format `.dot` Mealy protocol fixtures (`coffee_machine.dot`, `door_controller.dot`, `tcp_lite.dot`, `auth_handshake_hidden.dot`).
- `experiments/`
  - `run_ref_v1_acceptance.py`
  - `run_ref_v2_acceptance.py`
  - `run_benchmark_suite1.py`
- `tests/`
  - `test_clunity_ref_v1_acceptance.py` (23 tests)
  - `test_clunity_ref_v2_acceptance.py` (8 tests: Appendix fixture, shared principal, SwitchPrincipal vs RebindDelivery, channel-id drain, mutual cycles, 3-part resume, v1->v2 migration, v2 red-team)
  - `test_benchmark_suite1_zero_cheat.py` (5 tests)
  - `test_native_phase1.py` (5 tests)
- `results/`
  - `ref_v1_acceptance_report.json` (`SHA256=78284A63BD8C...`)
  - `ref_v2_acceptance_report.json` (`SHA256=9D51F9EF684E...`)
  - `benchmark_suite1_report.json` (`SHA256=E109DE909CE4...`)
  - `native_phase1_deterministic_metrics.json` (`SHA256=B1D817F3CA40...`, 20-seed zero-float archive)
  - `native_phase1_runtime_profile.json` (`SHA256=52C5BA22A61C...`, separated wall-clock microseconds)
- `clunity_ref_v2/`
  - Core v2 implementation separating **principal relation (`A -> B` in `LiveSnapshotV2`)** from **actual data transport (`B ~> A` producer ~> consumer with stable `channel_id`)**: `types_and_algebra.py`, `runtime.py`, `compiler.py` (including `migrate_v1_to_v2`), `reviser.py` (pure-int `ΔL/c` selector & minimax probe), `commit_engine.py` (4-gate check/commit, old-principal packet drain isolation, 3-part export/resume).
- `native_clunity/`
  - `stage0_expressivity.py` — Stage 0 mathematical expressivity (`signed_bipolar_mac`, `ReLU`/`|net|` from bipolar stress, 1-node `XOR₂` vs 4-node `deg⁺ ≤ 1` `XOR₃`, MLP fan-out stress tests, finite-state quotient & product invariance).
  - `envs/` — Process-isolated JSON-Lines host (`isolated_host.py`) & randomized generators (`stage_generators.py`) for Stages 1–5 (`stage1_logic_basic`, `stage2a_xor2`, `stage2b_xor3`, `stage3_int_func`, `stage4_history_parity`, `stage5_hidden_mod`), parent-enforced bounds/quotas, zero provenance, and DP-balanced full-prefix post-freeze evaluation.
  - `learner/` — Native Phase 1 learner (`frozen_spec.py`, version-bound `evidence_ledger.py`, pure-integer R1 `r1_local_fit.py`, input-split + causal back-prop chain split + 3-valued tentative `/~` `r2_causal_revision.py`, namespace-stubbed subprocess `worker.py` with 5 schedulers: `Uniform`, `Residual`, `Uncertainty`, `Conflict`, `Stress`) with zero `L*`, `RPNI`, gradient descent, or task-name branching.

## Reproduce

Run from repository root with bytecode disabled:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -B -m pytest -p no:cacheprovider -v tests
python -B experiments/run_ref_v1_acceptance.py
python -B experiments/run_ref_v2_acceptance.py
python -B experiments/run_benchmark_suite1.py
python -B experiments/run_native_phase1.py --seeds 20 --workers 16
```

### Verified Artifacts

- `tests`: `41 passed` (`23` v1 acceptance + `8` v2 spec/migration/red-team + `5` Suite 1 zero-cheat + `5` Native Phase 1 tests)
- `results/ref_v1_acceptance_report.json` SHA-256: `78284A63BD8CDE9F9FD12D81CE6D9A53511D870CD0C4AFAFEBD013D7376D1F0E` (`FLOATS=0`)
- `results/ref_v2_acceptance_report.json` SHA-256 (`PYTHONHASHSEED=0` == `42`): `9D51F9EF684E2085289B1B7BA6BEE7CF894BFF73757C63D7166731508CFAF664` (`FLOATS=0`)
- `results/benchmark_suite1_report.json` SHA-256 (`PYTHONHASHSEED=0` == `42`): `E109DE909CE47F322CEF8FCB372BDD8CAA1CD1CA90E8E1AEB7B12F26E270DD43` (`FLOATS=0`)
- `results/native_phase1_deterministic_metrics.json` SHA-256 (20 seeds × 6 stages × 9 arms = 1,080 runs): `B1D817F3CA406E98C5434BDBAF55FA2B0F0E96D61BEBA294D511612EE4780FAF` (`FLOATS=0`; 5-seed `PYTHONHASHSEED=0` == `42` verified `24B15A43CDEBF47E8CA21D6DAFA20EF02F54AE1A0654406825F8BADEE64ACBE9`)
- `results/native_phase1_runtime_profile.json` SHA-256: `52C5BA22A61C1B2141C50803FDF956AC55C14D85BB05A5FF4D28B237C5B55F95` (`FLOATS=0`)

### Native Phase 1 Honest 20-Seed Summary

- **Stage 0**: Signed bipolar MAC (`343/343`), `ReLU` & `|net|` from stress (`169/169`), 1-node `XOR₂` (`4/4`), single-node `XOR₃` impossibility + 4-node `deg⁺ ≤ 1` `XOR₃` (`8/8`, `9` input injections), fan-out stress (`4→6` nodes / `96` bits/tick; `6→14` nodes / `224` bits/tick), quotient/product (`8→6` buckets, `30/30`).
- **Stages 1–4**: `A0` (`1` bucket) solves Stage 1 (`20/20`) and `XOR₂` (`20/20` via `abs_net`), partially solves Stage 3 (`10/20`, `784‰`), and fails `XOR₃` (`0/20`, `875‰`) and Stage 4 (`0/20`, `503‰`). All `A1_K4/K8/K16` and `B_*` arms solve Stages 1–4 `20/20` (`1000‰`), with `B_*` compacting `XOR₃` (`3` vs `8`/`16` buckets) and Stage 4 (`2` vs `4`/`8`/`16` buckets, `1611 B` vs `2486 B` for `A1_K8`).
- **Stage 5 (Hidden Mod `m ∈ {3, 4, 5}` & 1D Stage 3 baseline)**: `A0` `0/20` (`625‰` final / `744‰` prefix); `A1_K4` `5/20` (`250‰`); `A1_K8` & `A1_K16` **`8/20` (`400‰`, `q_med=76`)**; all five `B_*` schedulers (`Uniform`, `Residual`, `Uncertainty`, `Conflict`, `Stress`) **`7/20` (`350‰`, `759‰` final / `855‰` prefix, `q_med=600`)**. Note: Phase 1 Stage 4–5 nodes have zero bipolar external inputs (`τ_fwd ≡ 0`), so `Stress` scheduling was not yet exercised on active conflict tasks in Phase 1.
