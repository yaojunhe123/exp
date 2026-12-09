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
  - `test_native_phase1_1.py` (4 tests: AST zero-leak & minimal sandbox isolation, 8-stage mechanism invariants, `τ_fwd > 0` & scheduler divergence, `GrowthOnly` vs `Quotient` telemetry contract)
- `results/`
  - `ref_v1_acceptance_report.json` (`SHA256=78284A63BD8C...`)
  - `ref_v2_acceptance_report.json` (`SHA256=9D51F9EF684E...`)
  - `benchmark_suite1_report.json` (`SHA256=E109DE909CE4...`)
  - `native_phase1_deterministic_metrics.json` (`SHA256=B1D817F3CA40...`, 20-seed zero-float archive)
  - `native_phase1_runtime_profile.json` (`SHA256=52C5BA22A61C...`, separated wall-clock microseconds)
  - `native_phase1_1_deterministic_metrics.json` (`SHA256=D464BA1362FE...`, 20 unseen seeds `1000..1019` × 8 stages × 11 arms = 1,760 isolated runs, `FLOATS=0`)
  - `native_phase1_1_runtime_profile.json` (`SHA256=A64F2E3F0745...`)
  - `native_phase1_1_replay_sample.json` (`SHA256=B9BAC314B8B9...`, seed `1000` practice transcripts + final compiled programs)
- `clunity_ref_v2/`
  - Core v2 implementation separating **principal relation (`A -> B` in `LiveSnapshotV2`)** from **actual data transport (`B ~> A` producer ~> consumer with stable `channel_id`)**: `types_and_algebra.py`, `runtime.py`, `compiler.py` (including `migrate_v1_to_v2`), `reviser.py` (pure-int `ΔL/c` selector & minimax probe), `commit_engine.py` (4-gate check/commit, old-principal packet drain isolation, 3-part export/resume).
- `native_clunity/`
  - `stage0_expressivity.py` — Stage 0 mathematical expressivity (`signed_bipolar_mac`, `ReLU`/`|net|` from bipolar stress, 1-node `XOR₂` vs 4-node `deg⁺ ≤ 1` `XOR₃`, MLP fan-out stress tests, finite-state quotient & product invariance).
  - `envs/` — Process-isolated JSON-Lines host (`isolated_host.py`) & randomized generators (`stage_generators.py`) for Stages 1–5 (`stage1_logic_basic`, `stage2a_xor2`, `stage2b_xor3`, `stage3_int_func`, `stage4_history_parity`, `stage5_hidden_mod`), parent-enforced bounds/quotas, zero provenance, and DP-balanced full-prefix post-freeze evaluation.
  - `learner/` — Native Phase 1 learner (`frozen_spec.py`, version-bound `evidence_ledger.py`, pure-integer R1 `r1_local_fit.py`, input-split + causal back-prop chain split + 3-valued tentative `/~` `r2_causal_revision.py`, namespace-stubbed subprocess `worker.py` with 5 schedulers: `Uniform`, `Residual`, `Uncertainty`, `Conflict`, `Stress`) with zero `L*`, `RPNI`, gradient descent, or task-name branching.
- `native_clunity_v2/`
  - Phase 1.1 over `clunity_ref_v2`: minimal-sandbox host (`envs/isolated_host.py`, staging ONLY `clunity_ref_v2/{types_and_algebra,runtime}.py` and `native_clunity_v2/learner/` into an isolated `-I -B` subprocess with zero `REPO_ROOT` exposure), 8-stage generators (`envs/stage_generators_v2.py` including partial-table `stage2c`, 2D piecewise extrapolation `stage3`, bipolar confluence `stage5b`, and v2 principal-switching `stage6`), and pure-integer v2 learner (`learner/{frozen_spec,evidence_ledger,r1_local_fit,r2_causal_revision,worker}.py`).

## Reproduce

Run from repository root with bytecode disabled:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -B -m pytest -p no:cacheprovider -v tests
python -B experiments/run_ref_v1_acceptance.py
python -B experiments/run_ref_v2_acceptance.py
python -B experiments/run_benchmark_suite1.py
python -B experiments/run_native_phase1.py --seeds 20 --workers 16
python -B experiments/run_native_phase1_1.py --seed-offset 1000 --seeds 20 --workers 16
```

### Verified Artifacts

- `tests`: `45 passed` (`23` v1 acceptance + `8` v2 spec/migration/red-team + `5` Suite 1 zero-cheat + `5` Native Phase 1 + `4` Native Phase 1.1 mechanism tests)
- `results/ref_v1_acceptance_report.json` SHA-256: `78284A63BD8CDE9F9FD12D81CE6D9A53511D870CD0C4AFAFEBD013D7376D1F0E` (`FLOATS=0`)
- `results/ref_v2_acceptance_report.json` SHA-256 (`PYTHONHASHSEED=0` == `42`): `9D51F9EF684E2085289B1B7BA6BEE7CF894BFF73757C63D7166731508CFAF664` (`FLOATS=0`)
- `results/benchmark_suite1_report.json` SHA-256 (`PYTHONHASHSEED=0` == `42`): `E109DE909CE47F322CEF8FCB372BDD8CAA1CD1CA90E8E1AEB7B12F26E270DD43` (`FLOATS=0`)
- `results/native_phase1_deterministic_metrics.json` SHA-256 (20 seeds × 6 stages × 9 arms = 1,080 runs): `B1D817F3CA406E98C5434BDBAF55FA2B0F0E96D61BEBA294D511612EE4780FAF` (`FLOATS=0`; 5-seed `PYTHONHASHSEED=0` == `42` verified `24B15A43CDEBF47E8CA21D6DAFA20EF02F54AE1A0654406825F8BADEE64ACBE9`)
- `results/native_phase1_runtime_profile.json` SHA-256: `52C5BA22A61C1B2141C50803FDF956AC55C14D85BB05A5FF4D28B237C5B55F95` (`FLOATS=0`)
- `results/native_phase1_1_deterministic_metrics.json` SHA-256 (unseen seeds `1000..1019` × 8 stages × 11 arms = 1,760 runs): `D464BA1362FE7EF0FE40989413056E4CA17313BD49F4C73FDBDB5304FF88C823` (`FLOATS=0`; 3-seed `PYTHONHASHSEED=0` == `42` verified `C482615701C88C6A8698111B763A82A126553405B1E8EB90A330BA58D4CB5FD1`)
- `results/native_phase1_1_runtime_profile.json` SHA-256: `A64F2E3F0745798F3AA1557E9A58B6F4E2B5AC24AF5F463C839F30BD1057B91B` (`FLOATS=0`)
- `results/native_phase1_1_replay_sample.json` SHA-256: `B9BAC314B8B9EF0783C3C2018E889774BA400C9A0249588BC4C0CFF8A2B87C27` (`FLOATS=0`)

### Native Phase 1.1 Honest 20-Unseen-Seed Summary (`seed-offset 1000..1019`, 1,760 runs, `ABNORMAL_FAILURES=0`)

- **Isolation & Scheduler Activity**: Child worker executes in a clean temp minimal sandbox with zero `REPO_ROOT` visibility; `scheduler_probe_divergence` is `20/20` seeds across all four active-probing/stress stages (`stage2c`, `stage3`, `stage5b`, `stage6`).
- **Stages 1, 2B, 4**: `A0_K1` (`11/20` Stage 1, `0/20` `XOR₃`, `0/20` Stage 4) fails nonlinear/memory tasks; all `K=8`/`K=16` arms solve `20/20` (`1000‰`), with `B_*` compacting to `1`/`3`/`2` buckets (`2459–2460 B`, `3079–3080 B`, `1880–1881 B`) vs `A1_Fixed_K16` (`4225 B`, `5859 B`, `3850 B`).
- **Partial-Table & 2D Extrapolation (`stage2c`, `stage3`)**: On 5-port `stage2c` (`12/32` budget), `A0_K1` reaches `14/20` (`unseen=860‰`), `A1_Fixed` & `Uniform` `B_*` reach `15/20` (`unseen=900‰`), `B_Uncertainty_K16` reaches `17/20` (`unseen=960‰`), `B_Stress_K16` `16/20` (`920‰`), and `B_Residual`/`B_Conflict` `14/20` (`890‰`). On 2D `stage3` (`[-2,2]^2` → `[-5,5]^2`), `A0_K1` hits `10/20` (`extrap=725‰`), `B_Uncertainty_K16` `18/20` (`965‰`), and the other 9 `K=8`/`K=16` arms `19/20` (`982‰` extrap, `1000‰` seen & interp_unseen).
- **Matched-Capacity Stage 5 (`m ∈ {3, 4, 5}`)**: With identical `max_buckets`, `A1_Fixed`, `B_GrowthOnly`, and `B_Quotient` tie on solve count (`8/20` at `K=8`; `9/20` at `K=16`), while `B_Quotient` reduces `queries_median` (`75` vs `79`) and storage (`2156–2157 B` vs `2708–3850 B`) with `0` resplits after merge; `B_Residual` and `B_Conflict` drop to `7/20` (`350‰`, `6` merges). By true modulus: `m=3` `7/8` (`6/8` for Residual/Conflict), `m=4` `1/6` (`0/6` for Residual/Conflict), `m=5` `0/6` (`K=8`) / `1/6` (`K=16`).
- **Genuine `τ_fwd > 0` Tasks (`stage5b`, `stage6`)**: On `stage5b` (`host_nonzero_stress_permille = 659‰`), `A0_K1` scores `0/20`; `B_Stress_K16` achieves **`20/20` (`q_med=39`, `3465` stress practice steps)** vs **`19/20` (`q_med=41`, `1809–1846` stress steps)** for all other `K=8`/`K=16` arms (`B_Quotient` compacts to `2` buckets / `2141–2142 B` vs `3` buckets / `2284–2285 B` for `B_GrowthOnly`). On `stage6` (`host_nonzero_stress_permille = 500‰`), all 11 arms (including `A0_K1`) solve `20/20` (`q_med=12`) via v2 principal switching without needing extra state buckets.

### Native Phase 1 Honest 20-Seed Summary

- **Stage 0**: Signed bipolar MAC (`343/343`), `ReLU` & `|net|` from stress (`169/169`), 1-node `XOR₂` (`4/4`), single-node `XOR₃` impossibility + 4-node `deg⁺ ≤ 1` `XOR₃` (`8/8`, `9` input injections), fan-out stress (`4→6` nodes / `96` bits/tick; `6→14` nodes / `224` bits/tick), quotient/product (`8→6` buckets, `30/30`).
- **Stages 1–4**: `A0` (`1` bucket) solves Stage 1 (`20/20`) and `XOR₂` (`20/20` via `abs_net`), partially solves Stage 3 (`10/20`, `784‰`), and fails `XOR₃` (`0/20`, `875‰`) and Stage 4 (`0/20`, `503‰`). All `A1_K4/K8/K16` and `B_*` arms solve Stages 1–4 `20/20` (`1000‰`), with `B_*` compacting `XOR₃` (`3` vs `8`/`16` buckets) and Stage 4 (`2` vs `4`/`8`/`16` buckets, `1611 B` vs `2486 B` for `A1_K8`).
- **Stage 5 (Hidden Mod `m ∈ {3, 4, 5}` & 1D Stage 3 baseline)**: `A0` `0/20` (`625‰` final / `744‰` prefix); `A1_K4` `5/20` (`250‰`); `A1_K8` & `A1_K16` **`8/20` (`400‰`, `q_med=76`)**; all five `B_*` schedulers (`Uniform`, `Residual`, `Uncertainty`, `Conflict`, `Stress`) **`7/20` (`350‰`, `759‰` final / `855‰` prefix, `q_med=600`)**. Note: Phase 1 Stage 4–5 nodes have zero bipolar external inputs (`τ_fwd ≡ 0`), so `Stress` scheduling was not yet exercised on active conflict tasks in Phase 1.
