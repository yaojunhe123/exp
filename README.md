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
  - `run_benchmark_suite1.py`
- `tests/`
  - `test_clunity_ref_v1_acceptance.py` (23 tests)
  - `test_benchmark_suite1_zero_cheat.py` (5 tests)
- `results/`
  - `ref_v1_acceptance_report.json` (`SHA256=78284A63BD8C...`)
  - `benchmark_suite1_report.json` (`SHA256=E109DE909CE4...`)

## Reproduce

Run from repository root with bytecode disabled:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -B -m pytest -p no:cacheprovider -v tests
python -B experiments/run_ref_v1_acceptance.py
python -B experiments/run_benchmark_suite1.py
```

### Verified Artifacts

- `tests`: `28 passed` (`23` core acceptance + `5` zero-cheat Suite 1 tests)
- `results/ref_v1_acceptance_report.json` SHA-256: `78284A63BD8CDE9F9FD12D81CE6D9A53511D870CD0C4AFAFEBD013D7376D1F0E` (`FLOATS=0`)
- `results/benchmark_suite1_report.json` SHA-256 (`PYTHONHASHSEED=0` == `42`): `E109DE909CE47F322CEF8FCB372BDD8CAA1CD1CA90E8E1AEB7B12F26E270DD43` (`FLOATS=0`)
