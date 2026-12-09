# CLUnity Minimal Unified Architecture (`clunity_min/`) & Reference Benchmarks

> **Latest (`clunity_min/`)**: Compressed the legacy 11,193-line v2 + native learner split into a **6-module, 2,909-line zero-float, zero-mode-switch unified engine** (`clunity_min/{__init__,model,kernel,gate,structure,brain}.py`) with homogeneous single-formula nodes, per-port learnable unique-decomposition readouts $u = \alpha_+ e_+ + \alpha_- e_- + \alpha_\tau \tau,\; y = u // D$, unified `P == N` midpoint adjoints, ONE horizon-normalized optimizer, true Gram–Schmidt $\ker(J_{\text{old}})$ & exact $\Delta p = \Delta n$ equal-pole nullspace invariance, atomic 4-gate `check_and_commit` (full-content `_contract_digest`, `STALE_RECEIPT` rejection, `snapshot.draining` delivery isolation, complete pair-bisimulation closure, unified `slot_deliveries` confluence, pure-packaging equivalence gate, evidence-based anti-ping-pong), recursive upward **`PackageSubgraph`** boundaries preserving unflattened child state spaces and supporting local repair / package-level `focus[U]`, bipolar **switching-stress mitosis** (`LiveSystem.switching_stress` & `discover_switch_mitosis` spawning homogeneous judge nodes `A_SW` / `U_SW` wired via `Channel(..., dest_slot="__FOCUS__")`), causal rewiring, order-invariant adaptive `/~` quotient & `×` product/mitosis, and autonomous expressivity branch growth. Verified **`86 passed in 96.65s`** and **deterministic (`PYTHONHASHSEED=0` == `42`)** across fresh unseen seeds `9000..9669`.

## Unified `clunity_min/` Architecture & Benchmark (`9000..9669`)

- **Codebase Compression & Hygiene**: `11,193` legacy lines -> **`2,909` lines (`< 2,950`, `3.848×`)**, `0` float constants, `0` `float` identifiers, `0` mode/stage dispatchers (`assert_no_floats` clean).
- **Modules (`clunity_min/`)**: `model.py` (`Bipolar`, `PortReadout.from_abc`, `FactoredTransition`, `SwitchRecord`, `Package`/`PackageInput`/`PackageOutput`, `InFlightPacket` draining metadata, `Node`, `Graph`, `LiveSystem` specs), `kernel.py` (`step_graph` with unified `slot_deliveries`, `snapshot.draining`, `expand_frame`, `_focus_ctrls_and_targets` / `__FOCUS__` first-class control channels, unified `_forward_backward_compiled` with `P==N` midpoint adjoint, `align_gauges`, `prune_dead_nodes`, `detect_same_visible_conflict`, single `run_pullback_revision` with $\ker(J_{\text{old}})$ Gram–Schmidt projection), `gate.py` (4-gate atomic `check_and_commit` with content digests, `STALE_RECEIPT`, `GATE3` drain + finite-state pair-bisimulation closure, pure-packaging equivalence gate, `LiveSystem.switching_stress` & same-regime noise anti-ping-pong), `structure.py` (`diagnose_and_rewire_principal` with noise floor, `SwitchMitosisOutcome` & `discover_switch_mitosis`, `plan_package` with sibling `action_source` port sharing, shared `_discover_orbit` up to `max_states - 1`, order-invariant `discover_product_and_mitosis`, `grow_expressivity_branches`), `brain.py` (zero-mode `UnifiedBrain.{package_subgraph, revise_and_commit}`).
- **20-Seed Unseen Benchmark Results (`experiments/run_clunity_min_benchmark.py --seeds 20 --workers 16`)**:
  - **Learnable Port Readouts**: Stress from `c=0` **`20/20`**, identifiability control (`tau=0 -> alpha_tau=0`) **`20/20`**, single-node `XOR2`/`XNOR2` **`18/20`**, autonomous `grow_branch` `XOR3`/`XNOR3` **`20/20`**.
  - **Equal-Pole Nullspace Invariance**: **`20/20`** solved with **`20/20` zero old-task violations at every epoch** and exact delay=1 drain continuity.
  - **Smooth Continuous Interpolation (Single Optimizer vs Matched Standardized `Float64_MLP_Ref`)**:
    - 1D Smooth Interpolation (`H=10`, `4` restarts / `280` epochs): **`20/20`**, median RMSE **`15/1000`** (`R² = 998‰`) vs matched `Float64_MLP_Ref` **`14/1000`** (`R² = 998‰`).
    - 2D Smooth Interpolation (`H=16`, `5` restarts / `400` epochs): **`20/20`**, median RMSE **`28/1000`** (`R² = 989‰`) vs matched `Float64_MLP_Ref` **`29/1000`** (`R² = 987‰`).
  - **Structural Evolution**: Causal principal rewiring **`20/20`**, deep `m=8` suffix discovery **`20/20`** (`17` median queries), `4×5` `K=24` `factor_in_node` **`20/20`**, `4×5` `K=8` `mitosis_split` **`20/20`**, coupled `K=8` `COUPLED_INFEASIBLE` **`20/20`**.
  - **Lifelong 4-Regime Continuous Stream**: **`10/10`** solved across baseline -> causal rewire -> stress readout -> delay=1 drain with 0 old violations.
  - **Upward Packaging (`PackageSubgraph`)**: **`20/20`** mid-flight `V(4) -> W(5) -> B` packaging without flattening child buckets (**`20/20`** 6-tick exact equivalence, **`20/20`** `U/W` local repair with old contract intact, **`20/20`** package-level `focus[U]` causal discovery, **`20/20`** recursive `U2 = Package(U, Z)`).
  - **Switching-Stress Judge Mitosis (`__FOCUS__`) & Anti-Ping-Pong**: **`20/20`** solved (**`20/20`** same-regime noise anti-ping-pong rejection + `LiveSystem.switching_stress` `0 -> 1` accumulation + evidenced `B -> C -> B` acceptance, **`20/20`** fixed-principal impossibility verification, **`20/20`** `mitosis_switch_judge` spawning homogeneous judge node `A_SW` + 6-tick alternating `B <-> C` live stream + `delay=1` `OUT_OLD` continuity + upward packaging `("A_SW", "A") -> "U_SYS"`).
- **Verified `clunity_min/` Artifacts (`tests`: `86 passed`, `--seeds 2` `PYTHONHASHSEED=0 == 42` deterministic `MATCH=True`)**:
  - `results/clunity_min_unified_deterministic_metrics.json` SHA-256: `AA6D44ADFDD43E3289441BDC0CAD13BA62FFDD57F6B8C94B578C3A7A6736DD71` (`FLOATS=0`)
  - `results/clunity_min_unified_runtime_profile.json` SHA-256: `9830EECD0BFD100232CB50489620D5F0FB8D2E29A3BDDAEBF371901EA0919E3C` (`FLOATS=0`)
  - `results/clunity_min_unified_replay_sample.json` SHA-256: `66ED9DBC0A7B0D602B39C8071B4B988F6D4BED71D50493D5112B3DF3A0097F6A` (`FLOATS=0`)

---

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
  - `run_native_phase1.py`
  - `run_native_phase1_1.py`
  - `run_native_phase1_2.py`
  - `run_native_phase1_3.py`
  - `run_native_phase2.py`
  - `run_native_phase3_backprop.py`
  - `run_native_phase3_1_continuous.py`
  - `run_clunity_min_benchmark.py`
- `tests/`
  - `test_clunity_min_unified.py` (13 tests: AST zero-float/zero-mode/`2,909 < 2,950` budget, 512 interior central-diff & `P==N` midpoint adjoint, learnable `c=0` stress + identifiability + `XOR2` + 2-layer ReLU `XOR3`, equal-pole nullspace 0-violation invariance, 1D/2D smooth continuous vs Float64 MLP, autonomous branch growth `XOR3`, unified brain causal rewire / deep `m=8` / `4×5` `K=24` vs `K=8` mitosis vs coupled infeasible, lifelong 4-regime continuous stream, P0 gate content-digest/stale-receipt/drain/pair-bisimulation/confluence, P1 order-invariant product/depth-10/`ker(J_old)`, `PackageSubgraph` mid-flight `V(4)->W(5)->B` local repair + `focus[U]`, recursive `U2=Package(U,Z)` + boundary-loop safety + 5 packaging red-team gates, and switching-stress mitosis spawning homogeneous judge node `A_SW` / `U_SW` wired via `__FOCUS__` + upward packaging `U_SYS` + nonlinear `XOR2` regime judge + evidence-based anti-ping-pong)
  - `test_clunity_ref_v1_acceptance.py` (23 tests)
  - `test_clunity_ref_v2_acceptance.py` (8 tests: Appendix fixture, shared principal, SwitchPrincipal vs RebindDelivery, channel-id drain, mutual cycles, 3-part resume, v1->v2 migration, v2 red-team)
  - `test_benchmark_suite1_zero_cheat.py` (5 tests)
  - `test_native_phase1.py` (5 tests)
  - `test_native_phase1_1.py` (4 tests: AST zero-leak & minimal sandbox isolation, 8-stage mechanism invariants, `τ_fwd > 0` & scheduler divergence, `GrowthOnly` vs `Quotient` telemetry contract)
  - `test_native_phase1_2.py` (5 tests: AST zero-leak & stage-name absence, per-tick stress counting, Stage 6 online `B -> C` drift impossibility + decoy + live `check_and_commit` + `H_OLD` packet preservation + `delay=1` drain, Stage 5B decoupled identical-prefix inputs & `max_symbols` cap, insufficient-evidence `Unknown` + host causal-witness rejection red-team)
  - `test_native_phase1_3.py` (4 tests: AST zero-leak, Stage 6 omitted-receipt & same-principal-patch Gate 2 red-team, Stage 7 equal-net/varying-stress impossibility vs capability, Stage 7 `Unknown` & omitted-receipt red-team)
  - `test_native_phase2.py` (7 tests: AST zero-leak / zero-L*-RPNI / stage-name absence, deep hidden states `m ∈ {4, 5, 8}` + `Cap4` depth-4 ablation, `4×5` mixed-receipt in-node `K=24` vs capacity-triggered physical mitosis `K=8` + in-flight `OUT_PIPE` continuity, hidden-coupling negative control under full & tight budgets, 6-vector Phase 2 commit-gate red-team, P0 duplicate-prefix aliasing + hidden-coupling `K=8` + scope/structure red-team, and P1 packet-preservation vs first-tick old-pipe accuracy ledger regression)
  - `test_native_phase3_backprop.py` (6 tests: AST zero-leak & stage-name absence, 540 randomized interior central finite differences matching `backward_graph_tape`, multi-node fan-out / §1 deduplication / scalar-bipolar bridge / `delay=1` BPTT / multi-bucket gradient isolation, Module 3.1 6-port nonlinear regression, Module 3.2 2-layer native nonlinear ReLU network, and Module 3.3 shared-upstream Gate 1 rejection vs contract-aware stress commit)
  - `test_native_phase3_1_continuous.py` (6 tests: AST zero-leak & zero-float enforcement across `learner/`, compiled static shadow bit-for-bit equality & `floordiv_net` adjoint, algebraic scaling-gauge quotienting & phantom dead-node pruning, Module 3.2 fresh unseen `8100..8103` extrapolation & ablation, Module 3.4 smooth 1D & 2D nonlinear regression matching `Float64_MLP_H16_Ref` + `OUT_OLD_PIPE` continuity, and Gate 2 precision-contract / Gate 1 old-task red-team rejection)
- `results/`
  - `ref_v1_acceptance_report.json` (`SHA256=78284A63BD8C...`)
  - `ref_v2_acceptance_report.json` (`SHA256=9D51F9EF684E...`)
  - `benchmark_suite1_report.json` (`SHA256=E109DE909CE4...`)
  - `native_phase1_deterministic_metrics.json` (`SHA256=B1D817F3CA40...`, 20-seed zero-float archive)
  - `native_phase1_runtime_profile.json` (`SHA256=52C5BA22A61C...`, separated wall-clock microseconds)
  - `native_phase1_1_deterministic_metrics.json` (`SHA256=D464BA1362FE...`, 20 unseen seeds `1000..1019` × 8 stages × 11 arms = 1,760 isolated runs, `FLOATS=0`)
  - `native_phase1_1_runtime_profile.json` (`SHA256=A64F2E3F0745...`)
  - `native_phase1_1_replay_sample.json` (`SHA256=B9BAC314B8B9...`, seed `1000` practice transcripts + final compiled programs)
  - `native_phase1_2_deterministic_metrics.json` (`SHA256=1A395C0BDAEC...`, 20 unseen seeds `2000..2019` × (7 Stage 6 online drift arms + 7 Stage 5B decoupled stress arms) = 280 isolated runs, `FLOATS=0`)
  - `native_phase1_2_runtime_profile.json` (`SHA256=923716997074...`)
  - `native_phase1_2_replay_sample.json` (`SHA256=AFDAEE0C4BD9...`, seeds `2000..2001` live commit logs + counterfactual pair witnesses)
  - `native_phase1_3_deterministic_metrics.json` (`SHA256=17D13B37EA1D...`, 20 unseen seeds `2000..2019` hardened Stage 6 + 20 unseen seeds `3000..3019` Stage 7 equal-net/varying-stress = 220 runs, `FLOATS=0`)
  - `native_phase1_3_runtime_profile.json` (`SHA256=B16C08F75653...`)
  - `native_phase1_3_replay_sample.json` (`SHA256=34FE4068839C...`, Stage 6 `2000..2001` & Stage 7 `3000..3001` replay bundles)
  - `native_phase2_deterministic_metrics.json` (`SHA256=87D9AB597458...`, 272 isolated runs across `m ∈ {4, 5, 8}` deep states, `4×5` mixed-receipt product & mitosis, and `4×5` hidden-coupling control, `FLOATS=0`)
  - `native_phase2_runtime_profile.json` (`SHA256=9C96047247F6...`)
  - `native_phase2_replay_sample.json` (`SHA256=7C8E29B77255...`, Module A `m=8` `4002`, Module B `K=24` & `K=8` `5000`, Module C coupled `6000` replay bundles)
  - `native_phase3_backprop_deterministic_metrics.json` (`SHA256=60773647E8E3...`, 160 isolated runs across Module 3.1 6-port features `7000..7019`, Module 3.2 2-layer ReLU `7100..7119`, and Module 3.3 dual-contract shared-upstream stress `7200..7219`, `FLOATS=0`)
  - `native_phase3_backprop_runtime_profile.json` (`SHA256=687EBAF478E6...`)
  - `native_phase3_backprop_replay_sample.json` (`SHA256=F8A0848BCE10...`, sample replay bundles from Modules 3.1, 3.2, and 3.3)
  - `native_phase3_1_continuous_deterministic_metrics.json` (`SHA256=35FC33D6DF8A...`, 260 fresh unseen runs `8000..8319` across Modules 3.1–3.4 + 40 diagnostic regression runs `7000..7119`, `FLOATS=0`)
  - `native_phase3_1_continuous_runtime_profile.json` (`SHA256=F563D3E2165A...`)
  - `native_phase3_1_continuous_replay_sample.json` (`SHA256=5F89664285F6...`, sample replay bundles from Modules 3.1–3.4 incl. 1D/2D smooth `floordiv_net` programs)
- `clunity_ref_v2/`
  - Core v2 implementation separating **principal relation (`A -> B` in `LiveSnapshotV2`)** from **actual data transport (`B ~> A` producer ~> consumer with stable `channel_id`)**: `types_and_algebra.py`, `runtime.py`, `compiler.py` (including `migrate_v1_to_v2`), `reviser.py` (pure-int `ΔL/c` selector & minimax probe), `commit_engine.py` (4-gate check/commit, old-principal packet drain isolation, 3-part export/resume).
- `native_clunity/`
  - `stage0_expressivity.py` — Stage 0 mathematical expressivity (`signed_bipolar_mac`, `ReLU`/`|net|` from bipolar stress, 1-node `XOR₂` vs 4-node `deg⁺ ≤ 1` `XOR₃`, MLP fan-out stress tests, finite-state quotient & product invariance).
  - `envs/` — Process-isolated JSON-Lines host (`isolated_host.py`) & randomized generators (`stage_generators.py`) for Stages 1–5 (`stage1_logic_basic`, `stage2a_xor2`, `stage2b_xor3`, `stage3_int_func`, `stage4_history_parity`, `stage5_hidden_mod`), parent-enforced bounds/quotas, zero provenance, and DP-balanced full-prefix post-freeze evaluation.
  - `learner/` — Native Phase 1 learner (`frozen_spec.py`, version-bound `evidence_ledger.py`, pure-integer R1 `r1_local_fit.py`, input-split + causal back-prop chain split + 3-valued tentative `/~` `r2_causal_revision.py`, namespace-stubbed subprocess `worker.py` with 5 schedulers: `Uniform`, `Residual`, `Uncertainty`, `Conflict`, `Stress`) with zero `L*`, `RPNI`, gradient descent, or task-name branching.
- `native_clunity_v2/`
  - Phase 1.1–3 over `clunity_ref_v2`: minimal-sandbox hosts (`envs/{isolated_host,online_drift_stage6,stress_capability_stage7,phase2_deep_states,phase2_product_mitosis,phase3_backprop_benchmark}.py`, staging ONLY `clunity_ref_v2/{types_and_algebra,runtime}.py` and `native_clunity_v2/learner/` into an isolated `-I -B` subprocess with zero `REPO_ROOT` or `commit_engine` exposure), 8-stage generators + `generate_stage5b_decoupled_v2` (`envs/stage_generators_v2.py`), deep hidden-state suite `m ∈ {4, 5, 8}` (`envs/phase2_deep_states.py`), online `4×5` mixed-receipt product factorization / capacity mitosis / hidden-coupling control (`envs/phase2_product_mitosis.py`), fixed-graph pure-integer bipolar backprop validator (`envs/phase3_backprop_benchmark.py`), and pure-integer v2 learner (`learner/{frozen_spec,evidence_ledger,r1_local_fit,r2_causal_revision,r2_deep_suffix,r3_online_factor,bipolar_backprop,worker}.py`).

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
python -B experiments/run_native_phase1_2.py --seed-offset 2000 --seeds 20 --workers 16
python -B experiments/run_native_phase1_3.py --seed-offset-s6 2000 --seed-offset-s7 3000 --seeds 20 --workers 16
python -B experiments/run_native_phase2.py --workers 16
python -B experiments/run_native_phase3_backprop.py --workers 16
python -B experiments/run_native_phase3_1_continuous.py --workers 16
```

### Verified Artifacts

- `tests`: `86 passed` (`13` unified `clunity_min` + `23` v1 acceptance + `8` v2 spec/migration/red-team + `5` Suite 1 zero-cheat + `5` Native Phase 1 + `4` Native Phase 1.1 + `5` Native Phase 1.2 + `4` Native Phase 1.3 + `7` Native Phase 2 + `6` Native Phase 3 bipolar-backprop + `6` Native Phase 3.1 continuous-fitting tests)
- `results/ref_v1_acceptance_report.json` SHA-256: `78284A63BD8CDE9F9FD12D81CE6D9A53511D870CD0C4AFAFEBD013D7376D1F0E` (`FLOATS=0`)
- `results/ref_v2_acceptance_report.json` SHA-256 (`PYTHONHASHSEED=0` == `42`): `9D51F9EF684E2085289B1B7BA6BEE7CF894BFF73757C63D7166731508CFAF664` (`FLOATS=0`)
- `results/benchmark_suite1_report.json` SHA-256 (`PYTHONHASHSEED=0` == `42`): `E109DE909CE47F322CEF8FCB372BDD8CAA1CD1CA90E8E1AEB7B12F26E270DD43` (`FLOATS=0`)
- `results/native_phase1_deterministic_metrics.json` SHA-256 (20 seeds × 6 stages × 9 arms = 1,080 runs): `B1D817F3CA406E98C5434BDBAF55FA2B0F0E96D61BEBA294D511612EE4780FAF` (`FLOATS=0`; 5-seed `PYTHONHASHSEED=0` == `42` verified `24B15A43CDEBF47E8CA21D6DAFA20EF02F54AE1A0654406825F8BADEE64ACBE9`)
- `results/native_phase1_runtime_profile.json` SHA-256: `52C5BA22A61C1B2141C50803FDF956AC55C14D85BB05A5FF4D28B237C5B55F95` (`FLOATS=0`)
- `results/native_phase1_1_deterministic_metrics.json` SHA-256 (unseen seeds `1000..1019` × 8 stages × 11 arms = 1,760 runs): `D464BA1362FE7EF0FE40989413056E4CA17313BD49F4C73FDBDB5304FF88C823` (`FLOATS=0`; 3-seed `PYTHONHASHSEED=0` == `42` verified `C482615701C88C6A8698111B763A82A126553405B1E8EB90A330BA58D4CB5FD1`)
- `results/native_phase1_1_runtime_profile.json` SHA-256: `A64F2E3F0745798F3AA1557E9A58B6F4E2B5AC24AF5F463C839F30BD1057B91B` (`FLOATS=0`)
- `results/native_phase1_1_replay_sample.json` SHA-256: `B9BAC314B8B9EF0783C3C2018E889774BA400C9A0249588BC4C0CFF8A2B87C27` (`FLOATS=0`)
- `results/native_phase1_2_deterministic_metrics.json` SHA-256 (unseen seeds `2000..2019`, 140 Stage 6 online drift runs + 140 Stage 5B decoupled stress runs): `1A395C0BDAECFFFBAC2D88BFA2722DAEA88F1FCBF13A44F855A6461D11FE04F9` (`FLOATS=0`; 3-seed `PYTHONHASHSEED=0` == `42` verified `267A1B337945F2B0484AF169815A6C4B5881AAA252C1F3DB610AA23E5B6306F0`)
- `results/native_phase1_2_runtime_profile.json` SHA-256: `92371699707455E21A5448E8155AA6C9DC17D25BEFC6B87125415048BE847155` (`FLOATS=0`)
- `results/native_phase1_2_replay_sample.json` SHA-256: `AFDAEE0C4BD9757236641ABE339E0D7F76C3CBC394BF40A93458B0C2B0E76BF2` (`FLOATS=0`)
- `results/native_phase1_3_deterministic_metrics.json` SHA-256 (unseen Stage 6 `2000..2019` + Stage 7 `3000..3019`, 220 runs): `17D13B37EA1D9C10F7A3AAAEC379711A4AA159892B7A0A00A72BA02A30373DB3` (`FLOATS=0`; 3-seed `PYTHONHASHSEED=0` == `42` verified `A3E26E81853E12BEEA6D5A2B5B80295789AF2D39A3739023BE51E11D24528B00`)
- `results/native_phase1_3_runtime_profile.json` SHA-256: `B16C08F7565370586BA647A8DB2A35E5224A7F15910F6B48CBDC02C726E6833D0`
- `results/native_phase1_3_replay_sample.json` SHA-256: `34FE4068839C00FBBDD965767D11476B1014955F6C057FDA8B2EAA846945F3C6` (`FLOATS=0`)
- `results/native_phase2_deterministic_metrics.json` SHA-256 (unseen `4000..4023` deep states, `5000..5019` `4×5` product/mitosis, `6000..6019` hidden coupling = 272 runs): `87D9AB597458A356E956BB2F5039DE53C9E0F6124A0123B8ADBCB703B074A291` (`FLOATS=0`; subset `PYTHONHASHSEED=0` == `42` verified `456F390F4F40422275F0E1260BFB7287478AE718A101F609BEE71E8DDC78F2F4`)
- `results/native_phase2_runtime_profile.json` SHA-256: `9C96047247F6C15BCD5004B240CD49286625D1D909B758CD80B946B250BA134F` (`FLOATS=0`)
- `results/native_phase2_replay_sample.json` SHA-256: `7C8E29B77255577C112B715F3CCAC9E0EC2F53FB9829E509F01A2FD8C9C1E1B6` (`FLOATS=0`)
- `results/native_phase3_backprop_deterministic_metrics.json` SHA-256 (unseen `7000..7019` 6-port nonlinear features, `7100..7119` 2-layer ReLU, `7200..7219` shared-upstream dual-contract stress = 160 runs): `60773647E8E328A364547E53F4B232534AA8C681A63728D03FF172BF61187346` (`FLOATS=0`; subset `PYTHONHASHSEED=0` == `42` verified `18D6D56E7D4E77A2229B5B4532AEA114D0792469D746DC23DFDFB23AB2F5BF27`)
- `results/native_phase3_backprop_runtime_profile.json` SHA-256: `687EBAF478E6A92DC0A683CC91AF94D9DED3F38B55054F440C81065DC1F84A0C` (`FLOATS=0`)
- `results/native_phase3_backprop_replay_sample.json` SHA-256: `F8A0848BCE10150CC38235C3312082824623F9985B3B6D79263D58126E686FDC` (`FLOATS=0`)
- `results/native_phase3_1_continuous_deterministic_metrics.json` SHA-256 (fresh unseen `8000..8319` Modules 3.1–3.4 [260 runs] + diagnostic `7000..7119` [40 runs] = 300 runs): `35FC33D6DF8A56CD582CE85B9ED828324DC224A52CF58810EF755D2C8F0FC398` (`FLOATS=0`; subset `PYTHONHASHSEED=0` == `42` verified `255B10CE79FDA04D214D8CE90A1619F7EE9714E79A12B313ACF3066369EE3377`)
- `results/native_phase3_1_continuous_runtime_profile.json` SHA-256: `F563D3E2165A20F70107D990FF46798A116216BB78DD7379102EF6636FF93230` (`FLOATS=0`)
- `results/native_phase3_1_continuous_replay_sample.json` SHA-256: `5F89664285F6772DB5E9986A0B752D75BC2B7F0B0DEE6FD0108A3F7E552B5110` (`FLOATS=0`)

### Native Phase 3.1 Continuous Nonlinear Function Fitting Summary (260 fresh unseen runs + 40 diagnostic runs, `ABNORMAL_FAILURES=0`)

- **Core Upgrades (`bipolar_backprop.py` via `SCALE=4096`, symmetric `_round_div`, zero floats)**:
  - Fixed systematic floor-division negative drift (`// 10` -> symmetric `_round_div`), raised fixed-point shadow scale (`SCALE=4096`), added `floordiv_net` forward & adjoint, pre-compiled static shadow evaluator `_compile_static_shadow_graph` / `_compiled_shadow_forward_backward`, algebraic scaling-gauge quotienting `align_homogeneous_gauges`, phantom dead-node & Occam pruning `prune_dead_and_redundant_nodes`, dimensional step-scale inference `_infer_parameter_unit_scales`, and pure-integer AdamW + STE-QAT for high-resolution continuous graphs (`high_res_mode`) alongside fast-forgetting RMSProp (`lr=250‰`) on exact small integer lattices (`not high_res_mode`).
- **Fresh Unseen Cohort (`8000..8319`, zero hyperparameter tuning on unseen seeds)**:
  - **Module 3.1 — 6-Port Features (`8000..8019`, 60 runs)**: `Backprop_ParamReviser` **`20/20` solved** (`20` committed, `1000‰`, `l1_med=0`, `cand_l1_med=0`, `ops_med=6,804`, `old_viol=0`) vs `R1_Coord_Expanded` (`4/20`, `213‰`, `cand_l1_med=533`) and `R1_Coord_Frozen` (`2/20`, `115‰`, `cand_l1_med=1572`).
  - **Module 3.2 — 2-Layer ReLU + Gauge/Prune Ablation (`8100..8119`, 80 runs)**: `SingleNode_R1_Coord` (`0/20`, `108‰`), `TwoLayer_FrozenHidden_R1` (`0/20`, `48‰`), `TwoLayer_Backprop_NoGaugePrune` (`16/20`, `19` committed, `905‰`, `ops_med=300,500`, `pkt_pres=19`), `TwoLayer_BipolarBackprop` (**`17/20` solved**, **`20/20` committed**, **`948‰` unseen**, **`cand_l1_med=0`**, **`ops_med=55,250`** — 5.4× fewer ops, **`pkt_pres=20`**, `old_viol=0`; remaining 3/20 exact-train commits differ slightly on unseen `[-5,5]^2` corners).
  - **Module 3.3 — Shared-Upstream Dual-Contract (`8200..8219`, 40 runs)**: `Unconstrained_NewOnly_Backprop` (`0/20`, `20/20` Gate 1 rejected, `old_viol=0`) vs `ContractAware_BipolarBackprop` (**`20/20` solved**, `1000‰`, `pkt_pres=20`, `old_viol=0`).
  - **Module 3.4 — Smooth 1D & 2D Continuous Nonlinear Fitting vs `Float64_MLP_H16_Ref` (`8300..8319`, 80 runs, precision Gate 2 `RMSE <= 75‰, MaxErr <= 180‰` + full `check_and_commit` Gate 1/3/4 on `H_OLD` & `ch_old_pipe`)**:
    - `SingleNode_R1_Coord`: `0/20` solved (`rmse_med=432`, `mae_med=371`, `max_med=806`, `r2_med=-67‰`).
    - `CLUnity_2Layer_H16_NoSTE`: `20/20` solved (`20/20` committed, `rmse_med=25`, `mae_med=18`, `max_med=67`, `r2_med=996‰`, `tr_rmse=23`, `pkt_pres=20`, `old_viol=0`).
    - `CLUnity_2Layer_H16_IntBackprop`: **`20/20` solved** (`20/20` committed, **`rmse_med=25`**, **`mae_med=18`**, **`max_med=67`**, **`r2_med=996‰`**, `tr_rmse=22`, **`pkt_pres=20`**, `old_viol=0`).
    - `Float64_MLP_H16_Ref` (external float reference): `20/20` solved (`rmse_med=21`, `mae_med=15`, `max_med=59`, `r2_med=997‰`, `tr_rmse=20`). Pure-integer CLUnity tracks continuous Float64 MLP within `4/1000` median RMSE (`R² = 0.996` vs `0.997`) while preserving live in-flight `OUT_OLD_PIPE` packets and immutable old linear contracts.
- **Diagnostic Before/After Cohort (`7000..7019` & `7100..7119`, 40 runs)**:
  - `Diag_M3.1 (7000..7019)`: `19/20` solved (`950‰`, `cand_l1_med=0`).
  - `Diag_M3.2 (7100..7119)`: **`20/20` solved** (`20/20` committed, **`1000‰`**, `cand_l1_med=0` — up from `7/20` in frozen Phase 3).

### Native Phase 3 Pure-Integer Bipolar Backpropagation Summary (160 runs, `ABNORMAL_FAILURES=0`)

- **Core Gradient Engine (`bipolar_backprop.py` via fixed-point `SCALE=1024` + `math.isqrt`)**:
  - Exact integer bipolar adjoint `(a, b) ⊗ (p, n)` verified against **540/540** randomized interior central finite differences across `net`, `stress`, `relu_pos`, `abs_net`, `pos`, `neg`, and `linear_net`, plus multi-node fan-out summation, §1 principal-input deduplication, scalar-to-bipolar bridge adjoints, `delay=1` BPTT, and multi-bucket isolation. Zero `float` ops in sandboxed learning and host validation; all accepted parameter patches pass `clunity_ref_v2.commit_engine.check_and_commit` (preserving immutable old contracts and `delay=1` packets while leaving discrete structure/quotient/focus revisions to R2/R3).
- **Module 3.1 — 6-Port Nonlinear Feature Regression (`7000..7019`, 60 runs)**:
  - `R1_Coord_Frozen`: `1/20` solved (`1` committed, `19` Gate 2 rejected), `unseen=65‰`, `l1_med=2316`, `cand_l1_med=1799`, `ops_med=896`, `old_viol=0`.
  - `R1_Coord_Expanded` (20 sweeps optimizing `L2` with joint closed-form optimal integer bias updates): `9/20` solved (`9` committed, `11` rejected), `unseen=456‰`, `l1_med=1919`, `cand_l1_med=403`, `ops_med=787`, `old_viol=0`.
  - `Backprop_ParamReviser`: **`19/20` solved** (`19` committed, `1` rejected), **`unseen=950‰`**, **`l1_med=0`**, **`cand_l1_med=0`**, `ops_med=7,650`, `q=18`, `old_viol=0`. Multi-coordinate coupled integer directions resolve correlated polynomial features where coordinate sweeps stall on diagonal plateaus.
- **Module 3.2 — 2-Layer Native ReLU Nonlinearity (`7100..7119`, 60 runs)**:
  - `SingleNode_R1_Coord`: `0/20` solved (`0` committed), `unseen=19‰`, `cand_l1_med=399`, `ops_med=32,525`, `old_viol=0`.
  - `TwoLayer_FrozenHidden_R1`: `0/20` solved (`0` committed), `unseen=48‰`, `cand_l1_med=363`, `ops_med=428`, `old_viol=0`.
  - `TwoLayer_BipolarBackprop`: **`7/20` bit-exact `1000‰` solved** (`9/20` Gate 2 exact-train commits, **`cand_l1_med=66`**, `unseen=452‰`, `pkt_pres=9`, `ops_med=620,500`, `q=25`, `old_viol=0`). Honest boundary: integer-rounding quantization and non-convex `relu_pos` piece boundaries still cause exact-train stalls on harder random seeds when hidden breakpoints must snap exactly without extra continuous float relaxation.
- **Module 3.3 — Shared-Upstream Dual-Contract Stress (`7200..7219`, 40 runs)**:
  - Both tasks read upstream node `U` (`OUT_OLD` depends on `U.net` via `delay=1` pipe; `OUT_NEW` depends on `U.stress` after crossing shared weights).
  - `Unconstrained_NewOnly_Backprop`: `0/20` solved (**`20/20` rejected by Gate 1** because optimizing `NEW` alone perturbs `U.net`), `old_viol=0` (protected by `check_and_commit`).
  - `ContractAware_BipolarBackprop`: **`20/20` solved** (`20/20` committed, **`unseen=1000‰`**, **`l1_med=0`**, `ops_med=14,300`, `q=10`, **`pkt_pres=20`**, `old_viol=0`), satisfying `U.stress` while holding `U.net` invariant.

### Native Phase 2 Honest Unseen-Seed Summary (272 runs, `ABNORMAL_FAILURES=0`)

- **Gate C1 / C2 Hardening (P0 + P1 Audit Remediation)**:
  - Host Gate C1 (`validate_and_commit_phase2_proposal`) replays every `u_prefixes[i]`, `v_prefixes[j]`, `u_prefixes[i] + v_prefixes[j]`, and `(i, j, a)` transition from `cand_gp`'s canonical reset state, enforces strict `alpha_L` / `alpha_R` prefix scoping, enforces partner-invariant `sep_L` / `sep_R` separation and factor independence across the candidate graph itself, and requires distinct `n_L × n_R × |alpha|` transition coverage (rejecting aliased `51/80` prefix-reuse attacks with hidden coupling).
  - First-tick handoff ledger separates **packet transport preservation** (`in_flight_old_pkt_delivered=20/20`: zero dropped or overwritten in-flight packets across commit) from **first-tick ground-truth pipe accuracy** (`first_post_commit_old_pipe_task_ok=6/20`, because the unlearned 1-bucket pre-commit `N0` emitted `0 != prev_true_y` on 14/20 seeds prior to commit; all subsequent ticks `t > first_commit_tick` maintain `post_commit_pipe_violations=0`).
- **Module A — Deep Hidden States (`m ∈ {4, 5, 8}`, seeds `4000..4023`, 72 runs)**:
  - Exact shortest distinguishing depths are `2` (`m=4`), `3` (`m=5`), and `6` (`m=8`).
  - `Legacy_Phase1_K16`: `3/24` (`m4=2/8`, `m5=1/8`, `m8=0/8`, `q_med=180`).
  - `ActiveSuffix_Cap4_K16` (depth capped at 4): `16/24` (`m4=8/8`, `m5=8/8`, **`m8=0/8`**, `d_med(m8)=3`, `q_med=49`).
  - `ActiveSuffix_Adaptive_K16`: **`24/24`** (**`m4=8/8` (`q_med=40`, `d=2`), `m5=8/8` (`q_med=60`, `d=3`), `m8=8/8` (`q_med=127`, `d=6`)**, `q_med=60`, `2,307 B`, `1000‰` prefix accuracy).
- **Module B — Online `4×5` Mixed-Receipt Product Factorization & Capacity Mitosis (`5000..5019`, 120 runs, `20` reachable states, `190` distinguishable pairs)**:
  - `Flat_K24` (`0/20`, `q_tot=220`, **`sym=1,106`**, exhausts 220-query budget at `js_disc=13` without `×`), `Flat_K8` (`0/20`, hits capacity wall at `8` states, `q_tot=85`, `sym=347`), and `Factored_InNode_K8` (`0/20`, certifies factors & hits capacity wall `20 > 8` with mitosis disabled, `q_tot=162`, `sym=1,239`).
  - `Factored_InNode_K24` & `Factored_Mitosis_K24`: **`20/20`** (`nodes=1`, **`uses_factored_transition=20`**, **`mitosis_triggered=0`** — no unnecessary split at `K=24`), discovering both factors in `q_disc=90` queries (`js_disc=16 < 20`), finishing certification + handoff at `q_tot=160` (`sym=1,218`, `handoff_wait_unknown=60` across 20 runs), with `first_post_commit_mix_ok=20/20`, **`in_flight_old_pkt_delivered=20/20`**, **`first_post_commit_old_pipe_task_ok=6/20`**, `post_commit_steady_loss=0`, `post_commit_pipe_violations=0`, `12,000` eval ops / `19,200` cross bits / `6,044 B`.
  - `Factored_Mitosis_K8`: **`20/20`** (`nodes=2`, **`mitosis_triggered=20`**, `uses_factored_transition=0`), proving the `20 > 8` capacity wall with pairwise receipt witnesses, splitting physically into `N0_L` (`4` states) `~> N0` (`5` states), and passing `check_and_commit` hot handoff at `q_disc=90` / `q_tot=162` (`sym=1,239`) with **`first_post_commit_mix_ok=20/20`**, **`in_flight_old_pkt_delivered=20/20`**, **`first_post_commit_old_pipe_task_ok=6/20`**, `post_commit_steady_loss=0`, `post_commit_pipe_violations=0`, `24,000` eval ops / `24,000` cross bits / **`5,397 B`**. Note on total workload: under the fixed `220`-query budget, factorization solves `20/20` where `Flat_K24` solves `0/20`, while full cross-intervention certification probes more total symbols (`1,218`/`1,239` vs `Flat_K24`'s `1,106` over shorter unfactored prefixes); matched-symbol-budget sample efficiency remains an open follow-up.
- **Module C — Hidden-Coupling Negative Control (`stage9b_hidden_coupling_4x5`, `6000..6019`, 80 runs)**:
  - Under full budget (`max_queries=220`), both `Factored_InNode_K24_Coupled` and `Factored_Mitosis_K8_Coupled` reject premature independence at cross-intervention with **`20/20` `coupling_detected`**, **`0` `false_independence_commit`**, and **`20/20` safe** (`q_med=136`).
  - Under tight budget (`max_queries=75`), both `TightBudget_InNode_K24_Coupled` and `TightBudget_Mitosis_K8_Coupled` abstain with **`0` `false_independence_commit`**, `20` `Unknown` abstentions, and **`20/20` safe**.


### Native Phase 1.3 Honest 20-Unseen-Seed Summary (220 runs, `ABNORMAL_FAILURES=0`)

- **Hardened Stage 6 Authoritative Gate (`seed-offset 2000..2019`, 140 runs)**:
  - Host gate (`validate_and_commit_online_proposal`) now pulls **ALL registered current-boundary receipts** unconditionally so omitting a conflicting receipt is impossible, and runs Gate 2 `new_contracts` on both switches and same-principal patches (`FixedPrincipal_Refit_*`: `0/20`, `155` commits / `208` rejections, `post_C_cf = 0‰`; all 5 `Switch_*` arms: **`20/20`**, `40` commits / `0` rejections, `post_C_cf = 1000‰`, `post_steady_loss = 0`).
- **Stage 7 Equal-Net Varying-Stress Capability (`seed-offset 3000..3019`, 80 runs, Mode 1 `stress_threshold` + Mode 2 `stress_net_joint`)**:
  - Immutable old task (`OUT_OLD` via `delay=1` pipe `ch_old_pipe: N0 -> OUT_OLD`, delivering `x.net`) preserves `0` violations across all 4 arms (`grid_old = 1000‰`, `in_flight_old_pkt_preserved = 20/20`).
  - **`ScalarNet_Baseline_K1` & `ScalarNet_Baseline_K16`** score **`0/20`**: `eq_net_cf = 0‰` (`0/200` equal-net/varying-stress pairs, `500‰` step acc), `grid_act = 603‰`, `stress_channel_active = 0/20`, `steady_act_loss = 268`, `unk = 268`.
  - **`Bipolar_Stress_K1` & `Bipolar_Stress_K16`** score **`20/20`** (`10/10` `stress_threshold` + `10/10` `stress_net_joint`): `stress_channel_active = 20/20`, `eq_net_cf = 1000‰` (`200/200` pairs, `1000‰` steps), `fix_stress_cf = 1000‰` on `stress_net_joint` (`100/100`; `0` varying-net flips exist in `stress_threshold`), **`grid_act = 1000‰` (`980/980`)**, **`grid_old = 1000‰` (`980/980`)**, **`post_final_steady_loss = 0`**, median probes **`22`** (`com = 22`: 20 initial stress activations + 2 boundary refinements). Note: `1` bucket (`Bipolar_Stress_K1`, `4316 B`) already solves `20/20` identically to `K16` (`5305 B`) because the stress readout is internal to `N0 -> N_ACT`.

### Native Phase 1.2 Honest 20-Unseen-Seed Summary (`seed-offset 2000..2019`, 280 runs, `ABNORMAL_FAILURES=0`)

- **Stage 6 Online Causal Principal Drift (`B → C`, passive-collinear decoy `D`, immutable `H_OLD` pipe, real `check_and_commit`)**:
  - **Commit Soundness Gate (`Unknown` + Causal Intervention Witness)**: Both the learner (`worker.py`) and the independent host validator (`validate_and_commit_online_proposal` in `online_drift_stage6.py`) reject principal switches lacking causal intervention evidence (`y1 != y2` under same-`x_ord`, single-target perturbation) and unconditionally verify Gate 2 `new_contracts` on all matching receipts (verified on `seed=2001, max_probes=1` + 6 red-team attack vectors).
  - Before hidden drift `t_drift`, all 7 arms isolate `B` (`pre_principal_exact = 20/20`) and reject `D` (`pre_D_cf = 1000‰`).
  - After drift, **`FixedPrincipal_Refit_K1` and `FixedPrincipal_Refit_K16` score `0/20`**: `post_principal_exact = 0/20`, counterfactual pairs varying only `C` are **`0/200` (`0‰` pair acc, `171‰` step acc)**, `post_D_cf = 0‰`, `post_all_indep = 162‰`, `first_post_commit_main_effective_ok = 0/20`, `post_steady_loss = 306`, while `H_OLD` stays unbroken (`old_task_violations = 0`).
  - All 5 switchable arms (**`Switch_Uniform_K1`, `Switch_Residual_K16`, `Switch_Uncertainty_K16`, `Switch_Conflict_K16`, `Switch_Stress_K16`**) score **`20/20`** (`40` live commits, `0` rejections, `0` `Unknown` abstentions under `max_probes=36`): `post_principal_exact = 20/20`, `post_C_cf = 1000‰` (`200/200` pairs, `1000‰` steps), `post_D_cf = 1000‰`, `post_all_indep = 1000‰`, median drift-to-commit **`1` tick**, `drift_repair_loss = 20` (`1` unavoidable mismatch tick per seed at `t_drift`), **`post_steady_loss = 0`**, **`old_task_violations = 0`**, **`first_post_commit_old_ok = 20/20`**, **`first_post_commit_main_effective_ok = 20/20`**, **`in_flight_old_pkt_preserved = 20/20`**, and **`in_flight_old_principal_drained = 5/5`** across all `delay=1` seeds. Total probes across 20 seeds: `Switch_Residual`/`Uncertainty` `153`, `Switch_Uniform` `166`, `Switch_Conflict` `174`, `Switch_Stress` `176` (all `host_nonzero_stress_permille = 987‰`).
- **Stage 5B Decoupled Stress Ranking vs Active `StressProbe` (matched `max_symbols = 140`, identical inputs per prefix)**:
  - `A0_K1` scores `0/20` (`447‰` final / `521‰` prefix, `sym_med=139`, `q_med=23`).
  - All 5 pure-ranking schedulers (`UniformRank`, `ResidualRank`, `UncertaintyRank`, `ConflictRank`, `StressRank`) AND `B_StressProbe_K16` tie at **`20/20` (`1000‰` final & prefix)** at `sym_med=139 (max<=140)`. Pure ranking alone did not surpass `UniformRank` in solve rate at `140` symbols, while structural revision churn decreased progressively: `UniformRank`/`UncertaintyRank` (`64` splits / `16` merges) → `ResidualRank`/`ConflictRank` (`53` / `7`) → `StressRank` (`49` / `6`) → active `StressProbe` (`31` / `0`, `2,627` stress practice steps, `q_med=30` vs `26`).

### Native Phase 1.1 Honest 20-Unseen-Seed Summary (`seed-offset 1000..1019`, 1,760 runs, `ABNORMAL_FAILURES=0`)

- **Isolation & Scheduler Activity**: Child worker executes in a clean temp minimal sandbox with zero `REPO_ROOT` visibility; `scheduler_probe_divergence` is `20/20` seeds across all four active-probing/stress stages (`stage2c`, `stage3`, `stage5b`, `stage6`).
- **Stages 1, 2B, 4**: `A0_K1` (`11/20` Stage 1, `0/20` `XOR₃`, `0/20` Stage 4) fails nonlinear/memory tasks; all `K=8`/`K=16` arms solve `20/20` (`1000‰`), with `B_*` compacting to `1`/`3`/`2` buckets (`2459–2460 B`, `3079–3080 B`, `1880–1881 B`) vs `A1_Fixed_K16` (`4225 B`, `5859 B`, `3850 B`).
- **Partial-Table & 2D Extrapolation (`stage2c`, `stage3`)**: On 5-port `stage2c` (`12/32` budget), `A0_K1` reaches `14/20` (`unseen=860‰`), `A1_Fixed` & `Uniform` `B_*` reach `15/20` (`unseen=900‰`), `B_Uncertainty_K16` reaches `17/20` (`unseen=960‰`, `384/400`), `B_Stress_K16` `16/20` (`920‰`, `368/400`), and `B_Residual`/`B_Conflict` `14/20` (`890‰`). On 2D `stage3` (`[-2,2]^2` → `[-5,5]^2`), `A0_K1` hits `10/20` (`extrap=725‰`), `B_Uncertainty_K16` `18/20` (`965‰`), and the other 9 `K=8`/`K=16` arms `19/20` (`982‰` extrap / `1887/1920`, `1000‰` seen & interp_unseen).
- **Matched-Capacity Stage 5 (`m ∈ {3, 4, 5}`)**: With identical `max_buckets`, `A1_Fixed`, `B_GrowthOnly`, and `B_Quotient` tie on solve count (`8/20` at `K=8`; `9/20` at `K=16`) and identical median total queried symbols (`595`). The storage reduction (`2156–2157 B` vs `2708–3850 B`) comes primarily from **on-demand bucket growth (`B_GrowthOnly` already achieves `2156–2157 B`)**, while `B_Quotient` performs `1` merge per tier and lowers median queries from `79` to `75` (`0` resplits). `B_Residual`/`B_Conflict` drop to `7/20` (`350‰`, `6` merges). By true modulus: `m=3` `7/8` (`6/8` for Residual/Conflict), `m=4` `1/6` (`0/6` for Residual/Conflict), `m=5` `0/6` (`K=8`) / `1/6` (`K=16`).
- **Genuine `τ_fwd > 0` Tasks (`stage5b`, `stage6`) & Phase 1.1 Caveats**: On `stage5b`, `B_Stress_K16` achieves `20/20` (rescuing seed `1016`; `q_med=39` vs `41`) while using longer sequences (`sym_med=150` vs `112–114`) and larger probe amplitudes—prompting the decoupled Phase 1.2 symbol-matched design above. On Phase 1.1 `stage6`, although output accuracy was `220/220`, true principal selection under 2-tick decoy collinearity was only `44/220` (`4/20` per arm) and per-tick eval stress used an `s0 or s1` denominator bug (both fixed in Phase 1.2).

### Native Phase 1 Honest 20-Seed Summary

- **Stage 0**: Signed bipolar MAC (`343/343`), `ReLU` & `|net|` from stress (`169/169`), 1-node `XOR₂` (`4/4`), single-node `XOR₃` impossibility + 4-node `deg⁺ ≤ 1` `XOR₃` (`8/8`, `9` input injections), fan-out stress (`4→6` nodes / `96` bits/tick; `6→14` nodes / `224` bits/tick), quotient/product (`8→6` buckets, `30/30`).
- **Stages 1–4**: `A0` (`1` bucket) solves Stage 1 (`20/20`) and `XOR₂` (`20/20` via `abs_net`), partially solves Stage 3 (`10/20`, `784‰`), and fails `XOR₃` (`0/20`, `875‰`) and Stage 4 (`0/20`, `503‰`). All `A1_K4/K8/K16` and `B_*` arms solve Stages 1–4 `20/20` (`1000‰`), with `B_*` compacting `XOR₃` (`3` vs `8`/`16` buckets) and Stage 4 (`2` vs `4`/`8`/`16` buckets, `1611 B` vs `2486 B` for `A1_K8`).
- **Stage 5 (Hidden Mod `m ∈ {3, 4, 5}` & 1D Stage 3 baseline)**: `A0` `0/20` (`625‰` final / `744‰` prefix); `A1_K4` `5/20` (`250‰`); `A1_K8` & `A1_K16` **`8/20` (`400‰`, `q_med=76`)**; all five `B_*` schedulers (`Uniform`, `Residual`, `Uncertainty`, `Conflict`, `Stress`) **`7/20` (`350‰`, `759‰` final / `855‰` prefix, `q_med=600`)**. Note: Phase 1 Stage 4–5 nodes have zero bipolar external inputs (`τ_fwd ≡ 0`), so `Stress` scheduling was not yet exercised on active conflict tasks in Phase 1.
