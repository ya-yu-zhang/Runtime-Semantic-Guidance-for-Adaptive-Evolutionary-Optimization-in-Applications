# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2026-10-07

### Changed

- Complete a recovery-only 25-claim evidence review after reported original
  storage loss; revise manuscript/supplement/highlights without altering
  historical numeric cells or executing new optimization runs. Pause the
  previous candidate experiment plan and retain unresolved provenance limits.

- Record the new-experiment evidence route with a candidate main/control
  matrix, disclosure policy and read-only preflight; no performance runs
  are relabelled or fabricated. Require successful, parsed LLM calls in
  the archive gate rather than counting failed request attempts as success.

- Restore exact published code/manuscript/review snapshots and their complete
  four-commit history through a read-only archival workflow. Commit an offline
  Git bundle as checksum-verified binary parts, per-file manifest and recovery
  scope; add an exact reassembly tool, standalone backup
  verifier and explicit-root legacy scanner without inventing missing runs.

- Audit the published repository history and retained score/summary contracts;
  preserve the distinction between verified release definitions and missing
  historical generating records. Add an exact-source 18-trial WSN-Small archive,
  recomputable provenance audit, and a historical-completeness failure gate.

- Preserve the confirmed aggregate reference byte-for-byte and distinguish it
  from the `eswa-alignment-v2` execution protocol.
- Generate ESWA tables, function ranks, Friedman/Nemenyi summaries and the
  actual request-wrapper listing from versioned sources; update the main
  manuscript, supplement and vector architecture diagrams to the implemented
  learning, memory and request-budget interfaces.
- Record trial seeds, objective definitions and measured FE convergence axes
  in new raw archives. Document original score/summary definitions still
  required for historical replay in `paper/eswa/RESULTS_ALIGNMENT.md`.

### Fixed

- Preserve stagnation counters for diagnosis triggers, normalize diversity,
  defer milestone consumption until admission, and retrieve SAKR context
  through the same feature encoding as the live state.
- Apply all eight continuous outputs, compose macro adjustments with emitted
  thresholds, count landscape probes, and respect the FE cap as LSHADE-RSP's
  population shrinks.
- Evaluate WSN coverage against fixed seeded samples without mutating
  candidates or consuming the optimizer RNG.

## [2.1.0] - 2026-09-16

### Added

- **S9 experiment suite** — implementation of the "designed future baselines" from the APIN manuscript's Supplementary Section S9:
  - `experiments/s9_experiments.yaml` — master specification (arms, problem sets, budgets, statistical settings).
  - `experiments/run_s9_experiments.py` — unified runner with `smoke` / `e1_rule_based` / `e2_kg_protocol` / `e3_rl_de` / `all` modes, `--dry-run`, guards, and full statistics (Friedman, Nemenyi CD, paired Wilcoxon with Holm correction, Cohen's d, W/T/L, average rank).
  - `experiments/S9_EXPERIMENT_DESIGN.md` — design, assumptions, decision criteria, and the reconciliation notes with the manuscript text.
  - `experiments/README_S9.md` — run manual (environment, commands, artifacts, checklist).
  - an internal experiment inventory and result-file specification used during development.
  - `experiments/templates/s9_result_example/` — annotated example of the six output files.
- `core/rule_based_orchestrator.py` — `RuleBasedOrchestrator` (pins `use_api = False`, so only the deterministic rule tables are reachable) and `RuleBasedSLIMSACCCA` (re-points the KG and the CLSD distiller at the same policy source), providing the rule-based control arm for the S9.1 ablation.
- `baselines/rldde.py` — RLDDE: tabular Q-learning control of the DE `(F, CR)` parameters (independent re-implementation from the published specification).
- `baselines/pgde.py` — PGDE: PPO policy-gradient control of `(F, CR)` with a continuous action space (independent re-implementation).
- Registered `RLDDE` and `PGDE` in `experiments/algorithm_registry.py`.

### Fixed

- `experiments/run_s9_experiments.py`: seed **all three** RNGs through `unified_runner.set_seed` (numpy + stdlib `random` + torch). Seeding only `numpy` made every run irreproducible, because the MA-DQN controller draws its epsilon-greedy actions and replay batches from the stdlib `random` module (`models/ma_dqn.py:175-176,210`). Verified bit-identical repeats for all four code paths.
- `experiments/run_s9_experiments.py`: the `llm_enabled` column now reports `False` for baseline arms, which never use the LLM.
- `core/llm_orchestrator.py`: OpenRouter `HTTP-Referer` default now points at the real repository.

## [2.0.1] - 2026-09-14

### Fixed

- **Naming consistency**: the SLIM-SACCCA expansion is now identical across the paper, README, CLI entry point (`main.py`), package `__init__`, user guide, and core modules — all use `Semantic LLM Integrated Meta-heuristic with Self-Adaptive Candidates Cooperation and Competition Algorithm`.
- **Configuration mismatch**: `configs/config.yaml` now mirrors the authoritative `configs/default.yaml` (cooldown 5, `max_tokens` 1000, LLM call budget 50, SHADE `H=100`, `arc_rate=1.4`, MA-DQN replay 2000) and documents the paper's problem definitions; `main.py` now defaults to `configs/default.yaml` instead of the diverging `configs/config.yaml`.
- **Code-paper alignment**: the Actor-Critic network size is stated as 128-64 everywhere (the value actually used in the reported experiments), replacing the incorrect 64-32 claim in README, CHANGELOG, and source docstrings.
- **Repository URL**: the OpenRouter `HTTP-Referer` site URL now points to the public release repository.
- **Documentation accuracy**: README metrics are reported per suite (Cohen's d: 70% CEC2020 / 83.3% CEC2022) instead of an averaged 77%; the transfer-learning result is labelled as an internal extension not included in the submitted manuscript; stale `IEEE TEVC` venue references removed from config headers.

### Changed

- Manuscript (`LINSHI_paper/SLIM_SACCCA_APIN.tex`): ablation contributions reported per component (KG 51.0%, CLSD 45.2%); `real-world` replaced by `real-life`; Actor-Critic hidden size stated explicitly; a remark added on the empirical status of the LLM-intervention assumptions ($p_{\mathrm{LLM}}$, $K(t)$); new limitation L4 on cross-run knowledge accumulation.
- Supplementary materials (`SLIM_SACCCA_APIN_sm.tex`): real author list and affiliations restored; UAV-Medium dimension corrected to $D=100$; new Section S9.4 specifying the per-run knowledge-graph reset ablation.

## [2.0.0] - 2026-05-25

### Added
- Three-layer hierarchical architecture: LLM Orchestrator + RL Controller + SACCCA Executor
- PPO network for macro-strategy selection (5 discrete actions, 128-64 architecture)
- Actor-Critic network for continuous parameter tuning (8 parameters, 128-64 architecture)
- Multi-Agent DQN for population coordination (6 behaviors, 64-32 architecture)
- 12-dimensional state vector encoding (Eq.1)
- Smart trigger mechanism with four conditions and cooldown logic
- Knowledge Graph with SAKR tuples and temporal decay
- Contrastive Learning-Driven Strategy Distillation (CLSD)
- SHADE-style parameter adaptation with success history memory
- Linear Population Size Reduction (LPSR)
- External diversity archive
- Smart restart mechanism
- SBX crossover and polynomial mutation operators
- CEC2020 and CEC2022 benchmark function support
- Multi-UAV Task Assignment (MUCTA) application module
- Wireless Sensor Network (WSN) deployment application module
- Ablation study runner
- Parameter sensitivity analysis
- Friedman + Nemenyi statistical tests
- Paper figure and table generation scripts
- YAML-based configuration system
- CLI entry point via `main.py`
- Comprehensive test suite (113 tests)

### Changed
- Refactored from monolithic to modular package structure
- Default configs aligned with paper specifications

## [1.0.0] - 2025-12-01

### Added
- Initial CCCA base algorithm implementation
- Basic LLM integration prototype
- Preliminary RL controller experiments
