# TCA experiments (v3 manuscript)

Code for the experiments of *When Is Large Language Model Advice Worth Asking For? Counterfactually
Learned Gating of Runtime Advice for Evolutionary Optimization in Engineering Applications*
(manuscript sources in `paper/eswa_v2/`). The method lives in `core/tca/`; this folder holds problems,
runner, counterfactual labelling, gate fitting and analysis.

## Reproducing the v3 manuscript

Release tag: `eswa-v3`. What is where:

| Item | Location |
|---|---|
| code, configs (`configs/v2_*.yaml`), prompts, tests | this repository |
| frozen policy, frozen gate (`gate.pkl`, SHA-256 in `FROZEN_SHA256.txt`), development pool, analysis outputs | `results/tca/{policy,gate_v2,dev_pool,v2_analysis}/` (in git) |
| per-run and per-call records of every experiment, counterfactual data, recorded LLM responses (51k files, 109 MB zipped) | data archive `tca_eswa_v3_data.zip`, attached to the GitHub release [`eswa-v3`](https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications/releases/tag/eswa-v3) of this repository (SHA-256 in the release notes); unzip into `results/tca/` |

With the archive unpacked, the tables, figures and both PDFs are regenerated without any API call:

```bash
# statistics behind Tables E1-E6 (results/tca/v2_analysis/*.json)
python -m experiments.tca.analyze_gate_validation results/tca/v2_e1_main --arms gated,rl_only,always_follow,fixed_mix,tca_exp4,jso,cmaes,lshade_rsp,madde --out results/tca/v2_analysis/e1.json
python -m experiments.tca.analyze_gate_validation results/tca/v2_e1_main,results/tca/v2_e2_gate_ablation --arms gated,rl_only,ask_always,ask_random,trust_follow,trust_mix,per_segment,gated_rule --out results/tca/v2_analysis/e2.json
#   (e3-e6 analogously; the exact arms are listed in paper/eswa_v2/build_v3.py, function rq3_6)
#   cost ledger (Table 2 of the manuscript, Section 4.6 and the Limitations): executor time per FE, live call latency
#   and price, calls per run, one-time cost of the counterfactual labels, API spend, advice and trust profiles
python -m experiments.tca.analyze_cost --out results/tca/v2_analysis/cost.json
python -m experiments.tca.make_figures                 # paper/eswa_v2/figs/*.pdf
python paper/eswa_v2/build_v3.py                       # anonymized manuscript .tex
python paper/eswa_v2/build_sm_v3.py                    # supplementary material .tex
python paper/eswa_v2/make_submission.py --out <dir>    # upload package (compiles with pdflatex)
```

Re-running an experiment from its config replays the recorded responses:
`python -m experiments.tca.run --config experiments/tca/configs/v2_e1_main.yaml --llm-mode replay`.
The full pipeline that produced the records, in order: `dev_pool` (hardness-stratified development
instances) -> `counterfactual --problems gate_train_v2_apps|gate_holdout_v2_apps` (labels on training
and development instances only) -> `fit_gate --train ... --holdout ... --out results/tca/gate_v2` ->
validation on held-out development instances (`configs/v2_gate_validation_pool.yaml`) -> E1-E6 on the
test set (`configs/v2_e*.yaml`). The test instances (`core_v2`) were never used for fitting or selection.
`python -m experiments.tca.make_release` rebuilds the data archive with a SHA-256 manifest.

| File | Purpose |
|---|---|
| `problems.py` | problem specs (`cec2022:f6:d20`, `train:rastrigin:d10:i3`, `uav:medium`, `wsn:large`) and named groups (`core`, `apps`, `train_e0`, ...) |
| `run.py` | runs a YAML config in parallel, resumable; writes `runs.jsonl`, `llm_calls.jsonl`, `manifest.json` |
| `train_policy.py` | PPO training of the macro-strategy policy on the training set only |
| `analyze.py` | summary tables, Wilcoxon + Holm, A12, Friedman/Nemenyi CD, advisor cost and diagnosis statistics |
| `analyze_cost.py` | cost ledger from the per-run and per-call records (`v2_analysis/cost.json`): executor wall time per FE, live latency and price per call, calls per run, one-time labelling cost, API spend, advice / trust profiles of the two advisors |
| `configs/` | `smoke`, `e0_model_selection`, `e1_main` ... `e6_robustness` |

## Order of work

```bash
# 0. offline end-to-end check (mock LLM, no API key needed)
python -m experiments.tca.run --config experiments/tca/configs/smoke.yaml --out results/tca/_smoke
python -m pytest tests/test_tca_core.py -q

# 1. train the learner on the training set (writes results/tca/policy/policy.pt)
python -m experiments.tca.train_policy --iters 100 --episodes 16 --workers 8

# 2. E0: choose the advisor model on training instances (needs OPENROUTER_API_KEY)
python -m experiments.tca.run --config experiments/tca/configs/e0_model_selection.yaml --dry-run
python -m experiments.tca.run --config experiments/tca/configs/e0_model_selection.yaml
python -m experiments.tca.analyze results/tca/e0_model_selection --ref rl_only --paired
#    then replace SET_AFTER_E0 / SET_SECOND_MODEL_AFTER_E0 in the E1-E6 configs
#    and, if desired, pin the provider: llm: {provider_order: [<provider>]}

# 3. checkpoint: small pilot of E2 and E3 before the large runs
python -m experiments.tca.run --config experiments/tca/configs/e2_controls.yaml --limit-seeds 5 --out results/tca/pilot_e2
python -m experiments.tca.run --config experiments/tca/configs/e3_semantic.yaml --limit-seeds 5 --out results/tca/pilot_e3

# 4. full experiments, then analysis
python -m experiments.tca.run --config experiments/tca/configs/e1_main.yaml
python -m experiments.tca.analyze results/tca/e1_main --ref tca
python -m experiments.tca.analyze results/tca/e2_controls --ref tca --paired
```

The runner skips runs already present in `runs.jsonl`, so an interrupted experiment
is continued by running the same command again.

## LLM calls, cost and reproducibility

* The API key is read from `OPENROUTER_API_KEY` (see `.env.example`); it is never written to any output.
* Requests use temperature 0 and are memoized in `results/tca/llm_cache/` by the hash of the
  exact request (model, provider, prompt, decoding settings). Identical requests in later runs
  or experiments are answered from the cache, which is recorded as `cached: true` with zero cost.
* `--llm-mode replay` answers only from the cache and fails on a miss: this reproduces a finished
  experiment without network access. `--llm-mode mock` uses a deterministic offline advisor.
* Do not use `:batch` or `:free` model variants for in-loop advice.

## Defective benchmark functions (blocker for CEC results)

`python -m experiments.tca.check_benchmarks` probes every CEC function with jSO. With
opfunu 1.0.1 six cases return values **below the documented global optimum**:
CEC2020 F2, F5, F8 (D=20) and CEC2022 F10 (D=10, 20) and F7 (D=20).
`problems.DEFECTIVE` removes them from every named group, and the core subset uses F8
instead of F7. Before the paper experiments, either verify a newer opfunu release with the
checker or switch to the official CEC C implementation, then restore the full suites.

## Not yet implemented (external baselines)

`NL-SHADE-LBC`, `EA4eig`, `LDE`, `RL-DAS`, `GLEET`, the official `LLaMEA` and `EoH` are listed in
`e1_main.yaml` but need their reference implementations (MetaBox for LDE/RL-DAS/GLEET; the
authors' packages for LLaMEA/EoH; the CEC 2022 competition code for NL-SHADE-LBC and EA4eig).
`run.py --dry-run` lists them; running E1 reports them as errors until an adapter is added in
`make_baseline()`.

## Implementation notes that the manuscript must match

* Online decision reward (EXP4 weights, policy bias, advice memory): `r_t = d / (d + m)`, where `d` is the
  improvement of the best value in the interval and `m` the median of the last 5 positive improvements of the run;
  0 without improvement, shift/scale-free, no optimum needed (`core/tca/optimizer.py: online_reward`).
* PPO training reward (training set, optimum 0): `log10(gap_before) - log10(gap_after)`, so the return equals
  the decades of final-error improvement (`log_gap_reward`).
* Executor settings for TCA: elitist competition (`greedy_competition=True`) and no internal stagnation restart
  (`enable_smart_restart=False`). The original competition overwrote elite solutions; with it, shifted Sphere
  (D=10) stalled at about 1 after 200k FEs. The defaults of `EnhancedCCCA` are unchanged for the old code.
* The learned network is frozen at test time; a per-action bias is adapted online with a bandit
  policy-gradient step, which also lets the learner use the domain operators.
* Domain operators act on the best `domain_k = 3` solutions every executor iteration while the
  operator is the active action; every evaluation counts toward the FE budget.
* WSN evaluations use `wsn/fast_objective.py`, which is numerically identical to the released
  `ForestFireWSNOptimizer.enhanced_objective_function` (tested) and 14-50 times faster.

## Changes after the first pilot (2026-11-17, see paper/eswa_v2/DIAGNOSIS_v3_pilot.md)

* Advice stays in force until the next query (`kappa = 1.0`); it expires at every new query.
* Sleeping advisor in EXP4: without valid advice in force the advisor abstains and its weight is not updated.
* Query pacing uses FE progress (at most `ceil(B * progress) + 1` calls by progress `p`); periodic and
  random rules are defined on FE progress as well.
* The advisor prompt contains a domain summary of the current best solution (`solution_summary`;
  decomposes an already-evaluated solution, no FE). It is removed in the anonymized condition.
* UAV: `uav/tca_problem.py` (feasible, priority-aware; base at the centre, range = 1.2 x sweep-heuristic
  makespan; vectorized). The released `uav/uav_optimizer.py` is unchanged.
* WSN: new operator `wsn_fill_gap` for area coverage (the only objective term not saturated mid-run).
* Development instances `uav:<scale>:devK`, `wsn:<scale>:devK` and group `apps_dev` for all tuning.
* Core subset: CEC2022 F2, F4, F6, F8, F11, F12 (D=20) from the screen in `results/tca/cec_screen`.
* E0 and E2-E6 run at 50k FEs; E5 repeats B in {0, 10} at 200k FEs; E1 stays at 200k FEs.
