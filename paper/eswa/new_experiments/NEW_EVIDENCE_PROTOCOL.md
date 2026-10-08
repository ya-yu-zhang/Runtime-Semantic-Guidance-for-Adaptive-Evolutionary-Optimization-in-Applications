# New evidence protocol — paused, not executed

**Scope update on 2026-10-08:** the author subsequently requested recovery and evidence review without new experiments. This candidate plan is preserved as a prior decision record and is paused. It is not a current launch requirement, a completed study or an externally preregistered protocol. See `../RECOVERY_ONLY_EVIDENCE_REVIEW.md`.

Earlier decision recorded on 2026-10-08: use explicitly new, traceable experiments to
support the manuscript's main empirical conclusions. Retain historical
aggregates as disclosed historical material. This protocol is a reviewable
execution plan, not a completed study or an external preregistration.

## Evidence and manuscript policy

The frozen `results/planB/planB_results.json` remains byte-for-byte unchanged.
The restored three published snapshots and four commits establish release
integrity, not the origin of historical experiments. The 18 WSN-Small trials
at 500 FEs with LLM disabled remain code checks. Neither archive supports a
new semantic-guidance superiority claim.

Historical WSN score mapping, per-run records and statistical export definitions
remain unknown. Do not derive a multiplier, synthesize runs from means/SDs,
or treat the initial release as the proven generating revision. The conditional
80/252 variance diagnostic is not a finding that the author's values are wrong.

For the next manuscript revision, the primary performance, cost and causal
claims must cite accepted new records. Historical tables/figures can be retained
in a clearly labelled archival appendix or supplement; final placement will be
decided during manuscript review. Until the new study passes its gates, keep
the PR as a draft and leave empirical conclusions unresolved. No new numbers
are inserted into the current manuscript by this protocol commit.

Suggested disclosure for the later manuscript revision:

> The original aggregate results and released materials are retained as
> historical artifacts. Their original run-level records, WSN score mapping
> and statistical export definitions could not be recovered in the inspected
> scope. The revised implementation has not been shown to generate those
> aggregates. Any newly reported experiments are identified by their own source,
> protocol, execution date and raw archives and are not described as recovered
> historical data.

## Planned main comparison

| Item | Fixed candidate protocol |
|---|---|
| Source | Clean, immutable commit containing the final runner, objective and control changes; pin after implementation, before pilot |
| CEC2020 | F1–F10, dimension 30 |
| CEC2022 | F1–F12, dimension 20 |
| UAV / WSN | small, medium and large for each application |
| Arms | SLIM-SACCCA, MadDE, LSHADE-RSP, LLaMEA-proxy, GA, PSO, DE, WOA, GWO |
| Replicates | 30 per arm/problem; run IDs 0–29 |
| Seeds | `42 + 100*r`, paired across arms for a given problem/run |
| Population / FE cap | 100; 50,000 actual objective evaluations, including initialization and landscape probes |
| State isolation | Fresh optimizer, controllers and knowledge graph per independent run; no train/test or cross-run memory reuse |
| LLM | OpenRouter; candidate model `openai/gpt-4o-mini-2024-07-18`, temperature 0.3; availability must be verified before pinning |
| Request cap | 50 HTTP request attempts per LLM-enabled trial, including retries and failures |
| Objective | Explicit, hashed definition per trial; fixed paired WSN area/risk sample points; identical objective for all arms within a paired instance |
| Summary | Final best objective of each run; mean, sample SD (`ddof=1`), minimum and maximum of that same sample in the same units |

The candidate main matrix has 28 problems × 9 arms × 30 runs = **7,560 new
trials**, with a maximum of **378,000,000 objective evaluations**. These are
planned counts, not observed execution counts. LLaMEA-proxy retains its public
proxy label; its results must not be attributed to the original external method.
Do not seek numerical agreement with the historical WSN scale: the released
normalized objective's lower bound is -58 under the audited default terms.

## Required controls before isolated causal claims

| Control | Operational contract | Implementation status |
|---|---|---|
| Rule-based guidance + RL | Deterministic guidance uses the same admitted trigger, state and downstream controller interfaces as the full method; zero provider attempts | Existing fallback code is a starting point; explicit arm and invariance tests still required |
| RL-only | Same RL/controller updates and executor; no semantic or rule-based diagnosis; fixed neutral guidance input; zero provider attempts | Must implement and test an explicit neutral arm; `--no-llm` alone does not certify this condition |
| Within-run KG reset | Same LLM/RL configuration; reset retained graph memory immediately before each admitted diagnostic, while preserving FE/request budgets and other controller state | Must implement and test; `enable_knowledge_graph=False` is a different intervention |

Use the same 28 problems, 30 paired seeds and FE cap for each of these three
additional controls. They add **2,520 trials** and at most **126,000,000 FEs**.
The full nine-arm comparison plus these controls totals **10,080 trials** and
at most **504,000,000 FEs**. Full SLIM-SACCCA and KG-reset would each contribute
840 LLM-enabled trials, so their combined ceiling is **84,000 request attempts**.
That ceiling is not a cost estimate. Pilot token use, latency and current provider
prices must be recorded before projecting the full execution budget. Existing
six-variant `--mode ablation` is not an implementation of this three-control plan.

## Execution stages and acceptance gates

1. Implement explicit controls, successful semantic-use events and a separate
   new-evidence reporting path. Audit that configuration switches actually reach
   the runtime. Pin source/driver/config hashes only after focused tests and a
   clean checkout. This protocol does not mark those changes complete.
2. Install the exact locked dependencies in an isolated Python 3.12 environment.
   Configure the provider credential outside Git. Run the read-only preflight:

       python tools/preflight_new_evidence.py --expected-source-commit FULL_COMMIT_SHA

   Exit 2 means blocked. Credential presence is checked without exposing its
   value; this check makes no provider calls and does not prove provider access.
3. Run a separately labelled pilot before a full launch. Candidate pilot scope:
   CEC2020:F1, CEC2022:F1, UAV-small and WSN-small; all nine main arms; seeds
   42/142; population 100; a 500-FE cap. Its 72 trials are diagnostics. Verify
   provider/model availability and measured admitted semantic use. If the short
   budget yields no admitted diagnosis, report that outcome and revise the pilot
   budget explicitly; do not reinterpret it as semantic evidence.
4. Pilot gates: exact identities, seeds, resolved configurations, objective/sample
   hashes, finite objectives, budget accounting, deterministic paired evaluator,
   no accidental fallback or unavailable-RL substitution, and recomputable
   summaries. Record request attempts, successful responses, parse successes,
   fallbacks and applied-guidance events separately. HTTP success/parse success
   alone does not establish that advice affected the optimizer.
5. Measure pilot runtime/tokens/request failures, record the resource projection
   and pin the final protocol. Run the complete main comparison and controls
   with append-only per-trial checkpoints. Do not replace failed trials with
   favourable seeds. Retain every attempt; report reasons and any predeclared
   rerun policy. Pilot runs stay outside the primary analysis.
6. Archive and validate the new main matrix with its actual clean source:

       python tools/validate_reproducibility.py --results NEW_MAIN_ARCHIVE --expected-runs 30 --expected-fes 50000 --paper-matrix --require-llm

   This gate checks successful, parsed LLM-call evidence after the fix in this
   commit. It is a minimum integrity gate, not a complete causal or historical
   replay certification. Controls require a separate matrix/arm validator;
   the existing nine-arm gate deliberately rejects extra control arms.
7. Generate new result tables/figures from accepted new raw records, with
   filenames and captions distinct from the frozen historical tables. Rebuild
   and inspect the manuscript only after the evidence is accepted.

## New archive and analysis contract

Each trial must have identity `(study, arm, problem, run)`, seed, error/status,
source commit/tree, driver hash, exact resolved config, package versions,
start/end UTC timestamps, elapsed time, actual FEs and final best fitness.
Archive measured best-so-far FE traces and explicit objective definitions,
including the fixed instance sample/hash. Use immutable hashes for every artifact.
Keep API keys and unredacted private response content outside the public archive.

Use the existing raw CSV, summary CSV, statistics JSON, config YAML, manifest,
report, convergence JSONL and objective-definitions JSONL as the minimum schema;
add successful applied-guidance, per-trial provenance and checkpoint records
before main execution. Set `evidence_role=new_empirical_study`,
`historical_reference_regenerated=false`, and the actual execution date. Never
label a planned or failed record as a completed independent run.

Pin analysis before main execution: report all problem-level mean/sample-SD/
extrema and actual sample counts; retain paired seed-level differences. Rank
methods within each problem and report problem-block Friedman/Nemenyi summaries
as a separate analysis from run-level comparisons. Any planned paired tests,
multiplicity correction, effect sizes and intervals must be documented and
validated against the new raw records before claims are made. Never pool WSN,
UAV and CEC objective magnitudes into a single improvement percentage. No claim
of an isolated semantic or memory effect is accepted without the corresponding
implemented, accepted control. Auxiliary transfer/sensitivity/CMA-ES-P or cost
conclusions require their own explicitly versioned experiment modules and data.

## Current execution status

**No new performance trial or provider call has been executed in this session.**
The saved `preflight_20261008.json` is a failed launch check of the local recovery
verification workspace, not an experiment archive. Its expected remote recovery
commit is `0fb915470285647fd383068c372ca8495a883972`; that local workspace's
HEAD is the restored `fc90` snapshot and is dirty because prepared changes were
applied for checking. Its history was never pushed. A fresh clean execution
checkout must be obtained after the protocol/controls are committed.

This runtime lacks or differs from the locked packages, including missing torch,
opfunu, networkx and pytest, and has no configured `OPENROUTER_API_KEY`.
Environment setup, explicit controls, semantic-use instrumentation, pilot,
resource projection and full experiment records therefore remain outstanding.
The historical-provenance completeness flag must continue to fail even after a
successful new study: new evidence supports new conclusions and does not recover
the lost original records.
