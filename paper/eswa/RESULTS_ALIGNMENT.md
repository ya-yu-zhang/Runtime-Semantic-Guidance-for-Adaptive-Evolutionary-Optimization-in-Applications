# Retained results and versioned implementation

The confirmed numerical reference is retained without changing any byte:

`results/planB/planB_results.json`

SHA-256: `ef13c5f1b8fa43b6bc750c1572439258cf0911c4c89ee9a5a53ca2d846c3b894`

## Reporting contract

| Material | Source and interpretation |
|---|---|
| Main CEC, UAV and WSN tables | Generated directly from the retained mean/std fields |
| Function ranks, category counts and best-mean counts | Computed from unrounded reported means; counts are descriptive |
| Friedman and Nemenyi | Functions are the blocks, not the 30 individual runs |
| Removal indices | Normalize Base–variant against Base–Full for each of six applications, then average |
| Cost summaries | Retained historical aggregate fields, separate from new request accounting |
| Sensitivity/CMA-ES-P tables and auxiliary effect-size reports | Retained manuscript reports outside the main JSON; original records and definitions are needed for regeneration |
| Original performance figures | Retained historical artifacts; no trajectories or coordinates reconstructed from aggregates |
| Architecture figures | Regenerated vector diagrams of the release interfaces, without performance claims |

Run `python tools/sync_paper_results.py` to regenerate the main tables and
`python tools/sync_paper_results.py --check` to detect stale generated files.
This tool does not synthesize raw runs, convergence curves, paired p-values,
or experimental outcomes. `experiments/rebuild_planB_refactored.py` remains a
synthetic reconstruction utility and is not a source of experimental evidence.

## Execution revision

The upstream source package at `cd49b4c3411721ef93770f6200266d412703d4de`
contains the retained reference. The revised execution protocol is
`eswa-alignment-v2`. New manifests explicitly state that this implementation
is not asserted to have generated the historical aggregates.

The revision preserves raw stagnation counts for triggers, normalizes
diversity by the domain diagonal, consumes milestones only after admission,
retrieves dictionary-backed SAKR contexts through the live state encoding,
applies all eight continuous outputs, and composes macro adjustments with
the emitted thresholds. LSHADE-RSP uses actual FE progress for population
reduction and can consume the final partial generation without overshooting.

New trials record their actual seeds, objective specifications and measured
FE axes. The WSN evaluator uses fixed instance sampling points and does not
mutate candidate coordinates or consume the search RNG for coverage noise.
These corrections change executable behavior; no revised-run measurement is
silently substituted into the confirmed tables.

Local landscape probes also consume the global FE cap; their sample count
is reduced when the remaining budget cannot accommodate 20 probes plus the
center evaluation. No landscape evaluations are treated as free observations.

## Learning implementation described in the manuscript

PPO uses 12 numerical features plus five guidance features. Action selection
is per iteration; training eligibility is checked every ten iterations and
requires at least 64 rollout states. The continuous controller receives the
12 numerical features, selects deterministic bounded parameters, and uses
discounted buffered returns, critic MSE and a reward-weighted head objective.
It is described as AC-style, not as a stochastic log-policy or TD(0) method.
MA-DQN uses candidate-local observations, MSE, actions every ten iterations,
training every fifty, and a soft target update after 100 training calls.

Fresh memory and a fresh distiller are used for independent benchmark runs.
A single terminal case cannot supply both successful and failed cases, so
the reset protocol produces no CLSD rules and no same-run CLSD fitness gain.
No automatic cross-run accumulation is implied by the diagrams or text.

## Definitions still needed from the original generating record

The repository-history audit, exact released formulas and field contracts,
and genuine new 18-trial verification archive are documented in
[HISTORICAL_PROVENANCE_AUDIT.md](HISTORICAL_PROVENANCE_AUDIT.md). Two published
commits, the main tree, releases, tags and Actions were inspected; no original
run archive was found in that scope. The new measurements have an explicit
verification role and do not resolve the historical correspondence below.

1. **Historical WSN score.** The normalized release benefits are in `[0,1]`
   with weights `(10,15,3,5,25)` and a nonnegative interference penalty, so
   the executable score has lower bound `-58`. The confirmed table retains
   values around `-550` to `-992` on its historical reporting scale. The
   original formula or source revision is required to recover the mapping.
   No scale factor or new benefit formula has been invented to fit the data.
2. **Historical summary fields.** The original definitions of `std`, `best`
   and `worst`, their reporting units, aggregation levels and `ddof` must be
   recovered. The fields are retained as supplied; the new raw-run summary
   uses sample SD (`ddof=1`) and does not retroactively assign that convention.
3. **Execution metadata.** The declared historical date and environment are
   retained unchanged. The reference includes a 2025-01-15 date and PyTorch
   2.9.1; the actual historical environment and date need their source record.
   New manifest timestamps and environment fields describe new runs only.
4. **Auxiliary reports.** Sensitivity/CMA-ES-P records, the original
   standardization for the historical WSN effect-size report, the denominator
   of the historical call reduction, solution coordinates, and FE-axis
   histories need the corresponding original archive.

These items concern the correspondence between confirmed outcomes and their
generating definitions. They are not resolved by changing the reported values
or by manufacturing a new raw archive. Until they are supplied, the revised
package is an auditable draft, not a claim of complete historical replay.
