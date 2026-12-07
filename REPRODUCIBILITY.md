# Reproducibility and release contract

This repository distinguishes the frozen paper-data release from an optional
fresh raw-run evidence release. The manuscript tables and
`results/planB/planB_results.json` are the canonical reference; executable
runs must report their protocol and compare against that reference rather than
silently replacing it. A raw archive distributed as new run-level evidence
must pass `python tools/validate_reproducibility.py`.

Each released experiment directory must contain:

- `raw_runs.csv`: one row for every `(arm, problem, run)`;
- `summary.csv` and `statistics.json`, generated from `raw_runs.csv`;
- `config_resolved.yaml`: the configuration actually used;
- `manifest.json`: command line, Python/runtime versions, platform, budget,
  seed policy, and source commit;
- `report.md`: an automatically generated report that does not replace the
  raw data.

The validator rejects aggregate-only reconstructions and any archive marked as
synthetic or synthesized. The canonical aggregate reference is intentionally
kept separate from raw-run archives; `results/planB_refactored` is an
execution-output directory and is not the frozen paper-data source.

The frozen aggregate reference is author-confirmed, but its generating source
and original run archive are not present in the inspected published history.
This repository provides non-rerun checks for schema, declared matrix,
metadata, and SHA-256 identity. These checks do not verify its original host,
date, score mapping, or statistical-field definitions. A new full matrix is
not required solely because the code and release documentation are being
prepared; it is required only when publishing new raw-run evidence or claiming
that a changed implementation has regenerated the reported aggregates.

## Main-paper protocol

An offline Git bundle and per-file manifest now preserve the first published
code, original manuscript package and reviewed package. All three snapshots
and their four reachable commits have been restored and verified. This is
recovery of existing published bytes, not recovery of unpublished performance
runs or their missing definitions. See [recovery/README.md](recovery/README.md)
for the scope, checksums, restore commands and read-only legacy scanner.

- 30 independent runs per algorithm/problem pair;
- For the CEC comparison this is $22 \times 9 \times 30 = 5{,}940$ raw
  objective runs; if the six application scales are included for all nine arms,
  the complete matrix is $28 \times 9 \times 30 = 7{,}560$ runs.
- population size 100;
- 50,000 objective-function evaluations as a cap, including initialization;
- seed for run `r`: `42 + 100*r`, unless the manifest declares another policy;
- fresh knowledge graph for every independent run;
- actual FE count recorded by the optimizer, not inferred from history length;
- LLM API hard cap of 50 calls per run across all call types;
- PPO receives the 12-D state concatenated with a one-hot five-strategy LLM
  guidance vector;
- no API key, unredacted response cache, or private prompt content in Git.

The no-LLM smoke mode validates code paths and archive structure. It is not a
replacement for the LLM-enabled runs used by claims about semantic guidance.
An archived WSN-Small check contains 18 genuine new trials at 500 FEs, with
source commit/tree, raw rows, recomputable summaries and measured FE histories.
See [the provenance audit](paper/eswa/HISTORICAL_PROVENANCE_AUDIT.md) for the
verified released score/field contracts and the missing historical inputs.
The full-matrix gate rejects this reduced archive as expected.

## Verification commands

1. Verify the frozen paper reference without rerunning experiments:
   `python tools/verify_paper_reference.py`
   Verify the saved provenance/measurement audit:
   `python tools/audit_paper_provenance.py --check`
   Require historical completeness (currently exits 2 for missing inputs):
   `python tools/audit_paper_provenance.py --check --require-complete`
2. Run a bounded no-LLM smoke test:
   `python experiments/run_planB_experiments.py --mode quick --runs 1 --max-fes 500 --no-llm`
3. For a distributed raw archive, require the complete matrix and actual LLM
   evidence:
   `python tools/validate_reproducibility.py --results results/planB_runs/<timestamped-run> --expected-runs 30 --expected-fes 50000 --paper-matrix --require-llm`

## Baseline disclosure

`baselines/llamea.py` is an in-repository LLaMEA-inspired adaptive-operator
proxy. It is not the official LLaMEA implementation. Results using it must be
labelled `LLaMEA-proxy`; an official comparison requires the official code,
license-compatible redistribution or a documented external dependency, and a
fresh rerun.

## Active recovery-only scope

After the author reported loss of original materials through hard-disk failure,
the active work is preservation and evidence review without new experiments.
The 25-claim review in `paper/eswa/RECOVERY_ONLY_EVIDENCE_REVIEW.md` limits
interpretation of the current manuscript. The earlier new-experiment candidate
plan is paused. Neither document repair nor recompiled PDFs certify complete
historical replay, raw-run statistics, score mapping or journal readiness.
