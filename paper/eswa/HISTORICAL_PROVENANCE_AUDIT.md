# Historical provenance and measured release verification

This audit preserves the author-confirmed outcomes. It establishes what can
be verified from the published repository and what still needs its original
generating record. A new code check cannot recover a historical score scale.

## Repository evidence

The inspected main head is `cd49b4c3411721ef93770f6200266d412703d4de`.
Its history has two commits: the root code release
`1a2a6c6d37c667bfbdce70ef3aa73323614baa73` and the manuscript-package commit.
There is no parent before that code release. The published main tree contains
183 files; its only file under `results/` is the aggregate reference. No tags,
releases, or GitHub Actions runs were present at the initial provenance audit,
before the read-only recovery-backup workflow was added.
The two JSON files in `experiments/templates/` are examples, not run records.

The initial and current reference Git blob is
`52be97b61c60aefffb879a334fbd7b5035f7c23e` (47,508 bytes), SHA-256
`ef13c5f1b8fa43b6bc750c1572439258cf0911c4c89ee9a5a53ca2d846c3b894`.
The audit does not establish whether records exist on an author's other host,
in private archives, or in another repository. Those locations were not accessed.

Machine-readable scope and findings:
[repository_scope.json](provenance/repository_scope.json) and
[historical_provenance.json](provenance/historical_provenance.json).
`experiments/rebuild_planB_refactored.py` synthesizes samples and convergence
curves from aggregates; its outputs cannot fill this provenance gap.

## Verified released WSN definition

For the default weights, the minimization score is

\[
J=-(10C+15K+3B+5U+25R)+2\sum_{i<j}\mathbf{1}[\|x_i-x_j\|<10].
\]

| Term | Executable definition |
|---|---|
| C | Fraction of fixed area sample points covered by at least one sensor |
| K | Fraction of alive nodes in the connected component of the node nearest the base station; a direct base-station radio link is not checked |
| B | `min(calculate_energy_balance()/100, 1)`; fresh equal-energy nodes return 1 |
| U | `clip(1-abs(mean_nearest_distance-ideal_spacing)/ideal_spacing, 0, 1)`, where `ideal_spacing=sqrt(area/node_count)` |
| R | Priority-weighted covered fraction of fixed sample points in risk-zone disks; high priority has weight 1 and other priorities 0.5 |
| Penalty | Two units for each unordered node pair closer than 10 m |

These five benefits lie in `[0,1]` for the released initialized instances;
the penalty is nonnegative. Therefore `J >= -58`. Coverage uses 500 area points
and 50 points per risk zone, with the paired trial seed (42 or 142 in this
archive). Candidates are copied and
projected to area bounds. The archived Small instance has 30 nodes, dimension
60, a 1,000 m square, and effective sensing/communication ranges of 45/80 m
after terrain/vegetation adjustments. Its complete objective definition is
recorded for every trial in the archive.

Source: `wsn/wsn_optimizer.py`, `wsn/network_model.py`, and the objective
definitions at verified commit `63023b9db6357e1a2e2c1bd360321c18fa3a8e80`.
The initial code release also has normalized benefits and the same weights;
it uses random coverage samples, unlike the revised fixed-instance evaluator.
Neither published definition supplies a mapping to historical scores near
`-550` to `-992`. A multiplier cannot be inferred from those values alone.
The historical mapping remains explicitly null.

## Verified released summary contract

One observation is the final best objective value of one independent run.
For minimization, mean is the arithmetic mean, best is the minimum, worst is
the maximum, and SD uses `ddof=1`. These fields share the objective's units.
`experiments/unified_runner.py:run_benchmark_suite` and
`utils/result_manager.py` use sample SD. Some paths in
`experiments/verify_paper_claims.py` use population SD (`ddof=0`), so there is
no basis for assigning one convention to all historical exports.

`write_raw_archive` computes sample SD from recorded per-run values for
`n>1`; for `n=1` its zero is a placeholder, not an estimate of variability.
The new verification uses two runs per arm and has directly recomputable SDs.
The historical reference's field units and aggregation levels remain unknown.

The audit checks a conditional hypothesis: all four historical fields describe
the same 30 observations and reporting scale, with best/worst as observed
extrema. Under that hypothesis, necessary variance bounds are

\[
\frac{(a-m)^2+(b-m)^2+((a-m)+(b-m))^2/(n-2)}{n-d}
\le s_d^2 \le \frac{n(m-a)(b-m)}{n-d},
\]

where `a=best`, `b=worst`, `m=mean`, `n=30`, and `d` is 0 or 1. The lower
bound follows by fixing both extrema and distributing the remaining residual
sum equally; the upper bound follows from every observation lying in `[a,b]`.
Of 252 main comparison rows, 80 violate a necessary bound under both SD
conventions. This is a diagnostic of that proposed common-sample contract;
it does not change the author-confirmed values or establish their actual
generating definitions. Per-row checks and tolerance are available in the
generated audit. Passing these necessary bounds alone also does not prove a
valid original sample exists.

## Genuine new verification records

The archive at [verification/wsn_small_500fe](verification/wsn_small_500fe)
contains 18 measured trials: nine arms, seeds 42 and 142, population 100,
WSN-Small only, LLM disabled, and a 500-FE cap. Every trial used 500 FEs;
there were zero provider request attempts. This checks code execution and
accounting, not the semantic-guidance performance claim or the original
7,560-run, 50,000-FE reporting matrix. No significance or ranking claim is
made from these two runs.

The optimizer checkout was clean at execution and had exact commit
`63023b9db6357e1a2e2c1bd360321c18fa3a8e80`, tree
`b2e39eefbe9fad924b6fea7c6f482761dd0fe1b7`. The external verification driver
is hashed in the manifest. Configurations, installed package versions, actual
command/timestamp, objective definitions, raw outputs and measured FE traces
are retained. SHA-256 hashes of all eight archive files are in the audit.
The manifest's `paper_protocol` describes the reference target; its `budget`
and `verification_condition` describe the actual reduced execution.

Reproduction with that source checked out cleanly into `../verification-source`:

```sh
mkdir -p ../verification-temp
TMPDIR="$(cd ../verification-temp && pwd)" python tools/run_release_verification.py \
  --source-root ../verification-source \
  --expected-source-commit 63023b9db6357e1a2e2c1bd360321c18fa3a8e80 \
  --runs 2 --max-fes 500
```

Validation:

```sh
python tools/verify_paper_reference.py
python tools/audit_paper_provenance.py --check
python tools/validate_reproducibility.py \
  --results paper/eswa/verification/wsn_small_500fe \
  --expected-runs 2 --expected-fes 500
```

The full paper-matrix/LLM gate rejects this archive as expected. Running
`python tools/audit_paper_provenance.py --check --require-complete` exits 2
while the original generating record is absent. Successful integrity checks
must not be interpreted as historical-replay certification.

## Inputs needed to close historical correspondence

The recovery investigation subsequently restored all three published snapshots
and their complete four-commit Git history, including the original large PDF.
An offline clone and exact per-file Git/SHA-256 checks passed. The recovery
workflow archives existing bytes and does not execute experiment code.
See [the recovery record](../../recovery/README.md). These backups preserve
published material; they do not resolve the missing original inputs below.

Provide the original WSN scoring code and any score transformation; the export
code defining historical mean/SD/best/worst, units and aggregation; and the
original run archive with seeds, resolved configuration, source version and
environment/date logs. Auxiliary sensitivity/CMA-ES-P reports, cost logs and
solution/FE histories also require their original records. An attached archive
or a specific repository/storage link is sufficient to continue the recovery.
Until these inputs exist, historical correspondence remains open and the PR
remains a review draft. The absence of records is not repaired by relabelling
new runs or creating plausible synthetic samples.

## Chosen new-evidence route (2026-10-08)

The author chose explicitly new experiments to support the primary empirical
conclusions. The candidate matrix, controls, disclosure and launch gates are in
[new_experiments/NEW_EVIDENCE_PROTOCOL.md](new_experiments/NEW_EVIDENCE_PROTOCOL.md).
No new performance run has yet been executed. The saved preflight is blocked by
the local verification checkout, locked dependencies and provider access. A
successful new study will not turn missing historical records into recovered
records or resolve the historical completeness flag.

## Recovery-only scope update (2026-10-08)

The author reports that hard-disk failure permanently lost original experiment
materials and requested continued work without new experiments. No further
request for the lost directory is made. The prior new-experiment route is paused,
not completed or deleted. The 25-claim review and revised manuscript retain
all historical numeric cells, disclose the loss and narrow unsupported
convergence, robustness, causal and replay assertions. See
[RECOVERY_ONLY_EVIDENCE_REVIEW.md](RECOVERY_ONLY_EVIDENCE_REVIEW.md).
