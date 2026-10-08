# ESWA submission checklist

This is the review checklist for the public source package. Confirmed numerical
results are retained; executable corrections are versioned separately as
`eswa-alignment-v2`. This checklist does not certify a journal submission or
full replay of the historical runs.

## Source and reporting package

- [x] Main and supplementary manuscripts use the bundled Elsevier CAS template.
- [x] Six author names and affiliations, title, abstract, keywords, plain-text
      highlights, declarations, and bibliography are present.
- [x] Main CEC/UAV/WSN tables are generated directly from the frozen aggregate file.
- [x] Descriptive ranks and function-block Friedman/Nemenyi summaries use the
      unrounded reported means; best-mean counts are not significance tests.
- [x] Actual learning interfaces, training schedules, memory decay, request
      accounting, and post-run CLSD scope are described consistently.
- [x] Architecture diagrams are regenerated from the implementation interfaces;
      original performance figures are retained as historical artifacts.
- [x] Writing-assistance disclosure includes this revision's code review,
      statistical-reporting scripts, and implementation diagrams.
- [ ] Check the private cover letter and editable highlights before upload.
      They are not included in the public package and were not audited here.
- [ ] Restore private corresponding-author contact details and ORCIDs in the
      submission copy; the public source intentionally omits them.
- [ ] Obtain every author's approval of the final content, contributions,
      declarations, and author order.
- [ ] Confirm current journal article type and upload requirements at submission.

## Reference preservation and implementation checks

- [x] `results/planB/planB_results.json` is unchanged byte-for-byte.
- [x] `python tools/verify_paper_reference.py` verifies the retained matrix and
      SHA-256 `ef13c5f1b8fa43b6bc750c1572439258cf0911c4c89ee9a5a53ca2d846c3b894`.
- [x] `python tools/sync_paper_results.py --check` detects stale tables,
      summary statistics, and the actual request-wrapper source listing.
- [x] Preserved handoff full-regression log (previous run): **156 passed, 1 skipped**. The skipped
      check concerns the private editable-highlights DOCX, not a code failure.
- [x] Behavioral checks cover unclipped stagnation triggers, admission-aware
      milestones, normalized diversity, matching state-memory encoding,
      repeatable WSN scoring, trial seeds, FE-limited landscape probes, and
      shrinking-population/partial-generation FE caps.
- [x] New raw archives include objective definitions and measured convergence
      FE axes rather than interpolated or reconstructed trajectories.
- [x] New manifests distinguish revised execution from historical aggregates;
      diagnostic runs are not relabelled as the original paper experiments.
- [x] Published main history/tree, tags, releases and Actions were checked for
      original records; scope and absence are recorded without claiming to
      inspect private author hosts.
- [x] Exact released WSN terms and summary-field definitions have source
      references; their unverified historical correspondence remains explicit.
- [x] An 18-trial WSN-Small archive (nine arms, two seeds, 500 FEs, no LLM)
      has verified source commit/tree, objective definitions and measured FE
      traces. Archive accounting passes; the full paper-matrix gate rejects it.
- [x] A generated provenance audit detects stale evidence and keeps historical
      completeness false; `--require-complete` fails while inputs are missing.
- [x] Record original WSN formula/source and reporting scale as unavailable;
      no score transformation is invented and no recovered mapping is claimed.
- [x] Record original statistical units, aggregation levels and SD convention
      as unavailable; no run-level statistical replay is certified.
- [x] Record original host/date, auxiliary sensitivity/CMA/cost-denominator
      and solution-coordinate archives as lost/unavailable.
- [x] Keep the already archived bounded trial records separate; no new full
      matrix is required or executed under the recovery-only instruction.
- [x] Withhold isolated causal conclusions because candidate controls remain
      unexecuted; retain the earlier plan as paused history.

See [HISTORICAL_PROVENANCE_AUDIT.md](HISTORICAL_PROVENANCE_AUDIT.md) for the
repository evidence, formulas, conditional field checks and measured archive.
See [RESULTS_ALIGNMENT.md](RESULTS_ALIGNMENT.md) for the exact historical-data
and revised-implementation correspondence. The declared reference matrix has
5,940 CEC runs and 1,620 application runs; this is the aggregate reporting scope,
not evidence that a complete raw archive has been regenerated locally.

## Build and final upload

- [x] Recover all three published snapshots and their four reachable commits
      into an offline Git bundle; verify original PDFs, every file's Git/SHA-256
      hash and a fresh offline restore. This does not recover unpublished runs.

- [x] Previous build: `python tools/build_eswa.py` builds the supplement before the main PDF,
      with bibliography and reference passes and no shell escape.
- [x] Previous build: the rebuilt PDFs have embedded outline fonts and resolved citations and
      cross-references. Bibliography: 42 cited entries, including four added
      primary references for related work and statistical methodology.
- [x] Previous build: title pages, algorithms, tables, figures, and pagination were visually
      inspected. Main PDF: 32 physical pages (including the highlights page);
      supplementary PDF: 7 pages. The CEC result panels use about 8-point type.
- [ ] Review the actual editorial-system preview before final submission.
- [ ] Upload the final source, PDFs, highlights, supplementary material,
      figures, and approved private cover letter in the requested categories.
- [ ] Identify the exact repository commit/release and test access through
      the availability link used in the submission.

Public code-path verification, unchanged historical outcomes, and author
submission approval are separate checks. The outstanding generating definitions
must remain visible until supported by their original records.

## Earlier new-evidence route — paused on 2026-10-08

- [x] Record the author's choice to support main empirical claims with explicitly
      new experiments; preserve the frozen historical aggregates.
- [x] Commit a candidate protocol, count/budget manifest and failed read-only
      preflight; distinguish plans from completed records.
- [x] Require successful, parsed LLM calls instead of treating failed HTTP
      attempts as successful semantic evidence. Focused gate tests pass.
- [ ] Obtain a clean pinned execution checkout and exact locked environment,
      with provider access configured outside Git.
- [ ] Implement/test explicit rule-guidance, neutral RL-only and within-run
      KG-reset controls plus applied-guidance and per-trial checkpoint records.
- [ ] Complete the pilot, record actual runtime/token costs and pin the final
      protocol/source before full execution.
- [ ] Execute/validate the 7,560-trial new main matrix and 2,520 planned control
      trials, or document a reviewed scope revision before execution.
- [ ] Base new main claims/tables/figures on accepted new raw evidence; keep
      historical material explicitly disclosed and distinct.

See [the new evidence protocol](new_experiments/NEW_EVIDENCE_PROTOCOL.md).

## Active recovery-only scope (2026-10-08)

- [x] Record original-material loss as an author report, not independently
      verified restoration of unavailable host data. Do not ask for lost records.
- [x] Classify 25 manuscript claims by surviving evidence and scope.
- [x] Preserve the frozen JSON and every inline numerical table body.
- [x] Preserve historical convergence/application figure bytes and verify them
      against the original published snapshot.
- [x] Revise abstract, contributions, highlights, evidence scope, captions,
      sensitivity/CMA reporting, reproducibility and conclusion disclosures.
- [x] Remove fastest-convergence, near-optimality, verified historical-host and
      externally-preregistered-study assertions unsupported by surviving records.
- [x] State that the no-LLM switch is not a certified neutral-guidance RL control.
- [x] Pause the earlier candidate experiment protocol; no new optimization run
      or provider call is included in this recovery-only revision.
- [ ] Approve the narrowed manuscript scope and final declarations with all authors.
- [ ] Check private editorial metadata and required submission documents.
- [ ] Confirm that the target journal accepts the final empirical scope; recovery
      integrity alone cannot establish editorial suitability.

See [the claim-by-claim review](RECOVERY_ONLY_EVIDENCE_REVIEW.md). Historical
record/mapping/export gaps remain unresolved; those boxes must not be checked
as recovered. The paused experiment matrix is not a requirement for completing
this recovery-only package.

- [x] Recovery-only revision: source-matched PDF build, reference/font checks and all-page visual review completed. Main: 33 physical pages; supplement: 7. See `RECOVERY_DOCUMENT_QA.md`. These document checks do not certify submission readiness.
