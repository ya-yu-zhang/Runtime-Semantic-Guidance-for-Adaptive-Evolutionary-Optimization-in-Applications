# ESWA manuscript source package

This directory contains the public source package for the manuscript
“Runtime Semantic Guidance for Adaptive Evolutionary Optimization in UAV and
Wireless Sensor Network Applications” and its supplementary material.

## Included

- `SLIM_SACCCA_ESWA.tex`: main manuscript source;
- `SLIM_SACCCA_ESWA_sm.tex`: supplementary-material source;
- `references.bib` and the bundled Elsevier CAS class/style files;
- figures used by the two TeX documents;
- `ESWA_Highlights.txt` and the submission/reproducibility checklist.

The public source keeps the author names and affiliations needed to identify
the manuscript, but omits direct email addresses and ORCID identifiers. The
final private submission package must supply and verify the complete editorial metadata.

## Build order

From the repository root, first synchronize the tables and, when architecture
interfaces have changed, regenerate the vector diagrams:

```text
python tools/sync_paper_results.py
python tools/sync_paper_results.py --check
python tools/generate_architecture_figures.py
```

The generator retains all reference values. It computes descriptive ranks,
function-block Friedman/Nemenyi summaries and per-instance removal indices;
it never reconstructs raw runs or trajectories. See `RESULTS_ALIGNMENT.md`
for the historical result/release-implementation mapping and pending original
score definitions.

The automated build checks the generated tables and compiles the supplement
before the main manuscript, including bibliography and reference passes:

```text
python tools/build_eswa.py
```

With a complete TeX installation, a manual sequence from this directory is:

```text
pdflatex SLIM_SACCCA_ESWA_sm.tex
bibtex SLIM_SACCCA_ESWA_sm
pdflatex SLIM_SACCCA_ESWA_sm.tex
pdflatex SLIM_SACCCA_ESWA_sm.tex

pdflatex SLIM_SACCCA_ESWA.tex
bibtex SLIM_SACCCA_ESWA
pdflatex SLIM_SACCCA_ESWA.tex
pdflatex SLIM_SACCCA_ESWA.tex
```

The repository-level code, configuration, tests, and frozen reference-data
digest remain the authoritative reproducibility materials. This directory is
the manuscript source and does not contain generated auxiliary files,
submission correspondence, API keys, or raw private run archives.

It now includes a public, measured release-code verification archive under
`verification/wsn_small_500fe/` and machine-readable evidence in `provenance/`.
These 18 already archived bounded no-LLM trials are separate from the historical experiment
matrix. [HISTORICAL_PROVENANCE_AUDIT.md](HISTORICAL_PROVENANCE_AUDIT.md) records
exact source formulas, field contracts and missing historical records.
Run `python tools/audit_paper_provenance.py --check` from the repository root
to check the saved audit and recompute that archive's summaries/FE checks.

The `generated/` directory is committed so the TeX package builds without
running Python. New execution archives contain measured convergence axes in
`convergence.jsonl` and objective definitions in `objective_definitions.jsonl`.
New v2 code-path checks are separate from the retained historical results.

## Active recovery-only revision

The author reports irrecoverable loss of original materials after hard-disk
failure and requested the maximum work possible without new experiments.
[RECOVERY_ONLY_REVIEW_ZH.md](RECOVERY_ONLY_REVIEW_ZH.md) provides the Chinese review summary.
[RECOVERY_ONLY_EVIDENCE_REVIEW.md](RECOVERY_ONLY_EVIDENCE_REVIEW.md) reviews
25 claims and maps their surviving evidence. Main/supplement sources explicitly
distinguish verified release interfaces, derivations from historical aggregates,
unverified historical reports and conditional theory. Existing bounded checks
remain separate. The previous new-experiment plan is paused. No synthetic trial
record, score mapping, curve or log fills the lost provenance.

The package remains an author-review draft; no submission-readiness or complete
historical replay certification is made. The revised PDFs have been rebuilt and visually checked against the source manifest.
See [RECOVERY_DOCUMENT_QA.md](RECOVERY_DOCUMENT_QA.md) for the exact CI run, hashes,
font/reference checks and residual template warnings; the build logs are retained.
