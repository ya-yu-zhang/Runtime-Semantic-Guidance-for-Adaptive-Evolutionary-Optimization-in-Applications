# ESWA submission checklist

This checklist is for the ESWA submission package. The manuscript and frozen
paper dataset are treated as the reporting baseline; executable-code checks
and optional fresh raw archives are tracked separately.

## Journal fit and manuscript package

- [x] Scope is framed around an intelligent system with UAV and wireless sensor network applications.
- [x] The main manuscript uses the Elsevier CAS single-column class.
- [x] The title, abstract, keywords, highlights, declarations, and references are in the ESWA package.
- [x] Separate editable highlights files are present: `ESWA_Highlights.txt` and `ESWA_Highlights.docx`.
- [x] A separate supplementary-materials manuscript is present.
- [x] The cover letter names Expert Systems with Applications and states originality and exclusivity.
- [ ] Confirm the current Editorial Manager article type and upload category at submission time.

## Author and declaration checks

- [x] All six authors and affiliations are listed in the CAS front matter.
- [x] A corresponding author and email address are identified.
- [x] Funding and competing-interest statements are included.
- [x] Data availability and code availability statements are included.
- [x] CRediT contributions are included.
- [x] Generative-AI use in the writing process is disclosed.
- [ ] Confirm every author has approved the final files and author order.
- [ ] Confirm ORCID identifiers and institutional postal addresses in Editorial Manager.

## Reproducibility and experiment evidence

- [x] Python regression suite passes after the submission-critical fixes.
- [x] The MA-DQN observation now matches the declared 12-dimensional input.
- [x] Successful knowledge-graph pattern extraction is reachable.
- [x] The rule-based ablation cannot inherit ambient API credentials.
- [x] All baseline objective evaluations use the shared function-evaluation counter.
- [x] The baseline factory caps fixed-population iterations so initialization is included in the FE cap.
- [x] Raw archives are checked by `tools/validate_reproducibility.py`; synthesized aggregate reconstructions are rejected.
- [x] The frozen manuscript reference dataset is verified by `tools/verify_paper_reference.py` and its digest is recorded by new run manifests.
- [x] The runner records per-run LLM availability, successful calls, token counts, parsing outcomes, and cost metadata without storing prompts or secrets.
- [x] The integrated RL and SACCCA paths share one hard FE cap; the 2,000-FE smoke matrix records exactly 2,000 FEs for all 12 arms.
- [x] Confirm the frozen paper matrix scope explicitly: 5,940 CEC runs (22 functions × 9 arms × 30 runs), plus 1,620 application runs if all six application scales use all nine arms.
- [ ] Distribute a fresh raw per-run archive, configurations, environment information, and commit hash if the journal or repository release requires run-level evidence.
- [ ] Recompute every table, p-value, effect size, rank, and figure from the archived raw results.
- [ ] Add completed results for the rule-based replacement, RL-only comparison, and KG-reset protocol before claiming those conclusions.
- [ ] Replace any “upon acceptance” wording if the repository is already public at submission.
- [ ] Publish the exact repository release tag and verify that the canonical URL resolves before submission.

## Final upload audit

- [x] Compile main manuscript and supplementary materials with the CAS template; the current local build produces a 29-page main manuscript and a 6-page supplement.
- [ ] Check all figures at publication resolution and confirm editable tables/equations.
- [x] Check that every cited reference appears in the bibliography and vice versa; all 39 cited keys resolve against `references.bib`.
- [x] Check that no old Springer, Applied Intelligence, MDPI, or anonymous-author files are uploaded accidentally.
- [ ] Upload source files, manuscript PDF, highlights, figures, supplementary material, and cover letter as separate items.
- [ ] Review the generated PDF and the Editorial Manager preview before final approval.

## Local validation note

The submission source passes the static CAS-front-matter checks and the Python
regression suite. A full local MiKTeX build completed successfully: the main
manuscript has 29 pages and the supplementary material has 6 pages. The final
logs contain no missing-file, fatal-error, or undefined-reference messages.
The remaining CAS warnings concern title-box spacing and duplicate PDF anchor
names introduced by the external supplementary-document labels; visual checks
show no clipped text or unreadable figures.

## Current ESWA format audit

- [x] The CAS single-column class and front matter are suitable for the Elsevier submission workflow.
- [x] The abstract is standalone and defines the benchmark-suite name.
- [x] The manuscript has six keywords, within the current maximum of six.
- [x] The supplementary manuscript contains supporting analyses only; uncompleted comparison protocols remain in the repository.
- [x] Submitted figure PDFs are below 10 MB, and tables and equations remain editable LaTeX source.

## Reference-data and code gate

The manuscript tables are tied to the frozen reference dataset. The local
`python tools/verify_paper_reference.py` check passes with the recorded SHA-256
digest. The available `results/planB_runs` folders are one-run smoke/diagnostic
archives rather than the 30-run paper matrix; they must not be labelled as
paper evidence. If a fresh raw archive is distributed, it must additionally
pass `tools/validate_reproducibility.py` with `--paper-matrix`; a reduced
no-LLM smoke run must never be labelled as the paper's LLM-enabled evidence.
