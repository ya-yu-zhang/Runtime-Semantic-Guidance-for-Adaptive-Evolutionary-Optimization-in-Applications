# Core-claim revision document validation (2026-10-09)

Latest manuscript source: `f3ce92fad9713ca16df84ddd09db4b35324a2d45`.
Successful [document-only CI run 37872687670](https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications/actions/runs/37872687670) produced artifact `11591140697`.
ZIP SHA-256 `7fddbe697e321314f19f4ffc2d1de80aeb5620699e2892242c27032c3d982118` matches GitHub's artifact digest.
Source TeX and every PDF/log/bibliography output match `recovery_document_build.json`.
The checked-in PDFs and compilation records now correspond to this source.

Main: **33 physical pages**, including one highlights page and 32 numbered pages; **38 bibliography entries**.
Supplement: **7 pages**, with references supplied in the main document.
References resolve and all listed fonts are embedded outline fonts, with no Type 3.
No optimizer or provider was invoked.

All 40 pages were rendered and inspected in overview sheets. Main physical pages 2, 3, 4, 18 and 19, covering the revised abstract, contributions, conclusion and their continuations, were inspected at full size.
No clipping, overlap or missing text was observed in those sections; the dense historical result panels and long appendices retain their existing layout.
Compilation warnings remain in the exact logs; successful compilation is not described as warning-free.
Detailed results are in `CORE_CLAIMS_DOCUMENT_QA.json` and `CORE_CLAIMS_VALIDATION.json`.
The scientific review is `CORE_CLAIMS_FINAL_REVIEW_ZH.md`; author approval and submission readiness remain unconfirmed.

## Previous validation record

The 2026-10-08 review below describes the earlier inputs and outputs preserved at
[commit 4b2ea919](https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications/commit/4b2ea9193a13c1ced18ed16b0b4646610e2ac51d).
Its build identifiers and file descriptions are historical; current checked-in PDFs/logs use the source and CI run above.

# Recovery-only document validation (2026-10-08)

Document source commit: `07ab72a94e571349d041dc1d2fb6d9a8b98ba10b`.
Successful [document-only CI run](https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications/actions/runs/37745407698) and artifact `11535830727` pin the build inputs and outputs. `recovery_document_build.json` is the exact CI manifest. `recovery_document_qa.json` records the downloaded ZIP digest, source tree, output hashes and local inspection results. Checked-in TeX bytes match the build manifest; this validation does not execute optimizers or providers.

| Document | Physical pages | Bibliography entries | Fonts | References |
|---|---:|---:|---|---|
| Main | 33 (one highlights page + 32 numbered pages) | 38 | Embedded outline fonts; no Type 3 | Resolved |
| Supplement | 7 | 0; references supplied in main | Embedded outline fonts; no Type 3 | Resolved |

All 40 pages were rendered with PyMuPDF and reviewed in overview sheets. Title/abstract, evidence disclosure, tables, declarations, appendix, diagrams and retained empirical figures remain within the page. Mathematical-symbol pages were also inspected at full size: epsilon, tau, inequalities, probability bounds and infinities render correctly after disabling the incompatible Latin Modern math override. The empty supplementary bibliography has been removed. Text/page counts match the immediately preceding font-review build.

Exact `.log`, main `.bbl` and font-list outputs are retained under `recovery_build_logs/`. Logs still report CAS title-box/empty-anchor warnings, optional float-position warnings, PDF-bookmark math sanitization and a float-only page. Shell escape is disabled, as intended. The title-box warning was visually checked; no clipped title or body was observed. These residual template warnings are retained, not described as a warning-free build. Dense CEC panels and long appendices retain the existing review layout; final editorial preview and private metadata are author tasks.

The frozen aggregate SHA-256, historical table-body fingerprints and original figure hashes still pass the separate preservation gate. Document validation does not recover original trial records or certify historical experimental conclusions. The previous 156-pass/1-skip log is preserved; this revision's 11 focused tests are a separate validation record.
