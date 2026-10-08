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
