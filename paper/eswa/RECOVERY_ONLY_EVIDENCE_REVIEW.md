# Recovery-only evidence review (2026-10-08)

The author reports permanent loss of original experiment materials after
hard-disk failure and requested all feasible recovery/review work without new
experiments. This review uses only surviving publication artifacts, the frozen
aggregate reference, release source and the already archived bounded code checks.
It is not an editorial acceptance assessment or a certification of historical
experimental correctness. No new optimization trial or provider call is performed.

## Evidence decisions

| ID | Claim | Surviving evidence status | Applied reporting decision |
|---|---|---|---|
| R01 | Published snapshots and four reachable commits | verified release integrity | Retain exact archives; no claim of restored unpublished runs |
| R02 | Event-triggered orchestration and request-attempt cap | source defined release | Describe released interfaces; historical calls unknown |
| R03 | Hierarchical state/action interfaces and updates | source defined release | Retain architecture; remove assumed semantic benefit |
| R04 | Within-run SAKR memory | source defined release | Describe temporal association; no causal identification |
| R05 | Post-run CLSD and fresh-case reset | source defined release | No same-run CLSD contribution |
| R06 | Box bounds, FE and request counters | conditional release property | Retain assumptions; no field-feasibility guarantee |
| R07 | Conditional epsilon reachability | conditional mathematical result | Retain proof; A3 is not established for finite released process |
| R08 | CEC smallest-mean counts and average ranks | recomputed from historical aggregates | Retain descriptive values; generating trials unavailable |
| R09 | Friedman/Nemenyi comparisons | recomputed from historical aggregates | Functions are blocks; no paired trial reconstruction |
| R10 | UAV historical means and std fields | preserved unverified historical report | Keep values; do not infer constraints or deployment validity |
| R11 | Historical WSN scores | preserved unverified historical report | Keep scale; no inferred multiplier or revised-code mapping |
| R12 | Released normalized WSN lower bound -58 | source defined release | Keep released formula separate from historical scale |
| R13 | 80/252 variance-bound diagnostic | conditional field contract diagnostic | Report conditional assumptions, not a verdict of wrong results |
| R14 | 76.7/59.1/51.0 removal indices | recomputed from historical aggregates | Keep ratios; historical interventions and pairing unverified |
| R15 | Isolated semantic, RL or memory benefits | unsupported by surviving evidence | Withdraw causal conclusions; controls unexecuted |
| R16 | LLM calls, USD cost, parsing and reduction | preserved unverified historical report | Retain reported fields; logs and denominators missing |
| R17 | Parameter sensitivity tables | preserved unverified historical report | Keep cells; withdraw optimality/robustness/tuning claims |
| R18 | CMA-ES-P comparison | preserved unverified historical report | Keep report; penalty source, selection and runs absent |
| R19 | Historical convergence plots | verified published artifact only | Preserve originals; no exact FE axis or fastest-convergence claim |
| R20 | UAV/WSN solution illustrations | verified published artifact only | Preserve figures; original coordinates/feasibility unavailable |
| R21 | Dimension-dependent runtime and scaling | unsupported by surviving evidence | Cross-suite confounding; no scalability conclusion |
| R22 | Historical environment, date, model, seeds and budget compliance | unrecoverable from current material | Record declarations as unverified; do not assign release environment retroactively |
| R23 | Superiority over official LLaMEA, AutoEP or OnDesign | unsupported by surviving evidence | Use proxy label and withdraw unmatched comparison claims |
| R24 | Existing 18 measured no-LLM WSN-Small checks | verified existing code check | 500 FEs, two seeds; no new experiment or semantic-performance evidence |
| R25 | 10,080-trial future candidate plan | paused unexecuted protocol | Preserve prior plan; no external preregistration or current execution |

The machine-readable inventory is `recovery_claim_review.json`; exact boundary
and preservation checks are in `recovery_scope_audit.json`. Source paths for every
claim are recorded in the inventory. `recovery_integrity_baseline.json` pins the
frozen JSON, original historical figure bytes and table-body fingerprints.

## What was changed

The abstract and C4 now describe evidence-preserving recovery rather than newly
validated performance. A dedicated evidence-scope section distinguishes archived
reports, release contracts and existing measured verification. Highlights no
longer assert application validation or available historical call manifests.
Historical sensitivity/CMA tables and curve captions are explicitly archival;
fastest-convergence, near-optimal parameter robustness and verified-host claims
are withdrawn. The no-LLM switch is not labelled a certified neutral RL-only arm.
Unexecuted candidate protocols are not described as externally preregistered.

All historical inline table cells, generated numerical table bodies, frozen JSON
and four original convergence/application illustrations are preserved. There is
no inferred WSN multiplier, synthesized raw sample, reconstructed solution or
invented request log. The manuscript's algorithms and theory describe released
interfaces and conditional assumptions, not the recovered origin of old results.

## Active scope and remaining limits

The earlier 10,080-trial candidate new-evidence plan is paused and preserved as
an earlier decision record. It is not required to finish this recovery-only
package. No original trial record, WSN scale mapping or historical export
contract has been recovered; their absence remains explicit in both manuscripts.
The conditional 80/252 variance diagnostic is not a finding that the author was
wrong and must not be used to change confirmed outcomes.

Under this scope, the defensible package is a released architecture with explicit
conditional properties, transparently retained historical reports, reproducible
aggregate-level calculations and a separate bounded code check. It does not
establish isolated semantic benefits, exact replay, deployed-system validity or
new performance of the revised implementation. Whether that scope meets the target
journal's expectations requires author/editorial judgment; no readiness promise
is made by successful file restoration or PDF compilation.

Remaining author tasks are scientific approval of this narrowed scope, review of
all declarations/contributions, private cover letter/highlights/contact metadata,
and final submission-system checks. We will not repeatedly request permanently
lost materials or reopen completed snapshot recovery.

## Validation

Run `python tools/audit_recovery_scope.py --check`, the frozen-reference check,
the existing historical-provenance freshness check and generated-table freshness
check. These perform reporting/integrity calculations, not experiments. The
local TeX executable lacks its format and package data, so the document-only CI
workflow supplies a complete pinned TeXLive year and saves exact PDFs, logs and
source hashes. The rebuilt 33-page main and 7-page supplement passed reference/font checks and all-page visual review; see `RECOVERY_DOCUMENT_QA.md` for exact records and residual template warnings.

Eleven focused regression tests pass (three recovery-scope, four bundle-transport and four LLM-evidence-gate tests). The three recovery-scope tests check: preserved-reference corruption, historical numeric-cell changes and accidental resumption of the paused experiment plan are rejected. These are document/archive checks, not performance experiments or a rerun of the earlier full regression.

The PDF review also found incompatible math-font overrides in the CAS template. The revision keeps Latin Modern text without overriding the template's mathematical fonts, removes an empty supplementary bibliography and clarifies a residual component-complementarity statement. Mathematical statements and historical table cells are unchanged.
