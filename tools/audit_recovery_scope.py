"""Audit recovery-only reporting without running optimizers or calling providers."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "paper/eswa"
BASELINE = PACKAGE / "recovery_integrity_baseline.json"


def table_digest(text):
    bodies = re.findall(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", text, re.S)
    return hashlib.sha256(json.dumps(bodies, ensure_ascii=False).encode()).hexdigest()


def audit(root=ROOT):
    package = root / "paper/eswa"
    baseline = json.loads((package / "recovery_integrity_baseline.json").read_text())
    review = json.loads((package / "recovery_claim_review.json").read_text())
    errors, hashes = [], {}
    for path, expected in baseline["immutable_file_sha256"].items():
        file = root / path
        digest = hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None
        hashes[path] = digest
        if digest != expected:
            errors.append("Preserved file mismatch: " + path)
    for path, expected in baseline["table_body_sha256"].items():
        file = root / path
        if not file.is_file() or table_digest(file.read_text()) != expected:
            errors.append("Historical table bodies changed: " + path)
    main = (package / "SLIM_SACCCA_ESWA.tex").read_text()
    sm = (package / "SLIM_SACCCA_ESWA_sm.tex").read_text()
    banned = ("SLIM-SACCCA achieves fastest convergence", "confirms robust performance",
              "The frozen manuscript aggregates were generated on the designated execution host",
              "maintained as preregistered follow-up", "mode using only RL+SACCCA",
              "SLIM-SACCCA exhibits consistently stable performance")
    for phrase in banned:
        if phrase in main or phrase in sm:
            errors.append("Unsupported reporting assertion: " + phrase)
    if "Evidence Scope and Recovery Limits" not in main or "no new optimization experiment" not in sm.lower():
        errors.append("Recovery-only evidence disclosure missing")
    highlights = [x for x in (package / "ESWA_Highlights.txt").read_text().splitlines() if x]
    if not 3 <= len(highlights) <= 5 or any(len(x) > 85 for x in highlights):
        errors.append("Highlights length/count contract violated")
    if any(r"\item " + x not in main for x in highlights):
        errors.append("TeX highlights do not match plain-text highlights")
    claims = review["reviewed_claims"]
    if len(claims) != 25 or len({x["id"] for x in claims}) != 25:
        errors.append("Claim inventory incomplete or duplicated")
    for claim in claims:
        if not (root / claim["source"]).is_file():
            errors.append("Claim source missing: " + claim["id"])
    protocol = json.loads((package / "new_experiments/protocol_candidate.json").read_text())
    if protocol.get("status") != "paused_under_recovery_only_scope":
        errors.append("Previous experiment plan is not paused")
    for path in ("paper/eswa/SLIM_SACCCA_ESWA.tex", "paper/eswa/SLIM_SACCCA_ESWA_sm.tex",
                 "paper/eswa/recovery_claim_review.json", "paper/eswa/ESWA_Highlights.txt",
                 "paper/eswa/new_experiments/protocol_candidate.json"):
        hashes[path] = hashlib.sha256((root / path).read_bytes()).hexdigest()
    return {"schema_version": 1, "active_scope": "recovery_only_no_new_experiments",
            "claims_reviewed": len(claims),
            "evidence_status_counts": dict(sorted(Counter(x["evidence_status"] for x in claims).items())),
            "input_sha256": hashes, "historical_raw_runs_recovered": False,
            "complete_historical_replay_certified": False,
            "integrity_and_reporting_checks_pass": not errors, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the committed audit for freshness")
    args = parser.parse_args()
    report = audit()
    output = PACKAGE / "recovery_scope_audit.json"
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not output.is_file() or output.read_text() != text:
            print("Recovery-scope audit is stale; regenerate it without experiments.")
            return 1
    else:
        output.write_text(text)
    print(json.dumps({"claims_reviewed": report["claims_reviewed"],
                      "checks_pass": not report["errors"], "errors": report["errors"]}))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
