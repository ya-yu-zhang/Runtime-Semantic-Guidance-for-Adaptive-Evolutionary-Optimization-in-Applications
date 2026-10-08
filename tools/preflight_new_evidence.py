"""Read-only launch checks. This tool performs no experiments or provider calls."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess

REFERENCE_SHA256 = "ef13c5f1b8fa43b6bc750c1572439258cf0911c4c89ee9a5a53ca2d846c3b894"


def preflight(root: Path, expected_commit: str) -> dict:
    blockers = []
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args],
                                       text=True, stderr=subprocess.PIPE).strip()
    commit, tree, dirty = None, None, None
    try:
        commit, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
        dirty = bool(git("status", "--porcelain"))
        if commit != expected_commit:
            blockers.append("source_commit_does_not_match_requested_commit")
        if dirty:
            blockers.append("source_tree_is_dirty")
    except (OSError, subprocess.CalledProcessError):
        blockers.append("source_git_identity_unavailable")
    reference = root / "results/planB/planB_results.json"
    digest = hashlib.sha256(reference.read_bytes()).hexdigest() if reference.is_file() else None
    if digest != REFERENCE_SHA256:
        blockers.append("frozen_reference_missing_or_changed")
    packages = {}
    for line in (root / "requirements_locked.txt").read_text().splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s]+)", line.strip())
        if not match:
            continue
        name, expected = match.groups()
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        packages[name] = {"expected": expected, "installed": installed}
        if installed != expected:
            blockers.append("dependency_not_locked:" + name)
    if platform.python_version_tuple()[:2] != ("3", "12"):
        blockers.append("python_is_not_3.12")
    # Report presence only. Never include key values, partial keys or request headers.
    credential_present = bool(os.environ.get("OPENROUTER_API_KEY"))
    if not credential_present:
        blockers.append("openrouter_credential_not_configured")
    return {"evidence_role": "new_experiment_preflight", "historical_reference_regenerated": False,
            "experiments_executed": 0, "provider_requests": 0,
            "source_commit": commit, "source_tree": tree, "source_dirty": dirty,
            "expected_source_commit": expected_commit, "reference_sha256": digest,
            "python": platform.python_version(), "platform": platform.platform(),
            "provider_credential_present": credential_present, "packages": packages,
            "blockers": blockers, "environment_ready_for_pilot": not blockers,
            "full_study_ready": False,
            "remaining_study_gates": ["review_and_pin_final_protocol_and_source",
                                      "implement_and_test_explicit_control_arms",
                                      "pilot_validate_actual_semantic_use_and_archive_accounting",
                                      "record_measured_runtime_and_provider_cost_projection"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path,
                        default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--expected-source-commit", required=True)
    args = parser.parse_args()
    report = preflight(args.source_root.resolve(), args.expected_source_commit)
    print(json.dumps(report, indent=2))
    return 0 if report["environment_ready_for_pilot"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
