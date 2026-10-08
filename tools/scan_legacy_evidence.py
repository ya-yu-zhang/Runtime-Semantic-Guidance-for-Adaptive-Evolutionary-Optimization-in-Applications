"""Inventory explicitly supplied old directories without changing their files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import zipfile

SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__", "site-packages"}
TERMS = ("planb", "wsn", "ccca", "result", "experiment", "raw_run", "convergence",
         "manifest", "backup", "archive")
SUFFIXES = {".json", ".jsonl", ".csv", ".log", ".yaml", ".yml", ".py",
            ".ipynb", ".zip", ".bak"}


def classify(name, data):
    """Describe candidates; never certify their historical origin."""
    lowered = name.lower()
    if (any(term in lowered for term in ("pytest", "example", "template"))
            or "tests" in Path(name).parts):
        return "example_or_test_fixture"
    suffix = Path(name).suffix.lower()
    if suffix == ".json":
        try:
            value = json.loads(data)
        except (ValueError, UnicodeError):
            return "unparsed_candidate"
        def synthetic(node):
            if isinstance(node, dict):
                return (node.get("synthetic") is True or node.get("synthesized") is True
                        or any(synthetic(v) for v in node.values()))
            if isinstance(node, list):
                return any(synthetic(v) for v in node)
            return False
        if synthetic(value):
            return "marked_synthetic"
        if isinstance(value, dict):
            if value.get("raw_runs_generated") is False:
                return "derived_aggregate_report"
            if isinstance(value.get("run_results"), list):
                return "run_level_candidate"
            if any(key in value for key in ("cec2020", "cec2022", "cost_analysis")):
                return "aggregate_candidate"
            if "source_commit" in value or "seed_policy" in value:
                return "provenance_candidate"
    if suffix == ".csv":
        try:
            reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
            if {"run", "seed", "best_fitness"} <= set(reader.fieldnames or []):
                return "run_level_candidate"
        except (ValueError, UnicodeError):
            pass
    if suffix == ".py":
        if b"coverage_weight" in data or b"ddof" in data:
            return "score_or_summary_source_candidate"
        return "source_candidate"
    if suffix in {".jsonl", ".log"}:
        return "trace_or_log_candidate"
    return "unclassified_candidate"


def scan(roots, max_bytes=20 * 1024 * 1024, max_files=5000):
    report = {"historical_data_recovered": False, "requires_manual_provenance_review": True,
              "roots": [str(Path(p).resolve()) for p in roots], "files": [],
              "git_repositories": [], "skipped": [], "limit_reached": False}
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    def inspect(name, data, location):
        report["files"].append({"location": location, "bytes": len(data),
                                "sha256": hashlib.sha256(data).hexdigest(),
                                "classification": classify(name, data)})
    for selected in report["roots"]:
        root = Path(selected)
        if not root.is_dir():
            report["skipped"].append({"path": selected, "reason": "not_a_directory"})
            continue
        for directory, dirs, files in os.walk(root, followlinks=False):
            current = Path(directory)
            if ".git" in dirs or ".git" in files:
                row = {"path": str(current)}
                for label, args in [
                    ("reflog_commits", ["reflog", "--all", "--format=%H"]),
                    ("unreachable_objects", ["fsck", "--full", "--no-reflogs", "--unreachable"]),
                ]:
                    result = subprocess.run(["git", "-C", str(current), *args],
                                            env=environment, capture_output=True, text=True)
                    if label == "reflog_commits":
                        row[label] = sorted(set(line for line in result.stdout.splitlines()
                                                if len(line) == 40))
                    else:
                        row[label] = []
                        for line in result.stdout.splitlines():
                            parts = line.split()
                            if len(parts) == 3 and parts[0] == "unreachable":
                                row[label].append({"type": parts[1], "sha": parts[2]})
                    row[label + "_exit_code"] = result.returncode
                report["git_repositories"].append(row)
            dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith("pip-")
                       and not (current / d).is_symlink()]
            for filename in files:
                if len(report["files"]) >= max_files:
                    report["limit_reached"] = True
                    return report
                path = current / filename
                relative = path.relative_to(root).as_posix()
                if path.is_symlink() or path.suffix.lower() not in SUFFIXES:
                    continue
                if not any(term in relative.lower() for term in TERMS):
                    continue
                try:
                    if path.stat().st_size > max_bytes:
                        report["skipped"].append({"path": str(path), "reason": "size_limit"})
                        continue
                    data = path.read_bytes()
                    inspect(relative, data, str(path))
                    if path.suffix.lower() == ".zip":
                        with zipfile.ZipFile(io.BytesIO(data)) as archive:
                            for item in archive.infolist():
                                if len(report["files"]) >= max_files:
                                    report["limit_reached"] = True
                                    return report
                                if (not item.is_dir() and item.file_size <= max_bytes
                                        and Path(item.filename).suffix.lower() in SUFFIXES - {".zip"}
                                        and any(term in item.filename.lower() for term in TERMS)):
                                    # Read one bounded member; never extract paths from an old ZIP.
                                    with archive.open(item) as stream:
                                        member = stream.read(max_bytes + 1)
                                    if len(member) <= max_bytes:
                                        inspect(item.filename, member, str(path) + "::" + item.filename)
                except (OSError, ValueError, zipfile.BadZipFile) as error:
                    report["skipped"].append({"path": str(path), "reason": type(error).__name__})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True,
                        help="explicit old project/backup directory; repeat to inspect several")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = scan(args.root)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"candidates": len(report["files"]),
                      "git_repositories": len(report["git_repositories"]),
                      "historical_data_recovered": False,
                      "requires_manual_provenance_review": True}))


if __name__ == "__main__":
    main()
