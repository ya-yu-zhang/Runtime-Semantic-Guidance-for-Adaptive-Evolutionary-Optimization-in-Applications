"""Validate a raw experiment archive before it is used in a paper.

The validator deliberately rejects aggregate-only or synthesized results.  A
valid archive has one row per (arm, problem, run), records the seed and actual
objective-function evaluations, and carries a manifest describing the runtime
and command line.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

# Make direct execution from ``tools/`` behave like execution from the
# repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.paper_protocol import PAPER_ALGORITHMS, expected_problem_keys


REQUIRED_COLUMNS = {"arm", "problem", "run", "seed", "best_fitness", "fes", "error"}


def _find_single(results_dir: Path, name: str) -> Path:
    candidates = sorted(results_dir.rglob(name))
    if not candidates:
        raise ValueError(f"missing required artifact: {name} under {results_dir}")
    if len(candidates) > 1:
        raise ValueError(
            f"expected one {name} under {results_dir}, found {len(candidates)}; "
            "pass the timestamped experiment directory"
        )
    return candidates[0]


def _load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        return list(reader)


def validate(
    results_dir: Path,
    expected_runs: int,
    expected_fes: int,
    require_llm: bool = False,
    require_paper_matrix: bool = False,
) -> List[str]:
    errors: List[str] = []
    manifest_path = _find_single(results_dir, "manifest.json")
    raw_path = _find_single(results_dir, "raw_runs.csv")
    for artifact in ("summary.csv", "statistics.json", "config_resolved.yaml", "report.md"):
        try:
            _find_single(results_dir, artifact)
        except ValueError as exc:
            errors.append(str(exc))

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"invalid manifest JSON: {exc}")
        manifest = {}

    if manifest.get("synthesized") is True or manifest.get("synthetic") is True:
        errors.append("manifest marks the archive as synthesized/synthetic")
    for field in ("python", "platform", "argv", "budget", "source_commit", "source_dirty"):
        if field not in manifest:
            errors.append(f"manifest is missing provenance field: {field}")
    if manifest.get("source_dirty") is True:
        errors.append("manifest was generated from a dirty source tree")
    if require_llm and manifest.get("llm_enabled") is not True:
        errors.append("archive is not marked as an LLM-enabled run")

    try:
        rows = _load_rows(raw_path)
    except ValueError as exc:
        errors.append(str(exc))
        rows = []

    if require_paper_matrix:
        expected_pairs = {
            (arm, problem)
            for arm in PAPER_ALGORITHMS
            for problem in expected_problem_keys()
        }
        # The matrix check is separate from the per-group run check so a
        # reduced smoke run cannot accidentally pass as a paper archive.
        actual_pairs = {
            (row.get("arm", "").strip(), row.get("problem", "").strip())
            for row in rows
        }
        for pair in sorted(expected_pairs - actual_pairs):
            errors.append(f"paper matrix missing {pair[0]}/{pair[1]}")
        for pair in sorted(actual_pairs - expected_pairs):
            errors.append(f"paper matrix contains unexpected {pair[0]}/{pair[1]}")

    if require_llm and rows:
        # llm_api_calls is a compatibility field for request attempts, including
        # failed retries. It cannot establish successful semantic guidance.
        llm_columns = {"llm_use_api", "llm_request_attempts",
                       "llm_successful_calls", "llm_parse_successes"}
        missing_llm_columns = llm_columns - set(rows[0].keys())
        if missing_llm_columns:
            errors.append(
                "LLM evidence columns are missing: "
                f"{sorted(missing_llm_columns)}"
            )
        slim_rows = [row for row in rows if row.get("arm", "").strip() == "SLIM-SACCCA"]
        if not slim_rows:
            errors.append("LLM-enabled archive contains no SLIM-SACCCA rows")
        for index, row in enumerate(slim_rows, start=2):
            use_api = str(row.get("llm_use_api", "")).strip().lower()
            counts = {}
            for field in ("llm_request_attempts", "llm_successful_calls", "llm_parse_successes"):
                try:
                    value = float(row.get(field, "0"))
                    count = int(value)
                    if count < 0 or count != value:
                        raise ValueError("not a nonnegative integer")
                    counts[field] = count
                except (TypeError, ValueError, OverflowError):
                    errors.append(f"row {index}: invalid LLM count: {field}")
                    counts[field] = 0
            attempts = counts["llm_request_attempts"]
            successful = counts["llm_successful_calls"]
            parsed = counts["llm_parse_successes"]
            if not 0 <= parsed <= successful <= attempts:
                errors.append(f"row {index}: inconsistent LLM attempt/success/parse counts")
            if use_api not in {"true", "1", "yes"} or successful <= 0 or parsed <= 0:
                errors.append(
                    f"row {index}: SLIM-SACCCA has no recorded successful, parsed LLM call"
                )

    groups: Dict[tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for index, row in enumerate(rows, start=2):
        key = (row.get("arm", "").strip(), row.get("problem", "").strip())
        if not all(key):
            errors.append(f"row {index}: arm and problem are required")
            continue
        groups[key].append(row)
        if row.get("error", "").strip():
            errors.append(f"row {index}: recorded error: {row['error']}")
        try:
            fes = int(float(row["fes"]))
            if fes <= 0 or fes > expected_fes:
                errors.append(f"row {index}: fes={fes} outside (0, {expected_fes}]")
            float(row["best_fitness"])
            int(row["run"])
            int(row["seed"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"row {index}: invalid numeric field ({exc})")

    for (arm, problem), group in sorted(groups.items()):
        if len(group) != expected_runs:
            errors.append(
                f"{arm}/{problem}: expected {expected_runs} rows, found {len(group)}"
            )
        run_ids = [row.get("run", "") for row in group]
        seeds = [row.get("seed", "") for row in group]
        if len(set(run_ids)) != len(run_ids):
            errors.append(f"{arm}/{problem}: duplicate run ids")
        if len(set(seeds)) != len(seeds):
            errors.append(f"{arm}/{problem}: duplicate seeds")

    if not groups:
        errors.append("raw archive contains no experiment rows")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--expected-runs", type=int, required=True)
    parser.add_argument("--expected-fes", type=int, required=True)
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="require per-run successful LLM-call evidence, not only a config flag",
    )
    parser.add_argument(
        "--paper-matrix",
        action="store_true",
        help="require the complete 22-problem x 9-arm paper matrix",
    )
    args = parser.parse_args()
    if args.expected_runs <= 0 or args.expected_fes <= 0:
        parser.error("expected-runs and expected-fes must be positive")

    errors = validate(
        args.results,
        args.expected_runs,
        args.expected_fes,
        require_llm=args.require_llm,
        require_paper_matrix=args.paper_matrix,
    )
    if errors:
        print("REPRODUCIBILITY CHECK: FAIL")
        for error in errors:
            print(f"- {error}")
        return 1
    print("REPRODUCIBILITY CHECK: PASS")
    print(f"archive={args.results}")
    print(f"runs_per_arm_problem={args.expected_runs}; fe_cap={args.expected_fes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
