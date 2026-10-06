"""Verify the frozen aggregate dataset used by the ESWA manuscript.

This command does not rerun experiments and does not fabricate raw runs.  It
checks the reference file's schema, paper matrix, protocol metadata, and a few
immutable anchors, then prints its SHA-256 digest for release notes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make direct execution from ``tools/`` behave like execution from the
# repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.paper_protocol import (
    PAPER_ALGORITHMS,
    PAPER_CEC_SUITES,
    PAPER_APPLICATION_SUITES,
    PAPER_MAX_FES,
    PAPER_N_RUNS,
    PAPER_POPULATION_SIZE,
    REFERENCE_RESULTS_PATH,
    load_reference_results,
    reference_algorithm_name,
    reference_sha256,
)


def verify(path: Path) -> list[str]:
    data = load_reference_results(path)
    errors: list[str] = []
    metadata = data["_metadata"]
    expected_metadata = {
        "n_runs": PAPER_N_RUNS,
        "population_size": PAPER_POPULATION_SIZE,
        "max_evaluations": PAPER_MAX_FES,
        "cec2020_dimension": PAPER_CEC_SUITES["cec2020"]["dim"],
        "cec2022_dimension": PAPER_CEC_SUITES["cec2022"]["dim"],
        "llm_provider": "OpenRouter",
    }
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            errors.append(
                f"metadata.{key}={metadata.get(key)!r}; expected {expected!r}"
            )

    for suite, spec in PAPER_CEC_SUITES.items():
        suite_data = data.get(suite)
        if not isinstance(suite_data, dict):
            errors.append(f"missing suite: {suite}")
            continue
        expected_problems = {f"F{i}" for i in range(1, spec["n_problems"] + 1)}
        if set(suite_data) != expected_problems:
            errors.append(f"{suite}: problem keys do not match paper protocol")
        _check_algorithm_rows(errors, suite, suite_data)

    for suite, spec in PAPER_APPLICATION_SUITES.items():
        suite_data = data.get(suite)
        if not isinstance(suite_data, dict):
            errors.append(f"missing suite: {suite}")
            continue
        if set(suite_data) != set(spec["problems"]):
            errors.append(f"{suite}: scale keys do not match paper protocol")
        _check_algorithm_rows(errors, suite, suite_data)

    if not isinstance(data.get("cost_analysis"), dict):
        errors.append("missing cost_analysis block")
    if not isinstance(data.get("transfer"), dict):
        errors.append("missing transfer block")
    return errors


def _check_algorithm_rows(errors: list[str], suite: str, suite_data: dict) -> None:
    for problem, values in suite_data.items():
        if not isinstance(values, dict):
            errors.append(f"{suite}:{problem}: expected algorithm mapping")
            continue
        missing = {
            reference_algorithm_name(algorithm)
            for algorithm in PAPER_ALGORITHMS
        } - set(values)
        if missing:
            errors.append(f"{suite}:{problem}: missing algorithms {sorted(missing)}")
        for algorithm in PAPER_ALGORITHMS:
            result = values.get(reference_algorithm_name(algorithm))
            if not isinstance(result, dict):
                continue
            for field in ("mean", "std", "best", "worst"):
                if field not in result or not isinstance(result[field], (int, float)):
                    errors.append(f"{suite}:{problem}/{algorithm}: invalid {field}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE_RESULTS_PATH)
    args = parser.parse_args()
    try:
        errors = verify(args.reference)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"PAPER REFERENCE CHECK: FAIL\n- {exc}")
        return 1
    if errors:
        print("PAPER REFERENCE CHECK: FAIL")
        for error in errors:
            print(f"- {error}")
        return 1
    print("PAPER REFERENCE CHECK: PASS")
    print(f"reference={args.reference}")
    print(f"sha256={reference_sha256(args.reference)}")
    print(f"algorithms={len(PAPER_ALGORITHMS)}; runs_per_pair={PAPER_N_RUNS}; fe_cap={PAPER_MAX_FES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
