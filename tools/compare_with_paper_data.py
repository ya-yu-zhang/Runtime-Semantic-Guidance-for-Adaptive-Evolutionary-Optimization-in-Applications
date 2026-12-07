"""Compare a generated summary archive with the frozen manuscript aggregates."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Make direct execution from ``tools/`` behave like execution from the
# repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.paper_protocol import (
    REFERENCE_RESULTS_PATH,
    compare_reference_summary,
    load_reference_results,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE_RESULTS_PATH)
    parser.add_argument(
        "--allow-differences",
        action="store_true",
        help="report differences but return success (useful for smoke runs)",
    )
    args = parser.parse_args()
    with args.summary.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    errors = compare_reference_summary(rows, load_reference_results(args.reference))
    if errors:
        print("PAPER DATA COMPARISON: DIFFERENCES FOUND")
        for error in errors:
            print(f"- {error}")
        return 0 if args.allow_differences else 1
    print("PAPER DATA COMPARISON: PASS")
    print(f"summary={args.summary}")
    print(f"reference={args.reference}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
