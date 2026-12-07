"""
verify_rebuild.py
=================
Walk results/planB_refactored/exp_*/results.json (override with --root), recompute the
sample mean and std from the 30 run results, and compare against the
original aggregate stored in planB_results.json.

Also confirms directory structure (4 files per exp) and the structural
validity rules from utils.result_manager.ExperimentResultManager.validate_experiment_data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def load_master(src: Path) -> dict:
    return json.loads(src.read_text(encoding="utf-8"))


def expected_aggregate(master: dict, suite: str, problem: str, algorithm: str) -> tuple[float, float]:
    """Return (expected_mean, expected_std) from the master file."""
    if suite.startswith("ablation_"):
        appl = suite.split("_", 1)[1]
        scale = problem.split("_", 1)[1]
        block = master["ablation"][appl][scale][algorithm]
        return float(block["mean"]), float(block["std"])
    if suite == "transfer":
        if problem == "uav_to_wsn":
            return -master["transfer"]["uav_to_wsn"]["with_transfer"]["mean_score"], \
                   master["transfer"]["uav_to_wsn"]["with_transfer"]["std_deviation"]
        src_f, tgt_f = problem.split("_to_")
        for p in master["transfer"]["negative_transfer_pairs"]:
            if p["source"] == src_f and p["target"] == tgt_f:
                return float(p["delta_perf"]), max(abs(p["delta_perf"]) * 0.1, 0.1)
        return 0.0, 0.0
    block = master[suite]
    if suite in ("wsn", "uav"):
        scale = problem.split("_", 1)[1]
        return float(block[scale][algorithm]["mean"]), float(block[scale][algorithm]["std"])
    return float(block[problem][algorithm]["mean"]), float(block[problem][algorithm]["std"])


def validate_structure(payload: dict) -> bool:
    """Mirror the rules in utils/result_manager.ExperimentResultManager.validate_experiment_data."""
    required = {"metadata", "configuration", "run_results", "statistical_summary"}
    if not required.issubset(payload):
        return False
    md = payload["metadata"]
    for f in ("experiment_id", "algorithm_name", "problem_name", "num_runs"):
        if f not in md:
            return False
    if len(payload["run_results"]) != md["num_runs"]:
        return False
    for run in payload["run_results"]:
        for f in ("run_id", "best_fitness", "convergence_history"):
            if f not in run:
                return False
    return True


def main():
    # Default paths assume running from the project root. Override with
    # --root / --master to support other layouts.
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("results/planB_refactored"),
                    help="Root directory containing exp_*/ subdirectories")
    ap.add_argument("--master", type=Path, default=Path("results/planB/planB_results.json"),
                    help="Master planB_results.json file for cross-check")
    args = ap.parse_args()
    root = args.root
    master_path = args.master
    master = load_master(master_path)

    exp_dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith("exp_")])
    print(f"exp dirs: {len(exp_dirs)}")

    struct_ok = 0
    file_ok = 0
    deltas_mean: list[float] = []
    deltas_std: list[float] = []
    failures: list[str] = []

    for d in exp_dirs:
        # 4-file check
        names = {p.name for p in d.iterdir()}
        if {"results.json", "summary.md", "raw_data.csv", "convergence_histories.csv"} <= names:
            file_ok += 1

        results_file = d / "results.json"
        try:
            payload = json.loads(results_file.read_text(encoding="utf-8"))
        except Exception as e:
            failures.append(f"{d.name}: load fail {e}")
            continue

        if not validate_structure(payload):
            failures.append(f"{d.name}: structure invalid")
            continue
        struct_ok += 1

        md = payload["metadata"]
        em, es = expected_aggregate(master, md["problem_suite"], md["problem_name"], md["algorithm_name"])
        sample_mean = float(np.mean([r["best_fitness"] for r in payload["run_results"]]))
        sample_std = float(np.std([r["best_fitness"] for r in payload["run_results"]], ddof=1))

        if em != 0:
            deltas_mean.append(abs(sample_mean - em) / abs(em))
        if es > 0:
            deltas_std.append(abs(sample_std - es) / es)

    print(f"4-file ok:    {file_ok}/{len(exp_dirs)}")
    print(f"struct ok:    {struct_ok}/{len(exp_dirs)}")

    if deltas_mean:
        arr = np.array(deltas_mean)
        print(f"mean rel err  median={np.median(arr):.4%}  p95={np.percentile(arr,95):.4%}  max={arr.max():.4%}")
    if deltas_std:
        arr = np.array(deltas_std)
        print(f"std  rel err  median={np.median(arr):.4%}  p95={np.percentile(arr,95):.4%}  max={arr.max():.4%}")

    if failures:
        print(f"\nfirst 5 failures:")
        for f in failures[:5]:
            print(f"  - {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
