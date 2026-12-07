"""Run measured, bounded WSN checks without claiming historical reproduction."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--max-fes", type=int, default=500)
    args = parser.parse_args()
    root = args.source_root.resolve()
    if args.runs < 1 or args.max_fes < 100:
        parser.error("Use at least one run and a budget of at least 100 FEs.")

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=root, text=True).strip()

    if git("rev-parse", "HEAD") != args.expected_source_commit:
        raise RuntimeError("The source checkout is not at the requested commit.")
    if git("status", "--porcelain"):
        raise RuntimeError("Use a clean source checkout for auditable verification.")
    source_tree = git("rev-parse", "HEAD^{tree}")
    sys.path.insert(0, str(root))
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        os.environ.pop(name, None)
    os.chdir(root)

    from experiments.run_planB_experiments import (
        _collect_raw_runs, load_config, write_raw_archive,
    )
    from experiments.unified_runner import run_benchmark_suite
    from experiments.paper_protocol import PAPER_ALGORITHMS, reference_algorithm_name

    config = copy.deepcopy(load_config(root / "configs/default.yaml"))
    config["experiment"].update(name="Release_Code_Verification",
                                n_runs=args.runs, num_runs=args.runs,
                                max_fes=args.max_fes, random_seed=42, seed=42)
    config["llm"].update(enabled=False, api_key=None)
    config["problems"]["wsn"]["scales"] = {
        "small": config["problems"]["wsn"]["scales"]["small"]
    }
    config["problems"]["wsn"]["algorithms"] = [
        reference_algorithm_name(arm) for arm in PAPER_ALGORITHMS
    ]
    results = {"wsn": run_benchmark_suite("wsn", config)}
    records = _collect_raw_runs(results)
    expected = len(PAPER_ALGORITHMS) * args.runs
    if len(records) != expected or any(record.get("error") for record in records):
        raise RuntimeError("The verification matrix contains missing or failed trials.")
    if any(not 0 < int(record["fes"]) <= args.max_fes for record in records):
        raise RuntimeError("A trial exceeded its FE cap or recorded no evaluations.")
    if any(int((record.get("llm_usage") or {}).get("request_attempts", 0))
           for record in records):
        raise RuntimeError("A provider attempt occurred in the no-LLM condition.")
    if git("status", "--porcelain"):
        raise RuntimeError("The source checkout changed during verification.")

    archive = write_raw_archive(records, config, "release_verification", root)
    manifest_path = archive / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(
        evidence_role="release_code_verification",
        historical_reference_regenerated=False,
        provider_calls_allowed=False,
        source_tree_sha=source_tree,
        verification_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime_packages={
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "torch", "opfunu", "networkx", "PyYAML")
        },
        verification_condition={
            "suite": "wsn", "scale": "small", "n_runs": args.runs,
            "max_fes": args.max_fes, "population_size": 100,
            "llm_enabled": False,
        },
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (archive / "report.md").write_text(
        "# Measured release verification\n\n"
        f"Source commit: {args.expected_source_commit}; tree: {source_tree}.\n\n"
        f"This contains {len(records)} measured WSN-Small trials, with "
        f"{args.runs} run(s) per arm and an FE cap of {args.max_fes}. "
        "The LLM is disabled and no provider call is permitted. "
        "These records verify released code paths and archive accounting; "
        "they are not the original 30-run paper experiment or a regeneration "
        "of its historical WSN score scale.\n"
    )
    print(json.dumps({"archive": str(archive), "records": len(records),
                      "source_commit": args.expected_source_commit}))


if __name__ == "__main__":
    main()
