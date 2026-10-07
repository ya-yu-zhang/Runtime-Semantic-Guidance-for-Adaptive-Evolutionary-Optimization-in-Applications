"""Audit published evidence without recovering or synthesizing historical runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EXPECTED_REFERENCE_SHA256 = "ef13c5f1b8fa43b6bc750c1572439258cf0911c4c89ee9a5a53ca2d846c3b894"
ARCHIVE = Path("paper/eswa/verification/wsn_small_500fe")


def summary_hypothesis(mean, std, best, worst, n, ddof):
    """Necessary bounds if all four fields describe one common n-value sample.

    The upper bound is Bhatia--Davis, expressed for the chosen SD denominator.
    The lower bound fixes both observed extrema and spreads the remaining
    residual sum equally. Passing these bounds does not prove realizability.
    """
    if n < 3 or ddof not in (0, 1):
        raise ValueError("Require n >= 3 and ddof in {0, 1}.")
    if not all(math.isfinite(x) for x in (mean, std, best, worst)):
        return {"violations": ["nonfinite_field"]}
    if std < 0 or not best <= mean <= worst:
        return {"violations": ["ordering_or_negative_sd"]}
    low, high = best - mean, worst - mean
    lower = (low * low + high * high + (low + high) ** 2 / (n - 2)) / (n - ddof)
    upper = n * (mean - best) * (worst - mean) / (n - ddof)
    variance = std * std
    # The retained fields are rounded decimal observations, not exact rationals.
    tolerance = 1e-8 * max(lower, upper, variance, 1e-20)
    violations = []
    if variance < lower - tolerance:
        violations.append("sd_below_extrema_lower_bound")
    if variance > upper + tolerance:
        violations.append("sd_above_range_upper_bound")
    return {"violations": violations, "sd_lower_bound": math.sqrt(lower),
            "sd_upper_bound": math.sqrt(max(upper, 0.0))}


def verify_archive(root, archive, scope):
    """Check the measured archive's summaries, FE traces and evidence role."""
    from tools.validate_reproducibility import validate

    directory = root / archive
    manifest = json.loads((directory / "manifest.json").read_text())
    condition = manifest["verification_condition"]
    errors = validate(directory, condition["n_runs"], condition["max_fes"])
    if errors:
        raise ValueError(errors)
    assert manifest["evidence_role"] == "release_code_verification"
    assert manifest["historical_reference_regenerated"] is False
    assert manifest["source_commit"] == scope["verification_source"]["commit"]
    assert manifest["source_tree_sha"] == scope["verification_source"]["tree"]
    assert manifest["verification_driver_sha256"] == hashlib.sha256(
        (root / "tools/run_release_verification.py").read_bytes()).hexdigest()
    with (directory / "raw_runs.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (directory / "summary.csv").open(newline="") as handle:
        summaries = list(csv.DictReader(handle))
    for summary in summaries:
        values = [float(row["best_fitness"]) for row in rows
                  if (row["arm"], row["problem"]) == (summary["arm"], summary["problem"])]
        expected = {"mean_best_fitness": statistics.mean(values),
                    "std_best_fitness": statistics.stdev(values) if len(values) > 1 else 0.,
                    "best_fitness": min(values), "worst_fitness": max(values)}
        assert int(summary["n_runs"]) == len(values)
        for field, value in expected.items():
            assert math.isclose(float(summary[field]), value, rel_tol=1e-12, abs_tol=1e-12)
    curves = [json.loads(line) for line in (directory / "convergence.jsonl").read_text().splitlines()]
    objectives = [json.loads(line) for line in (directory / "objective_definitions.jsonl").read_text().splitlines()]
    def key(record):
        arm = record["algorithm"]
        return ("LLaMEA-proxy" if arm == "LLaMEA" else arm,
                record["suite"] + ":" + record["problem"], str(record["run_id"]), str(record["seed"]))
    row_map = {(row["arm"], row["problem"], row["run"], row["seed"]): row for row in rows}
    assert len(row_map) == len(curves) == len(objectives) == len(rows)
    assert {key(record) for record in curves} == set(row_map)
    assert {key(record) for record in objectives} == set(row_map)
    for curve in curves:
        row = row_map[key(curve)]
        assert curve["axis_available"] and curve["fes"]
        assert len(curve["fes"]) == len(curve["fitness"])
        assert all(0 < left <= right for left, right in zip(curve["fes"], curve["fes"][1:]))
        assert curve["fes"][-1] == int(row["fes"])
        assert math.isclose(curve["fitness"][-1], float(row["best_fitness"]), abs_tol=1e-12)
    assert all(int(row["llm_request_attempts"]) == 0 for row in rows)
    assert all(float(row["best_fitness"]) >= record["objective"]["lower_bound"]
               for record in objectives for row in [row_map[key(record)]])
    # A reduced verification archive must not pass the full historical matrix gate.
    full_errors = validate(directory, 30, 50000, require_llm=True, require_paper_matrix=True)
    assert full_errors
    return {
        "archive": archive.as_posix(), "records": len(rows),
        "runs_per_arm": condition["n_runs"], "max_fes": condition["max_fes"],
        "arms": sorted({row["arm"] for row in rows}),
        "seeds": sorted({int(row["seed"]) for row in rows}),
        "source_commit": manifest["source_commit"], "source_tree_sha": manifest["source_tree_sha"],
        "source_dirty": manifest["source_dirty"], "provider_request_attempts": 0,
        "historical_reference_regenerated": False,
        "full_paper_matrix_gate": "rejected_as_expected",
        "full_paper_matrix_errors": len(full_errors),
        "artifact_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(directory.iterdir()) if p.is_file()},
    }


def build_audit(root=ROOT):
    reference_path = root / "results/planB/planB_results.json"
    digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    if digest != EXPECTED_REFERENCE_SHA256:
        raise ValueError("The retained reference changed.")
    data = json.loads(reference_path.read_text())
    scope = json.loads((root / "paper/eswa/provenance/repository_scope.json").read_text())
    n = int(data["_metadata"]["n_runs"])
    checks = []
    for suite in ("cec2020", "cec2022", "uav", "wsn"):
        for problem, algorithms in data[suite].items():
            for arm, fields in algorithms.items():
                checks.append({"suite": suite, "problem": problem, "arm": arm,
                               "ddof_0": summary_hypothesis(**fields, n=n, ddof=0),
                               "ddof_1": summary_hypothesis(**fields, n=n, ddof=1)})
    incompatible = [row for row in checks if row["ddof_0"]["violations"] and row["ddof_1"]["violations"]]
    return {
        "historical_provenance_status": "blocked_missing_generating_record",
        "ready_for_complete_historical_replay": False,
        "reference_sha256": digest, "repository_scope": scope,
        "release_wsn_definition": {
            "source": "wsn/wsn_optimizer.py:ForestFireWSNOptimizer",
            "verified_release_commit": scope["verification_source"]["commit"],
            "formula": "J = -(10*C + 15*K + 3*B + 5*U + 25*R) + 2*close_pairs",
            "benefit_range": [0, 1], "lower_bound": -58,
            "historical_score_mapping": None,
        },
        "release_summary_definition": {
            "source": "experiments/unified_runner.py:run_benchmark_suite; experiments/run_planB_experiments.py:write_raw_archive",
            "observation": "one final best objective value per completed independent run",
            "mean": "arithmetic mean", "std": "sample SD, ddof=1 for n>1",
            "single_run_archive_std": "0 placeholder; not an estimate of sampling variability",
            "best": "minimum", "worst": "maximum", "units": "the executable objective's units",
            "historical_field_mapping": None,
        },
        "historical_common_sample_hypothesis": {
            "assumption": "mean/std/best/worst share one n-run objective sample and one reporting scale",
            "n": n, "checked_rows": len(checks),
            "incompatible_under_both_ddof_0_and_1": len(incompatible),
            "interpretation": "Conditional field-contract diagnostic, not a correction of confirmed outcomes; original definitions are required.",
            "rows": checks,
        },
        "measured_verification": verify_archive(root, ARCHIVE, scope),
        "missing_original_inputs": [
            "WSN generating formula/source and score transformation",
            "historical std/best/worst units, aggregation level and SD convention",
            "original per-run outputs, seeds, resolved configuration and environment/date logs",
            "original auxiliary experiments, per-call logs and solution/FE histories",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="reject a stale generated audit")
    parser.add_argument("--require-complete", action="store_true", help="fail when historical inputs remain missing")
    args = parser.parse_args()
    audit = build_audit()
    output = ROOT / "paper/eswa/provenance/historical_provenance.json"
    rendered = json.dumps(audit, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if not output.exists() or output.read_text() != rendered:
            raise SystemExit("The generated provenance audit is stale.")
    else:
        output.write_text(rendered)
    brief = {key: audit[key] for key in ("historical_provenance_status", "ready_for_complete_historical_replay")}
    brief["verified_new_run_records"] = audit["measured_verification"]["records"]
    brief["conditional_summary_mismatches"] = audit["historical_common_sample_hypothesis"]["incompatible_under_both_ddof_0_and_1"]
    print(json.dumps(brief))
    if args.require_complete and not audit["ready_for_complete_historical_replay"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
