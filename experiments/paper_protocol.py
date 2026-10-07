"""Canonical protocol and frozen reference-data helpers for the ESWA paper.

The manuscript tables and ``results/planB/planB_results.json`` are the
reference contract for this project.  Executable experiments may be used to
reproduce or audit that contract, but they must not silently redefine its
algorithm names, problem matrix, seed policy, or reporting metadata.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_RESULTS_PATH = PROJECT_ROOT / "results" / "planB" / "planB_results.json"

PAPER_ALGORITHMS = (
    "SLIM-SACCCA",
    "MadDE",
    "LSHADE-RSP",
    "LLaMEA-proxy",
    "GA",
    "PSO",
    "DE",
    "WOA",
    "GWO",
)
REFERENCE_ALGORITHM_ALIASES = {"LLaMEA-proxy": "LLaMEA"}
PAPER_CEC_SUITES = {
    "cec2020": {"n_problems": 10, "dim": 30},
    "cec2022": {"n_problems": 12, "dim": 20},
}
PAPER_APPLICATION_SUITES = {
    "uav": {"problems": ("small", "medium", "large")},
    "wsn": {"problems": ("small", "medium", "large")},
}
PAPER_N_RUNS = 30
PAPER_POPULATION_SIZE = 100
PAPER_MAX_FES = 50_000
PAPER_BASE_SEED = 42
PAPER_SEED_STRIDE = 100
PAPER_LLM_MODEL = "openai/gpt-4o-mini-2024-07-18"
PAPER_LLM_PROVIDER = "OpenRouter"
PAPER_LLM_TEMPERATURE = 0.3
# Hard cap on actual HTTP request attempts, including failed retries.  The
# legacy name is retained below for compatibility with existing metadata.
PAPER_LLM_MAX_REQUEST_ATTEMPTS = 50
PAPER_LLM_MAX_CALLS = PAPER_LLM_MAX_REQUEST_ATTEMPTS
PAPER_STATE_DIM = 12
PAPER_PPO_ACTIONS = 5
PAPER_AC_PARAMETERS = 8
PAPER_DQN_ACTIONS = 6
EXECUTION_PROTOCOL_VERSION = "eswa-alignment-v2"


def load_reference_results(path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load the frozen aggregate data used by the manuscript.

    A missing reference is an explicit setup error.  Falling back to live or
    synthesized numbers would make a paper-data mismatch difficult to detect.
    """

    reference_path = Path(path) if path is not None else REFERENCE_RESULTS_PATH
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Frozen paper reference data not found: {reference_path}"
        )
    with reference_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("_metadata"), dict):
        raise ValueError(f"Invalid paper reference data: {reference_path}")
    return data


def reference_sha256(path: Optional[Path | str] = None) -> str:
    """Return the SHA-256 digest of the frozen reference data file."""

    reference_path = Path(path) if path is not None else REFERENCE_RESULTS_PATH
    digest = hashlib.sha256()
    with reference_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_algorithm_name(name: str) -> str:
    """Map a public paper label to the historical reference-data key."""
    return REFERENCE_ALGORITHM_ALIASES.get(name, name)


def display_algorithm_name(name: str) -> str:
    """Return the transparent label used in public raw archives."""
    return "LLaMEA-proxy" if name == "LLaMEA" else name


def expected_problem_keys(
    suites: Iterable[str] = ("cec2020", "cec2022", "uav", "wsn"),
) -> tuple[str, ...]:
    """Return canonical ``suite:problem`` keys in manuscript order."""

    keys = []
    for suite in suites:
        if suite in PAPER_CEC_SUITES:
            keys.extend(
                f"{suite}:F{i}"
                for i in range(1, PAPER_CEC_SUITES[suite]["n_problems"] + 1)
            )
        elif suite in PAPER_APPLICATION_SUITES:
            keys.extend(
                f"{suite}:{name}"
                for name in PAPER_APPLICATION_SUITES[suite]["problems"]
            )
        else:
            raise KeyError(f"Unknown paper suite: {suite}")
    return tuple(keys)


def paper_protocol_metadata() -> Dict[str, Any]:
    """Return a serializable protocol block for manifests and reports."""

    return {
        "execution_protocol_version": EXECUTION_PROTOCOL_VERSION,
        "reference_relationship": "retained_historical_aggregates_not_generated_by_v2",
        "reference_data": "results/planB/planB_results.json",
        "algorithms": list(PAPER_ALGORITHMS),
        "cec_suites": PAPER_CEC_SUITES,
        "application_suites": {
            suite: dict(values) for suite, values in PAPER_APPLICATION_SUITES.items()
        },
        "n_runs": PAPER_N_RUNS,
        "population_size": PAPER_POPULATION_SIZE,
        "max_fes": PAPER_MAX_FES,
        "seed_policy": {
            "base_seed": PAPER_BASE_SEED,
            "stride": PAPER_SEED_STRIDE,
            "formula": "seed = base_seed + stride * run_id",
        },
        "llm": {
            "provider": PAPER_LLM_PROVIDER,
            "model": PAPER_LLM_MODEL,
            "temperature": PAPER_LLM_TEMPERATURE,
            "max_request_attempts_per_run": PAPER_LLM_MAX_REQUEST_ATTEMPTS,
            "max_api_calls_per_run": PAPER_LLM_MAX_REQUEST_ATTEMPTS,
        },
        "rl": {
            "state_dim": PAPER_STATE_DIM,
            "ppo_actions": PAPER_PPO_ACTIONS,
            "actor_critic_parameters": PAPER_AC_PARAMETERS,
            "ma_dqn_actions": PAPER_DQN_ACTIONS,
        },
    }


def compare_reference_summary(
    summary_rows: Iterable[Mapping[str, Any]],
    reference: Optional[Mapping[str, Any]] = None,
    *,
    mean_tolerance: float = 1e-9,
    std_tolerance: float = 1e-9,
) -> list[str]:
    """Compare generated summary rows with the frozen paper aggregates.

    This is intentionally opt-in: a no-LLM smoke run or a reduced-budget run
    should report differences, not be mistaken for the historical 30-run data.
    """

    reference = reference or load_reference_results()
    errors: list[str] = []
    for row in summary_rows:
        arm = str(row.get("arm", ""))
        problem = str(row.get("problem", ""))
        suite, _, problem_name = problem.partition(":")
        expected = reference.get(suite, {}).get(problem_name, {}).get(
            reference_algorithm_name(arm)
        )
        if not isinstance(expected, Mapping):
            errors.append(f"reference missing {arm}/{problem}")
            continue
        for field, tolerance in (
            ("mean_best_fitness", mean_tolerance),
            ("std_best_fitness", std_tolerance),
        ):
            expected_field = field.replace("_best_fitness", "")
            if field not in row or expected_field not in expected:
                errors.append(f"{arm}/{problem}: missing comparison field {field}")
                continue
            actual = float(row[field])
            target = float(expected[expected_field])
            if abs(actual - target) > tolerance * max(1.0, abs(target)):
                errors.append(
                    f"{arm}/{problem}: {field}={actual:.12g} differs from "
                    f"paper={target:.12g}"
                )
    return errors


def frozen_cost_analysis(reference: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return the cost-analysis values reported in the manuscript data."""

    data = reference or load_reference_results()
    values = data.get("cost_analysis")
    if not isinstance(values, dict):
        raise ValueError("Paper reference has no cost_analysis block")
    return dict(values)
