from experiments.paper_protocol import (
    PAPER_ALGORITHMS,
    PAPER_MAX_FES,
    PAPER_N_RUNS,
    expected_problem_keys,
    frozen_cost_analysis,
    load_reference_results,
    reference_sha256,
    display_algorithm_name,
    reference_algorithm_name,
)


def test_frozen_reference_contains_the_declared_matrix():
    data = load_reference_results()
    assert data["_metadata"]["n_runs"] == PAPER_N_RUNS
    assert data["_metadata"]["max_evaluations"] == PAPER_MAX_FES
    assert {reference_algorithm_name(a) for a in PAPER_ALGORITHMS} == set(data["cec2020"]["F1"])
    assert display_algorithm_name("LLaMEA") == "LLaMEA-proxy"


def test_expected_problem_keys_match_22_cec_and_six_application_scales():
    keys = expected_problem_keys()
    assert len(keys) == 28
    assert keys[0] == "cec2020:F1"
    assert keys[-1] == "wsn:large"


def test_frozen_cost_analysis_is_available():
    cost = frozen_cost_analysis()
    assert cost["avg_llm_calls_per_run"] > 0
    assert cost["parsing_success_rate"] == 98.2


def test_reference_digest_is_stable_for_the_current_file():
    digest = reference_sha256()
    assert len(digest) == 64
    assert all(char in "0123456789abcdef" for char in digest)
