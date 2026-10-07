"""Static checks for the ESWA upload package."""

from pathlib import Path

import pytest


PACKAGE = Path(__file__).resolve().parents[1] / "paper" / "eswa"

pytestmark = pytest.mark.skipif(
    not PACKAGE.exists(),
    reason="The ESWA submission package is distributed separately from the public code repository.",
)


def test_eswa_package_contains_required_upload_files():
    required = {
        "SLIM_SACCCA_ESWA.tex",
        "SLIM_SACCCA_ESWA_sm.tex",
        "references.bib",
        "ESWA_Highlights.txt",
        "cas-sc.cls",
        "cas-common.sty",
        "cas-model2-names.bst",
    }
    assert required.issubset({path.name for path in PACKAGE.iterdir()})


def test_eswa_highlights_meet_length_contract():
    highlights = [
        line.strip()
        for line in (PACKAGE / "ESWA_Highlights.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 3 <= len(highlights) <= 5
    assert all(len(line) <= 85 for line in highlights)


def test_editable_highlights_match_plain_text_file():
    if not (PACKAGE / 'ESWA_Highlights.docx').exists():
        pytest.skip('The editable DOCX is part of the private submission package.')
    docx = pytest.importorskip("docx")
    expected = [
        line.strip()
        for line in (PACKAGE / "ESWA_Highlights.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    paragraphs = [
        paragraph.text.strip()
        for paragraph in docx.Document(PACKAGE / "ESWA_Highlights.docx").paragraphs
        if paragraph.text.strip()
    ]

    assert paragraphs[0] == "Highlights"
    assert paragraphs[1:] == expected


def test_eswa_latex_uses_cas_front_matter_and_disclosures():
    main = (PACKAGE / "SLIM_SACCCA_ESWA.tex").read_text(encoding="utf-8")

    assert "\\documentclass[a4paper,fleqn]{cas-sc}" in main
    assert "\\begin{highlights}" in main
    assert "\\begin{keywords}" in main
    assert "Data availability" in main
    assert "Declaration of generative AI" in main
    assert 'RESULTS_ALIGNMENT.md' in {p.name for p in PACKAGE.iterdir()}


def test_eswa_manuscript_matches_runtime_consistency_repairs():
    main = (PACKAGE / "SLIM_SACCCA_ESWA.tex").read_text(encoding="utf-8")
    supplement = (PACKAGE / "SLIM_SACCCA_ESWA_sm.tex").read_text(encoding="utf-8")

    table = (PACKAGE / 'generated/cec2020_results.tex').read_text()
    assert '$F_{4}$ (Expanded Rosenbrock--Griewank)' in table
    assert "F_4$ (Expanded Rosenbrock--Griewank" in supplement
    assert "F_4$ (Rastrigin)" not in main
    assert "45.2" not in main
    assert r"P_{\text{boundary}}" not in main
    assert "without mutating the caller's candidate" in main
    assert r"\rho_t=\pi_{\theta_p}(a_t|s_t,g_t)/\pi_{\theta_{p,\text{old}}}(a_t|s_t,g_t)" in main
    assert 'HTTP attempt' in main
    assert 'generated/cec2020_results.tex' in main
    assert 'historical reporting scale' in main
    assert "Ss1mpleee/SLIM_SACCCA" not in main
