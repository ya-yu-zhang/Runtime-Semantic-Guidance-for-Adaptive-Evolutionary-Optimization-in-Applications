import json

from tools.validate_reproducibility import validate


def _write_archive(root, rows, *, synthesized=False):
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "python": "3.12",
                "platform": "test",
                "argv": ["test"],
                "budget": {"max_fes": 100},
                "source_commit": "0123456789abcdef",
                "source_dirty": False,
                "synthesized": synthesized,
            }
        ),
        encoding="utf-8",
    )
    header = "arm,problem,run,seed,best_fitness,fes,error\n"
    (root / "raw_runs.csv").write_text(header + "".join(rows), encoding="utf-8")
    (root / "summary.csv").write_text("arm,problem,n_runs\nDE,sphere,2\n", encoding="utf-8")
    (root / "statistics.json").write_text("{}", encoding="utf-8")
    (root / "config_resolved.yaml").write_text("experiment:\n  max_fes: 100\n", encoding="utf-8")
    (root / "report.md").write_text("# Test archive\n", encoding="utf-8")


def test_validator_accepts_complete_raw_archive(tmp_path):
    _write_archive(
        tmp_path / "archive",
        [
            "DE,sphere,0,42,1.0,100,\n",
            "DE,sphere,1,142,0.5,100,\n",
        ],
    )
    assert validate(tmp_path / "archive", expected_runs=2, expected_fes=100) == []


def test_validator_rejects_synthesized_archive(tmp_path):
    archive = tmp_path / "archive"
    _write_archive(
        archive,
        ["DE,sphere,0,42,1.0,100,\n"],
        synthesized=True,
    )
    errors = validate(archive, expected_runs=1, expected_fes=100)
    assert any("synthesized" in error for error in errors)


def test_validator_can_require_llm_enabled_archive(tmp_path):
    archive = tmp_path / "archive"
    _write_archive(
        archive,
        ["DE,sphere,0,42,1.0,100,\n"],
    )
    errors = validate(archive, expected_runs=1, expected_fes=100, require_llm=True)
    assert any("LLM-enabled" in error for error in errors)
