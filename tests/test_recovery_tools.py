import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

import pytest

from tools.create_recovery_backup import create_backup, verify_backup
from tools.scan_legacy_evidence import classify, scan


def test_backup_preserves_bytes_history_and_detects_damage(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args],
                                       stderr=subprocess.PIPE).decode().strip()
    git("init")
    git("config", "user.name", "Recovery test")
    git("config", "user.email", "fixture@example.invalid")
    (root / "result.txt").write_bytes(b"initial\n\n")
    git("add", ".")
    git("commit", "-m", "Fixture one")
    first = git("rev-parse", "HEAD")
    (root / "result.txt").write_bytes(b"updated without a final newline")
    (root / "binary.dat").write_bytes(bytes(range(256)))
    git("add", ".")
    git("commit", "-m", "Fixture two")
    second = git("rev-parse", "HEAD")
    snapshots = {"original_code": first, "reviewed_package": second}
    package = create_backup(root, tmp_path / "backup", snapshots, reference_sha256=None)
    result = verify_backup(package, snapshots)
    assert result["reachable_commits"] == 2
    assert result["historical_raw_runs_recovered"] is False
    with zipfile.ZipFile(package) as archive:
        with zipfile.ZipFile(io.BytesIO(archive.read("original_code.zip"))) as source:
            assert source.read("result.txt") == b"initial\n\n"
        members = {name: archive.read(name) for name in archive.namelist()}
    members["reviewed_package.zip"] += b"corruption"
    damaged = tmp_path / "damaged.zip"
    with zipfile.ZipFile(damaged, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_backup(damaged, snapshots)


def test_scanner_keeps_candidates_separate_from_synthetic_and_fixtures(tmp_path):
    records = json.dumps({"run_results": [{"seed": 42, "best_fitness": -50.}]}).encode()
    assert classify("results/run.json", records) == "run_level_candidate"
    assert classify("tests/results/run.json", records) == "example_or_test_fixture"
    assert classify("results/run.json", json.dumps(
        {"metadata": {"synthetic": True}, "run_results": []}).encode()) == "marked_synthetic"
    old = tmp_path / "old_results"
    old.mkdir()
    path = old / "results.json"
    path.write_bytes(records)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    report = scan([old])
    assert report["files"][0]["classification"] == "run_level_candidate"
    assert report["historical_data_recovered"] is False
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
