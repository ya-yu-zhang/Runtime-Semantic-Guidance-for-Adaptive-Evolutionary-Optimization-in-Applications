import json
import shutil
import statistics

import pytest

from tools.audit_paper_provenance import (
    ARCHIVE, ROOT, summary_hypothesis, verify_archive,
)


@pytest.mark.parametrize("ddof", [0, 1])
def test_necessary_bounds_accept_a_real_sample(ddof):
    sample = [-3., 1., 2., 2., 4., 7.]
    sd = statistics.pstdev(sample) if ddof == 0 else statistics.stdev(sample)
    result = summary_hypothesis(statistics.mean(sample), sd, min(sample),
                                max(sample), len(sample), ddof)
    assert not result["violations"]


def test_bounds_reject_sd_incompatible_with_observed_extrema():
    assert "sd_below_extrema_lower_bound" in summary_hypothesis(
        0., 0., -1., 1., 30, 1)["violations"]
    assert "sd_above_range_upper_bound" in summary_hypothesis(
        0., 10., -1., 1., 30, 1)["violations"]


def test_invalid_common_sample_ordering_is_explicit():
    assert summary_hypothesis(5., 1., 0., 2., 30, 1)["violations"] == [
        "ordering_or_negative_sd"]


def test_code_verification_cannot_be_relabelled_as_historical(tmp_path):
    shutil.copytree(ROOT / ARCHIVE, tmp_path / ARCHIVE)
    (tmp_path / "tools").mkdir()
    shutil.copyfile(ROOT / "tools/run_release_verification.py",
                    tmp_path / "tools/run_release_verification.py")
    scope = json.loads((ROOT / "paper/eswa/provenance/repository_scope.json").read_text())
    manifest_path = tmp_path / ARCHIVE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["historical_reference_regenerated"] = True
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError):
        verify_archive(tmp_path, ARCHIVE, scope)
