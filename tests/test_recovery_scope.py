"""Regression checks for preservation and evidence-scope violations."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("recovery_scope", ROOT / "tools/audit_recovery_scope.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RecoveryScopeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        # Copy only the files the audit reads; do not execute project code.
        import json
        package = ROOT / "paper/eswa"
        baseline = json.loads((package / "recovery_integrity_baseline.json").read_text())
        review = json.loads((package / "recovery_claim_review.json").read_text())
        paths = set(baseline["immutable_file_sha256"]) | set(baseline["table_body_sha256"])
        paths |= {x["source"] for x in review["reviewed_claims"]}
        paths |= {"paper/eswa/" + x for x in (
            "recovery_integrity_baseline.json", "recovery_claim_review.json",
            "SLIM_SACCCA_ESWA.tex", "SLIM_SACCCA_ESWA_sm.tex", "ESWA_Highlights.txt",
            "new_experiments/protocol_candidate.json")}
        for path in paths:
            destination = self.root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, destination)

    def test_preserved_reference_corruption_is_rejected(self):
        self.assertFalse(module.audit(self.root)["errors"])
        path = self.root / "results/planB/planB_results.json"
        path.write_bytes(path.read_bytes() + b"\n")
        self.assertIn("Preserved file mismatch: results/planB/planB_results.json",
                      module.audit(self.root)["errors"])

    def test_changed_historical_numeric_cell_is_rejected(self):
        path = self.root / "paper/eswa/SLIM_SACCCA_ESWA.tex"
        text = path.read_text()
        start = text.index(r"\begin{tabular}")
        text = text[:start] + text[start:].replace("76.7", "76.8", 1)
        path.write_text(text)
        self.assertIn("Historical table bodies changed: paper/eswa/SLIM_SACCCA_ESWA.tex",
                      module.audit(self.root)["errors"])

    def test_unpaused_experiment_plan_is_rejected(self):
        path = self.root / "paper/eswa/new_experiments/protocol_candidate.json"
        path.write_text(path.read_text().replace("paused_under_recovery_only_scope", "ready"))
        self.assertIn("Previous experiment plan is not paused", module.audit(self.root)["errors"])


if __name__ == "__main__":
    unittest.main()
