"""Failed HTTP attempts and unparsed responses cannot certify semantic evidence."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from tools.validate_reproducibility import validate


class LLMEvidenceGateTests(unittest.TestCase):
    def errors(self, attempts, successful, parsed):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(json.dumps({
                "python": "fixture", "platform": "fixture", "argv": ["fixture"],
                "budget": {"max_fes": 500}, "source_commit": "fixture",
                "source_dirty": False, "llm_enabled": True,
            }))
            row = {"arm": "SLIM-SACCCA", "problem": "wsn:small", "run": 0,
                   "seed": 42, "best_fitness": -20, "fes": 500, "error": "",
                   "llm_use_api": True, "llm_api_calls": attempts,
                   "llm_request_attempts": attempts, "llm_successful_calls": successful,
                   "llm_parse_successes": parsed}
            with (root / "raw_runs.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            for name in ("summary.csv", "statistics.json", "config_resolved.yaml", "report.md"):
                (root / name).write_text("fixture\n")
            return validate(root, 1, 500, require_llm=True)

    def test_only_failed_attempts_are_rejected(self):
        self.assertTrue(any("no recorded successful" in e for e in self.errors(3, 0, 0)))

    def test_unparsed_response_is_rejected(self):
        self.assertTrue(any("no recorded successful" in e for e in self.errors(3, 1, 0)))

    def test_successful_parsed_response_is_accepted(self):
        self.assertEqual(self.errors(3, 1, 1), [])

    def test_impossible_and_nonfinite_counts_are_rejected(self):
        self.assertTrue(any("inconsistent" in e for e in self.errors(1, 2, 1)))
        for value in ("nan", "inf", "1.5", "-1"):
            with self.subTest(value=value):
                self.assertTrue(any("invalid LLM count" in e for e in self.errors(value, 1, 1)))
