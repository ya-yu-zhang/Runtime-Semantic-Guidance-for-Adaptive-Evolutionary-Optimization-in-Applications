"""The transport fallback must reject incomplete/damaged backups before writing."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tools.reassemble_history_bundle import reassemble, BUNDLE_SHA256


class BundlePartsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source = Path(__file__).resolve().parent.parent / "recovery/paper-history.parts"
        self.parts = self.root / "parts"
        shutil.copytree(source, self.parts)
        self.output = self.root / "restored.bundle"

    def test_complete_bundle_and_no_overwrite(self):
        self.assertEqual(reassemble(self.parts, self.output)["sha256"], BUNDLE_SHA256)
        with self.assertRaises(FileExistsError):
            reassemble(self.parts, self.output)

    def test_corrupt_part_is_rejected_without_output(self):
        part = self.parts / "part-0001.bin"
        data = bytearray(part.read_bytes())
        data[0] ^= 1
        part.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "checksum/size mismatch"):
            reassemble(self.parts, self.output)
        self.assertFalse(self.output.exists())

    def test_missing_part_is_rejected_without_output(self):
        (self.parts / "part-0002.bin").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            reassemble(self.parts, self.output)
        self.assertFalse(self.output.exists())

    def test_reordered_manifest_is_rejected(self):
        path = self.parts / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["parts"].reverse()
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "reordered"):
            reassemble(self.parts, self.output)
        self.assertFalse(self.output.exists())
