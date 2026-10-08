"""Restore the exact published-history bundle from its committed binary parts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

BUNDLE_BYTES = 6_897_047
BUNDLE_SHA256 = "bb88c323f433f0f03a6dfe9f2cd5439c2ba7153705a3130e2d6439bfa4c7c41f"
BUNDLE_GIT_BLOB = "c20f065beaa741d6e4b63ac5ee09a8bd0061e80b"
PART_BYTES = 512 * 1024


def reassemble(parts: Path, output: Path) -> dict:
    manifest = json.loads((parts / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version"), manifest.get("bytes"),
            manifest.get("sha256"), manifest.get("git_blob_sha")) != (
            1, BUNDLE_BYTES, BUNDLE_SHA256, BUNDLE_GIT_BLOB):
        raise ValueError("Manifest does not identify the pinned recovery bundle.")
    entries = manifest.get("parts", [])
    count = (BUNDLE_BYTES + PART_BYTES - 1) // PART_BYTES
    names = [f"part-{i:04d}.bin" for i in range(1, count + 1)]
    if [item.get("path") for item in entries] != names:
        raise ValueError("Missing, reordered or unexpected bundle parts.")
    if sorted(p.name for p in parts.glob("part-*.bin")) != names:
        raise ValueError("The parts directory is incomplete or contains extra parts.")
    blocks = []
    for index, item in enumerate(entries):
        payload = (parts / item["path"]).read_bytes()
        size = min(PART_BYTES, BUNDLE_BYTES - index * PART_BYTES)
        if (item.get("bytes") != size or len(payload) != size or
                hashlib.sha256(payload).hexdigest() != item.get("sha256")):
            raise ValueError("Bundle part checksum/size mismatch: " + item["path"])
        blocks.append(payload)
    payload = b"".join(blocks)
    git_sha = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
    if (len(payload) != BUNDLE_BYTES or hashlib.sha256(payload).hexdigest() != BUNDLE_SHA256
            or git_sha != BUNDLE_GIT_BLOB):
        raise ValueError("Reassembled bundle checksum mismatch.")
    # Validate every input before creating the output; never replace an existing file.
    with output.open("xb") as handle:
        handle.write(payload)
    return {"output": str(output), "bytes": len(payload), "sha256": BUNDLE_SHA256,
            "git_blob_sha": git_sha, "historical_raw_runs_recovered": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path,
                        default=Path(__file__).resolve().parent.parent / "recovery/paper-history.parts")
    parser.add_argument("--output", type=Path, required=True,
                        help="New bundle path; an existing file is never overwritten.")
    args = parser.parse_args()
    print(json.dumps(reassemble(args.parts, args.output)))


if __name__ == "__main__":
    main()
