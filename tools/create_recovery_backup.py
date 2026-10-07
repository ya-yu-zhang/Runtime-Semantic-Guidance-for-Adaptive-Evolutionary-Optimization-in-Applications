"""Archive exact published Git objects without running experiment code."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

SNAPSHOTS = {
    "original_code": "1a2a6c6d37c667bfbdce70ef3aa73323614baa73",
    "published_manuscript": "cd49b4c3411721ef93770f6200266d412703d4de",
    "reviewed_package": "fc90d38396ef85960ecef49409682f27ac895fdc",
}
REFERENCE_SHA256 = "ef13c5f1b8fa43b6bc750c1572439258cf0911c4c89ee9a5a53ca2d846c3b894"


def git(root, *args, data=None):
    return subprocess.check_output(["git", "-C", str(root), *args], input=data,
                                   stderr=subprocess.PIPE)


def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def zip_bytes(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content, mode in entries:
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError("Unsafe archive path.")
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = int(mode, 8) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return stream.getvalue()


def create_backup(root, output, snapshots=SNAPSHOTS, reference_sha256=REFERENCE_SHA256):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "evidence_role": "recovered_published_snapshots",
        "historical_raw_runs_recovered": False,
        "original_generating_revision_identified": False,
        "recovery_method": "exact Git objects; no optimization, resampling or synthesis",
        "snapshots": {},
    }
    cache, payloads = {}, {}
    for label, commit in snapshots.items():
        resolved = git(root, "rev-parse", commit + "^{commit}").decode().strip()
        if resolved != commit:
            raise ValueError("Use complete immutable commit IDs.")
        files, entries = [], []
        tree = git(root, "rev-parse", commit + "^{tree}").decode().strip()
        for record in git(root, "ls-tree", "-rz", commit).split(b"\0"):
            if not record:
                continue
            attributes, name = record.split(b"\t", 1)
            mode, kind, sha = attributes.decode().split()
            path = name.decode()
            if kind != "blob":
                raise ValueError("Submodule backup needs a separate source archive.")
            if sha not in cache:
                cache[sha] = git(root, "cat-file", "blob", sha)
            content = cache[sha]
            assert blob_sha(content) == sha
            if path == "results/planB/planB_results.json" and reference_sha256:
                assert hashlib.sha256(content).hexdigest() == reference_sha256
            files.append({"path": path, "git_blob_sha": sha,
                          "sha256": hashlib.sha256(content).hexdigest(),
                          "bytes": len(content), "mode": mode})
            entries.append((path, content, mode))
        payloads[label + ".zip"] = zip_bytes(entries)
        manifest["snapshots"][label] = {"commit": commit, "tree": tree, "files": files}

    with tempfile.TemporaryDirectory(prefix="paper-backup-") as temporary:
        bare = Path(temporary) / "objects.git"
        subprocess.run(["git", "init", "--bare", str(bare)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        objects = Path(git(root, "rev-parse", "--git-path", "objects").decode().strip())
        if not objects.is_absolute():
            objects = root / objects
        (bare / "objects/info/alternates").write_text(str(objects.resolve()) + "\n")
        refs = []
        for label, commit in snapshots.items():
            ref = "refs/heads/" + label.replace("_", "-")
            git(bare, "update-ref", ref, commit)
            refs.append(ref)
        bundle = Path(temporary) / "paper-history.bundle"
        git(bare, "bundle", "create", str(bundle), *refs)
        payloads[bundle.name] = bundle.read_bytes()

    manifest["reference_sha256"] = reference_sha256
    payloads["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    payloads["README.txt"] = (
        "Recovered published versions, not recovered original performance runs.\n\n"
        "original_code.zip: first published code commit.\n"
        "published_manuscript.zip: original published manuscript package and code.\n"
        "reviewed_package.zip: reviewed implementation/manuscript plus 18 NEW code checks.\n"
        "paper-history.bundle: complete reachable Git history of these three snapshots.\n"
        "manifest.json: commit/tree IDs and exact per-file Git/SHA-256 hashes.\n\n"
        "Offline restore (in a new directory):\n"
        "git clone --branch reviewed-package paper-history.bundle restored-project\n"
        "git -C restored-project fsck --full\n"
        "git -C restored-project switch --detach " + SNAPSHOTS["original_code"] + "\n\n"
        "The initial published code is not identified as the historical generating code.\n"
        "No original run records, score mapping or missing statistical definitions were invented.\n"
        "Old source and original figures are preserved without endorsing their unreconciled claims.\n"
        "Verify with: python tools/create_recovery_backup.py --verify RECOVERED_RELEASES.zip\n"
    ).encode()
    payloads["SHA256SUMS"] = "".join(
        hashlib.sha256(data).hexdigest() + "  " + name + "\n"
        for name, data in sorted(payloads.items())
    ).encode()
    package = output / "RECOVERED_RELEASES.zip"
    package.write_bytes(zip_bytes([(name, data, "100644")
                                  for name, data in sorted(payloads.items())]))
    verify_backup(package, snapshots)
    return package


def verify_backup(package, expected_snapshots=SNAPSHOTS):
    with zipfile.ZipFile(package) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members.")
        checksums = archive.read("SHA256SUMS").decode().splitlines()
        checked = set()
        for line in checksums:
            digest, name = line.split("  ", 1)
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Package checksum mismatch: " + name)
            checked.add(name)
        if checked != set(names) - {"SHA256SUMS"}:
            raise ValueError("Unverified package members.")
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["evidence_role"] == "recovered_published_snapshots"
        assert manifest["historical_raw_runs_recovered"] is False
        assert manifest["original_generating_revision_identified"] is False
        assert {label: item["commit"] for label, item in manifest["snapshots"].items()} == expected_snapshots
        for label, snapshot in manifest["snapshots"].items():
            with zipfile.ZipFile(io.BytesIO(archive.read(label + ".zip"))) as source:
                assert set(source.namelist()) == {item["path"] for item in snapshot["files"]}
                for item in snapshot["files"]:
                    data = source.read(item["path"])
                    assert len(data) == item["bytes"]
                    assert blob_sha(data) == item["git_blob_sha"]
                    assert hashlib.sha256(data).hexdigest() == item["sha256"]
        with tempfile.TemporaryDirectory(prefix="paper-backup-verify-") as temporary:
            bare = Path(temporary) / "verify.git"
            subprocess.run(["git", "init", "--bare", str(bare)], check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            bundle = Path(temporary) / "history.bundle"
            bundle.write_bytes(archive.read("paper-history.bundle"))
            git(bare, "bundle", "verify", str(bundle))
            git(bare, "fetch", str(bundle), "refs/heads/*:refs/heads/*")
            git(bare, "fsck", "--full", "--no-reflogs")
            commits = int(git(bare, "rev-list", "--all", "--count").strip())
            for label, snapshot in manifest["snapshots"].items():
                assert git(bare, "rev-parse", snapshot["commit"] + "^{tree}").decode().strip() == snapshot["tree"]
                actual = {}
                for record in git(bare, "ls-tree", "-rz", snapshot["commit"]).split(b"\0"):
                    if record:
                        attributes, name = record.split(b"\t", 1)
                        actual[name.decode()] = attributes.decode().split()[2]
                assert actual == {item["path"]: item["git_blob_sha"] for item in snapshot["files"]}
    return {"verified": True, "historical_raw_runs_recovered": False,
            "reachable_commits": commits,
            "snapshots": {label: len(item["files"]) for label, item in manifest["snapshots"].items()},
            "package_sha256": hashlib.sha256(Path(package).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        package = args.verify
    else:
        if args.output is None:
            parser.error("--output is required when creating a backup")
        package = create_backup(args.repository_root, args.output)
    print(json.dumps(verify_backup(package)))


if __name__ == "__main__":
    main()
