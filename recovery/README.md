# Recovery of published project materials

The available published versions have been recovered and verified. Original
unpublished performance runs, the historical WSN score mapping and statistical
export contract have **not** been recovered. The author currently has no
accessible old experimental directory or old Git copy.

## Exact snapshots

| Archive / bundle branch | Source commit | Files | Scope |
|---|---|---:|---|
| original_code / original-code | 1a2a6c6d37c667bfbdce70ef3aa73323614baa73 | 165 | First published code, configuration and aggregate reference |
| published_manuscript / published-manuscript | cd49b4c3411721ef93770f6200266d412703d4de | 183 | Original published paper PDFs, TeX, figures and code |
| reviewed_package / reviewed-package | fc90d38396ef85960ecef49409682f27ac895fdc | 211 | Reviewed code/materials, including 18 explicitly new code checks |

The reassembled Git bundle contains the complete four-commit history reachable from these
snapshots. It preserves original commit/tree/blob IDs and bytes, including
binary PDFs and file modes. Old manuscript and figure versions are archived
without endorsing their unreconciled claims. The first published implementation
is not identified as the original experiment-generating revision.

The [read-only recovery workflow](https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications/actions/runs/37621381097)
succeeded. It used a repository token with contents-read permission, fetched
complete Git history and packaged objects without executing experiment code.
It provided the original large PDF that the text-oriented connector could not
download directly. Its snapshots and an independently restored local copy
have identical per-file manifests. Local offline clone, Git fsck and all
Git/SHA-256 checks passed. Python regression: 156 passed, one private-DOCX
check skipped.

## Persistent backup and offline restore

**paper-history.parts/** commits the exact bundle in 14 binary parts, each at
most 512 KiB, plus a per-part checksum manifest. This transport fallback was
used because this session has no terminal GitHub credential; no single large
blob request was retried. Reassembly produces the original
**paper-history.bundle** byte-for-byte as an independent offline backup.
**published_snapshots_manifest.json** records every snapshot's commit/tree,
file path, mode, byte count, Git blob SHA and SHA-256. **recovery_search.json**
records the inspected scope and workflow/artifact provenance.

The reassembly tool rejects missing, reordered, corrupted and extra parts,
checks the complete SHA-256 and Git blob ID, and never overwrites an existing
output. It needs only Python standard-library modules. The committed parts
are durable independently of the expiring Actions artifact.

Bundle SHA-256:
bb88c323f433f0f03a6dfe9f2cd5439c2ba7153705a3130e2d6439bfa4c7c41f.

Restore into a new directory without changing an existing project:

    python tools/reassemble_history_bundle.py --output ../paper-history.bundle
    git clone --branch reviewed-package ../paper-history.bundle restored-project
    git -C restored-project fsck --full
    git -C restored-project switch --detach 1a2a6c6d37c667bfbdce70ef3aa73323614baa73

The delivered **RECOVERED_RELEASES.zip** contains three complete source ZIPs,
the same Git bundle, a manifest, SHA256SUMS, restoration instructions and a
standalone verifier. Its SHA-256 is
292d86f7482f9a489612c8289702e37f323bc1f399d6b0cab6ae6549f76cc68c.
The standalone verification also passes with Python optimization enabled.

Unpack the delivery into the folder containing the downloaded ZIP, then run:

    python verify_backup.py --verify RECOVERED_RELEASES.zip

To create a fresh self-contained delivery from a full clone containing the
pinned commits, use a new output directory:

    python tools/create_recovery_backup.py --output recovery-output

Existing backup files are not overwritten. GitHub Actions retains its download
artifact for 90 days; the committed Git bundle and manifest provide a separate
copy. The local delivery adds the standalone verifier to the CI-sourced
snapshots; source files and the bundle remain unchanged.

## Investigation and remaining gap

Remote branches, PR refs, all PRs/issues and their available comments, project
name/code search, and local reflogs/unreferenced objects were inspected. No
earlier project revision or original raw archive was found in that scope.
The repository metadata reports zero forks; its fork-list endpoint is not
available through the connector. Seven local unreferenced blobs contain this
review's derived statistics, tests, notes and intermediate PDFs; their hashes
and classification are retained in **local_unreferenced_objects.json**.
Locally generated test fixtures and new code-check logs are not historical
experimental evidence.

This investigation cannot establish what remains on an unavailable original
machine, private backup, storage snapshot or different repository. If an old
directory later becomes accessible, the supplied scanner can inventory it:

    python tools/scan_legacy_evidence.py --root "/path/to/old-project-or-backup" --output legacy_inventory.json

It reads only explicitly supplied roots, ignores symlinks and dependency
directories, checks local Git reflogs/unreachable objects, and reads bounded
members of single-level ZIPs without extracting or executing them. It does
not delete, prune or rewrite old files. Candidate run records, aggregates,
synthetic files and test examples remain separate classifications. Finding a
candidate is not a claim that its historical origin has been established.

Confirmed aggregate outcomes remain unchanged. Recovering the missing
generating definitions requires their actual older source/export code or
genuine run archive. New experiments and samples synthesized from means/SDs
cannot restore those original records.
