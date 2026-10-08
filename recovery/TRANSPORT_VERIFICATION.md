# Recovery transport verification (2026-10-08)

The terminal could not authenticate a normal GitHub clone. The handoff's
connector fallback is therefore used: 14 binary parts of at most 512 KiB
replace the single bundle path. The reassembly tool produces exactly the
handed-over 6,897,047 bytes, SHA-256
`bb88c323f433f0f03a6dfe9f2cd5439c2ba7153705a3130e2d6439bfa4c7c41f`,
Git blob `c20f065beaa741d6e4b63ac5ee09a8bd0061e80b`.

The commit is constructed on the live GitHub tree and parent
`18e34a640468cc8361ebe067e2bda1584edc6bb1`. The local published-history
checkout is used for verification only; its history is not pushed or used as
a substitute for the live remote parent. The two differences from the restored
review snapshot are the existing recovery workflow and backup generator.

Validation in this handoff session:

- All 18 handoff SHA-256 checksum entries passed; the 12 supplied file blob
  identities were checked before applying them.
- Four standard-library regression cases passed for exact reassembly,
  refusing overwrite, corrupted/missing parts and reordered manifests.
- The reassembled bundle passed an offline clone and `git fsck --full`.
- `python tools/verify_paper_reference.py`,
  `python tools/audit_paper_provenance.py --check` and
  `python tools/sync_paper_results.py --check` passed.
- Frozen result SHA-256 remains
  `ef13c5f1b8fa43b6bc750c1572439258cf0911c4c89ee9a5a53ca2d846c3b894`.

`handoff_regression.log` preserves the previous session's reported full
regression: **156 passed, 1 skipped, 14 warnings**. That suite was not rerun in
this session: pytest, torch, opfunu and networkx are absent from this runtime.
The four transport tests above were run with `python -m unittest
 tests.test_recovery_bundle_parts -v` (on a single command line).

No optimization runs were performed for this transport change. Published
snapshots and the existing 18 reduced code checks do not recover original
run-level records or establish historical WSN/statistical definitions.
