"""Pack the records behind the v3 manuscript into one archive for a data repository (e.g. Zenodo).

    python -m experiments.tca.make_release [--out release/tca_eswa_v3_data.zip]

The archive holds the frozen models, the counterfactual data, every per-run and per-call record of the
reported experiments, the recorded LLM responses (cache) and the analysis outputs, together with a
README and a SHA-256 manifest of every file. The code that produced and analyses them is in the
repository at the commit recorded in each experiment's manifest.json.
"""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "tca"

# directories (and their run logs) used by the manuscript, supplement and figures
DIRS = {
    "policy": "learned macro-strategy policy (policy.pt) and its training log",
    "dev_pool": "hardness-stratified selection of development instances (pool.json)",
    "diag_feature_shift": "feature-range diagnosis of the first test pilot (no tuning)",
    "gate_data_train": "counterfactual labels, training functions and first development instances",
    "gate_data_holdout": "counterfactual labels, held-out development instances (first set)",
    "gate_data_train_v2": "counterfactual labels, stratified development instances (gate training)",
    "gate_data_holdout_v2": "counterfactual labels, stratified development instances (gate holdout)",
    "gate": "first gate (used only in the test pilot)",
    "gate_v2": "frozen gate used in all test experiments (gate.pkl, FROZEN_SHA256.txt)",
    "gate_validation": "validation of the first gate on held-out development instances",
    "v2_gate_validation": "validation of the per-segment gate on held-out development instances",
    "v2_gate_validation_pool": "validation of the pooled (final) gate on held-out development instances",
    "gate_test_pilot": "test pilot of the first gate on the original test instances (Appendix A)",
    "v2_e1_main": "E1 main comparison on the test set",
    "v2_e2_gate_ablation": "E2 gate ablations",
    "v2_e3_semantic": "E3 anonymized advisor input",
    "v2_e4_corruption": "E4 adversarial advice",
    "v2_e5_budget": "E5 call budget, threshold and 200k FEs",
    "v2_e6_robustness": "E6 second LLM (gpt-oss-20b)",
    "v3_online_dev": "design of the online check (development instances, offline advisor)",
    "v3_online_test": "online check on the test set (corrupted, honest and gpt-oss-20b advice)",
    "v2_analysis": "statistical analyses behind the result tables",
    "llm_cache": "recorded LLM responses keyed by request hash; allows replay without API calls",
}
FILES = {
    "prompt_example.json": "logged prompt/response example reproduced in Appendix B",
    "spend_extension.json": "API spend ledger of the seed extension of E2, E3, E5 and E6",
}
LOGS = ["ext_e2.log", "ext_e3.log", "ext_e5.log", "ext_e6.log"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def readme(commit, gate_sha):
    lines = [
        "# Records for: When Is Large Language Model Advice Worth Asking For?",
        "",
        "Counterfactually learned gating of runtime LLM advice for evolutionary optimization.",
        "",
        f"Code: the project repository at commit `{commit}` (release tag `eswa-v3`).",
        "Unpack this archive into `results/tca/` of a checkout of that commit; the scripts in",
        "`experiments/tca/` and `paper/eswa_v2/` then regenerate every table and figure:",
        "",
        "```",
        "python -m experiments.tca.analyze_gate_validation results/tca/v2_e1_main ...   # see experiments/tca/README.md",
        "python -m experiments.tca.make_figures",
        "python paper/eswa_v2/build_v3.py && python paper/eswa_v2/build_sm_v3.py",
        "```",
        "",
        "Re-running an experiment with `python -m experiments.tca.run --config <config> --llm-mode replay`",
        "answers every LLM request from the recorded responses in `llm_cache/`; no API key is needed for",
        "the reported seeds (a request that is not in the cache is reported as an error).",
        "",
        f"Frozen gate `gate_v2/gate.pkl`, SHA-256 `{gate_sha}`.",
        "",
        "## Contents",
        "",
        "Each experiment directory holds `manifest.json` (configuration, code commit, package versions),",
        "`runs.jsonl` (one record per run: final quality, convergence trace, decisions) and",
        "`llm_calls.jsonl` (one record per LLM call: request hash, tokens, cost, verifier outcome, gate decision).",
        "Counterfactual directories hold `jobs.json` and the labelled states.",
        "",
    ]
    lines += [f"- `{d}/`: {t}" for d, t in DIRS.items()]
    lines += [f"- `{f}`: {t}" for f, t in FILES.items()]
    lines += ["- `logs/`: console logs of the runs", "", "`MANIFEST.sha256` lists the SHA-256 of every file.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "release" / "tca_eswa_v3_data.zip"))
    out = Path(ap.parse_args(argv).out)
    out.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    gate_sha = sha256(R / "gate_v2" / "gate.pkl")
    entries = []
    for d in DIRS:
        assert (R / d).is_dir(), d
        entries += [(p, p.relative_to(R).as_posix()) for p in sorted((R / d).rglob("*")) if p.is_file()]
        log = R / (d + ".log")
        if log.exists():
            entries.append((log, "logs/" + log.name))
    entries += [(R / f, f) for f in FILES]
    entries += [(R / f, "logs/" + f) for f in LOGS if (R / f).exists()]
    manifest = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p, arc in entries:
            z.write(p, arc)
            manifest.append(f"{sha256(p)}  {arc}")
        z.writestr("MANIFEST.sha256", "\n".join(manifest) + "\n")
        z.writestr("README.md", readme(commit, gate_sha))
    info = dict(archive=out.name, files=len(entries), bytes=out.stat().st_size, sha256=sha256(out),
                code_commit=commit, gate_sha256=gate_sha)
    out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
