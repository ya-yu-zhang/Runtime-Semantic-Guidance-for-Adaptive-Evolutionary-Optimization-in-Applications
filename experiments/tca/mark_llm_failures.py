"""Mark runs whose advisor was cut off by the API (key or credit limit) as invalid.

    python -m experiments.tca.mark_llm_failures results/tca/v2_e2_gate_ablation [...]

A run in which LLM calls were refused because the API key's spending limit was exhausted ran (partly)
without advice; it is not a valid run of its arm.  Such runs get status ``llm_error`` in runs.jsonl
(the original file is kept as runs.jsonl.bak): every analysis skips them and ``run.py`` re-runs them
on resume.  Isolated transient failures (timeouts, connection resets) are part of normal operation
and are left unchanged.
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

FATAL = ("key limit", "limit exceeded", "insufficient credits", "402", "401")


def fatal(err) -> bool:
    s = str(err).lower()
    return any(k in s for k in FATAL)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    args = ap.parse_args(argv)
    for d in map(Path, args.dirs):
        bad = Counter()
        for line in open(d / "llm_calls.jsonl", encoding="utf-8"):
            c = json.loads(line)
            if c.get("error") and fatal(c["error"]):
                bad[(c["arm"], c["problem"], c["seed"])] += 1
        runs = [json.loads(l) for l in open(d / "runs.jsonl", encoding="utf-8")]
        n = Counter()
        for r in runs:
            k = (r["arm"], r["problem"], r["seed"])
            if k in bad and r.get("status") == "ok":
                r["status"] = "llm_error"
                r["error"] = f"{bad[k]} LLM calls refused (API key limit)"
                n[r["arm"]] += 1
        if n:
            bak = d / "runs.jsonl.bak"
            if not bak.exists():
                shutil.copy(d / "runs.jsonl", bak)
            with open(d / "runs.jsonl", "w", encoding="utf-8") as f:
                for r in runs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(d.name, dict(n) or "no runs affected")


if __name__ == "__main__":
    main()
