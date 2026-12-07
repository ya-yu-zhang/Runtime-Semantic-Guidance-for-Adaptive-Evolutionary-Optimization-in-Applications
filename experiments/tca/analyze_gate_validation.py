"""Final-quality analysis of the learned-gate runs (validation, test pilot and the v2 experiments).

    python -m experiments.tca.analyze_gate_validation results/tca/gate_validation
    python -m experiments.tca.analyze_gate_validation results/tca/v2_e1_main,results/tca/v2_e2_gate_ablation \
        --ref gated --out results/tca/v2_analysis/e2.json

Several run directories can be combined (comma-separated); comparisons are paired by (problem, seed)
over the keys both arms share.  Quality is the log10 gap to the known optimum or lower bound
(train 0, CEC2022 documented optima, uav 0, wsn -58), so differences are in decades.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, rankdata, wilcoxon

LB = {"train": 0.0, "uav": 0.0, "wsn": -58.0}
# documented CEC2022 optima (F1..F12)
CEC2022_OPT = [300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700]
FAM = {"train": "blackbox", "cec2022": "blackbox", "uav": "uav", "wsn": "wsn"}


def lower_bound(r):
    if r["family"] == "cec2022":
        return float(CEC2022_OPT[int(r["problem"].split(":")[1].lstrip("f")) - 1])
    return LB[r["family"]]


def load(dirs):
    q, calls, cost, info = {}, defaultdict(int), defaultdict(float), {}
    for d in dirs:
        d = Path(d)
        for l in open(d / "runs.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r.get("status") != "ok":
                continue
            q[(r["arm"], r["problem"], r["seed"])] = np.log10(max(r["best"] - lower_bound(r), 0) + 1e-8)
            info[(r["arm"], r["problem"], r["seed"])] = r
        cp = d / "llm_calls.jsonl"
        if cp.exists():
            for l in open(cp, encoding="utf-8"):
                c = json.loads(l)
                if (c["arm"], c["problem"], c["seed"]) not in q:   # calls of invalid runs (status != ok)
                    continue
                calls[c["arm"]] += 1
                cost[c["arm"]] += c.get("cost") or 0.0
    return q, dict(calls), dict(cost), info


def fam_of(problem):
    return FAM[problem.split(":")[0]]


def compare(q, ref, arms, verbose=True):
    rep = {}
    for fam in ("blackbox", "uav", "wsn", "all"):
        for other in arms:
            if other == ref:
                continue
            K = sorted(k[1:] for k in q if k[0] == ref and (other,) + k[1:] in q
                       and (fam == "all" or fam_of(k[1]) == fam))
            if not K:
                continue
            diff = np.array([q[(other,) + k] - q[(ref,) + k] for k in K])   # > 0: ref better
            w, l = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
            p_sign = binomtest(w, w + l).pvalue if w + l else 1.0
            p_w = wilcoxon(diff).pvalue if np.any(np.abs(diff) > 1e-12) else 1.0
            rep[f"{fam}:{ref}_vs_{other}"] = dict(n=len(K), wins=w, losses=l, p_sign=float(p_sign),
                                                  p_wilcoxon=float(p_w), mean_decades=float(diff.mean()))
            if verbose:
                print(f"{fam:8} {ref} vs {other:16} {w:3d}/{l:3d}  mean {diff.mean():+.4f} dec  "
                      f"sign p={p_sign:.3g}  wilcoxon p={p_w:.3g}")
    return rep


def ranks(q, arms, verbose=True):
    """Average rank of each arm over (problem, seed) cases that every arm has, per family (Friedman)."""
    out = {}
    for fam in ("blackbox", "uav", "wsn", "all"):
        keys = sorted({k[1:] for k in q if fam == "all" or fam_of(k[1]) == fam})
        keys = [k for k in keys if all((a,) + k in q for a in arms)]
        if len(keys) < 2 or len(arms) < 3:
            continue
        M = np.array([[q[(a,) + k] for a in arms] for k in keys])
        R = np.apply_along_axis(rankdata, 1, M)
        p = friedmanchisquare(*M.T).pvalue
        out[fam] = dict(n=len(keys), mean_rank={a: float(r) for a, r in zip(arms, R.mean(0))}, friedman_p=float(p))
        if verbose:
            order = sorted(arms, key=lambda a: out[fam]["mean_rank"][a])
            print(f"{fam:8} n={len(keys):3d} Friedman p={p:.2g}  " +
                  "  ".join(f"{a} {out[fam]['mean_rank'][a]:.2f}" for a in order))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="?", default="results/tca/gate_validation")
    ap.add_argument("--ref", default="gated")
    ap.add_argument("--arms", default=None, help="restrict to these arms (comma-separated)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    dirs = args.dirs.split(",")
    q, calls, cost, info = load(dirs)
    arms = args.arms.split(",") if args.arms else sorted({k[0] for k in q})
    q = {k: v for k, v in q.items() if k[0] in arms}
    rep = dict(calls=calls, cost=cost)
    print("== paired comparisons")
    rep["compare"] = compare(q, args.ref, arms)
    print("\n== mean ranks (lower is better)")
    rep["ranks"] = ranks(q, arms)
    print("\n== per problem mean log10 gap (lower is better)")
    probs = sorted({k[1] for k in q})
    print(f"{'problem':22}" + "".join(f"{a[:13]:>14}" for a in arms))
    rep["per_problem"] = {}
    for p in probs:
        m = {a: float(np.mean([v for k, v in q.items() if k[0] == a and k[1] == p]))
             for a in arms if any(k[0] == a and k[1] == p for k in q)}
        rep["per_problem"][p] = m
        print(f"{p:22}" + "".join(f"{m[a]:14.4f}" if a in m else f"{'-':>14}" for a in arms))
    # LLM calls per run for each arm
    runs_per_arm = defaultdict(int)
    for k in q:
        runs_per_arm[k[0]] += 1
    rep["calls_per_run"] = {a: calls.get(a, 0) / runs_per_arm[a] for a in arms if runs_per_arm[a]}
    print("\ncalls/run", {a: round(v, 2) for a, v in rep["calls_per_run"].items()},
          "cost", {a: round(c, 4) for a, c in cost.items()})
    out = Path(args.out) if args.out else Path(dirs[0]) / "analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
