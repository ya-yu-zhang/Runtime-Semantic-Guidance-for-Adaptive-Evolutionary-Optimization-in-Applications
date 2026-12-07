"""Statistics, tables and figures from runs.jsonl files.

    python -m experiments.tca.analyze results/tca/e2_controls --ref tca --paired
    python -m experiments.tca.analyze results/tca/e1_main results/tca/e2_controls --ref tca

Writes ``analysis/`` next to the first input directory:
    summary.csv        per (problem, arm): n, median, IQR, mean, std, mean FEs
    pairwise.csv       ref vs each arm per problem: p (Holm), A12, outcome (+/=/-)
    wtl.csv            +/=/- counts per arm
    friedman.json      average ranks, Friedman statistic, Nemenyi critical difference
    advisor.csv        calls, API calls, cache hits, cost, rejection and prediction-hit rates
    cd_diagram.png     critical-difference diagram (if matplotlib is available)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

# Nemenyi critical values q_0.05 for k = 2..20 (Demsar 2006, Table 5 extended)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
       11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489,
       19: 3.517, 20: 3.544}


def load(dirs):
    runs = []
    for d in dirs:
        with open(Path(d) / "runs.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") == "ok":
                    r["_src"] = Path(d).name
                    runs.append(r)
    return runs


def a12(x, y):
    """Vargha-Delaney A12: probability that a value from x is SMALLER (better) than from y."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] < y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(x) * len(y)))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--ref", default="tca")
    ap.add_argument("--paired", action="store_true", help="signed-rank test on seed-matched runs")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--arms", default=None, help="comma-separated subset of arms")
    args = ap.parse_args(argv)

    runs = load(args.dirs)
    if args.arms:
        keep = set(args.arms.split(","))
        runs = [r for r in runs if r["arm"] in keep]
    out = Path(args.dirs[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    by = defaultdict(dict)                      # problem -> arm -> {seed: best}
    for r in runs:
        by[r["problem"]].setdefault(r["arm"], {})[r["seed"]] = r["best"]
    arms = sorted({r["arm"] for r in runs})
    problems = sorted(by)

    # summary
    lines = ["problem,arm,n,median,q1,q3,mean,std"]
    for p in problems:
        for a, d in sorted(by[p].items()):
            v = np.array(list(d.values()))
            lines.append(f"{p},{a},{len(v)},{np.median(v):.6g},{np.percentile(v, 25):.6g},"
                         f"{np.percentile(v, 75):.6g},{v.mean():.6g},{v.std(ddof=1) if len(v) > 1 else 0:.6g}")
    (out / "summary.csv").write_text("\n".join(lines), encoding="utf-8")

    # pairwise vs reference
    rows, wtl = [], defaultdict(lambda: [0, 0, 0])
    for p in problems:
        if args.ref not in by[p]:
            continue
        ref = by[p][args.ref]
        tests = []
        for a in arms:
            if a == args.ref or a not in by[p]:
                continue
            other = by[p][a]
            if args.paired:
                seeds = sorted(set(ref) & set(other))
                x = np.array([ref[s] for s in seeds]); y = np.array([other[s] for s in seeds])
                diff = x - y
                pv = 1.0 if np.allclose(diff, 0) or len(seeds) < 5 else stats.wilcoxon(x, y).pvalue
            else:
                x = np.array(list(ref.values())); y = np.array(list(other.values()))
                pv = 1.0 if len(x) < 5 or len(y) < 5 else stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
            tests.append((a, pv, a12(x, y), float(np.median(x)), float(np.median(y))))
        adj = holm([t[1] for t in tests]) if tests else []
        for (a, pv, eff, mx, my), pa in zip(tests, adj):
            outcome = "=" if pa >= args.alpha else ("+" if mx < my else "-")
            wtl[a][{"+": 0, "=": 1, "-": 2}[outcome]] += 1
            rows.append(f"{p},{a},{pv:.4g},{pa:.4g},{eff:.3f},{outcome}")
    (out / "pairwise.csv").write_text("problem,arm,p_raw,p_holm,A12_ref_better,outcome\n" + "\n".join(rows),
                                      encoding="utf-8")
    (out / "wtl.csv").write_text("arm,ref_better(+),no_difference(=),ref_worse(-)\n" +
                                 "\n".join(f"{a},{w},{t},{l}" for a, (w, t, l) in sorted(wtl.items())),
                                 encoding="utf-8")

    # Friedman + Nemenyi on per-problem medians (problems where all arms are present)
    full = [p for p in problems if all(a in by[p] for a in arms)]
    fr = {}
    if len(full) >= 2 and len(arms) >= 2:
        M = np.array([[np.median(list(by[p][a].values())) for a in arms] for p in full])
        R = np.vstack([stats.rankdata(row) for row in M])
        avg = R.mean(axis=0)
        k, n = len(arms), len(full)
        chi2 = 12 * n / (k * (k + 1)) * (np.sum(avg ** 2) - k * (k + 1) ** 2 / 4)
        cd = Q05.get(k, float("nan")) * math.sqrt(k * (k + 1) / (6 * n))
        fr = dict(arms=arms, problems=full, avg_rank=dict(zip(arms, avg.round(3).tolist())),
                  chi2=float(chi2), p=float(stats.chi2.sf(chi2, k - 1)), nemenyi_cd=cd)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            order = np.argsort(avg)
            fig, ax = plt.subplots(figsize=(7, 0.35 * k + 1.2))
            ax.hlines(range(k), 1, avg[order], color="0.85")
            ax.plot(avg[order], range(k), "o", color="C0")
            ax.set_yticks(range(k)); ax.set_yticklabels([arms[i] for i in order])
            ax.errorbar(avg[order][0], -0.8, xerr=[[0], [cd]], fmt="none", color="C3", capsize=3)
            ax.text(avg[order][0] + cd / 2, -1.2, f"CD = {cd:.2f}", ha="center", color="C3", fontsize=8)
            ax.set_xlabel("average rank (lower is better)"); ax.invert_yaxis()
            fig.tight_layout(); fig.savefig(out / "cd_diagram.png", dpi=200); plt.close(fig)
        except Exception:
            pass
    (out / "friedman.json").write_text(json.dumps(fr, indent=1), encoding="utf-8")

    # advisor statistics
    adv = defaultdict(lambda: defaultdict(list))
    for r in runs:
        a = r.get("advisor")
        if not a or a.get("type") in (None, "none"):
            continue
        s = adv[r["arm"]]
        s["queries"].append(a["queries"]); s["api"].append(a["api_calls"]); s["cache"].append(a["cache_hits"])
        s["cost"].append(a["cost"]); s["rej"].append(a["verifier"]["rejection_rate"])
        s["mem"].append(a["memory"]["hits"]); s["trust"].append(r.get("trust_final", 0))
        if a["predictions"]["hit_rate"] is not None:
            s["hit"].append(a["predictions"]["hit_rate"])
    lines = ["arm,runs,queries_mean,api_calls_total,cache_hits_total,cost_total_usd,rejection_mean,"
             "prediction_hit_mean,memory_hits_mean,trust_final_mean"]
    for a, s in sorted(adv.items()):
        lines.append(f"{a},{len(s['queries'])},{np.mean(s['queries']):.2f},{int(np.sum(s['api']))},"
                     f"{int(np.sum(s['cache']))},{np.sum(s['cost']):.4f},{np.mean(s['rej']):.3f},"
                     f"{np.mean(s['hit']) if s['hit'] else float('nan'):.3f},{np.mean(s['mem']):.2f},"
                     f"{np.mean(s['trust']):.3f}")
    (out / "advisor.csv").write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(runs)} runs, {len(problems)} problems, {len(arms)} arms -> {out}")
    print((out / "wtl.csv").read_text())
    if fr:
        print("avg ranks:", fr["avg_rank"], "CD =", round(fr["nemenyi_cd"], 3))
    print((out / "advisor.csv").read_text())


if __name__ == "__main__":
    main()
