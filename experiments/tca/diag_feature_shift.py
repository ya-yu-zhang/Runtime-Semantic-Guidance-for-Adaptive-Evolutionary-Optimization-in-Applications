"""Diagnosis only (no tuning): are the test application instances inside the feature range of the
gate's training data?  Runs the policy alone (no LLM) and records the gate's pre-call features at the
10 candidate query points, then compares them with the counterfactual training checkpoints.

    python -m experiments.tca.diag_feature_shift
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FIELDS = ["over_frac", "overrun_rel", "makespan_rel", "imbalance_rel", "late_critical", "latency_rel",
          "coverage_rel", "risk_coverage", "disconnected_frac", "close_frac"]


def trace(spec, seed, max_fes=50000):
    from core.tca import TCAConfig, TCAOptimizer
    from experiments.tca.problems import make_problem
    P = make_problem(spec)
    tc = TCAConfig(max_fes=max_fes, seed=seed, advisor="none",
                   policy_path=str(ROOT / "results/tca/policy/policy.pt"))
    rec, k = [], [0]
    holder = {}

    def hook(*a):
        o = holder["o"]
        prog = o.ccca.n_evals / max_fes
        if k[0] < 10 and prog >= (k[0] + 0.5) / 10:
            k[0] += 1
            rec.append(o.domain.summary_features(o.ccca.best_position))

    o = TCAOptimizer(P.objective, P.dim, P.bounds, tc, domain=P.domain, problem_text=P.problem_text,
                     transition_hook=hook)
    holder["o"] = o
    res = o.optimize()
    return rec, float(o.ccca.best_fitness)


def job(a):
    import warnings; warnings.filterwarnings("ignore")
    s, seed = a
    r, f = trace(s, seed)
    return s, seed, r, f


def main():
    from concurrent.futures import ProcessPoolExecutor
    train = json.loads((ROOT / "results/tca/gate_data_train/jobs.json").read_text())
    tr = {}
    for j in train:
        fam = j["spec"].split(":")[0]
        if fam in ("uav", "wsn"):
            for cp in j["checkpoints"]:
                tr.setdefault(fam, []).append(cp["summary"])
    specs = ["uav:medium", "uav:large", "wsn:medium", "wsn:large"]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(job, [(s, sd) for s in specs for sd in (0, 1)]))
    out = {}
    for s in specs:
        fam = s.split(":")[0]
        T = tr[fam]
        R = [x for (ss, _, r, _) in res if ss == s for x in r]
        finals = [f for (ss, _, _, f) in res if ss == s]
        row = {}
        print(f"\n{s}  policy-only final {np.mean(finals):.3f}")
        for k in FIELDS:
            if k not in R[0]:
                continue
            tv = np.array([t[k] for t in T]); te = np.array([r[k] for r in R])
            lo, hi = np.percentile(tv, [1, 99])
            outside = float(np.mean((te < lo) | (te > hi)))
            row[k] = dict(train_p1=float(lo), train_p99=float(hi), train_med=float(np.median(tv)),
                          test_med=float(np.median(te)), test_max=float(te.max()), share_outside=outside)
            flag = "  <-- OUT" if outside > 0.3 else ""
            print(f"  {k:18} train [{lo:8.3f},{hi:8.3f}] med {np.median(tv):8.3f} | test med {np.median(te):8.3f}"
                  f" max {te.max():8.3f}  outside {outside:.2f}{flag}")
        out[s] = dict(final=float(np.mean(finals)), features=row)
    d = ROOT / "results/tca/diag_feature_shift"
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
