"""Stratified development-instance selection (route A, v2).

Draw a pool of development instances from the same generators as the application problems
(uav/wsn x medium/large, dev1..dev30), measure each instance's hardness by the policy-only final
quality (no LLM, 1 seed, 50k FEs), and pick instances at evenly spaced hardness quantiles so that the
gate's training data cover the generator's full hardness range.  Every 4th selected instance (by
hardness rank) goes to the gate hold-out set.  Test instances (fixed and v2 "testK") are never touched.

    python -m experiments.tca.dev_pool
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

POOL = 30
PICK = 12          # per family x scale
ALREADY_USED = {"uav:medium": range(1, 7), "uav:large": range(1, 4),
                "wsn:medium": range(1, 7), "wsn:large": range(1, 4)}


def hardness(spec):
    import warnings; warnings.filterwarnings("ignore")
    from core.tca import TCAConfig, TCAOptimizer
    from experiments.tca.problems import make_problem
    P = make_problem(spec)
    tc = TCAConfig(max_fes=50000, seed=0, advisor="none", policy_path=str(ROOT / "results/tca/policy/policy.pt"))
    o = TCAOptimizer(P.objective, P.dim, P.bounds, tc, domain=P.domain, problem_text=P.problem_text)
    o.optimize()
    lb = -58.0 if spec.startswith("wsn") else 0.0
    f = float(o.ccca.best_fitness)
    return spec, f, float(np.log10(max(f - lb, 0) + 1e-8))


def main():
    out = ROOT / "results/tca/dev_pool"
    out.mkdir(parents=True, exist_ok=True)
    specs = [f"{fs}:dev{k}" for fs in ALREADY_USED for k in range(1, POOL + 1)]
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(hardness, specs))
    H = {s: dict(final=f, log_gap=g) for s, f, g in res}
    sel = {"gate_train": [], "gate_holdout": []}
    for fs in ALREADY_USED:
        pool = sorted([s for s in H if s.startswith(fs + ":")], key=lambda s: H[s]["log_gap"])
        idx = np.unique(np.round(np.linspace(0, len(pool) - 1, PICK)).astype(int))
        chosen = [pool[i] for i in idx]
        for r, s in enumerate(chosen):
            sel["gate_holdout" if r % 4 == 2 else "gate_train"].append(s)
        print(fs, "hardness range", f"{H[pool[0]]['log_gap']:.3f} .. {H[pool[-1]]['log_gap']:.3f}",
              "chosen", [s.split(":")[-1] for s in chosen])
    (out / "pool.json").write_text(json.dumps(dict(hardness=H, selection=sel), indent=1))
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
