"""Check CEC implementations: no point may score below the documented optimum.

    python -m experiments.tca.check_benchmarks            # all suites used in the paper
    python -m experiments.tca.check_benchmarks --fes 50000

For each function the script (1) evaluates the stored global optimum,
(2) samples random points and (3) runs jSO as an adversarial probe.  Any value
below f_global means the implementation is defective for that function and
dimension; results on such functions must not be reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SUITES = [("cec2020", 10, [20]), ("cec2022", 12, [10, 20])]


def main(argv=None):
    import warnings
    warnings.filterwarnings("ignore")
    from opfunu.cec_based import cec2020, cec2022
    from baselines.jso import JSO
    mods = {"cec2020": cec2020, "cec2022": cec2022}
    ap = argparse.ArgumentParser()
    ap.add_argument("--fes", type=int, default=50000)
    ap.add_argument("--out", default=str(ROOT / "results" / "tca" / "benchmark_check.json"))
    args = ap.parse_args(argv)
    report = []
    for suite, n, dims in SUITES:
        for d in dims:
            for i in range(1, n + 1):
                f = getattr(mods[suite], f"F{i}{suite[3:]}")(ndim=d)
                fg = float(f.f_global)
                at_opt = float(f.evaluate(f.x_global))
                rng = np.random.default_rng(0)
                rand_min = min(float(f.evaluate(rng.uniform(f.lb, f.ub))) for _ in range(2000))
                _, probe, _ = JSO(d, (float(f.lb[0]), float(f.ub[0])), max_fes=args.fes, seed=0).optimize(f.evaluate)
                ok = abs(at_opt - fg) < 1e-6 and rand_min >= fg - 1e-6 and probe >= fg - 1e-6
                report.append(dict(problem=f"{suite}:f{i}:d{d}", f_global=fg, f_at_optimum=at_opt,
                                   random_min=rand_min, jso_probe=float(probe), ok=bool(ok)))
                print(f"{suite}:f{i}:d{d:<3} f*={fg:<7g} probe={probe:<12.6g} {'ok' if ok else 'DEFECTIVE'}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    bad = [r["problem"] for r in report if not r["ok"]]
    print("defective:", bad if bad else "none")


if __name__ == "__main__":
    main()
