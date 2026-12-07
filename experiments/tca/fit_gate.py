"""Fit the learned advice-value gate on counterfactual data and evaluate it on held-out instances.

    python -m experiments.tca.fit_gate --train results/tca/gate_data_train --holdout results/tca/gate_data_holdout

Segment-level evaluation (decades of gap reduction per query segment, relative to the policy):
* train: out-of-fold (GroupKFold by instance) predictions,
* holdout: models fitted on all training data, evaluated on instances never used for fitting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load(dirs, families=None):
    """Checkpoints from comma-separated result directories.  A directory may carry a family filter,
    e.g. ``results/tca/gate_data_train@train`` (black-box checkpoints only)."""
    out = []
    for item in str(dirs).split(","):
        d, _, f = item.partition("@")
        fam = set(f.split("+")) if f else families
        jobs = json.loads((Path(d) / "jobs.json").read_text())
        out += [cp for j in jobs for cp in j["checkpoints"]
                if fam is None or cp["spec"].split(":")[0] in fam]
    return out


def ci(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    b = [rng.choice(x, len(x)).mean() for _ in range(4000)]
    return tuple(np.percentile(b, [2.5, 97.5]))


def summarize(rows, gate, where, use_oof):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(0)
    out = {}
    for pt in ("blackbox", "uav", "wsn", "all"):
        R = [r for r in rows if pt == "all" or r["ptype"] == pt]
        if not R:
            continue
        ok = [r for r in R if r["ok"]]
        if use_oof:
            pa = np.array([r["oofA"] for r in ok]); pm = np.array([r["oofM"] for r in ok])
        else:
            Xp = np.stack([r["x_post"] for r in ok])
            pa, pm = gate.mA.predict(Xp), gate.mM.predict(Xp)
        dA = np.array([r["dA"] for r in ok]); dM = np.array([r["dM"] for r in ok])
        lam = np.array([gate.choose(a, m) for a, m in zip(pa, pm)])
        post_gain = np.where(lam == 1.0, dA, np.where(lam == 0.5, dM, 0.0))
        # pre-call gate (skipped segments and rejected advice give 0)
        V = gate.mV.predict(np.stack([r["x_pre"] for r in R]))
        ask = V > gate.threshold
        idx = {id(r): i for i, r in enumerate(ok)}
        full = np.array([post_gain[idx[id(r)]] if (r["ok"] and a) else 0.0 for r, a in zip(R, ask)])
        P = np.array([r["out"]["P"].mean() for r in ok])
        out[pt] = dict(
            n=len(R), n_ok=len(ok),
            spearman_dA=float(spearmanr(pa, dA)[0]) if len(ok) > 2 else None,
            always_follow=float(dA.mean()), always_mix=float(dM.mean()),
            post_gate=float(post_gain.mean()), post_gate_ci=list(ci(post_gain, rng)),
            full_gate=float(full.mean()), full_gate_ci=list(ci(full, rng)),
            ask_rate=float(ask.mean()), follow_rate=float((lam == 1).mean()), mix_rate=float((lam == 0.5).mean()),
            policy_gain=float(P.mean()))
        print(f"[{where}] {pt:8} n={len(R):4d}  rho(dA)={out[pt]['spearman_dA']:+.2f}  always follow {dA.mean():+.4f}  "
              f"always mix {dM.mean():+.4f}  gate(post) {post_gain.mean():+.4f} CI [{out[pt]['post_gate_ci'][0]:+.4f},"
              f"{out[pt]['post_gate_ci'][1]:+.4f}]  gate(ask+post) {full.mean():+.4f} CI [{out[pt]['full_gate_ci'][0]:+.4f},"
              f"{out[pt]['full_gate_ci'][1]:+.4f}]  ask {ask.mean():.2f} follow {np.mean(lam == 1):.2f} mix {np.mean(lam == 0.5):.2f}"
              f"  (policy gain {P.mean():.3f})")
    return out


def main(argv=None):
    from core.tca.gate import AdviceGate
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "results/tca/gate_data_train"))
    ap.add_argument("--holdout", default=str(ROOT / "results/tca/gate_data_holdout"))
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--families", default=None, help="restrict to these families, e.g. train,uav,wsn")
    ap.add_argument("--out", default=str(ROOT / "results/tca/gate"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fams = set(args.families.split(",")) if args.families else None
    rows = AdviceGate.dataset(load(args.train, fams))
    gate = AdviceGate(threshold=args.threshold).fit(rows)
    rep = dict(train_oof=summarize(rows, gate, "train-OOF", True))
    if all(Path(d.partition("@")[0], "jobs.json").exists() for d in args.holdout.split(",")):
        rep["holdout"] = summarize(AdviceGate.dataset(load(args.holdout, fams)), gate, "holdout", False)
    gate.save(out / "gate.pkl")
    (out / "gate_report.json").write_text(json.dumps(rep, indent=1))
    print("saved", out / "gate.pkl")


if __name__ == "__main__":
    main()
