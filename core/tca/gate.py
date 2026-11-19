"""Learned advice-value gate (route A): when to ask and how much to trust.

Two models are fitted on counterfactual data (experiments/tca/counterfactual.py, training and
development instances only):

* post-advice models  dA(x_post), dM(x_post): predicted gain (decades of gap reduction over one
  query segment) of following the advice (lambda = 1) or mixing it 50/50 with the policy
  (lambda = 0.5), relative to the policy alone.  The gate uses lambda = argmax over {0, 0.5, 1}
  of {0, dM, dA}.
* pre-call model  V(x_pre): predicted realized gain of asking, i.e. of the post-advice choice
  made by the out-of-fold post models (0 when the advice is rejected).  The gate asks if V > c.

Features use only quantities available at decision time: the evidence card, the policy's
distribution, the numeric summary of the current best solution (application problems) and the
problem type (black-box, UAV, WSN); the post model adds the advice distribution.
"""

from __future__ import annotations

import pickle
from typing import Dict, List, Optional, Sequence

import numpy as np

CARD_FIELDS = ["progress", "diversity", "diversity_trend", "fdc", "dispersion", "nbc_ratio",
               "skewness", "success_rate", "stagnation", "policy_entropy"]
UAV_FIELDS = ["over_frac", "overrun_rel", "makespan_rel", "imbalance_rel", "late_critical", "latency_rel"]
WSN_FIELDS = ["coverage_rel", "risk_coverage", "disconnected_frac", "close_frac"]
GENERIC = ["explore", "exploit", "diversify", "intensify", "restart"]


def _entropy(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1)
    return float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0


def problem_type(family_or_domain) -> str:
    name = family_or_domain if isinstance(family_or_domain, str) else type(family_or_domain).__name__.lower()
    if "uav" in name:
        return "uav"
    if "wsn" in name:
        return "wsn"
    return "blackbox"


def pre_features(card: Dict[str, float], pi: Sequence[float], actions: Sequence[str],
                 summary: Dict[str, float], ptype: str) -> np.ndarray:
    pi = np.asarray(pi, float)
    dom = np.array([not a in GENERIC for a in actions])
    f = [float(card.get(k, 0.0)) for k in CARD_FIELDS]
    f += [_entropy(pi), float(pi.max()), float(pi[dom].sum()) if dom.any() else 0.0]
    f += [float(ptype == "uav"), float(ptype == "wsn")]
    f += [float(summary.get(k, 0.0)) for k in UAV_FIELDS + WSN_FIELDS]
    return np.asarray(f, float)


def post_features(x_pre: np.ndarray, pi: Sequence[float], q: Sequence[float], actions: Sequence[str]) -> np.ndarray:
    pi, q = np.asarray(pi, float), np.asarray(q, float)
    top = int(np.argmax(q))
    name = actions[top]
    onehot = [float(name == g) for g in GENERIC] + [float(name not in GENERIC)]
    f = [_entropy(q), float(q.max()), 0.5 * float(np.abs(pi - q).sum()), float(pi[top]),
         float(np.argmax(pi) == top)]
    return np.concatenate([x_pre, onehot, f])


def _model():
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                                     min_samples_leaf=10, random_state=0)


class AdviceGate:
    def __init__(self, threshold: float = 0.0):
        self.threshold = threshold
        self.mA = self.mM = self.mV = None
        self.meta: Dict = {}

    # ------------------------------------------------------------------ fitting
    @staticmethod
    def dataset(checkpoints: List[dict]):
        rows = []
        for cp in checkpoints:
            ptype = problem_type(cp["family"])
            xp = pre_features(cp["card"], cp["pi"], cp["actions_names"], cp.get("summary") or {}, ptype)
            r = dict(x_pre=xp, ok=bool(cp.get("ok")), group=cp["spec"], ptype=ptype)
            if cp.get("ok"):
                o = {b: np.asarray(cp["out"][b]) for b in ("P", "A", "M")}
                r.update(x_post=post_features(xp, cp["pi"], cp["q"], cp["actions_names"]),
                         dA=float(o["A"].mean() - o["P"].mean()), dM=float(o["M"].mean() - o["P"].mean()),
                         out=o)
            rows.append(r)
        return rows

    def fit(self, rows, folds: int = 5):
        from sklearn.model_selection import GroupKFold
        ok = [r for r in rows if r["ok"]]
        Xp = np.stack([r["x_post"] for r in ok])
        yA = np.array([r["dA"] for r in ok])
        yM = np.array([r["dM"] for r in ok])
        g = np.array([r["group"] for r in ok])
        oofA, oofM = np.zeros(len(ok)), np.zeros(len(ok))
        for tr, te in GroupKFold(n_splits=min(folds, len(set(g)))).split(Xp, yA, g):
            oofA[te] = _model().fit(Xp[tr], yA[tr]).predict(Xp[te])
            oofM[te] = _model().fit(Xp[tr], yM[tr]).predict(Xp[te])
        for r, a, m in zip(ok, oofA, oofM):
            r["oofA"], r["oofM"] = float(a), float(m)
            lam = self.choose(a, m)
            r["realized"] = 0.0 if lam == 0 else (r["dA"] if lam == 1.0 else r["dM"])
        self.mA = _model().fit(Xp, yA)
        self.mM = _model().fit(Xp, yM)
        Xv = np.stack([r["x_pre"] for r in rows])
        yV = np.array([r.get("realized", 0.0) for r in rows])
        self.mV = _model().fit(Xv, yV)
        self.meta = dict(n=len(rows), n_ok=len(ok), groups=sorted(set(r["group"] for r in rows)))
        return self

    # --------------------------------------------------------------- deciding
    @staticmethod
    def choose(dA: float, dM: float) -> float:
        best = max((0.0, 0.0), (dM, 0.5), (dA, 1.0))
        return best[1]

    def value_of_asking(self, x_pre: np.ndarray) -> float:
        return float(self.mV.predict(x_pre[None])[0])

    def should_ask(self, x_pre: np.ndarray) -> bool:
        return self.value_of_asking(x_pre) > self.threshold

    def trust(self, x_post: np.ndarray) -> float:
        return self.choose(float(self.mA.predict(x_post[None])[0]), float(self.mM.predict(x_post[None])[0]))

    # ------------------------------------------------------------------- io
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "AdviceGate":
        with open(path, "rb") as f:
            return pickle.load(f)
