"""Trust-calibrated fusion of experts with EXP4 (Auer et al., 2002).

Experts provide distributions over the K actions.  The controller samples from
the weight-averaged mixture with uniform exploration gamma and updates expert
weights with importance-weighted reward estimates.  The advisor's normalized
weight is the online trust lambda_t.

Modes
-----
``exp4``        full TCA fusion
``fixed``       fixed mixture (1-lam) * policy + lam * advice (no learning)
``full_trust``  follow the latest advice directly (old "execute advice" design)
``policy_only`` ignore the advisor

Sleeping advisor: when no valid advice is in force (none received yet, or the
latest query was rejected), the advisor expert abstains.  The mixture then uses
the policy and uniform experts only and the advisor weight is not updated, so
the trust weight is learned only from decisions on which advice was in force
(sleeping experts; Freund et al., 1997).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

POLICY, ADVISOR, UNIFORM = 0, 1, 2


def default_gamma(K: int, n_experts: int, horizon: int) -> float:
    horizon = max(1, horizon)
    return float(min(1.0, math.sqrt(K * math.log(n_experts) / ((math.e - 1) * horizon))))


class EXP4Fusion:
    def __init__(self, K: int, mode: str = "exp4", gamma: Optional[float] = None,
                 horizon: int = 200, lambda0: float = 0.3, uniform_weight0: float = 0.1,
                 fixed_lambda: float = 0.5):
        if mode not in ("exp4", "fixed", "full_trust", "policy_only"):
            raise ValueError(f"unknown fusion mode {mode}")
        self.K = K
        self.mode = mode
        self.gamma = default_gamma(K, 3, horizon) if gamma is None else float(gamma)
        self.fixed_lambda = fixed_lambda
        w0 = np.array([max(1e-6, 1.0 - lambda0 - uniform_weight0), max(1e-6, lambda0),
                       max(1e-6, uniform_weight0)])
        self.logw = np.log(w0 / w0.sum())
        self.advisor_active = False
        self.last: Dict = {}
        self.trust_history: List[float] = []

    # ------------------------------------------------------------------ utils
    def _active(self) -> np.ndarray:
        return np.array([True, self.advisor_active, True])

    def weights(self) -> np.ndarray:
        act = self._active()
        lw = np.where(act, self.logw, -np.inf)
        w = np.exp(lw - lw[act].max())
        return w / w.sum()

    @property
    def trust(self) -> float:
        if self.mode == "exp4":
            return float(self.weights()[ADVISOR])
        if self.mode == "fixed":
            return self.fixed_lambda if self.advisor_active else 0.0
        if self.mode == "full_trust":
            return 1.0 if self.advisor_active else 0.0
        return 0.0

    def activate_advisor(self):
        self.advisor_active = True

    # --------------------------------------------------------------- decision
    def distribution(self, pi: np.ndarray, q: np.ndarray, q_raw: Optional[np.ndarray] = None,
                     awake: Optional[bool] = None) -> np.ndarray:
        """Action distribution; ``awake`` says whether valid advice is in force now."""
        K = self.K
        u = np.full(K, 1.0 / K)
        pi = np.asarray(pi, float)
        awake = self.advisor_active if awake is None else (bool(awake) and self.advisor_active)
        if self.mode == "policy_only" or not awake:
            if self.mode == "exp4":
                w = self.weights()
                w = np.array([w[POLICY], 0.0, w[UNIFORM]])
                w = w / w.sum()
                xi = np.stack([pi, u, u])
                p = (1 - self.gamma) * (w @ xi) + self.gamma * u if self.advisor_active else pi
            else:
                p = pi
        elif self.mode == "full_trust":
            p = np.asarray(q_raw if q_raw is not None else q, float)
        elif self.mode == "fixed":
            p = (1 - self.fixed_lambda) * pi + self.fixed_lambda * np.asarray(q, float)
        else:
            w = self.weights()
            xi = np.stack([pi, np.asarray(q, float), u])
            p = (1 - self.gamma) * (w @ xi) + self.gamma * u
        p = np.clip(p, 0, None)
        p = p / p.sum()
        self.last = dict(pi=pi, q=np.asarray(q, float), u=u, p=p, awake=awake)
        return p

    def update(self, action: int, reward: float):
        """EXP4 weight update over the experts awake at this decision; no-op for other modes."""
        self.trust_history.append(self.trust)
        if self.mode != "exp4" or not self.last or not self.advisor_active:
            return
        reward = float(np.clip(reward, 0.0, 1.0))
        p = self.last["p"]
        xi = np.stack([self.last["pi"], self.last["q"], self.last["u"]])
        r_hat = reward / max(p[action], 1e-12)
        y_hat = xi[:, action] * r_hat
        act = np.array([True, bool(self.last.get("awake", True)), True])
        self.logw = np.where(act, self.logw + (self.gamma / self.K) * y_hat, self.logw)
        self.logw -= self.logw[self._active()].max()
