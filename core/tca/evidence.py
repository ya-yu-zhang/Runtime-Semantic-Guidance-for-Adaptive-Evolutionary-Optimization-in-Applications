"""Evidence card: landscape and search-dynamics features at zero extra FEs.

All features are computed from the current population and its fitness values,
which the executor has already evaluated.  No objective function call is made.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np

# Fixed qualitative cut-points (low < c1 <= medium < c2 <= high).  They are part
# of the method specification and must not be tuned on test problems.
CUTPOINTS: Dict[str, tuple] = {
    "progress": (1 / 3, 2 / 3),
    "diversity": (0.05, 0.20),
    "diversity_trend": (-0.01, 0.01),
    "fdc": (0.15, 0.50),
    "dispersion": (0.50, 0.90),
    "nbc_ratio": (1.50, 3.00),
    "skewness": (-0.5, 0.5),
    "success_rate": (0.30, 0.55),
    "stagnation": (1, 3),            # decision intervals without best improvement
    "policy_entropy": (0.40, 0.80),
}

POLICY_FEATURES = [
    "progress", "diversity", "diversity_trend", "fdc", "dispersion",
    "nbc_ratio", "skewness", "success_rate", "stagnation",
]

FIELD_DESCRIPTIONS = {
    "progress": "fraction of the evaluation budget used",
    "diversity": "mean distance to the population centroid / search-range diagonal",
    "diversity_trend": "change of diversity over the last three decision intervals",
    "fdc": "fitness-distance correlation to the current best (high: big-valley structure)",
    "dispersion": "mean pairwise distance of the best 10% / of all solutions (low: elites cluster)",
    "nbc_ratio": "mean nearest-better distance / mean nearest-neighbour distance (high: several basins)",
    "skewness": "skewness of the population fitness distribution",
    "success_rate": "fraction of the population better than the previous interval's median",
    "stagnation": "decision intervals since the best solution last improved",
    "policy_entropy": "normalized entropy of the learned controller (high: controller is unsure)",
}


def level(name: str, value: float) -> str:
    c1, c2 = CUTPOINTS[name]
    if value < c1:
        return "low"
    if value < c2:
        return "medium"
    return "high"


@dataclass
class EvidenceCard:
    values: Dict[str, float]
    levels: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.levels:
            self.levels = {k: level(k, v) for k, v in self.values.items() if k in CUTPOINTS}

    def policy_state(self) -> np.ndarray:
        v = self.values
        return np.array([
            v["progress"], v["diversity"], v["diversity_trend"] * 10.0, v["fdc"],
            v["dispersion"], min(v["nbc_ratio"], 10.0) / 10.0, np.tanh(v["skewness"]),
            v["success_rate"], min(v["stagnation"], 10.0) / 10.0,
        ], dtype=np.float32)

    def similarity_vector(self) -> np.ndarray:
        """Vector used by the advice memory (policy state plus entropy)."""
        return np.append(self.policy_state(), self.values.get("policy_entropy", 0.0)).astype(float)

    def to_prompt_lines(self) -> List[str]:
        lines = []
        for k in CUTPOINTS:
            if k in self.values:
                lines.append(f"- {k} = {self.values[k]:.3g} ({self.levels[k]}): {FIELD_DESCRIPTIONS[k]}")
        return lines

    def to_dict(self) -> Dict:
        return asdict(self)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


class EvidenceTracker:
    """Keeps the short history needed for trend and success-rate features."""

    def __init__(self, lb, ub, dim: int):
        lb = np.broadcast_to(np.asarray(lb, dtype=float), (dim,))
        ub = np.broadcast_to(np.asarray(ub, dtype=float), (dim,))
        self.diag = float(np.linalg.norm(ub - lb)) or 1.0
        self.div_hist: List[float] = []
        self.prev_median: Optional[float] = None
        self.best_hist: List[float] = []
        self.stagnation = 0

    def card(self, pop: np.ndarray, fit: np.ndarray, progress: float,
             policy_entropy: float = 0.0) -> EvidenceCard:
        pop = np.asarray(pop, dtype=float)
        fit = np.asarray(fit, dtype=float)
        finite = np.isfinite(fit)
        if finite.sum() >= 2:
            pop, fit = pop[finite], fit[finite]
        n = len(fit)

        centroid = pop.mean(axis=0)
        diversity = float(np.mean(np.linalg.norm(pop - centroid, axis=1)) / self.diag)
        self.div_hist.append(diversity)
        ref = self.div_hist[-4] if len(self.div_hist) >= 4 else self.div_hist[0]
        trend = diversity - ref

        best_idx = int(np.argmin(fit))
        d_best = np.linalg.norm(pop - pop[best_idx], axis=1)
        fdc = _safe_corr(fit, d_best)

        dist = np.linalg.norm(pop[:, None, :] - pop[None, :, :], axis=2)
        iu = np.triu_indices(n, 1)
        mean_all = float(dist[iu].mean()) if n > 1 else 0.0
        k = max(2, int(np.ceil(0.1 * n)))
        elite = np.argsort(fit)[:k]
        de = dist[np.ix_(elite, elite)]
        mean_elite = float(de[np.triu_indices(k, 1)].mean()) if k > 1 else 0.0
        dispersion = mean_elite / mean_all if mean_all > 1e-12 else 0.0

        np.fill_diagonal(dist, np.inf)
        nn = dist.min(axis=1)
        order = np.argsort(fit)
        nb = []
        for rank, i in enumerate(order[1:], start=1):
            nb.append(dist[i, order[:rank]].min())
        nb_mean = float(np.mean(nb)) if nb else 0.0
        nn_mean = float(np.mean(nn[np.isfinite(nn)])) if n > 1 else 0.0
        nbc_ratio = nb_mean / nn_mean if nn_mean > 1e-12 else 1.0

        sd = fit.std()
        skew = float(np.mean(((fit - fit.mean()) / sd) ** 3)) if sd > 1e-12 else 0.0

        median = float(np.median(fit))
        success = float(np.mean(fit < self.prev_median)) if self.prev_median is not None else 0.5
        self.prev_median = median

        best = float(fit.min())
        if self.best_hist and best >= self.best_hist[-1] - 1e-12 * max(1.0, abs(self.best_hist[-1])):
            self.stagnation += 1
        else:
            self.stagnation = 0
        self.best_hist.append(min(best, self.best_hist[-1]) if self.best_hist else best)

        return EvidenceCard(values=dict(
            progress=float(np.clip(progress, 0.0, 1.0)), diversity=diversity,
            diversity_trend=float(trend), fdc=fdc, dispersion=float(dispersion),
            nbc_ratio=float(nbc_ratio), skewness=skew, success_rate=success,
            stagnation=float(self.stagnation), policy_entropy=float(policy_entropy),
        ))


def normalized_entropy(p: Sequence[float]) -> float:
    p = np.asarray(p, dtype=float)
    K = len(p)
    if K <= 1:
        return 0.0
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(K))
