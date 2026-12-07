"""Advice structure, evidence-consistency verifier and prediction scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .evidence import CUTPOINTS, EvidenceCard

LABELS = [
    "premature_convergence",
    "basin_stagnation",
    "slow_progress",
    "multi_basin_exploration",
    "healthy_progress",
]

PREDICTION_INDICATORS = ["diversity", "success_rate", "best_improvement"]
PREDICTION_DIRECTIONS = ["up", "down"]
MAX_HORIZON = 5


@dataclass
class Advice:
    """Structured advice returned by any advisor."""
    label: Optional[str]
    evidence: List[str]
    q: np.ndarray                      # distribution over the action list
    prediction: Optional[Dict]         # {"indicator", "direction", "horizon"}
    source: str = "llm"
    rationale: str = ""
    raw: Optional[str] = None
    parse_ok: bool = True
    meta: Dict = field(default_factory=dict)


# Necessary evidence conditions Gamma_label(e).  A diagnosis is rejected if its
# condition is false.  The conditions only exclude contradictions; they do not
# prove that a diagnosis is correct.
def _cond(label: str, lv: Dict[str, str], v: Dict[str, float]) -> bool:
    if label == "premature_convergence":
        return lv["diversity"] == "low" and v["progress"] < CUTPOINTS["progress"][1]
    if label == "basin_stagnation":
        return v["stagnation"] >= CUTPOINTS["stagnation"][0]
    if label == "slow_progress":
        return lv["success_rate"] != "high" and lv["diversity"] != "low"
    if label == "multi_basin_exploration":
        return lv["nbc_ratio"] == "high" or lv["dispersion"] == "high"
    if label == "healthy_progress":
        return lv["success_rate"] != "low" and v["stagnation"] < CUTPOINTS["stagnation"][0]
    return False


class DiagnosisVerifier:
    def __init__(self, n_actions: int, enabled: bool = True):
        self.n_actions = n_actions
        self.enabled = enabled
        self.n_checked = 0
        self.n_rejected = 0
        self.reasons: Dict[str, int] = {}

    def _reject(self, reason: str) -> Tuple[bool, str]:
        self.n_rejected += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        return False, reason

    def check(self, advice: Advice, card: EvidenceCard) -> Tuple[bool, str]:
        """Return (accepted, reason)."""
        self.n_checked += 1
        if not advice.parse_ok:
            return self._reject("parse_error")
        q = np.asarray(advice.q, dtype=float)
        if q.shape != (self.n_actions,) or not np.all(np.isfinite(q)) or q.min() < -1e-9 \
                or abs(q.sum() - 1.0) > 1e-3:
            return self._reject("invalid_distribution")
        if not self.enabled:
            return True, "verifier_disabled"
        if advice.label not in LABELS:
            return self._reject("unknown_label")
        unknown = [e for e in advice.evidence if e not in card.values]
        if unknown or not advice.evidence:
            return self._reject("unknown_or_missing_evidence")
        if not _cond(advice.label, card.levels, card.values):
            return self._reject("label_contradicts_evidence")
        p = advice.prediction
        if p is not None:
            if p.get("indicator") not in PREDICTION_INDICATORS \
                    or p.get("direction") not in PREDICTION_DIRECTIONS:
                return self._reject("invalid_prediction")
        return True, "accepted"

    def stats(self) -> Dict:
        return dict(checked=self.n_checked, rejected=self.n_rejected,
                    rejection_rate=self.n_rejected / max(1, self.n_checked),
                    reasons=dict(self.reasons))


class PredictionLedger:
    """Scores short-horizon predictions after their horizon has passed."""

    def __init__(self):
        self.pending: List[Dict] = []
        self.scored: List[Dict] = []

    def add(self, decision: int, prediction: Optional[Dict], card: EvidenceCard,
            best: float, source: str):
        if not prediction:
            return
        h = int(np.clip(int(prediction.get("horizon", 1) or 1), 1, MAX_HORIZON))
        self.pending.append(dict(
            made_at=decision, due=decision + h, indicator=prediction["indicator"],
            direction=prediction["direction"], source=source,
            div0=card.values["diversity"], sr0=card.values["success_rate"], best0=best))

    def update(self, decision: int, card: EvidenceCard, best: float):
        keep = []
        for p in self.pending:
            if decision < p["due"]:
                keep.append(p)
                continue
            if p["indicator"] == "diversity":
                up = card.values["diversity"] > p["div0"]
            elif p["indicator"] == "success_rate":
                up = card.values["success_rate"] > p["sr0"]
            else:  # best_improvement: "up" means the best value improved
                up = best < p["best0"]
            p["hit"] = bool(up if p["direction"] == "up" else not up)
            self.scored.append(p)
        self.pending = keep

    def stats(self) -> Dict:
        hits = [p["hit"] for p in self.scored]
        return dict(scored=len(hits), hits=int(sum(hits)),
                    hit_rate=float(np.mean(hits)) if hits else None)
