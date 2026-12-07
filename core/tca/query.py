"""When to ask: budget-paced query rule, baseline query rules, advice memory."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .evidence import CUTPOINTS, EvidenceCard


class QueryRule:
    """Base class.  Pacing uses the FE progress p in [0, 1] of the run, so it does not
    depend on an estimate of the number of decisions (which varies with population size
    reduction and the FE cost of the actions): by progress p at most ceil(B * p) + 1
    calls may have been made."""
    name = "base"

    def __init__(self, budget: int, horizon: int = 0, cooldown: int = 2):
        self.budget = int(budget)
        self.horizon = max(1, int(horizon))          # kept for reporting only
        self.cooldown = int(cooldown)
        self.calls = 0
        self.last_call = -10 ** 9
        self.progress = 0.0
        self.d_progress = 0.0
        self.history: List[dict] = []

    def can_call(self, t: int) -> bool:
        return (self.calls < self.budget and (t - self.last_call) >= self.cooldown
                and self.calls < math.ceil(self.budget * self.progress) + 1)

    def wants(self, t: int, card: EvidenceCard, trust: float, rng) -> bool:
        raise NotImplementedError

    def decide(self, t: int, card: EvidenceCard, trust: float, rng, progress: Optional[float] = None) -> bool:
        if progress is not None:
            self.d_progress = max(0.0, progress - self.progress)
            self.progress = progress
        want = self.can_call(t) and self.wants(t, card, trust, rng)
        self.history.append(dict(t=t, want=bool(want), calls=self.calls, progress=self.progress))
        return want

    def register(self, t: int, called: bool):
        """Record whether a real LLM call (not a memory hit) was made."""
        if called:
            self.calls += 1
            self.last_call = t


class BudgetPacedQuery(QueryRule):
    """g_t = max(trust, lambda_min) * H_hat * rho_t; call iff g_t >= mu_t.

    mu_{t+1} = [mu_t + eta_mu * (c_t - B * dp_t)]_+ paces calls to the budget, where dp_t is
    the FE progress made since the previous decision (so the target spend is B over the run).
    """
    name = "paced"

    def __init__(self, budget: int, horizon: int = 0, cooldown: int = 2, lambda_min: float = 0.1,
                 z_rho: float = 2.0, mu0: float = 0.05, eta_mu: float = 0.05):
        super().__init__(budget, horizon, cooldown)
        self.lambda_min = lambda_min
        self.z_rho = z_rho
        self.mu = mu0
        self.eta_mu = eta_mu
        self.last_g = 0.0

    def score(self, card: EvidenceCard, trust: float) -> float:
        v = card.values
        rho = 1.0 - math.exp(-v["stagnation"] / self.z_rho)
        if card.levels.get("diversity") == "low":
            rho = 1.0
        rho = max(rho, 0.1)   # a small floor keeps early, informative calls possible
        return max(trust, self.lambda_min) * v.get("policy_entropy", 1.0) * rho

    def wants(self, t, card, trust, rng):
        self.last_g = self.score(card, trust)
        return self.last_g >= self.mu

    def register(self, t: int, called: bool):
        super().register(t, called)
        target = self.budget * self.d_progress
        self.mu = max(0.0, self.mu + self.eta_mu * ((1.0 if called else 0.0) - target))


class PeriodicQuery(QueryRule):
    name = "periodic"

    def wants(self, t, card, trust, rng):
        # one call in the middle of each of B equal FE segments
        return self.progress >= (self.calls + 0.5) / max(1, self.budget)


class StagnationQuery(QueryRule):
    """The original trigger design: stagnation or diversity collapse."""
    name = "stagnation"

    def wants(self, t, card, trust, rng):
        return card.values["stagnation"] >= CUTPOINTS["stagnation"][0] or card.levels["diversity"] == "low"


class RandomTimeQuery(QueryRule):
    name = "random"

    def wants(self, t, card, trust, rng):
        return rng.random() < min(1.0, self.budget * self.d_progress)


class NeverQuery(QueryRule):
    name = "never"

    def wants(self, t, card, trust, rng):
        return False


def make_query_rule(name: str, budget: int, horizon: int, **kw) -> QueryRule:
    if budget <= 0 or name == "never":
        return NeverQuery(0, horizon)
    rules = dict(paced=BudgetPacedQuery, periodic=PeriodicQuery,
                 stagnation=StagnationQuery, random=RandomTimeQuery)
    cls = rules[name]
    if cls is BudgetPacedQuery:
        return cls(budget, horizon, **kw)
    return cls(budget, horizon, cooldown=kw.get("cooldown", 2))


@dataclass
class MemoryEntry:
    vec: np.ndarray
    q: np.ndarray
    label: Optional[str]
    made_at: int
    rewards: List[float]


class AdviceMemory:
    """Within-run store of (evidence, advice, utility).

    Utility u = mean reward in the intervals following the advice minus the
    mean reward of intervals in which no advice was active.
    """

    def __init__(self, enabled: bool = True, threshold: float = 0.97, follow_window: int = 5):
        self.enabled = enabled
        self.threshold = threshold
        self.follow_window = follow_window
        self.entries: List[MemoryEntry] = []
        self.baseline_rewards: List[float] = []
        self.hits = 0
        self.lookups = 0

    def add(self, card: EvidenceCard, q: np.ndarray, label: Optional[str], t: int):
        if self.enabled:
            self.entries.append(MemoryEntry(card.similarity_vector(), np.asarray(q, float), label, t, []))

    def record_reward(self, t: int, reward: float, advice_active: bool):
        if not advice_active:
            self.baseline_rewards.append(reward)
        for e in self.entries:
            if 0 < t - e.made_at <= self.follow_window:
                e.rewards.append(reward)

    def utility(self, e: MemoryEntry) -> Optional[float]:
        if not e.rewards:
            return None
        base = float(np.mean(self.baseline_rewards)) if self.baseline_rewards else 0.5
        return float(np.mean(e.rewards)) - base

    def lookup(self, card: EvidenceCard) -> Optional[MemoryEntry]:
        if not self.enabled or not self.entries:
            return None
        self.lookups += 1
        v = card.similarity_vector()
        best, best_sim = None, -1.0
        for e in self.entries:
            denom = np.linalg.norm(v) * np.linalg.norm(e.vec)
            sim = float(v @ e.vec / denom) if denom > 1e-12 else 0.0
            if sim > best_sim:
                best, best_sim = e, sim
        if best is not None and best_sim >= self.threshold:
            u = self.utility(best)
            if u is not None and u > 0:
                self.hits += 1
                return best
        return None

    def stats(self):
        return dict(entries=len(self.entries), lookups=self.lookups, hits=self.hits)
