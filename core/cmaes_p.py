"""
CMA-ES-P: Constraint-Aware Covariance Matrix Adaptation Evolution Strategy
with Penalty Term.

Paper L775 (SLIM-SACCCA APIN submission, Section V-E, Comparison with CMA-ES
under a Penalty Term):

    "CMA-ES-P augments the standard CMA-ES sampler with an additive quadratic
    penalty P(X) = λ_cma · max(0, g(X))^2 for the UAV hard constraints
    (collision avoidance) and P(X) = λ_cma · Σ max(0, h_i(X))^2 for the WSN
    hard constraints (sensor range). The penalty coefficient is tuned per
    problem via preliminary sweeps in {10, 100, 1000}."

This module provides a thin wrapper that:
  1. Calls a CMA-ES sampler (we use the de-facto `pycma` package if
     available, falling back to a minimal pure-numpy implementation).
  2. Adds a quadratic penalty term evaluated against the user-supplied
     constraint function `g_or_h(x)`.
  3. Returns the constrained-aware optimized population.

Usage (matches the two application-inspired synthetic benchmarks in the paper):

    from core.cmaes_p import CMAES_P
    es = CMAES_P(
        dim=40,                      # search-space dimension
        objective=cost_fn,           # callable f(x) -> float (lower is better)
        penalty_fn=uav_penalty_fn,   # callable g(x) -> float  (≤ 0 means feasible)
        penalty_coef=100.0,          # λ_cma in {10, 100, 1000}
        popsize=20,                  # CMA-ES population
        max_fes=50_000,              # function-evaluation budget
        seed=42,
    )
    best_x, best_f, history = es.optimize()

The class is intentionally a single-file drop-in to keep the dependency
surface minimal. The fallback pure-numpy implementation does not use a
full CMA-ES update (rank-μ update of C); it uses a simple isotropic
Gaussian sampler with 1/5-success rule for step-size control. This is a
deliberate choice so the module remains usable without pycma; for the
paper's reported numbers we recommend installing pycma.
"""
from __future__ import annotations

import math
import numpy as np
from typing import Callable, Optional, Tuple, List, Dict


# Try to import pycma; if unavailable, fall back to a minimal sampler.
try:
    import cma  # type: ignore
    _HAS_PYCMA = True
except ImportError:  # pragma: no cover
    _HAS_PYCMA = False


class CMAES_P:
    """
    Constraint-Aware CMA-ES with quadratic penalty.

    The optimization objective is the *augmented* function
        F(x) = f(x) + λ_cma * sum( max(0, g_i(x))^2 )

    where the user supplies `f` and a single vector-valued `g_or_h(x)`
    that returns a 1-D array of constraint violations (≤ 0 means the
    constraint is satisfied for the standard convention
    `g_i(x) ≤ 0`).
    """

    def __init__(self,
                 dim: int,
                 objective: Callable[[np.ndarray], float],
                 penalty_fn: Callable[[np.ndarray], np.ndarray],
                 penalty_coef: float = 100.0,
                 popsize: Optional[int] = None,
                 sigma: float = 0.5,
                 max_fes: int = 50_000,
                 lb: Optional[np.ndarray] = None,
                 ub: Optional[np.ndarray] = None,
                 seed: Optional[int] = None,
                 use_pycma: bool = True) -> None:
        """
        Args:
            dim:               Search-space dimensionality D.
            objective:         Black-box function f(x) -> float (minimization).
            penalty_fn:        Vector-valued function g(x) -> array-like,
                               where g_i(x) > 0 is the i-th violation.
            penalty_coef:      λ_cma (paper: tuned in {10, 100, 1000}).
            popsize:           CMA-ES population size λ. If None, default
                               to 4 + floor(3 * ln(D)).
            sigma:             Initial step size.
            max_fes:           Function-evaluation budget.
            lb, ub:            Box bounds. If None, unbounded.
            seed:              RNG seed.
            use_pycma:         If True and pycma is available, use the
                               full CMA-ES update; otherwise fall back
                               to a minimal Gaussian sampler with the
                               1/5-success rule.
        """
        self.dim = int(dim)
        self.objective = objective
        self.penalty_fn = penalty_fn
        self.penalty_coef = float(penalty_coef)
        self.popsize = popsize if popsize is not None else max(4, 4 + int(math.floor(3 * math.log(self.dim))))
        self.sigma = float(sigma)
        self.max_fes = int(max_fes)
        self.lb = None if lb is None else np.asarray(lb, dtype=np.float64)
        self.ub = None if ub is None else np.asarray(ub, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.use_pycma = bool(use_pycma) and _HAS_PYCMA
        self.history: List[Dict] = []

    # ------------------------------------------------------------------ #
    # Augmented objective
    # ------------------------------------------------------------------ #
    def _augmented_objective(self, x: np.ndarray) -> float:
        """F(x) = f(x) + λ_cma · Σ max(0, g_i(x))^2 (paper L775)."""
        f_val = float(self.objective(x))
        violations = np.asarray(self.penalty_fn(x), dtype=np.float64)
        pos_violations = np.maximum(0.0, violations)
        penalty = self.penalty_coef * float(np.sum(pos_violations ** 2))
        return f_val + penalty

    def _clip(self, x: np.ndarray) -> np.ndarray:
        if self.lb is not None:
            x = np.maximum(x, self.lb)
        if self.ub is not None:
            x = np.minimum(x, self.ub)
        return x

    # ------------------------------------------------------------------ #
    # pycma path
    # ------------------------------------------------------------------ #
    def _optimize_pycma(self) -> Tuple[np.ndarray, float]:
        x0 = self.rng.uniform(-1.0, 1.0, size=self.dim) * self.sigma
        es = cma.CMAEvolutionStrategy(
            x0.tolist(),
            self.sigma,
            {"popsize": self.popsize, "verbose": -9, "seed": int(self.rng.integers(0, 2 ** 31 - 1))},
        )
        fe_used = 0
        while not es.stop() and fe_used < self.max_fes:
            xs = np.asarray(es.ask())
            xs_clipped = np.stack([self._clip(x) for x in xs], axis=0)
            fs = np.asarray([self._augmented_objective(x) for x in xs_clipped])
            es.tell(xs.tolist(), fs.tolist())
            fe_used += len(xs)
            best_idx = int(np.argmin(fs))
            self.history.append({
                "fe_used": fe_used,
                "best_f": float(fs[best_idx]),
                "best_x": xs_clipped[best_idx].tolist(),
            })
        best_x = np.asarray(es.result.xbest, dtype=np.float64)
        best_f = float(es.result.fbest)
        return self._clip(best_x), best_f

    # ------------------------------------------------------------------ #
    # Minimal pure-numpy fallback
    # ------------------------------------------------------------------ #
    def _optimize_fallback(self) -> Tuple[np.ndarray, float]:
        """
        Minimal CMA-ES-like sampler (isotropic Gaussian with 1/5-success
        rule for step-size control). No full rank-μ covariance update.
        This is *not* a faithful CMA-ES but provides a reasonable
        constraint-aware evolutionary baseline for ablation when pycma
        is unavailable.
        """
        x_mean = self.rng.uniform(-1.0, 1.0, size=self.dim) * self.sigma
        sigma = self.sigma
        best_x = x_mean.copy()
        best_f = float("inf")
        fe_used = 0
        target_success = 0.2
        damping = 1.0 + self.dim / (2.0 * self.popsize)
        while fe_used < self.max_fes:
            zs = self.rng.standard_normal((self.popsize, self.dim))
            xs = x_mean + sigma * zs
            xs = np.stack([self._clip(x) for x in xs], axis=0)
            fs = np.asarray([self._augmented_objective(x) for x in xs])
            fe_used += len(xs)
            order = np.argsort(fs)
            elite_idx = order[: max(1, self.popsize // 5)]
            successes = fs[order[0]] < best_f
            x_mean = xs[elite_idx].mean(axis=0)
            if successes:
                sigma *= math.exp((1.0 - target_success) / damping)
            else:
                sigma *= math.exp(-target_success / damping)
            if float(fs[order[0]]) < best_f:
                best_f = float(fs[order[0]])
                best_x = xs[order[0]].copy()
            self.history.append({
                "fe_used": fe_used,
                "best_f": best_f,
                "best_x": best_x.tolist(),
            })
        return self._clip(best_x), best_f

    # ------------------------------------------------------------------ #
    # Public entry
    # ------------------------------------------------------------------ #
    def optimize(self) -> Tuple[np.ndarray, float, List[Dict]]:
        """Run the optimization and return (best_x, best_f, history)."""
        if self.use_pycma:
            best_x, best_f = self._optimize_pycma()
        else:
            best_x, best_f = self._optimize_fallback()
        return best_x, best_f, self.history


# ---------------------------------------------------------------------- #
# Convenience: per-application penalty functions matching the paper.
# ---------------------------------------------------------------------- #
def uav_penalty_fn(collision_module) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build a UAV penalty function from a collision_avoidance module.

    Paper L619-624: MUCTA has 5 weighted cost components plus a
    penalty(X) term for hard constraints (collision avoidance).
    Here we only return the constraint violation array; the cost
    function f(x) is the user's MUCTA cost.

    Args:
        collision_module: An object exposing `evaluate_violations(x) -> ndarray`
                          (e.g. uav.collision_avoidance.CollisionAvoidance).
    """
    def _g(x: np.ndarray) -> np.ndarray:
        return np.asarray(collision_module.evaluate_violations(x), dtype=np.float64)
    return _g


def wsn_penalty_fn(network_module) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build a WSN penalty function from a network_model module.

    Paper L659-664: WSN hard constraint is the sensor-range connectivity
    requirement h_i(x): for each node, the i-th nearest sensor must lie
    within communication radius.
    """
    def _g(x: np.ndarray) -> np.ndarray:
        return np.asarray(network_module.evaluate_violations(x), dtype=np.float64)
    return _g
