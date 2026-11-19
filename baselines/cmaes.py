"""CMA-ES with IPOP restarts (Hansen & Ostermeier 2001; Auger & Hansen 2005).

Pure NumPy implementation of the standard (mu/mu_w, lambda)-CMA-ES with
cumulative step-size adaptation, rank-one and rank-mu covariance updates.
Box constraints are handled by evaluating the projected point and adding a
quadratic distance penalty to the ranking value (the reported objective is the
value of the projected, feasible point).  The run stops at ``max_fes`` calls.
"""

from __future__ import annotations

import math
from typing import Callable, Tuple

import numpy as np

from .base import BaseOptimizer


class CMAES(BaseOptimizer):
    def __init__(self, dim: int, bounds: Tuple[float, float], pop_size: int = None,
                 max_iter: int = 10 ** 9, max_fes: int = 100000, sigma0: float = 0.3,
                 ipop: bool = True, seed: int = None):
        lam = pop_size or 4 + int(3 * math.log(dim))
        super().__init__(dim, bounds, lam, max_iter)
        self.max_fes = int(max_fes)
        self.sigma0 = sigma0
        self.ipop = ipop
        self.rng = np.random.default_rng(seed)

    def _run_once(self, f, lam):
        n, rng = self.dim, self.rng
        span = self.ub - self.lb
        mu = lam // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        mueff = 1 / np.sum(w ** 2)
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        cs = (mueff + 2) / (n + mueff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        m = rng.uniform(self.lb, self.ub, n)
        sigma = self.sigma0 * span
        pc, ps = np.zeros(n), np.zeros(n)
        B, Dg, C = np.eye(n), np.ones(n), np.eye(n)
        invsqrtC = np.eye(n)
        eigen_at = 0
        hist_best = []
        gen = 0
        while self.n_evals < self.max_fes:
            Z = rng.standard_normal((lam, n))
            Y = Z @ (B * Dg).T
            X = m + sigma * Y
            Xp = np.clip(X, self.lb, self.ub)
            vals = np.empty(lam)
            rank_vals = np.empty(lam)
            for i in range(lam):
                if self.n_evals >= self.max_fes:
                    return
                vals[i] = self._evaluate(Xp[i], f)
                rank_vals[i] = vals[i] + 1e-8 * np.sum(((X[i] - Xp[i]) / span) ** 2) * (abs(vals[i]) + 1)
                if vals[i] < self.best_fitness:
                    self.best_fitness, self.best_solution = float(vals[i]), Xp[i].copy()
            idx = np.argsort(rank_vals)
            old = m
            m = w @ X[idx[:mu]]
            y_w = (m - old) / sigma
            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ y_w)
            hsig = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chin < 1.4 + 2 / (n + 1)
            pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y_w
            artmp = (X[idx[:mu]] - old) / sigma
            C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C) \
                + cmu * (artmp.T * w) @ artmp
            sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
            sigma = min(sigma, 2 * float(np.max(span)))
            if self.n_evals - eigen_at > lam / (c1 + cmu) / n / 10:
                eigen_at = self.n_evals
                C = np.triu(C) + np.triu(C, 1).T
                ev, B = np.linalg.eigh(C)
                Dg = np.sqrt(np.maximum(ev, 1e-20))
                invsqrtC = B @ np.diag(1 / Dg) @ B.T
            gen += 1
            hist_best.append(vals.min())
            self.history.append(self.best_fitness)
            self.history_fes.append(self.n_evals)
            # restart conditions
            if sigma * Dg.max() < 1e-12 * float(np.max(span)) or Dg.max() > 1e7 * Dg.min():
                return
            if len(hist_best) > 10 + 30 * n / lam:
                recent = hist_best[-int(10 + 30 * n / lam):]
                if max(recent) - min(recent) < 1e-12 * (abs(min(recent)) + 1e-12):
                    return

    def optimize(self, objective_func: Callable):
        self._start_run()
        lam = self.pop_size
        while self.n_evals < self.max_fes:
            self._run_once(objective_func, lam)
            if not self.ipop:
                break
            lam *= 2
        return self.best_solution, self.best_fitness, self.history
