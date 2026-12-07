"""jSO (Brest, Maucec and Boskovic, IEEE CEC 2017).

L-SHADE variant with current-to-pBest-w/1 mutation, weighted F, linearly
decreasing p, staged CR/F limits and linear population size reduction.
The run stops at ``max_fes`` objective calls, including the initial population.
"""

from __future__ import annotations

import math
from typing import Callable, Tuple

import numpy as np

from .base import BaseOptimizer


class JSO(BaseOptimizer):
    def __init__(self, dim: int, bounds: Tuple[float, float], pop_size: int = None,
                 max_iter: int = 10 ** 9, max_fes: int = 10000 * 10, H: int = 5, seed: int = None):
        n_init = pop_size or int(round(25 * math.log(dim) * math.sqrt(dim)))
        super().__init__(dim, bounds, n_init, max_iter)
        self.max_fes = int(max_fes)
        self.H = H
        self.N_init = n_init
        self.N_min = 4
        self.rng = np.random.default_rng(seed)

    def _repair(self, v, x):
        lb, ub = self.lb, self.ub
        v = np.where(v < lb, (lb + x) / 2, v)
        return np.where(v > ub, (ub + x) / 2, v)

    def optimize(self, objective_func: Callable):
        self._start_run()
        rng, D = self.rng, self.dim
        N = self.N_init
        X = rng.uniform(self.lb, self.ub, (N, D))
        fit = np.array([self._evaluate(x, objective_func) for x in X])
        M_F = np.full(self.H, 0.3)
        M_CR = np.full(self.H, 0.8)
        M_F[-1], M_CR[-1] = 0.9, 0.9
        k = 0
        archive = np.empty((0, D))
        p_max, p_min = 0.25, 0.125
        best_i = int(np.argmin(fit))
        self.best_fitness, self.best_solution = float(fit[best_i]), X[best_i].copy()

        while self.n_evals < self.max_fes:
            ratio = self.n_evals / self.max_fes
            p = p_max - (p_max - p_min) * ratio
            r = rng.integers(0, self.H, N)
            CR = np.where(M_CR[r] < 0, 0.0, np.clip(rng.normal(M_CR[r], 0.1), 0, 1))
            if ratio < 0.25:
                CR = np.maximum(CR, 0.7)
            elif ratio < 0.5:
                CR = np.maximum(CR, 0.6)
            F = np.empty(N)
            for i in range(N):
                f = -1.0
                while f <= 0:
                    f = M_F[r[i]] + 0.1 * math.tan(math.pi * (rng.random() - 0.5))
                F[i] = min(f, 1.0)
            if ratio < 0.6:
                F = np.minimum(F, 0.7)
            Fw = F * (0.7 if ratio < 0.2 else 0.8 if ratio < 0.4 else 1.2)

            order = np.argsort(fit)
            n_p = max(2, int(round(p * N)))
            union = np.vstack([X, archive]) if len(archive) else X
            trials = np.empty_like(X)
            for i in range(N):
                pb = X[order[rng.integers(n_p)]]
                r1 = rng.integers(N)
                while r1 == i:
                    r1 = rng.integers(N)
                r2 = rng.integers(len(union))
                while r2 == i or r2 == r1:
                    r2 = rng.integers(len(union))
                v = X[i] + Fw[i] * (pb - X[i]) + F[i] * (X[r1] - union[r2])
                v = self._repair(v, X[i])
                jr = rng.integers(D)
                mask = rng.random(D) < CR[i]
                mask[jr] = True
                trials[i] = np.where(mask, v, X[i])

            S_F, S_CR, dfs = [], [], []
            for i in range(N):
                if self.n_evals >= self.max_fes:
                    break
                ft = self._evaluate(trials[i], objective_func)
                if ft <= fit[i]:
                    if ft < fit[i]:
                        S_F.append(F[i]); S_CR.append(CR[i]); dfs.append(fit[i] - ft)
                        archive = np.vstack([archive, X[i]]) if len(archive) else X[i][None].copy()
                    X[i], fit[i] = trials[i], ft
                    if ft < self.best_fitness:
                        self.best_fitness, self.best_solution = float(ft), trials[i].copy()
            if len(archive) > N:
                archive = archive[rng.choice(len(archive), N, replace=False)]
            if S_F:
                w = np.asarray(dfs) / np.sum(dfs)
                sf, scr = np.asarray(S_F), np.asarray(S_CR)
                if k != self.H - 1:
                    M_F[k] = (M_F[k] + np.sum(w * sf ** 2) / np.sum(w * sf)) / 2
                    if M_CR[k] < 0 or scr.max() == 0:
                        M_CR[k] = -1.0
                    else:
                        M_CR[k] = (M_CR[k] + np.sum(w * scr ** 2) / np.sum(w * scr)) / 2
                k = (k + 1) % self.H
            N_new = int(round(self.N_init + (self.N_min - self.N_init) * self.n_evals / self.max_fes))
            if N_new < N:
                keep = np.argsort(fit)[:max(self.N_min, N_new)]
                X, fit = X[keep], fit[keep]
                N = len(X)
                if len(archive) > N:
                    archive = archive[rng.choice(len(archive), N, replace=False)]
            self.history.append(self.best_fitness)
            self.history_fes.append(self.n_evals)
        return self.best_solution, self.best_fitness, self.history
