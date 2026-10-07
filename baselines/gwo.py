"""
Grey Wolf Optimizer (GWO)

Reference:
    S. Mirjalili, S. M. Mirjalili, and A. Lewis, "Grey wolf optimizer,"
    Advances in Engineering Software, vol. 69, pp. 46-61, 2014.
"""

import numpy as np
from typing import Callable, Tuple

from .base import BaseOptimizer


class GWO(BaseOptimizer):
    """Grey Wolf Optimizer."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float],
                 pop_size: int = 50, max_iter: int = 500):
        super().__init__(dim, bounds, pop_size, max_iter)
    
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        # Initialize
        positions = self.initialize_population()
        fitness = np.array([self._evaluate(ind, objective_func) for ind in positions])
        
        # Sort and get alpha, beta, delta (top 3)
        sorted_idx = np.argsort(fitness)
        alpha = positions[sorted_idx[0]].copy()
        alpha_fit = fitness[sorted_idx[0]]
        beta = positions[sorted_idx[1]].copy()
        beta_fit = fitness[sorted_idx[1]]
        delta = positions[sorted_idx[2]].copy()
        delta_fit = fitness[sorted_idx[2]]
        
        self.history = [alpha_fit]
        self.history_fes = [self.n_evals]

        for t in range(self.max_iter):
            a = 2.0 - t * (2.0 / self.max_iter)  # Linearly decreasing from 2 to 0
            
            for i in range(self.pop_size):
                # Update position based on alpha, beta, delta
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = np.abs(C1 * alpha - positions[i])
                X1 = alpha - A1 * D_alpha
                
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = np.abs(C2 * beta - positions[i])
                X2 = beta - A2 * D_beta
                
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = np.abs(C3 * delta - positions[i])
                X3 = delta - A3 * D_delta
                
                positions[i] = (X1 + X2 + X3) / 3.0
                positions[i] = self.clip_bounds(positions[i])
                
                new_fit = self._evaluate(positions[i], objective_func)
                fitness[i] = new_fit
            
            # Update alpha, beta, delta
            for i in range(self.pop_size):
                if fitness[i] < alpha_fit:
                    delta = beta.copy()
                    delta_fit = beta_fit
                    beta = alpha.copy()
                    beta_fit = alpha_fit
                    alpha = positions[i].copy()
                    alpha_fit = fitness[i]
                elif fitness[i] < beta_fit:
                    delta = beta.copy()
                    delta_fit = beta_fit
                    beta = positions[i].copy()
                    beta_fit = fitness[i]
                elif fitness[i] < delta_fit:
                    delta = positions[i].copy()
                    delta_fit = fitness[i]
            
            self.history.append(alpha_fit)
            self.history_fes.append(self.n_evals)
        
        return alpha, alpha_fit, self.history

