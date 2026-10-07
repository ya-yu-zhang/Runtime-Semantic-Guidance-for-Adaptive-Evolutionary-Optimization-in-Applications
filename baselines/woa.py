"""
Whale Optimization Algorithm (WOA)

Reference:
    S. Mirjalili and A. Lewis, "The whale optimization algorithm,"
    Advances in Engineering Software, vol. 95, pp. 51-67, 2016.
"""

import numpy as np
from typing import Callable, Tuple

from .base import BaseOptimizer


class WOA(BaseOptimizer):
    """Whale Optimization Algorithm."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float],
                 pop_size: int = 50, max_iter: int = 500):
        super().__init__(dim, bounds, pop_size, max_iter)
    
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        # Initialize
        positions = self.initialize_population()
        fitness = np.array([self._evaluate(ind, objective_func) for ind in positions])
        
        best_idx = np.argmin(fitness)
        best = positions[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        self.history = [best_fitness]
        self.history_fes = [self.n_evals]

        for t in range(self.max_iter):
            a = 2.0 - t * (2.0 / self.max_iter)  # Linearly decreasing from 2 to 0
            a2 = -1.0 + t * (-1.0 / self.max_iter)  # Linearly decreasing from -1 to -2
            
            for i in range(self.pop_size):
                r1, r2 = np.random.rand(), np.random.rand()
                A = 2 * a * r1 - a
                C = 2 * r2
                b = 1.0
                l = (a2 - 1) * np.random.rand() + 1
                p = np.random.rand()
                
                if p < 0.5:
                    if abs(A) < 1:
                        # Encircling prey (exploitation)
                        D = np.abs(C * best - positions[i])
                        positions[i] = best - A * D
                    else:
                        # Search for prey (exploration)
                        rand_idx = np.random.randint(self.pop_size)
                        X_rand = positions[rand_idx]
                        D = np.abs(C * X_rand - positions[i])
                        positions[i] = X_rand - A * D
                else:
                    # Spiral updating (bubble-net attack)
                    D_prime = np.abs(best - positions[i])
                    positions[i] = (D_prime * np.exp(b * l) * 
                                   np.cos(2 * np.pi * l) + best)
                
                positions[i] = self.clip_bounds(positions[i])
                
                new_fit = self._evaluate(positions[i], objective_func)
                if new_fit < fitness[i]:
                    fitness[i] = new_fit
                    if new_fit < best_fitness:
                        best = positions[i].copy()
                        best_fitness = new_fit
            
            self.history.append(best_fitness)
            self.history_fes.append(self.n_evals)
        
        return best, best_fitness, self.history

