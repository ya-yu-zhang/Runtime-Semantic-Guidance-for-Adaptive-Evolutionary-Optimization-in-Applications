"""
Differential Evolution (DE)
"""

import numpy as np
from typing import Callable, Tuple

from .base import BaseOptimizer

class DE(BaseOptimizer):
    """Differential Evolution."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float],
                 pop_size: int = 50, max_iter: int = 500,
                 F: float = 0.5, CR: float = 0.9):
        super().__init__(dim, bounds, pop_size, max_iter)
        self.F = F
        self.CR = CR
    
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        # Initialize
        population = self.initialize_population()
        fitness = np.array([self._evaluate(ind, objective_func) for ind in population])
        
        best_idx = np.argmin(fitness)
        best = population[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        self.history = [best_fitness]
        self.history_fes = [self.n_evals]

        for _ in range(self.max_iter):
            for i in range(self.pop_size):
                # Select three random individuals
                candidates = [j for j in range(self.pop_size) if j != i]
                a, b, c = np.random.choice(candidates, 3, replace=False)
        
                # Mutation
                mutant = population[a] + self.F * (population[b] - population[c])
                mutant = self.clip_bounds(mutant)
                
                # Crossover
                trial = np.copy(population[i])
                j_rand = np.random.randint(self.dim)
                for j in range(self.dim):
                    if np.random.rand() < self.CR or j == j_rand:
                        trial[j] = mutant[j]
                
                # Selection
                trial_fitness = self._evaluate(trial, objective_func)
                if trial_fitness < fitness[i]:
                    population[i] = trial
                    fitness[i] = trial_fitness
                    
                    if trial_fitness < best_fitness:
                        best = trial.copy()
                        best_fitness = trial_fitness
            
            self.history.append(best_fitness)
            self.history_fes.append(self.n_evals)
        
        return best, best_fitness, self.history

