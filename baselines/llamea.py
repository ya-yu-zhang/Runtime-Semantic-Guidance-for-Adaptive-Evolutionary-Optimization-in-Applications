"""
LLaMEA Proxy (LLM-based Algorithm Evolution Approximation)

This is a simplified proxy that captures the key characteristic of LLaMEA:
using adaptive operator generation. Since the real LLaMEA requires an LLM
to generate operators at design time, this proxy uses a pool of
pre-generated mutation strategies that are selected adaptively.

Reference:
    N. van Stein, H. Wang, and T. Bäck, "LLaMEA: A large language model
    evolutionary algorithm for automatically generating metaheuristics,"
    IEEE Trans. Evol. Comput., early access, 2024.
"""

import numpy as np
from typing import Callable, Tuple

from .base import BaseOptimizer


class LLaMEA(BaseOptimizer):
    """LLaMEA proxy with adaptive multi-operator strategy pool."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float],
                 pop_size: int = 50, max_iter: int = 500):
        super().__init__(dim, bounds, pop_size, max_iter)
        # Strategy success counters for adaptive selection
        self.n_strategies = 5
    
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        # Initialize
        population = self.initialize_population()
        fitness = np.array([self._evaluate(ind, objective_func) for ind in population])
        
        best_idx = np.argmin(fitness)
        best = population[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        # Adaptive strategy selection (LLM-inspired operator adaptation)
        strategy_success = np.ones(self.n_strategies)
        strategy_total = np.ones(self.n_strategies)
        
        self.history = [best_fitness]
        self.history_fes = [self.n_evals]

        for gen in range(self.max_iter):
            # Compute selection probabilities from success rates
            probs = strategy_success / (strategy_total + 1e-10)
            probs = probs / probs.sum()
            
            # Adaptive parameters
            progress = gen / self.max_iter
            F = 0.5 + 0.3 * (1 - progress)  # Decreasing mutation scale
            CR = 0.9 - 0.3 * progress  # Decreasing crossover rate
            
            for i in range(self.pop_size):
                # Select strategy adaptively
                s = np.random.choice(self.n_strategies, p=probs)
                
                candidates = [j for j in range(self.pop_size) if j != i]
                
                if s == 0:
                    # Strategy 1: DE/best/1 with adaptive F
                    r1, r2 = np.random.choice(candidates, 2, replace=False)
                    mutant = best + F * (population[r1] - population[r2])
                
                elif s == 1:
                    # Strategy 2: Directed mutation toward centroid of top-k
                    k = max(3, int(0.15 * self.pop_size))
                    top_k = np.argsort(fitness)[:k]
                    centroid = np.mean(population[top_k], axis=0)
                    r1 = np.random.choice(candidates)
                    mutant = population[i] + F * (centroid - population[i]) + \
                             0.5 * F * (population[r1] - population[i])
                
                elif s == 2:
                    # Strategy 3: Opposition-based learning
                    opposite = self.lb + self.ub - population[i]
                    r1 = np.random.choice(candidates)
                    mutant = opposite + F * (best - population[r1])
                
                elif s == 3:
                    # Strategy 4: Levy flight mutation
                    sigma = 0.5
                    levy = np.random.standard_cauchy(self.dim) * sigma
                    mutant = population[i] + levy * (best - population[i])
                
                else:
                    # Strategy 5: Rank-weighted recombination
                    ranks = np.argsort(np.argsort(fitness))  # Double argsort = ranks
                    weights = 1.0 / (ranks + 1.0)
                    weights = weights / weights.sum()
                    weighted_mean = np.average(population, axis=0, weights=weights)
                    r1 = np.random.choice(candidates)
                    mutant = weighted_mean + F * (population[r1] - population[i])
                
                mutant = self.clip_bounds(mutant)
                
                # Crossover
                trial = population[i].copy()
                j_rand = np.random.randint(self.dim)
                for j in range(self.dim):
                    if np.random.rand() < CR or j == j_rand:
                        trial[j] = mutant[j]
                
                # Selection
                trial_fit = self._evaluate(trial, objective_func)
                strategy_total[s] += 1
                
                if trial_fit <= fitness[i]:
                    population[i] = trial
                    fitness[i] = trial_fit
                    strategy_success[s] += 1
                    
                    if trial_fit < best_fitness:
                        best = trial.copy()
                        best_fitness = trial_fit
            
            # Decay success counters to adapt to changing landscape
            if gen % 50 == 0 and gen > 0:
                strategy_success = strategy_success * 0.5 + 0.5
                strategy_total = strategy_total * 0.5 + 0.5
            
            self.history.append(best_fitness)
            self.history_fes.append(self.n_evals)
        
        return best, best_fitness, self.history

