"""
MadDE (Modified adaptive Differential Evolution)

A simplified implementation of MadDE with history-based parameter adaptation,
Bayesian hyperparameter optimization concepts, and mutation strategy adaptation.

Reference:
    S. Biswas et al., "Improving differential evolution through Bayesian
    hyperparameter optimization," Proc. IEEE CEC, 2021, pp. 832-840.
"""

import numpy as np
from typing import Callable, Tuple

from .base import BaseOptimizer


class MadDE(BaseOptimizer):
    """Modified adaptive Differential Evolution with history-based adaptation."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float],
                 pop_size: int = 50, max_iter: int = 500,
                 H: int = 5):
        super().__init__(dim, bounds, pop_size, max_iter)
        self.H = H  # History size for parameter adaptation
    
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        # Initialize
        population = self.initialize_population()
        fitness = np.array([self._evaluate(ind, objective_func) for ind in population])
        
        best_idx = np.argmin(fitness)
        best = population[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        # Historical memories for F and CR (SHADE-style)
        M_F = np.full(self.H, 0.5)
        M_CR = np.full(self.H, 0.5)
        k = 0  # Memory index
        
        # Archive for diversity
        archive = []
        arc_size = int(self.pop_size * 2.0)
        
        self.history = [best_fitness]
        self.history_fes = [self.n_evals]

        for gen in range(self.max_iter):
            S_F, S_CR, S_delta = [], [], []
            
            for i in range(self.pop_size):
                # Generate F and CR from historical memories
                r_idx = np.random.randint(self.H)
                F_i = np.clip(np.random.standard_cauchy() * 0.1 + M_F[r_idx], 0.01, 1.0)
                CR_i = np.clip(np.random.normal(M_CR[r_idx], 0.1), 0.0, 1.0)
                
                # Select mutation strategy adaptively
                strategy = np.random.choice(['current-to-pbest', 'rand/1', 'current-to-rand'])
                
                if strategy == 'current-to-pbest':
                    # current-to-pbest/1 mutation
                    p = max(2, int(0.1 * self.pop_size))
                    pbest_idx = np.argsort(fitness)[:p]
                    x_pbest = population[np.random.choice(pbest_idx)]
                    
                    candidates = [j for j in range(self.pop_size) if j != i]
                    r1 = np.random.choice(candidates)
                    
                    # Select r2 from population + archive
                    combined = list(range(self.pop_size))
                    if archive:
                        combined_pop = np.vstack([population, np.array(archive)])
                    else:
                        combined_pop = population
                    r2 = np.random.choice(len(combined_pop))
                    while r2 == i or r2 == r1:
                        r2 = np.random.choice(len(combined_pop))
                    
                    mutant = (population[i] + F_i * (x_pbest - population[i]) + 
                             F_i * (population[r1] - combined_pop[r2]))
                
                elif strategy == 'rand/1':
                    candidates = [j for j in range(self.pop_size) if j != i]
                    a, b, c = np.random.choice(candidates, 3, replace=False)
                    mutant = population[a] + F_i * (population[b] - population[c])
                
                else:  # current-to-rand
                    candidates = [j for j in range(self.pop_size) if j != i]
                    r1, r2 = np.random.choice(candidates, 2, replace=False)
                    K = np.random.rand()
                    mutant = (population[i] + K * (population[r1] - population[i]) + 
                             F_i * (population[r1] - population[r2]))
                
                mutant = self.clip_bounds(mutant)
                
                # Binomial crossover
                trial = population[i].copy()
                j_rand = np.random.randint(self.dim)
                for j in range(self.dim):
                    if np.random.rand() < CR_i or j == j_rand:
                        trial[j] = mutant[j]
                
                # Selection
                trial_fitness = self._evaluate(trial, objective_func)
                if trial_fitness <= fitness[i]:
                    delta_f = fitness[i] - trial_fitness
                    if delta_f > 0:
                        S_F.append(F_i)
                        S_CR.append(CR_i)
                        S_delta.append(delta_f)
                    
                    # Add old individual to archive
                    if len(archive) < arc_size:
                        archive.append(population[i].copy())
                    elif archive:
                        archive[np.random.randint(len(archive))] = population[i].copy()
                    
                    population[i] = trial
                    fitness[i] = trial_fitness
                    
                    if trial_fitness < best_fitness:
                        best = trial.copy()
                        best_fitness = trial_fitness
            
            # Update historical memories (weighted Lehmer mean)
            if S_F and S_CR:
                weights = np.array(S_delta)
                weights = weights / (np.sum(weights) + 1e-30)
                
                F_arr = np.array(S_F)
                CR_arr = np.array(S_CR)
                
                # Weighted Lehmer mean for F
                M_F[k] = np.sum(weights * F_arr ** 2) / (np.sum(weights * F_arr) + 1e-30)
                # Weighted mean for CR
                M_CR[k] = np.sum(weights * CR_arr)
                
                k = (k + 1) % self.H
            
            self.history.append(best_fitness)
            self.history_fes.append(self.n_evals)
        
        return best, best_fitness, self.history

