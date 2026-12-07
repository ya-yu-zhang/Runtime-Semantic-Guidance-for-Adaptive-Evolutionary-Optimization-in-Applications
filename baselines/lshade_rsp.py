"""
LSHADE-RSP (L-SHADE with Rank-based Selective Pressure)

SHADE with Linear Population Size Reduction and rank-based mutation selection.

Reference:
    R. Tanabe and A. Fukunaga, "Improving the search performance of SHADE
    using linear population size reduction," Proc. IEEE CEC, 2014, pp. 1658-1665.
"""

import numpy as np
from typing import Callable, Tuple

from .base import BaseOptimizer


class LSHADE_RSP(BaseOptimizer):
    """L-SHADE with Rank-based Selective Pressure."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float],
                 pop_size: int = 50, max_iter: int = 500,
                 H: int = 6, N_min: int = 4):
        super().__init__(dim, bounds, pop_size, max_iter)
        self.H = H
        self.N_min = max(N_min, 4)
        self.N_init = pop_size
        self.max_fes = None
        self.history_fes = []
    
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        if self.max_fes is not None and self.max_fes < self.N_init:
            raise ValueError("FE budget must include the initial population")
        N = self.N_init
        population = self.initialize_population()
        fitness = np.array([self._evaluate(ind, objective_func) for ind in population])
        
        best_idx = np.argmin(fitness)
        best = population[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        # Historical memories
        M_F = np.full(self.H, 0.5)
        M_CR = np.full(self.H, 0.5)
        k = 0
        
        # Archive
        archive = []
        arc_rate = 2.0
        
        self.history = [best_fitness]
        self.history_fes = [self.n_evals]
        
        for gen in range(self.max_iter):
            if self.max_fes is not None and self.n_evals >= self.max_fes:
                break
            progress = (self.n_evals / self.max_fes if self.max_fes is not None
                        else gen / self.max_iter)
            S_F, S_CR, S_delta = [], [], []
            
            # Rank-based selection pressure: p decreases over generations
            p_min, p_max = 2.0 / N, 0.2
            p = p_max - (p_max - p_min) * progress
            
            trials = []
            trial_fitness_list = []
            
            for i in range(N):
                if self.max_fes is not None and self.n_evals >= self.max_fes:
                    break
                # Generate F and CR
                r_idx = np.random.randint(self.H)
                F_i = -1
                while F_i <= 0:
                    F_i = np.random.standard_cauchy() * 0.1 + M_F[r_idx]
                    if F_i > 1:
                        F_i = 1.0
                
                CR_i = np.clip(np.random.normal(M_CR[r_idx], 0.1), 0.0, 1.0)
                
                # current-to-pbest/1 mutation with rank-based p
                n_pbest = max(2, int(p * N))
                pbest_idx = np.argsort(fitness[:N])[:n_pbest]
                x_pbest = population[np.random.choice(pbest_idx)]
                
                candidates = [j for j in range(N) if j != i]
                r1 = np.random.choice(candidates)
                
                # r2 from population + archive
                if archive:
                    combined = np.vstack([population[:N], np.array(archive)])
                else:
                    combined = population[:N]
                r2 = np.random.choice(len(combined))
                while r2 == i or r2 == r1:
                    r2 = np.random.choice(len(combined))
                
                mutant = (population[i] + F_i * (x_pbest - population[i]) + 
                         F_i * (population[r1] - combined[r2]))
                mutant = self.clip_bounds(mutant)
                
                # Binomial crossover
                trial = population[i].copy()
                j_rand = np.random.randint(self.dim)
                for j in range(self.dim):
                    if np.random.rand() < CR_i or j == j_rand:
                        trial[j] = mutant[j]
                
                trial_fit = self._evaluate(trial, objective_func)
                trials.append(trial)
                trial_fitness_list.append(trial_fit)
                
                # Selection
                if trial_fit <= fitness[i]:
                    delta_f = fitness[i] - trial_fit
                    if delta_f > 0:
                        S_F.append(F_i)
                        S_CR.append(CR_i)
                        S_delta.append(delta_f)
                    
                    # Archive old individual
                    arc_max = int(arc_rate * self.N_init)
                    if len(archive) < arc_max:
                        archive.append(population[i].copy())
                    elif archive:
                        archive[np.random.randint(len(archive))] = population[i].copy()
                    
                    population[i] = trial
                    fitness[i] = trial_fit
                    
                    if trial_fit < best_fitness:
                        best = trial.copy()
                        best_fitness = trial_fit
            
            # Update memories
            if S_F and S_CR:
                weights = np.array(S_delta)
                weights = weights / (np.sum(weights) + 1e-30)
                F_arr = np.array(S_F)
                CR_arr = np.array(S_CR)
                M_F[k] = np.sum(weights * F_arr ** 2) / (np.sum(weights * F_arr) + 1e-30)
                M_CR[k] = np.sum(weights * CR_arr)
                k = (k + 1) % self.H
            
            # Linear Population Size Reduction (LPSR)
            reduction_progress = (self.n_evals / self.max_fes if self.max_fes is not None
                                  else gen / self.max_iter)
            new_N = int(round(self.N_init + (self.N_min - self.N_init) * reduction_progress))
            new_N = max(new_N, self.N_min)
            
            if new_N < N:
                # Remove worst individuals
                sorted_idx = np.argsort(fitness[:N])
                keep_idx = sorted_idx[:new_N]
                population_new = population[keep_idx].copy()
                fitness_new = fitness[keep_idx].copy()
                
                # Resize arrays
                full_pop = np.zeros((self.pop_size, self.dim))
                full_fit = np.full(self.pop_size, float('inf'))
                full_pop[:new_N] = population_new
                full_fit[:new_N] = fitness_new
                population = full_pop
                fitness = full_fit
                N = new_N
                
                # Trim archive
                arc_max = int(arc_rate * N)
                while len(archive) > arc_max:
                    archive.pop(np.random.randint(len(archive)))
            
            self.history.append(best_fitness)
            self.history_fes.append(self.n_evals)
        
        return best, best_fitness, self.history
