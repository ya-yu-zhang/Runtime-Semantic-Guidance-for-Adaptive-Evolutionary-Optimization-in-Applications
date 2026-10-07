"""
Genetic Algorithm (GA)
"""

import numpy as np
from typing import Callable, Tuple

from .base import BaseOptimizer

class GA(BaseOptimizer):
    """Genetic Algorithm."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float],
                 pop_size: int = 50, max_iter: int = 500,
                 mutation_rate: float = 0.1, crossover_rate: float = 0.8):
        super().__init__(dim, bounds, pop_size, max_iter)
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
    
    def tournament_selection(self, population: np.ndarray, 
                            fitness: np.ndarray, k: int = 3) -> np.ndarray:
        """Tournament selection."""
        selected = []
        for _ in range(len(population)):
            candidates = np.random.choice(len(population), k, replace=False)
            winner = candidates[np.argmin(fitness[candidates])]
            selected.append(population[winner].copy())
        return np.array(selected)
    
    def crossover(self, p1: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """SBX crossover."""
        if np.random.rand() > self.crossover_rate:
            return p1.copy(), p2.copy()
        
        eta = 20
        c1, c2 = p1.copy(), p2.copy()
        
        for i in range(self.dim):
            if np.random.rand() < 0.5:
                if abs(p1[i] - p2[i]) > 1e-14:
                    if p1[i] < p2[i]:
                        y1, y2 = p1[i], p2[i]
                    else:
                        y1, y2 = p2[i], p1[i]
                    
                    beta = 1.0 + (2.0 * (y1 - self.lb) / (y2 - y1))
                    alpha = 2.0 - beta ** (-(eta + 1.0))
                    rand = np.random.rand()
                    
                    if rand <= 1.0 / alpha:
                        betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
                    else:
                        betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))
                    
                    c1[i] = 0.5 * ((y1 + y2) - betaq * (y2 - y1))
                    c2[i] = 0.5 * ((y1 + y2) + betaq * (y2 - y1))
        
        return self.clip_bounds(c1), self.clip_bounds(c2)
    
    def mutate(self, x: np.ndarray) -> np.ndarray:
        """Polynomial mutation."""
        y = x.copy()
        eta = 20
        
        for i in range(self.dim):
            if np.random.rand() < self.mutation_rate:
                delta = min(x[i] - self.lb, self.ub - x[i]) / (self.ub - self.lb)
                rand = np.random.rand()
                
                if rand < 0.5:
                    deltaq = (2.0 * rand + (1.0 - 2.0 * rand) * (1.0 - delta) ** (eta + 1.0)) ** (1.0 / (eta + 1.0)) - 1.0
                else:
                    deltaq = 1.0 - (2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (1.0 - delta) ** (eta + 1.0)) ** (1.0 / (eta + 1.0))
                
                y[i] = x[i] + deltaq * (self.ub - self.lb)
        
        return self.clip_bounds(y)
    
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        population = self.initialize_population()
        fitness = np.array([self._evaluate(ind, objective_func) for ind in population])
        
        best_idx = np.argmin(fitness)
        best = population[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        self.history = [best_fitness]
        self.history_fes = [self.n_evals]

        for _ in range(self.max_iter):
            # Selection
            selected = self.tournament_selection(population, fitness)
            
            # Crossover and mutation
            offspring = []
            for i in range(0, self.pop_size - 1, 2):
                c1, c2 = self.crossover(selected[i], selected[i + 1])
                offspring.append(self.mutate(c1))
                offspring.append(self.mutate(c2))
            
            if len(offspring) < self.pop_size:
                offspring.append(self.mutate(selected[-1]))
            
            offspring = np.array(offspring[:self.pop_size])
            offspring_fitness = np.array([self._evaluate(ind, objective_func) for ind in offspring])
            
            # Elitism
            worst_idx = np.argmax(offspring_fitness)
            if best_fitness < offspring_fitness[worst_idx]:
                offspring[worst_idx] = best.copy()
                offspring_fitness[worst_idx] = best_fitness
            
            population = offspring
            fitness = offspring_fitness
            
            # Update best
            current_best_idx = np.argmin(fitness)
            if fitness[current_best_idx] < best_fitness:
                best = population[current_best_idx].copy()
                best_fitness = fitness[current_best_idx]
            
            self.history.append(best_fitness)
            self.history_fes.append(self.n_evals)
        
        return best, best_fitness, self.history

