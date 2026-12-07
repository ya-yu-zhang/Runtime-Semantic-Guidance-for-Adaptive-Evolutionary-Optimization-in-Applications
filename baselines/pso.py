"""
Particle Swarm Optimization (PSO)
"""

import numpy as np
from typing import Callable, Tuple
from .base import BaseOptimizer


class PSO(BaseOptimizer):
    """Particle Swarm Optimization."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float],
                 pop_size: int = 50, max_iter: int = 500,
                 w: float = 0.7, c1: float = 1.5, c2: float = 1.5):
        super().__init__(dim, bounds, pop_size, max_iter)
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        # Initialize
        positions = self.initialize_population()
        velocities = np.random.uniform(-1, 1, (self.pop_size, self.dim))
        
        # Personal best
        pbest = positions.copy()
        pbest_fitness = np.array([self._evaluate(p, objective_func) for p in positions])
        
        # Global best
        gbest_idx = np.argmin(pbest_fitness)
        gbest = pbest[gbest_idx].copy()
        gbest_fitness = pbest_fitness[gbest_idx]
        
        self.history = [gbest_fitness]
        self.history_fes = [self.n_evals]

        for _ in range(self.max_iter):
            for i in range(self.pop_size):
                r1, r2 = np.random.rand(2)
                
                # Update velocity
                velocities[i] = (self.w * velocities[i] +
                               self.c1 * r1 * (pbest[i] - positions[i]) +
                               self.c2 * r2 * (gbest - positions[i]))
                
                # Update position
                positions[i] = self.clip_bounds(positions[i] + velocities[i])
            
                # Evaluate
                fitness = self._evaluate(positions[i], objective_func)
            
            # Update personal best
                if fitness < pbest_fitness[i]:
                    pbest[i] = positions[i].copy()
                    pbest_fitness[i] = fitness
            
            # Update global best
                    if fitness < gbest_fitness:
                        gbest = positions[i].copy()
                        gbest_fitness = fitness
            
            self.history.append(gbest_fitness)
            self.history_fes.append(self.n_evals)
        
        return gbest, gbest_fitness, self.history

