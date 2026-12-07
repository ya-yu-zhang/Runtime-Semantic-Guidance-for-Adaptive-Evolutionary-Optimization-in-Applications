"""
Base Class for Optimizers
"""

from abc import ABC, abstractmethod
from typing import Callable, Tuple
import numpy as np

class BaseOptimizer(ABC):
    """Base class for all optimization algorithms."""
    
    def __init__(self, dim: int, bounds: Tuple[float, float], 
                 pop_size: int = 50, max_iter: int = 500):
        self.dim = dim
        self.lb, self.ub = bounds
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.best_fitness = float('inf')
        self.best_solution = None
        self.history = []
        self.history_fes = []
        self.n_evals = 0 # Add a unified evaluation counter
    
    def initialize_population(self) -> np.ndarray:
        """Initialize random population."""
        return np.random.uniform(self.lb, self.ub, (self.pop_size, self.dim))
    
    def clip_bounds(self, x: np.ndarray) -> np.ndarray:
        """Clip solution to bounds."""
        return np.clip(x, self.lb, self.ub)
    
    # It's good practice to have a unified evaluation wrapper in the base class
    def _evaluate(self, x: np.ndarray, objective_func: Callable) -> float:
        self.n_evals += 1
        return objective_func(x)

    def _start_run(self) -> None:
        """Reset per-run bookkeeping before an optimizer is reused."""
        self.n_evals = 0
        self.history = []
        self.history_fes = []
        self.best_fitness = float('inf')
        self.best_solution = None

    @abstractmethod
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        """Run optimization."""
        pass

