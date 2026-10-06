"""
Interfaces for Controllable and Meta-Optimizers
=================================================

This module defines the abstract base classes that form the foundation for an
open and extensible optimization framework. It decouples the high-level
'meta-optimizer' (like the LLM-RL system) from the low-level 'controllable
optimizer' (like Enhanced CCCA, PSO, etc.).

This design allows the LLM-RL intelligence to be applied to any algorithm
that implements the `ControllableOptimizer` interface.

Date: 2025-12-22
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Callable
import numpy as np

class ControllableOptimizer(ABC):
    """
    Abstract Base Class for any optimizer that can be controlled by a meta-optimizer.

    This interface defines the essential 'knobs' (set_parameters) and 'dials'
    (get_status_metrics) that a meta-optimizer needs to interact with.
    """

    def __init__(self, objective_func: Callable, dim: int, bounds: Tuple[float, float], config: Dict):
        self.objective_func = objective_func
        self.dim = dim
        self.bounds = bounds
        self.config = config
        self.best_fitness = float('inf')
        self.best_position = np.zeros(dim)
        self.iteration = 0

    @abstractmethod
    def get_tunable_parameters(self) -> Dict[str, Tuple[float, float]]:
        """
        Returns a dictionary of parameters that can be tuned by a meta-optimizer.

        Returns:
            A dict where keys are param names and values are their (min, max) bounds.
            Example: {'F': (0.1, 1.0), 'CR': (0.0, 1.0)}
        """
        pass

    @abstractmethod
    def set_parameters(self, params: Dict[str, float]):
        """
        Sets the values of tunable parameters for the next iteration.

        Args:
            params: A dict with parameter names and their new values.
        """
        pass

    @abstractmethod
    def get_status_metrics(self) -> Dict[str, Any]:
        """
        Returns a dictionary of the optimizer's current internal state.

        Returns:
            A dict of metrics like 'fitness_improvement', 'diversity', 'best_fitness'.
        """
        pass

    @abstractmethod
    def step(self) -> bool:
        """
        Executes a single step or generation of the optimization process.

        Returns:
            True if the optimization should continue, False if it has terminated.
        """
        pass
    
    @abstractmethod
    def initialize(self):
        """
        Initializes the optimizer's population and state.
        """
        pass


class MetaOptimizer(ABC):
    """
    Abstract Base Class for a meta-optimizer that controls a ControllableOptimizer.

    This represents the LLM-RL system, which operates on a higher level of
    abstraction.
    """

    def __init__(self, optimizer: ControllableOptimizer, config: Dict):
        self.optimizer = optimizer
        self.config = config

    def optimize(self, verbose: bool = True):
        """
        The main optimization loop.
        """
        self.optimizer.initialize()
        
        while self.optimizer.step():
            # 1. Observe: Get the current state of the low-level optimizer
            status = self.optimizer.get_status_metrics()

            # 2. Decide: Use the meta-heuristic (LLM/RL) to decide on new parameters
            new_params = self._decide_next_parameters(status)

            # 3. Act: Apply the new parameters
            if new_params:
                self.optimizer.set_parameters(new_params)
            
            if verbose and self.optimizer.iteration % 50 == 0:
                print(f"Iter {self.optimizer.iteration}: Best Fitness = {status.get('best_fitness', 'N/A'):.6e}")
        
        return self.optimizer.best_position, self.optimizer.best_fitness

    @abstractmethod
    def _decide_next_parameters(self, status: Dict[str, Any]) -> Dict[str, float]:
        """
        The core logic of the meta-optimizer.

        Args:
            status: The current status metrics from the controllable optimizer.

        Returns:
            A dictionary of new parameters to set, or an empty dict to change nothing.
        """
        pass


# --- Example of how to adapt ASCCCA to this interface ---

# You would modify `enhanced_ccca.py` to inherit from `ControllableOptimizer`
# and implement the abstract methods. For example:

# class EnhancedCCCA(CCCABase, ControllableOptimizer): # Multiple inheritance
#     ...
#     def get_tunable_parameters(self) -> Dict[str, Tuple[float, float]]:
#         return {
#             'sigma': (0.1, 1.0),
#             'theta': (0.1, 1.0),
#             # ... other params from SHADE
#         }
#
#     def set_parameters(self, params: Dict[str, float]):
#         if 'sigma' in params:
#             self.sigma = params['sigma'] # Override the adaptive one
#         if 'theta' in params:
#             self.theta = params['theta']
#
#     def get_status_metrics(self) -> Dict[str, Any]:
#         # ... calculate diversity, improvement, etc.
#         return {'diversity': ..., 'best_fitness': self.best_fitness}
#
#     def step(self) -> bool:
#         # ... logic for one iteration from the old optimize() method
#         self.iteration += 1
#         return self.iteration < self.max_iter


