"""
Algorithm Registry and Factory (Refactored)
==========================================

This module provides a centralized factory for creating baseline algorithm
instances, adapted for the new modular framework and unified configuration.

Key Features:
- Instantiates baseline algorithms by name.
- Parses the `configs/default.yaml` structure correctly.
- Allows algorithm-specific configurations.
"""

from typing import Dict, Callable, Any, List, Tuple
import sys
from pathlib import Path

# Ensure project root is in path to import baseline implementations
sys.path.insert(0, str(Path(__file__).parent.parent))

# It is assumed that baseline algorithm implementations exist in a `baselines` directory.
# The factory will attempt to import them. If they don't exist, a fallback stub is used.
class Placeholder: pass

# Core baselines (always available)
try:
    from baselines.de import DE
except ImportError:
    DE = Placeholder

try:
    from baselines.pso import PSO
except ImportError:
    PSO = Placeholder

try:
    from baselines.ga import GA
except ImportError:
    GA = Placeholder

# Paper-required baselines (Section V, Table II)
try:
    from baselines.woa import WOA
except ImportError:
    WOA = Placeholder

try:
    from baselines.gwo import GWO
except ImportError:
    GWO = Placeholder

try:
    from baselines.madde import MadDE
except ImportError:
    MadDE = Placeholder

try:
    from baselines.lshade_rsp import LSHADE_RSP
except ImportError:
    LSHADE_RSP = Placeholder

try:
    from baselines.llamea import LLaMEA
except ImportError:
    LLaMEA = Placeholder

# S9.3 direct RL-adaptive DE competitors (implemented in this repository)
try:
    from baselines.rldde import RLDDE
except ImportError:
    RLDDE = Placeholder

try:
    from baselines.pgde import PGDE
except ImportError:
    PGDE = Placeholder

class AlgorithmFactory:
    """A factory class for creating baseline algorithm instances."""

    _registry: Dict[str, Callable[..., Any]] = {}

    @classmethod
    def register_algorithm(cls, name: str, algorithm_class: Callable[..., Any]):
        """Registers an algorithm class with a given name."""
        if name in cls._registry:
            print(f"[Warning] Algorithm '{name}' is already registered. Overwriting.")
        cls._registry[name] = algorithm_class

    @classmethod
    def get_algorithm(
        cls,
        name: str,
        dim: int,
        bounds: Tuple[float, float],
        config: Dict[str, Any],
        problem_type: str = 'continuous'
    ) -> Any:
        """
        Gets a configured instance of a baseline algorithm.
        
        Note: objective_func is NOT passed here. Baselines accept it in
        their optimize() method, not in __init__().

        Args:
            name: The name of the algorithm.
            dim: The dimensionality of the problem.
            bounds: The search space bounds (min, max).
            config: The master experiment configuration dictionary.
            problem_type: The type of problem ('continuous' or 'combinatorial').

        Returns:
            An instance of the requested algorithm.
        """
        if name not in cls._registry or cls._registry[name] is Placeholder:
            raise ValueError(f"Algorithm '{name}' is not registered or its implementation is missing.")

        algorithm_class = cls._registry[name]
        exp_config = config['experiment']
        
        # Get population size: try ccca flat config first, then nested
        ccca_cfg = config.get('ccca', {})
        default_pop_size = ccca_cfg.get('N_pop', ccca_cfg.get('pop_size', 100))

        # Look for algorithm-specific config, fall back to defaults
        alg_config = config.get(name.lower(), {})
        pop_size = alg_config.get('pop_size', default_pop_size)
        requested_max_iter = int(exp_config.get('max_iter', 500))
        max_iter = requested_max_iter

        # The paper budget is a cap on objective-function calls, including the
        # initial population.  Fixed-population baselines therefore receive at
        # most floor((max_fes - N) / N) generations.  This prevents the old
        # 50,100-FE off-by-one overshoot when N=100 and max_fes=50,000.
        max_fes = exp_config.get('max_fes')
        if max_fes is not None and pop_size > 0 and name != 'LSHADE-RSP':
            max_iter = min(
                max_iter,
                max(0, (int(max_fes) - int(pop_size)) // int(pop_size)),
            )

        # Instantiate — baselines take (dim, bounds, pop_size, max_iter)
        try:
            optimizer = algorithm_class(
                dim=dim,
                bounds=bounds,
                pop_size=pop_size,
                max_iter=max_iter
            )
            if name == 'LSHADE-RSP' and max_fes is not None:
                # Shrinking populations cannot use the fixed-N generation
                # conversion. The algorithm stops at the actual FE budget.
                optimizer.max_fes = int(max_fes)
                optimizer.max_iter = max(1, (int(max_fes) - int(pop_size) + optimizer.N_min - 1) // optimizer.N_min)
            return optimizer
        except TypeError as e:
            # Some algorithms may accept extra kwargs
            try:
                return algorithm_class(
                    dim=dim,
                    bounds=bounds,
                    pop_size=pop_size,
                    max_iter=max_iter,
                    config=alg_config
                )
            except TypeError:
                raise ValueError(f"Cannot instantiate algorithm '{name}': {e}")

# --- Register all known baseline algorithms (paper Table II) --- 
def _register_all_algorithms():
    _algorithms = {
        'DE': DE,
        'PSO': PSO,
        'GA': GA,
        'WOA': WOA,
        'GWO': GWO,
        'MadDE': MadDE,
        'LSHADE-RSP': LSHADE_RSP,
        'LLaMEA': LLaMEA,
        # S9.3: RL-adaptive DE competitors
        'RLDDE': RLDDE,
        'PGDE': PGDE,
    }
    for name, cls in _algorithms.items():
        if cls is not Placeholder:
            AlgorithmFactory.register_algorithm(name, cls)

# Automatically register algorithms when this module is imported
_register_all_algorithms()

# Module-level constants expected by experiments/__init__.py
STANDARD_ALGORITHMS = list(AlgorithmFactory._registry.keys())

ALGORITHM_DESCRIPTIONS = {
    'DE': 'Differential Evolution (Storn & Price, 1997)',
    'PSO': 'Particle Swarm Optimization (Kennedy & Eberhart, 1995)',
    'GA': 'Genetic Algorithm (Holland, 1975)',
    'WOA': 'Whale Optimization Algorithm (Mirjalili & Lewis, 2016)',
    'GWO': 'Grey Wolf Optimizer (Mirjalili et al., 2014)',
    'MadDE': 'Ensemble DE with Mutation Adaptation (Biswas et al., 2021)',
    'LSHADE-RSP': 'L-SHADE with Rank-based Selective Pressure (Stanovov et al., 2018)',
    'LLaMEA': 'LLaMEA-inspired adaptive-operator proxy (not the official LLaMEA implementation)',
    'RLDDE': 'Q-learning DE parameter control (Sharma et al., 2019) [independent re-implementation]',
    'PGDE': 'Policy-gradient DE parameter tuning (Guo et al., 2025) [independent re-implementation]',
}

def get_algorithm_description(name: str) -> str:
    """Get human-readable description of an algorithm."""
    return ALGORITHM_DESCRIPTIONS.get(name, f'{name} (no description available)')

NIAPY_AVAILABLE = False  # Not using NiaPy in this project
ALL_BASELINES_AVAILABLE = all(
    cls is not Placeholder
    for cls in [DE, PSO, GA, WOA, GWO, MadDE, LSHADE_RSP, LLaMEA, RLDDE, PGDE]
)
