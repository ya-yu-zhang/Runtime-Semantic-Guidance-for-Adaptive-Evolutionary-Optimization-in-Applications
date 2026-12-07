"""
Quickstart Example for SLIM-SACCCA

Demonstrates basic optimization of the Sphere function.

Usage:
    python examples/quickstart.py
"""

import numpy as np
import yaml
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.slim_saccca_optimizer import SLIMSACCCAOptimizer
from utils.benchmark_functions import get_function


def main():
    config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Quick test overrides
    config['ccca']['N_pop'] = 30
    config['ccca']['max_iter'] = 100
    config['llm']['enabled'] = False  # No API key needed for quickstart

    func = get_function('sphere', 10)
    bounds = func.get_bounds()

    np.random.seed(42)

    optimizer = SLIMSACCCAOptimizer(
        objective_func=func,
        dim=10,
        bounds=bounds,
        config=config,
    )

    best_pos, best_fit, history = optimizer.optimize()

    print(f"Best fitness: {best_fit:.6e}")
    print(f"Best position (first 5 dims): {np.round(best_pos[:5], 4)}")


if __name__ == "__main__":
    main()
