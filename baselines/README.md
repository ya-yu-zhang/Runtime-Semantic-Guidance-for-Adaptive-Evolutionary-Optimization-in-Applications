# Baseline Algorithms

Classic optimization algorithms for comparison with SLIM-SACCCA.

## Available Algorithms

| File | Class | Description |
|------|-------|-------------|
| `pso.py` | `PSO` | Particle Swarm Optimization |
| `de.py` | `DE` | Differential Evolution |
| `ga.py` | `GA` | Genetic Algorithm |

Additional in-repository baselines (WOA, GWO, MadDE, LSHADE-RSP, and a LLaMEA-inspired proxy) are available for experiments. The proxy is not the official LLaMEA implementation and must be labelled as such in any paper or benchmark report.
via external libraries or wrappers in `experiments/algorithm_registry.py`.

## Usage

```python
from baselines import PSO, DE, GA

optimizer = PSO(dim=30, bounds=(-100, 100), pop_size=50, max_iter=500)
best_pos, best_fit, history = optimizer.optimize(objective_func)
```

All algorithms inherit from `base.py:BaseOptimizer` and follow the same interface.

