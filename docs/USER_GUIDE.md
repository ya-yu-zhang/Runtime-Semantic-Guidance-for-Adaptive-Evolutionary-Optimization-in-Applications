# SLIM-SACCCA User Guide

**Semantic LLM Integrated Meta-heuristic with Self-Adaptive Candidates Cooperation and Competition Algorithm**

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Installation](#2-installation)
3. [Quick Start](#3-quick-start)
4. [Configuration](#4-configuration)
5. [Usage Examples](#5-usage-examples)
6. [Advanced Features](#6-advanced-features)
7. [FAQ](#7-faq)

---

## 1. Introduction

### 1.1 What is SLIM-SACCCA?

SLIM-SACCCA is a general-purpose optimization framework that achieves cross-domain intelligent optimization through deep integration of three technologies:

- **LLM (Large Language Model)** — Strategic reasoning layer, responsible for semantic analysis and high-level strategy generation
- **RL (Reinforcement Learning)** — Tactical control layer, comprising PPO, Actor-Critic, and MA-DQN subsystems
- **SACCCA (Semantic-Adaptive CCCA)** — Execution layer, implementing population-based evolutionary search

### 1.2 Core Features

- **Generality**: Applicable to continuous optimization, combinatorial optimization, multi-objective optimization, and more
- **Intelligence**: LLM provides semantic understanding and strategic guidance
- **Adaptivity**: RL enables dynamic parameter and strategy adjustment
- **Efficiency**: SACCCA integrates multiple SOTA enhancement techniques
- **Extensibility**: Modular design, easy to extend and customize

### 1.3 Applicable Scenarios

- Engineering optimization problems
- Machine learning hyperparameter tuning
- Scheduling and planning problems
- Multi-UAV task assignment
- Wireless sensor network deployment
- Other complex optimization problems

---

## 2. Installation

### 2.1 Requirements

- Python 3.8+
- PyTorch 1.10+ (for RL module)
- NumPy, SciPy, PyYAML

### 2.2 Installation Steps

```bash
# 1. Clone the repository
git clone https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications.git
cd slim-saccca

# 2. Create a virtual environment
python -m venv myenv
source myenv/bin/activate  # Linux/Mac
myenv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify installation
python -c "from core.slim_saccca_optimizer import SLIMSACCCAOptimizer; print('OK')"
```

### 2.3 Optional Dependencies

```bash
# LLM functionality (requires API key)
pip install openai python-dotenv

# Visualization
pip install matplotlib seaborn

# Advanced statistics
pip install scipy statsmodels
```

---

## 3. Quick Start

### 3.1 Minimal Example

```python
from core.slim_saccca_optimizer import SLIMSACCCAOptimizer
import numpy as np

# Define objective function
def sphere(x):
    return np.sum(x**2)

# Configuration
config = {
    'llm': {'enabled': False},  # Disable LLM (when no API key)
    'rl': {'enabled': True},
    'ccca': {
        'N_pop': 40,
        'max_iter': 500
    }
}

# Create optimizer
optimizer = SLIMSACCCAOptimizer(
    objective_func=sphere,
    dim=30,
    bounds=(-100, 100),
    config=config
)

# Run optimization
best_pos, best_fit, history = optimizer.optimize()

print(f"Best solution: {best_fit:.6e}")
```

### 3.2 Command Line Usage

```bash
# Basic run
python slim_saccca_main.py --function sphere --dim 30

# Multiple runs (statistical analysis)
python slim_saccca_main.py --function rastrigin --dim 30 --runs 30

# Disable LLM
python slim_saccca_main.py --function ackley --dim 30 --no-llm

# Use custom configuration
python slim_saccca_main.py --config configs/slim_saccca_config.yaml
```

### 3.3 Using Configuration Files

```yaml
# configs/my_config.yaml
saccca:
  N_pop: 50
  max_iter: 1000

llm:
  enabled: false

rl:
  enabled: true
  ppo:
    lr: 0.0003

experiment:
  problem_dim: 30
  num_runs: 30
```

```python
import yaml
from core.slim_saccca_optimizer import SLIMSACCCAOptimizer

with open('configs/my_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Handle configuration key compatibility
if 'saccca' in config:
    config['ccca'] = config['saccca']

optimizer = SLIMSACCCAOptimizer(func, dim, bounds, config)
```

---

## 4. Configuration

### 4.1 SACCCA Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `N_pop` | 40 | Population size |
| `max_iter` | 1000 | Maximum iterations |
| `k_help` | 20 | Cooperation phase trigger interval |
| `sigma` | 0.4 | Learning step size parameter |
| `theta` | 0.6 | Learning ability decay parameter |
| `use_enhanced` | true | Use enhanced SACCCA |

### 4.2 LLM Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | true | Whether to enable LLM |
| `model` | "gpt-4o-mini" | Model name |
| `temperature` | 0.7 | Sampling temperature |
| `diagnosis_interval` | 50 | Diagnosis interval (generations) |

### 4.3 RL Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | true | Whether to enable RL |
| `ppo.lr` | 0.0003 | PPO learning rate |
| `ppo.gamma` | 0.99 | Discount factor |
| `actor_critic.actor_lr` | 0.0001 | Actor learning rate |

---

## 5. Usage Examples

### 5.1 Custom Objective Function

```python
import numpy as np
from core.slim_saccca_optimizer import SLIMSACCCAOptimizer

# Custom objective function
class MyFunction:
    def __init__(self, dim):
        self.dim = dim
        self.name = "MyFunction"
        self.bounds = (-10, 10)
        self.global_optimum = 0.0
    
    def __call__(self, x):
        # Your objective function implementation
        return np.sum(x**2) + 10 * np.sum(1 - np.cos(2 * np.pi * x))

# Usage
func = MyFunction(30)
optimizer = SLIMSACCCAOptimizer(func, func.dim, func.bounds, config)
best_pos, best_fit, history = optimizer.optimize()
```

### 5.2 Constrained Optimization

```python
# Objective function with constraints
class ConstrainedFunction:
    def __init__(self):
        self.name = "Constrained"
        self.bounds = (-5, 5)
        self.global_optimum = 0.0
    
    def __call__(self, x):
        # Objective function
        f = np.sum(x**2)
        
        # Constraint violation penalty
        g1 = x[0] + x[1] - 1  # g1 <= 0
        g2 = x[0]**2 + x[1]**2 - 1  # g2 <= 0
        
        penalty = 1000 * (max(0, g1)**2 + max(0, g2)**2)
        
        return f + penalty
```

### 5.3 Multi-Run Statistical Analysis

```python
from core.slim_saccca_optimizer import SLIMSACCCAOptimizer
from utils.statistical_tests import calculate_improvement, cohens_d
import numpy as np

# Run multiple experiments
results = []
for run in range(30):
    np.random.seed(42 + run)
    optimizer = SLIMSACCCAOptimizer(func, dim, bounds, config)
    _, best_fit, _ = optimizer.optimize(verbose=False)
    results.append(best_fit)

# Statistical analysis
print(f"Mean +/- Std: {np.mean(results):.6e} +/- {np.std(results):.6e}")
print(f"Median: {np.median(results):.6e}")
print(f"Best: {np.min(results):.6e}")
```

### 5.4 Ablation Experiments

```python
# Full version
config_full = {'llm': {'enabled': True}, 'rl': {'enabled': True}, ...}

# Without LLM
config_no_llm = {'llm': {'enabled': False}, 'rl': {'enabled': True}, ...}

# Without RL
config_no_rl = {'llm': {'enabled': True}, 'rl': {'enabled': False}, ...}

# Base version
config_base = {'llm': {'enabled': False}, 'rl': {'enabled': False}, ...}

# Run and compare
for name, cfg in [('Full', config_full), ('No-LLM', config_no_llm), ...]:
    optimizer = SLIMSACCCAOptimizer(func, dim, bounds, cfg)
    _, best_fit, _ = optimizer.optimize()
    print(f"{name}: {best_fit:.6e}")
```

---

## 6. Advanced Features

### 6.1 Enabling LLM

```bash
# Set API key (.env file)
echo "OPENROUTER_API_KEY=your_api_key_here" > .env
```

```python
# Configure LLM
config = {
    'llm': {
        'enabled': True,
        'model': 'openai/gpt-4o-mini',
        'temperature': 0.7,
        'diagnosis_interval': 50
    },
    ...
}
```

### 6.2 Knowledge Graph

```python
from core.knowledge_graph_memory import EvolutionaryKnowledgeGraph

# Create knowledge graph
kg = EvolutionaryKnowledgeGraph()

# Add optimization trajectory
trajectory = {
    'state': {'phase': 'exploration', 'diversity': 0.25},
    'action': {'strategy': 'increase_competition'},
    'outcome': {'fitness_improvement': 0.05}
}
kg.add_optimization_trajectory(trajectory)

# Query recommended strategy
current_state = {'phase': 'exploration', 'diversity': 0.22}
recommendation = kg.reason_on_graph(current_state)
```

### 6.3 Cross-Domain Transfer

```python
# Learn from source problem
optimizer_source = SLIMSACCCAOptimizer(source_func, dim, bounds, config)
optimizer_source.optimize()

# Save knowledge graph
optimizer_source.knowledge_graph.save_knowledge_graph('kg_source.json')

# Use in target problem
from core.knowledge_graph_memory import EvolutionaryKnowledgeGraph
kg = EvolutionaryKnowledgeGraph()
kg.load_knowledge_graph('kg_source.json')

optimizer_target = SLIMSACCCAOptimizer(target_func, dim, bounds, config, 
                                        knowledge_graph=kg)
optimizer_target.optimize()
```

---

## 7. FAQ

### Q1: How to choose appropriate parameters?

**A**: It is recommended to use the paper's default parameters as a starting point:
- Population size: 40-100
- Maximum iterations: 500-1000
- For complex problems, increase population size and iterations

### Q2: What to do if LLM API calls fail?

**A**: 
1. Verify the API key is correctly set
2. Check network connectivity
3. Set `llm.enabled: false` to use pure numerical optimization

### Q3: How to improve optimization performance?

**A**:
1. Enable all enhancement features (SHADE, LPSR, Archive, Restart)
2. Increase population size appropriately
3. Enable LLM and RL modules
4. Use knowledge transfer (if experience from related problems is available)

### Q4: How to verify statistical significance of results?

**A**:
```python
from utils.statistical_tests import wilcoxon_test, cohens_d

# Run 30 experiments
results_slim = [...]  # SLIM-SACCCA results
results_baseline = [...]  # Baseline results

# Wilcoxon test
p_value = wilcoxon_test(results_slim, results_baseline)
print(f"P-value: {p_value:.6f}")

# Effect size
d = cohens_d(results_slim, results_baseline)
print(f"Cohen's d: {d:.4f}")
```

### Q5: How to contribute code?

**A**: 
1. Fork the repository
2. Create a feature branch
3. Submit a Pull Request
4. Ensure all tests pass

---

## Contact

- **GitHub Issues**: [Project URL]
- **Email**: [Contact Email]
- **Paper citation**: See `paper/` directory

---

**Last Updated**: 2024-12-27  
**Version**: v1.0
