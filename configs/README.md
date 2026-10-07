# SLIM-SACCCA Configuration Guide

For the current ESWA release, `default.yaml` and execution protocol `eswa-alignment-v2` are authoritative. Its changes do not retroactively redefine the retained historical outcomes. `active_module` examples below do not select a single controller in the integrated path: the configured PPO, continuous controller and MA-DQN are initialized together. Post-run distillation has no same-run contribution under the reset protocol. See `paper/eswa/RESULTS_ALIGNMENT.md` for the reporting and implementation mapping.

**Version:** 2.0  
**Date:** 2026-02-26

---

## Available Configuration Files

### 1. `config.yaml` - Main Configuration

**Purpose:** Primary configuration used by `main.py` and most code paths.
Contains LLM, RL, CCCA parameters with core innovations enabled.

```python
from core.config_loader import load_config
config = load_config()  # Loads configs/default.yaml by default
```

### 2. `default.yaml` - Experiment Configuration

**Purpose:** Formal experiment settings matching paper specifications.
Used by experiment runners (`experiments/unified_runner.py`, `experiments/run_planB_experiments.py`).

- `max_fes: 50000`, `pop_size: 100`, `n_runs: 30`

### 3. `slim_saccca_config.yaml` - Tuning Configuration

**Purpose:** Extended parameter ranges for algorithm tuning and research.
**NOT for formal experiments** — use `default.yaml` for paper reproduction.

---

## Configuration Comparison

| Feature | config.yaml | default.yaml | slim_saccca_config.yaml |
|---------|-------------|-------------|------------------------|
| **Purpose** | Main runtime | Paper experiments | Tuning/research |
| **Pop size** | 40 | 100 | 40 |
| **Max iter** | 1000 | 500 | 1000 |
| **N runs** | - | 30 | - |
| **For paper** | Development | Yes | No |

---

## ⚙️ Key Configuration Sections

### 1. CCCA Parameters

```yaml
ccca:
  N_pop: 40          # Population size
  max_iter: 1000     # Maximum iterations
  k_help: 20         # Cooperation interval
  S_threshold: 10    # Competition threshold
  R_helpers: 5       # Number of helpers
  # ... other parameters
```

**Tuning Guidelines:**
- `N_pop`: 30-100 (larger for complex problems)
- `max_iter`: 500-2000 (more for high-dimensional problems)
- `k_help`: max_iter / 50 (cooperation frequency)
- `S_threshold`: 5-15 (competition sensitivity)

---

### 2. LLM Configuration

```yaml
llm:
  enabled: true
  model: "gpt-4o-mini"  # Best cost-performance
  temperature: 0.7      # Creativity vs precision
  max_tokens: 1000      # Response length
```

**Model Selection:**
- `gpt-4o-mini`: ⭐ **Recommended** - Best cost/performance ratio
- `gpt-4`: Highest quality, expensive
- `gpt-3.5-turbo`: Fastest, cheapest, lower quality

**Important:** 
- Never hardcode API key in config!
- Always use `.env` file: `OPENAI_API_KEY=your_key_here`

---

### 3. RL Configuration

```yaml
rl:
  enabled: true
  active_module: "ppo"  # Choose: ppo, actor_critic, ma_dqn
```

**Module Selection:**
- `ppo`: ⭐ **Recommended** - Most stable
- `actor_critic`: Faster convergence
- `ma_dqn`: For multi-agent scenarios

---

### 4. Advanced Features (CORE INNOVATIONS!)

```yaml
enable_knowledge_graph: true     # ✅ MUST enable for paper
enable_distillation: true        # ✅ MUST enable for paper
enable_landscape_analysis: true  # ✅ Recommended
```

The main protocol enables these interfaces and resets memory for each run.
Within-run KG retrieval can influence later diagnoses. CLSD operates after
termination and produces no rule from one fresh terminal case; disabling it
does not change the already completed run's fitness. Landscape probes consume
the shared FE budget. Follow the explicit ablation configuration when removing
an interface.

---

## 🚀 Quick Start Guide

### For Beginners

```python
# 1. Use default configuration
from utils.config_loader import load_config

config = load_config()  # Loads config.yaml by default

# 2. Run optimization
from core.integration import LLMRLCCCAOptimizer
from benchmarks.classic_functions import sphere

optimizer = LLMRLCCCAOptimizer(
    objective_func=sphere,
    dim=30,
    bounds=(-100, 100),
    config=config
)

best_pos, best_fitness = optimizer.optimize()
```

### For SCI Journal Experiments

```python
# Use default.yaml for paper experiments
from core.config_loader import load_config

config = load_config('configs/default.yaml')
# default.yaml already has n_runs=30, max_fes=50000
```

---

## 🎯 Configuration for Different Scenarios

### Scenario 1: Quick Testing

```yaml
# Modify config.yaml
experiment:
  num_runs: 3           # Fast (not for publication)
  benchmark_functions:
    - sphere
  random_seed: 42       # Reproducible

logging:
  level: "DEBUG"        # Verbose output
```

### Scenario 2: SCI Journal Paper

```yaml
# Use default.yaml (already configured for paper)
experiment:
  n_runs: 30
  max_fes: 50000
  pop_size: 100
```

### Scenario 4: Cost-Sensitive LLM Usage

```yaml
# Minimize LLM API costs
llm:
  enabled: true
  model: "gpt-4o-mini"  # Cheapest quality model
  max_api_calls: 100    # Budget limit
  cost_tracking: true   # Monitor spending
  
  diagnosis_interval: 50    # Less frequent calls
  strategy_update_interval: 200
```

---

## 📊 Benchmark Function Suite

### Basic Functions (4) - config.yaml

```yaml
- sphere        # Unimodal, simple gradient
- rastrigin     # Multimodal, many local optima
- ackley        # Multimodal, highly complex
- rosenbrock    # Unimodal, narrow valley
```

### Extended Suite (18) - via opfunu

**Classic Functions (8):**
- sphere, rastrigin, ackley, rosenbrock
- griewank, schwefel, levy, zakharov

**CEC2020 Functions (10):**
- cec2020_f1 ... cec2020_f10

**CEC2022 Functions (12):**
- cec2022_f1 ... cec2022_f12

**Coverage:**
- ✅ Unimodal (3)
- ✅ Multimodal (15)
- ✅ Rotated (10)
- ✅ Shifted (10)
- ✅ Hybrid (3)
- ✅ Composition (1)

---

## 🔧 Customizing Configuration

### Option 1: Modify Existing File

```python
import yaml

# Load config
with open('configs/default.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Modify
config['ccca']['N_pop'] = 100
config['experiment']['num_runs'] = 51

# Save (optional)
with open('configs/my_config.yaml', 'w') as f:
    yaml.dump(config, f)
```

### Option 2: Override at Runtime

```python
from utils.config_loader import load_config

config = load_config()

# Override specific values
config['llm']['model'] = 'gpt-4'
config['experiment']['random_seed'] = 2025
```

### Option 3: Create Custom Config

```bash
# Copy template
cp configs/config_optimized.yaml configs/my_experiment.yaml

# Edit as needed
nano configs/my_experiment.yaml
```

---

## ⚠️ Common Issues and Solutions

### Issue 1: LLM API Key Not Found

**Error:** `OpenAI API key not found`

**Solution:**
1. Create `.env` file in project root
2. Add: `OPENAI_API_KEY=sk-...`
3. Never commit `.env` to git!

### Issue 2: Core Innovations Not Working

**Error:** Algorithm performs similar to basic CCCA

**Solution:**
Check that core innovations are enabled:
```yaml
enable_knowledge_graph: true  # Must be true!
enable_distillation: true     # Must be true!
```

### Issue 3: RL Module Not Available

**Warning:** `RL modules not available (torch not found)`

**Solution:**
```bash
pip install torch
pip install gym  # If using RL environments
```

### Issue 4: CEC Functions Not Found

**Error:** `Function cec2020_f1 not found`

**Solution:**
1. Install opfunu: `pip install opfunu`
2. Ensure function names use the supported format: `cec2020_f1` or `cec2022_f1`
3. Or remove CEC functions from config if you only want classic functions

---

## 📚 Configuration Best Practices

### 1. Version Control

```bash
# Track configuration changes
git add configs/*.yaml
git commit -m "Update config for experiment X"
```

### 2. Documentation

Always document configuration changes:
```yaml
# Custom config for Experiment 3
# Date: 2025-11-29
# Purpose: Test high-dimensional performance
# Changes: N_pop=100, dim=100
```

### 3. Reproducibility

For SCI papers, always:
- Set `random_seed: 42` (or any fixed number)
- Save config with results
- Document all parameter changes

### 4. Validation

Before running experiments:
```python
from utils.config_validator import validate_config

errors = validate_config(config)
if errors:
    print("Configuration errors:", errors)
```

---

## 🎓 Advanced Topics

### Custom Benchmark Functions

```python
# Define your function
def my_function(x):
    return np.sum(x**2) + custom_penalty(x)

my_function.name = "my_custom_function"

# Add to config
config['experiment']['benchmark_functions'].append('my_custom_function')

# Register function
from benchmarks.function_registry import register_function
register_function('my_custom_function', my_function)
```

### Dynamic Configuration

```python
# Adapt configuration based on problem
def adaptive_config(problem_dim):
    config = load_config()
    
    if problem_dim > 50:
        config['ccca']['N_pop'] = 100  # Larger population
        config['ccca']['max_iter'] = 2000  # More iterations
    
    return config

config = adaptive_config(dim=100)
```

---

## 📖 References

- **CCCA Algorithm:** [Original paper reference]
- **LLM for Optimization:** Yang et al., 2024
- **RL for EA:** Hao et al., 2024
- **CEC Benchmarks:** CEC2020, CEC2022 technical reports (see `paper/references.bib`)

---

## 📝 Change Log

### Version 2.1 (2025-02)
- Removed duplicate `config_optimized.yaml` (use `slim_saccca_config.yaml` for tuning)
- Clarified 3-file config structure

### Version 2.0 (2025-11-29)
- Enabled core innovations in `config.yaml`
- Extended benchmark function suite
- Improved documentation

### Version 1.0 (2025-11-26)
- Initial configuration file
- Basic CCCA, LLM, RL parameters

---

## 💡 Tips for Success

1. **Start Simple:** Use `config.yaml` for learning
2. **Paper Experiments:** Use `default.yaml` for formal experiments
3. **Document Everything:** Track all configuration changes
4. **Test First:** Run with `num_runs: 3` before full experiment
5. **Monitor Costs:** Enable LLM cost tracking
6. **Save Results:** Always enable `save_results: true`
7. **Use Version Control:** Track configs with git

---

## 📧 Support

For configuration issues:
1. Check this README
2. See examples in `examples/` directory
3. Run validation: `python utils/config_validator.py`
4. Check logs in `./logs/`

---

**Last Updated:** 2025-11-29  
**Maintainer:** SLIM-SACCCA Team  
**License:** MIT
