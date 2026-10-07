# SLIM-SACCCA

**Semantic LLM Integrated Meta-heuristic with Self-Adaptive Candidates Cooperation and Competition Algorithm**

> Target submission: Expert Systems with Applications (ESWA)

## Overview

SLIM-SACCCA is a hierarchical optimization framework integrating LLM semantic guidance, learned tactical control, and evolutionary population-based search. It operates through three interacting layers:

- **Layer 1 - LLM Orchestrator**: Semantic reasoning via GPT-4o-mini, 12D state encoding, smart trigger logic; per-run request attempts, successful responses, retries, tokens, parsing outcomes, and cost are recorded in the release manifest.
- **Layer 2 - RL Controller**: PPO macro-strategy (5 actions), Actor-Critic parameter tuning (8 params), MA-DQN individual coordination (6 behaviors)
- **Layer 3 - SACCCA Executor**: CCCA with SHADE adaptation, LPSR, archive, and smart restart

The **Knowledge Graph** supplies within-run experience to later diagnoses.
The optional **CLSD** case interface operates after termination; with a fresh
distiller and one terminal case it produces no rule. Cross-run transfer is a
separate controlled protocol.

## Project Structure

```
SLIM-SACCCA/
├── core/                        # Framework core
│   ├── ccca_base.py             # CCCA base algorithm
│   ├── enhanced_ccca.py         # SACCCA executor (SHADE/LPSR/Archive/Restart)
│   ├── llm_orchestrator.py      # LLM orchestrator layer
│   ├── integration.py           # Three-layer integration (main optimizer)
│   ├── slim_saccca_optimizer.py # Unified entry point
│   ├── knowledge_graph_memory.py # Knowledge graph module
│   ├── contrastive_distillation.py # CLSD mechanism
│   ├── advanced_features.py     # Landscape analyzer, ensemble, transfer
│   ├── application_diagnosis.py # UAV/WSN-specific diagnosis
│   ├── config_loader.py         # Configuration management
│   └── exceptions.py            # Exception hierarchy
├── models/                      # RL neural networks
│   ├── ppo_network.py           # PPO controller (5 macro-strategies)
│   ├── actor_critic.py          # Actor-Critic (8 continuous parameters)
│   └── ma_dqn.py                # MA-DQN (6 individual behaviors)
├── uav/                         # Multi-UAV Task Assignment application
├── wsn/                         # WSN Deployment application
├── baselines/                   # Baselines, including a clearly labelled LLaMEA-inspired proxy
├── utils/                       # Benchmarks, metrics, visualization, stats
├── configs/                     # YAML configuration files
├── experiments/                 # Experiment runners and analysis scripts
├── tests/                       # Unit and integration tests
├── examples/                    # Usage examples
├── docs/                        # User / API documentation
└── main.py                      # CLI entry point
```

The retained aggregate results are included at `results/planB/planB_results.json`,
and the manuscript package is under [`paper/eswa`](paper/eswa/README.md).
The revised code uses execution protocol `eswa-alignment-v2`; it is not asserted
to have generated the historical values. See the
[result and implementation mapping](paper/eswa/RESULTS_ALIGNMENT.md) for
original score definitions still needed for historical replay.

```bash
python tools/verify_paper_reference.py
python tools/sync_paper_results.py --check
python tools/build_eswa.py  # requires a configured LaTeX installation
```

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Configure LLM (optional)

```bash
cp .env.example .env
# Edit .env: set OPENROUTER_API_KEY=your-key
```

The framework falls back to rule-based strategies if LLM is unavailable.

### Run

```bash
# Single optimization
python main.py --function sphere

# 30 independent runs with specific dimensionality
python main.py --function rastrigin --dim 30 --runs 30

# Reproducible run with fixed seed
python main.py --function sphere --dim 30 --seed 42 --runs 30

# Algorithm comparison (ablation)
python main.py --function ackley --compare --runs 30

# Run without LLM (RL+SACCCA only, no API key needed)
python main.py --function sphere --no-llm

# Run without RL (LLM+SACCCA only)
python main.py --function sphere --no-rl
```

### Python API

```python
import yaml
from core.slim_saccca_optimizer import SLIMSACCCAOptimizer
from utils.benchmark_functions import get_function

with open('configs/config.yaml') as f:
    config = yaml.safe_load(f)

func = get_function('rastrigin', 30)
optimizer = SLIMSACCCAOptimizer(func, 30, func.bounds, config)
best_pos, best_fit, history = optimizer.optimize()
```

## Paper Results and Evidence Policy

The paper protocol targets CEC2020 (10 functions, 30D), CEC2022 (12 functions, 20D), and two application-inspired synthetic benchmarks. The in-repository comparison includes GA, DE, PSO, WOA, GWO, MadDE, LSHADE-RSP, and a LLaMEA-inspired proxy; the proxy is not the official LLaMEA implementation.

The numerical values in the manuscript are frozen in the canonical reference
dataset `results/planB/planB_results.json`; the paper and this dataset are the
source of truth for the release. The executable runner now records its
protocol, reference-data digest, actual objective-function evaluations, and
per-run LLM evidence so a fresh archive can be audited against that contract.
The aggregate is retained as the confirmed paper-data reference. Its original
generating host, score definitions and source revision must be recovered from
the originating record; the v2 code is not asserted to reproduce it. Local
checks validate the schema, declared protocol and digest. A fresh matrix
requires independent versioned raw records and cannot replace that provenance.
The frozen aggregate dataset is not presented as a substitute for raw runs;
when raw evidence is distributed, it must contain one record per
`(algorithm, problem, run_id)`, the seed, resolved configuration, environment
manifest, and source commit.

## Reproducing Paper Results

1. **Install the locked environment**: `pip install -r requirements_locked.txt`
2. **Run the no-LLM smoke test** (no API key needed):
   `python experiments/run_s9_experiments.py --experiment smoke --no-llm`
3. **Run the main ESWA matrix** with explicit overrides, for example:
   `python experiments/run_planB_experiments.py --mode full --runs 30 --max-fes 50000`
4. **Validate the raw archive** before using it as additional evidence:
   `python tools/validate_reproducibility.py --results results/planB_runs/<timestamped-run> --expected-runs 30 --expected-fes 50000 --paper-matrix --require-llm`
5. **LLM-enabled runs** require `OPENROUTER_API_KEY`; archive a redacted response cache only after checking provider terms and removing secrets.
6. **Verify the frozen paper data** without rerunning experiments:
   `python tools/verify_paper_reference.py`

All paths are relative to the repository root; no hardcoded absolute paths.

## ESWA Submission Package

The ESWA-ready manuscript package is maintained separately from this public
code repository. The repository contains the implementation, experiment
protocol, frozen reference aggregate, validation tools, and code-paper mapping;
the Elsevier CAS source files, figures, cover letter, and editable Highlights
are supplied as a separate submission package.

The regression suite also protects the main reproducibility contracts:

```bash
python -m pytest -q
```

The no-LLM path is deterministic when the experiment runner's NumPy, Python,
and PyTorch seeds are fixed. API-backed results should additionally archive
the resolved configuration and cached responses.

## Code-Paper Alignment

This codebase implements the SLIM-SACCCA framework described in the ESWA submission package. Key paper-to-code mappings:

| Paper Section | Code Location | Description |
|--------------|---------------|-------------|
| III-B, Eq.(1) | `core/integration.py::_extract_state_features` | 12D state vector encoding |
| III-B Trigger | `core/integration.py::optimize()` (lines 769-807) | Smart trigger conditions |
| III-C PPO | `models/ppo_network.py` | PPO macro-strategy network (128-64) |
| III-C AC | `models/actor_critic.py` | Actor-Critic parameter network (128-64) |
| III-C MA-DQN | `models/ma_dqn.py` | Multi-agent DQN (64-32) |
| III-D SACCCA | `core/enhanced_ccca.py::saccca_step` | Four-phase executor |
| III-D Eq.(2) | `core/enhanced_ccca.py::shade_mutation_phase` | SHADE current-to-pbest/1 |
| III-E KG | `core/knowledge_graph_memory.py` | Knowledge graph with SAKR tuples |
| III-F CLSD | `core/contrastive_distillation.py::distill_from_trajectory` | Trajectory-level CLSD |
| Algorithm 1 | `core/integration.py::optimize()` | Main optimization loop |

## Known Limitations / Future Work

- **Raw archive versus reference data**: The manuscript uses the frozen reference dataset. A fresh raw archive is recommended for an executable release and must pass the validator if it is distributed as run-level evidence.
- **Official LLaMEA comparison**: The repository contains an explicitly labelled proxy, not the official LLaMEA implementation; an official comparison is future work.
- **LLM cache**: API-dependent results require a redacted cache or an explicit statement that only the no-LLM path is reproducible.
- **Scalability**: The application study reaches (D=200); (D=500) and (D=1000) remain future work.
- **BBOB benchmark suite**: Listed as future work in the paper.

## License

MIT License
