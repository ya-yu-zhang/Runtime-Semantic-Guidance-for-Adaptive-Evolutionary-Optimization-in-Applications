# Multi-UAV Cooperative Task Assignment Module

This module implements multi-UAV cooperative task assignment optimization using the SLIM-SACCCA framework.

## Overview

The multi-UAV task assignment problem is a complex combinatorial optimization problem where multiple UAVs must be assigned to complete a set of tasks efficiently. This module provides:

- **UAV Swarm Model**: Realistic UAV dynamics with battery consumption, speed limits, and communication ranges
- **Task Environment**: Flexible task definition with priorities, deadlines, and spatial distribution
- **Path Planning**: Multiple path planning algorithms with obstacle avoidance
- **Collision Avoidance**: Real-time inter-UAV and obstacle collision avoidance
- **SLIM-SACCCA Optimization**: Intelligent task assignment using the hybrid optimization framework

## Features

### UAV Model (`uav_model.py`)
- Individual UAV agent with realistic dynamics
- Battery/energy consumption modeling
- Sensor and communication range
- Trajectory tracking

### Task Environment (`task_environment.py`)
- Multiple task types (surveillance, delivery, search, tracking)
- Priority levels and deadlines
- Obstacle modeling (static and dynamic)
- Assignment quality evaluation metrics

### Path Planning (`path_planner.py`)
- Direct path planning
- Potential field obstacle avoidance
- Path smoothing
- Multi-UAV coordinated planning

### Collision Avoidance (`collision_avoidance.py`)
- Threat detection and prediction
- Potential field avoidance
- Reciprocal Velocity Obstacles (RVO)
- Formation control

### Optimizer (`uav_optimizer.py`)
- Problem formulation for optimization
- SLIM-SACCCA integration
- Simulation and visualization support

## Usage

### Quick Start

```python
from uav import MultiUAVOptimizer, create_uav_scenario

# Create scenario
swarm, env = create_uav_scenario(
    scenario_name="surveillance",
    num_uavs=5,
    num_targets=20,
    seed=42
)

# Create optimizer
optimizer = MultiUAVOptimizer(
    swarm=swarm,
    environment=env,
    use_llm=False,  # Set True to enable LLM guidance
    use_rl=True     # Enable RL-based parameter adaptation
)

# Run optimization
assignment, fitness, history = optimizer.optimize()

# Simulate execution
results = optimizer.simulate_execution()
print(f"Completion rate: {results['completion_rate']:.2%}")
```

### Predefined Scenarios

| Scenario | Area Size | Max Speed | Battery | Description |
|----------|-----------|-----------|---------|-------------|
| `surveillance` | 1000x1000 | 15 m/s | 2000 | Area monitoring |
| `search_and_rescue` | 2000x2000 | 25 m/s | 1500 | Emergency response |
| `delivery` | 3000x3000 | 20 m/s | 1200 | Package delivery |
| `military_recon` | 5000x5000 | 30 m/s | 2500 | Reconnaissance |

## Problem Formulation

### Decision Variables
- **Assignment**: Which UAV handles which tasks
- **Sequence**: Order of tasks for each UAV

### Objectives
1. Minimize total mission time (makespan)
2. Maximize task coverage
3. Balance workload across UAVs
4. Respect deadlines and priorities

### Constraints
- UAV battery/range limits
- Collision avoidance (inter-UAV and obstacles)
- Communication connectivity

## Integration with SLIM-SACCCA

The optimizer leverages the SLIM-SACCCA framework:

1. **LLM Analysis**: Understands task distribution patterns and suggests assignment strategies
2. **RL Adaptation**: Dynamically adjusts optimization parameters based on problem state
3. **CCCA Optimization**: Cooperative coevolutionary search with knowledge transfer

## Comparison with WSN Module

| Aspect | WSN Deployment | UAV Task Assignment |
|--------|---------------|---------------------|
| **Problem Type** | Static deployment | Dynamic assignment |
| **Time Horizon** | Long-term | Mission-based |
| **Mobility** | Fixed nodes | Mobile agents |
| **Energy Model** | Communication-based | Movement-based |
| **Cooperation** | Coverage overlap | Task sharing |

Both demonstrate the framework's versatility in different optimization domains.

## File Structure

```
uav/
├── __init__.py              # Module exports
├── uav_model.py             # UAV and swarm models
├── task_environment.py      # Task and environment
├── uav_optimizer.py         # SLIM-SACCCA optimizer
├── path_planner.py          # Path planning algorithms
├── collision_avoidance.py   # Collision avoidance
└── README.md                # This file
```

## References

1. Multi-Robot Task Allocation: A Review
2. Cooperative Path Planning for Multi-UAV Systems
3. Velocity Obstacles for Multi-Agent Navigation
4. CCCA: Cooperative Coevolutionary Algorithm

## License

MIT License - SLIM-SACCCA Research Team
