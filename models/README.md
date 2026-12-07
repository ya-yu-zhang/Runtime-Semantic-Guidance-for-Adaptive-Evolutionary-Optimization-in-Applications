# Models Module Documentation

ESWA release interface: PPO receives 17 inputs (12 features plus five guidance entries). The continuous controller is state-only and uses a deterministic reward-weighted head objective with buffered returns, not TD(0). MA-DQN uses MSE with target-update counts measured in training calls. See `paper/eswa/RESULTS_ALIGNMENT.md` for the versioned protocol; examples below may illustrate generic component use.

## Overview

This module contains Reinforcement Learning (RL) models used in the SLIM-SACCCA framework for adaptive optimization control.

## Architecture

The models implement different RL algorithms for various control tasks:

```
models/
├── ppo_network.py          # Policy Gradient (PPO)
├── actor_critic.py         # Value-based Actor-Critic
├── ma_dqn.py               # Multi-Agent Deep Q-Network
└── README.md               # This file
```

## Model Descriptions

### 1. PPOController (`ppo_network.py`)

**Purpose:** High-level strategic control with hierarchical enhancement

**Use Case:** Strategy selection and meta-parameter adjustment

**Key Features:**
- Policy gradient optimization
- Hierarchical action space
- Exploration bonus support
- Reward normalization

**Interface:**
```python
controller = PPOController(state_dim, action_dim, config)
action = controller.select_action(state, exploration_bonus=0.0)
loss = controller.update(state, action, reward, next_state, done)
```

**When to Use:**
- High-level strategy selection
- Continuous action spaces
- Need for stable policy updates

---

### 2. ActorCriticController (`actor_critic.py`)

**Purpose:** Low-level parameter fine-tuning

**Use Case:** Fine-grained parameter adjustment during optimization

**Key Features:**
- Independent actors per parameter
- Global critic for value estimation
- Direct parameter control (0-1 range)
- Fine-tuning optimization

**Interface:**
```python
controller = ActorCriticController(state_dim, param_dim, config)
params = controller.get_params(state)  # Returns normalized params [0,1]
loss = controller.update(state, params, reward, next_state)
```

**When to Use:**
- Parameter tuning
- Multiple independent parameters
- Need precise control

---

### 3. MultiAgentDQN (`ma_dqn.py`)

**Purpose:** Multi-agent cooperative control

**Use Case:** Coordinated swarm parameter control

**Key Features:**
- Multiple agents (one per swarm/subpopulation)
- Discrete action space
- Experience replay
- Epsilon-greedy exploration

**Interface:**
```python
controller = MultiAgentDQN(n_agents, state_dim, action_dim, config)
action = controller.select_action(agent_idx, state, explore=True)
controller.update(agent_idx, state, action, reward, next_state, done)
```

**When to Use:**
- Multiple subpopulations/swarms
- Discrete action choices
- Agent coordination needed

---

## Design Philosophy

### Why Different Interfaces?

The models intentionally have different interfaces because they solve **different problems**:

1. **PPOController** - Continuous policy optimization
2. **ActorCriticController** - Direct parameter generation
3. **MultiAgentDQN** - Multi-agent discrete control

**This is not a bug, it's a feature!** 

Forcing a common interface would:
- ❌ Reduce flexibility
- ❌ Add unnecessary abstractions
- ❌ Make code less clear
- ❌ Limit algorithm-specific optimizations

### Current Design Benefits

✅ **Algorithm-appropriate interfaces**
✅ **Clear purpose and usage**
✅ **Optimized for specific tasks**
✅ **Easy to understand and extend**
✅ **No forced abstractions**

---

## Usage Examples

### Example 1: Using PPOController for Strategy Selection

```python
from models import PPOController

# Initialize
config = {
    'lr': 3e-4,
    'gamma': 0.99,
    'clip': 0.2  # PPO clip parameter
}
controller = PPOController(state_dim=10, action_dim=5, config=config)

# Use in optimization loop
for iteration in range(max_iter):
    state = get_current_state()
    action = controller.select_action(state)
    
    # Apply action and get reward
    reward = apply_action_and_evaluate(action)
    next_state = get_current_state()
    
    # Update controller
    controller.update(state, action, reward, next_state, done=False)
```

### Example 2: Using ActorCriticController for Parameter Tuning

```python
from models import ActorCriticController

# Initialize for 3 parameters (e.g., mutation rate, crossover rate, selection pressure)
controller = ActorCriticController(
    state_dim=10, 
    param_dim=3,
    config={'lr': 1e-3, 'gamma': 0.95}
)

# Get adaptive parameters
state = get_optimization_state()
params = controller.get_params(state)  # Returns [0,1]^3

# Scale to actual ranges
mutation_rate = params[0] * 0.5  # [0, 0.5]
crossover_rate = params[1]        # [0, 1]
selection_pressure = params[2] * 2 + 1  # [1, 3]

# Apply and update
reward = evaluate_with_params(mutation_rate, crossover_rate, selection_pressure)
controller.update(state, params, reward, next_state)
```

### Example 3: Using MultiAgentDQN for Swarm Coordination

```python
from models import MultiAgentDQN

# Initialize for 4 swarms
n_swarms = 4
controller = MultiAgentDQN(
    n_agents=n_swarms,
    state_dim=8,
    action_dim=3,  # e.g., [explore, exploit, cooperate]
    config={'lr': 1e-3, 'epsilon': 0.1}
)

# Each swarm selects action
for swarm_idx in range(n_swarms):
    state = get_swarm_state(swarm_idx)
    action = controller.select_action(swarm_idx, state, explore=True)
    
    # Apply action
    reward = apply_swarm_action(swarm_idx, action)
    next_state = get_swarm_state(swarm_idx)
    
    # Update agent
    controller.update(swarm_idx, state, action, reward, next_state, done=False)
```

---

## Model Selection Guide

| Requirement | Recommended Model |
|-------------|-------------------|
| High-level strategy | PPOController |
| Parameter tuning | ActorCriticController |
| Multi-swarm control | MultiAgentDQN |
| Continuous actions | PPOController |
| Discrete actions | MultiAgentDQN |
| Fine-grained control | ActorCriticController |
| Stable learning | PPOController |
| Fast adaptation | ActorCriticController |
| Agent coordination | MultiAgentDQN |

---

## Extension Guide

### Adding a New RL Model

1. Create new file: `models/your_model.py`

2. Implement your model class:
```python
class YourController:
    def __init__(self, config):
        # Initialize
        pass
    
    # Implement methods appropriate for your algorithm
    def select_action(self, state):
        pass
    
    def update(self, experience):
        pass
```

3. Update `models/__init__.py`:
```python
from .your_model import YourController
__all__ = [..., 'YourController']
```

4. Document in this README

**Note:** Your model doesn't need to match existing interfaces. Design the API that makes sense for your algorithm!

---

## Performance Tips

### PPOController
- Use learning rate scheduling
- Tune clip parameter for stability
- Monitor KL divergence

### ActorCriticController
- Normalize state inputs
- Use appropriate param_bounds
- Balance actor/critic learning rates

### MultiAgentDQN
- Tune epsilon decay
- Use prioritized experience replay
- Consider QMIX for true coordination

---

## Testing

All models have unit tests in `tests/`:
```bash
pytest tests/test_models.py -v
```

---

## References

- **PPO:** [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- **Actor-Critic:** [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book.html)
- **DQN:** [Human-level control through deep RL](https://www.nature.com/articles/nature14236)

---

**Last Updated:** November 29, 2025  
**Version:** 2.0.0  
**Maintainer:** SLIM-SACCCA Team


