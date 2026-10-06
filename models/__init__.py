"""
Neural Network Models Module - SLIM-SACCCA Framework
===================================================

Provides Reinforcement Learning models for adaptive optimization control
in the SLIM-SACCCA framework. Implements a three-tier hierarchical RL
architecture for intelligent parameter adaptation.

Components:
-----------
1. **PPOController** (Upper-level)
   - Discrete macro-strategy selection over 5 strategies
   - Uses Proximal Policy Optimization (Schulman et al., 2017)
   - Strategies: Exploration, Exploitation, Diversification, Intensification, Restart
   - LLM guidance integrated via logit bias (Algorithm 1: a_macro <- pi_PPO(s_t, G_llm))
   
2. **ActorCriticController** (Mid-level)
   - Fine-grained parameter tuning (sigma, eta, theta)
   - Independent actors per parameter with global critic
   - Outputs normalized parameters in [0, 1] range
   
3. **MultiAgentDQN** (Lower-level)
   - Multi-agent cooperative/competitive control
   - Discrete action space for CCCA mechanisms
   - Actions: seek_help, provide_help, discuss, compete, self_study, avoid

Architecture:
------------
    PPOController (Upper)
           ↓ strategy commands
    ActorCriticController (Mid)
           ↓ parameter suggestions
    MultiAgentDQN (Lower)
           ↓ agent coordination

Quick Start:
-----------
Upper-level strategy control:
    >>> from models import PPOController
    >>> from models.ppo_network import MACRO_STRATEGIES
    >>> controller = PPOController(state_dim=12, action_dim=5, config={'lr': 3e-4})
    >>> action_idx = controller.select_action(state)  # Returns int 0-4
    >>> print(f"Selected: {MACRO_STRATEGIES[action_idx]}")
    >>> controller.store_reward(reward)

Mid-level parameter tuning:
    >>> from models import ActorCriticController
    >>> controller = ActorCriticController(state_dim=10, param_dim=3, config={})
    >>> params = controller.get_params(state)  # Returns [0,1]^3

Lower-level agent coordination:
    >>> from models import MultiAgentDQN
    >>> controller = MultiAgentDQN(n_agents=40, state_dim=8, action_dim=6, config={})
    >>> action = controller.select_action(agent_idx=0, state=state, explore=True)

References:
----------
- PPO: Schulman et al. "Proximal Policy Optimization Algorithms" (2017)
- Actor-Critic: Sutton & Barto "Reinforcement Learning: An Introduction" (2018)
- DQN: Mnih et al. "Human-level control through deep RL" (2015)

For detailed documentation, see README.md
"""

from .ppo_network import PPOController, PPONetwork, MACRO_STRATEGIES
from .actor_critic import ActorCriticController, ActorCriticNetwork
from .ma_dqn import MultiAgentDQN, DQNNetwork

__all__ = [
    'PPOController', 'PPONetwork', 'MACRO_STRATEGIES',
    'ActorCriticController', 'ActorCriticNetwork',
    'MultiAgentDQN', 'DQNNetwork'
]

__version__ = '2.0.0'
__author__ = 'SLIM-SACCCA Research Team'
__license__ = 'MIT'

# Model type constants
MODEL_PPO = 'ppo'
MODEL_ACTOR_CRITIC = 'actor_critic'
MODEL_MA_DQN = 'ma_dqn'

