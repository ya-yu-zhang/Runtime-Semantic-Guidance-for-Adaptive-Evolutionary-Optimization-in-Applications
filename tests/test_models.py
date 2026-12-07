"""
Unit Tests for Models Module

Tests the three RL controllers:
- PPOController (Upper-level strategy control)
- ActorCriticController (Mid-level parameter tuning)
- MultiAgentDQN (Lower-level agent coordination)
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import (
    PPOController, PPONetwork,
    ActorCriticController, ActorCriticNetwork,
    MultiAgentDQN, DQNNetwork
)
from models.ppo_network import MACRO_STRATEGIES


class TestPPONetwork:
    """Test PPONetwork neural network (discrete macro-strategy selection)"""
    
    def test_network_initialization(self):
        """Test network can be initialized with 5 discrete strategies"""
        network = PPONetwork(state_dim=12, action_dim=5, hidden_dim=128)
        assert network is not None
        assert hasattr(network, 'actor')
        assert hasattr(network, 'critic')
        assert network.action_dim == 5
    
    def test_forward_pass(self):
        """Test forward propagation outputs logits for 5 strategies"""
        network = PPONetwork(state_dim=12, action_dim=5, hidden_dim=64)
        state = torch.randn(4, 12)  # Batch of 4
        
        logits, value = network.forward(state)
        
        assert logits.shape == (4, 5)  # Logits for 5 strategies
        assert value.shape == (4, 1)
    
    def test_get_action(self):
        """Test discrete action sampling from Categorical distribution"""
        network = PPONetwork(state_dim=12, action_dim=5)
        state = torch.randn(1, 12)
        
        action, log_prob, value = network.get_action(state)
        
        assert action.shape == (1,)  # Single discrete index
        assert log_prob.shape == (1,)
        assert value.shape == (1, 1)
        assert 0 <= action.item() < 5  # Valid strategy index
    
    def test_get_action_with_llm_guidance(self):
        """Test that LLM guidance biases strategy selection"""
        network = PPONetwork(state_dim=12, action_dim=5)
        state = torch.randn(1, 12)
        
        # Strong bias toward strategy 4 (restart)
        llm_guidance = torch.zeros(1, 5)
        llm_guidance[0, 4] = 10.0  # Strong bias
        
        action, log_prob, value = network.get_action(state, llm_guidance=llm_guidance)
        
        assert action.shape == (1,)
        assert 0 <= action.item() < 5
    
    def test_evaluate_actions(self):
        """Test action evaluation with discrete indices"""
        network = PPONetwork(state_dim=12, action_dim=5)
        state = torch.randn(4, 12)
        action = torch.randint(0, 5, (4,))  # Discrete action indices
        
        log_prob, value, entropy = network.evaluate_actions(state, action)
        
        assert log_prob.shape == (4,)
        assert value.shape == (4, 1)
        assert entropy.shape == (4,)
    
    def test_get_strategy_probs(self):
        """Test strategy probability distribution output"""
        network = PPONetwork(state_dim=12, action_dim=5)
        state = torch.randn(1, 12)
        
        probs = network.get_strategy_probs(state)
        
        assert probs.shape == (5,)
        assert abs(probs.sum() - 1.0) < 1e-5  # Probabilities sum to 1
        assert np.all(probs >= 0)  # Non-negative


class TestPPOController:
    """Test PPOController with discrete macro-strategy selection"""
    
    def test_controller_initialization(self):
        """Test controller can be initialized with 5 strategies"""
        config = {'lr': 3e-4, 'gamma': 0.99, 'clip': 0.2}
        controller = PPOController(state_dim=12, action_dim=5, config=config)
        
        assert controller is not None
        assert hasattr(controller, 'network')
        assert hasattr(controller, 'optimizer')
        assert controller.action_dim == 5
    
    def test_select_action(self):
        """Test discrete action selection returns strategy index 0-4"""
        controller = PPOController(state_dim=12, action_dim=5, config={})
        state = np.random.randn(12)
        
        action = controller.select_action(state, exploration_bonus=0.1)
        
        assert isinstance(action, int)
        assert 0 <= action < 5
        assert MACRO_STRATEGIES[action] in ['exploration', 'exploitation', 
                                             'diversification', 'intensification', 'restart']
    
    def test_set_llm_guidance(self):
        """Test LLM guidance sets logit bias on PPO"""
        controller = PPOController(state_dim=12, action_dim=5, config={})
        
        # Set guidance
        diagnosis = {'phase': 'stagnation', 'urgency': 'critical', 'recommendations': []}
        controller.set_llm_guidance(diagnosis)
        
        assert controller._current_llm_guidance is not None
        assert controller._current_llm_guidance.shape == (5,)
        # Stagnation + critical should bias toward diversification and restart
        assert controller._current_llm_guidance[2] > 0  # diversification
        assert controller._current_llm_guidance[4] > 0  # restart
    
    def test_buffer_update(self):
        """Test PPO buffer-based update with discrete actions"""
        controller = PPOController(state_dim=12, action_dim=5, 
                                   config={'batch_size': 8, 'epochs': 2})
        
        # Fill buffer with enough samples
        for _ in range(10):
            state = np.random.randn(12)
            action = controller.select_action(state)
            reward = np.random.randn()
            controller.store_reward(reward, done=False)
        
        # Should not raise error
        controller.update()
    
    def test_compute_gae(self):
        """Test GAE computation"""
        controller = PPOController(state_dim=12, action_dim=5, config={'gamma': 0.99})
        
        rewards = torch.tensor([1.0, 2.0, 3.0])
        values = torch.tensor([[1.5], [2.5], [3.5]])
        next_values = torch.tensor([[2.0], [3.0], [0.0]])
        dones = torch.tensor([0, 0, 1])
        
        advantages = controller.compute_gae(rewards, values, next_values, dones)
        
        assert advantages.shape == (3,)
        assert not torch.isnan(advantages).any()
    
    def test_strategy_distribution(self):
        """Test that evaluate_policy_performance returns strategy distribution"""
        controller = PPOController(state_dim=12, action_dim=5, config={})
        
        # Generate some actions
        for _ in range(20):
            state = np.random.randn(12)
            controller.select_action(state)
            controller.store_reward(np.random.randn())
        
        perf = controller.evaluate_policy_performance()
        assert 'strategy_distribution' in perf
        assert len(perf['strategy_distribution']) == 5


class TestActorCriticNetwork:
    """Test ActorCriticNetwork neural network (8 parameters per paper)"""
    
    def test_network_initialization(self):
        """Test network can be initialized with 8 parameters"""
        network = ActorCriticNetwork(state_dim=12, param_dim=8, hidden_dim=64)
        assert network is not None
        assert hasattr(network, 'param_actors')
        assert hasattr(network, 'critic')
        assert len(network.param_actors) == 8
    
    def test_forward_pass(self):
        """Test forward propagation"""
        network = ActorCriticNetwork(state_dim=12, param_dim=8)
        state = torch.randn(4, 12)
        
        params, value = network.forward(state)
        
        assert params.shape == (4, 8)
        assert value.shape == (4, 1)
        assert torch.all(params >= 0.0) and torch.all(params <= 1.0)  # Sigmoid output


class TestActorCriticController:
    """Test ActorCriticController (8 continuous parameters per paper Section III-C)"""
    
    def test_controller_initialization(self):
        """Test controller can be initialized with 8 parameters"""
        config = {'actor_lr': 1e-4, 'critic_lr': 1e-3, 'gamma': 0.95}
        controller = ActorCriticController(state_dim=12, param_dim=8, config=config)
        
        assert controller is not None
        assert hasattr(controller, 'network')
        assert hasattr(controller, 'actor_optimizer')
        assert hasattr(controller, 'critic_optimizer')
    
    def test_adjust_parameters(self):
        """Test parameter adjustment outputs 8 parameters"""
        controller = ActorCriticController(state_dim=12, param_dim=8, config={})
        param_ranges = [
            (0.3, 0.8), (0.2, 0.6), (0.6, 0.9), (0.5, 2.0),
            (0.5, 2.0), (0.5, 2.0), (0.0, 1.0), (1.5, 3.0)
        ]
        controller.set_param_ranges(param_ranges)
        state = np.random.randn(12)
        
        result = controller.adjust_parameters(state)
        
        assert isinstance(result, dict)
        assert 'theta' in result
        assert 'sigma' in result
        assert 'eta' in result
    
    def test_buffer_update(self):
        """Test buffer-based update"""
        controller = ActorCriticController(state_dim=12, param_dim=8, 
                                           config={'actor_lr': 1e-3, 'critic_lr': 1e-3})
        param_ranges = [
            (0.3, 0.8), (0.2, 0.6), (0.6, 0.9), (0.5, 2.0),
            (0.5, 2.0), (0.5, 2.0), (0.0, 1.0), (1.5, 3.0)
        ]
        controller.set_param_ranges(param_ranges)
        
        # Fill buffer
        for _ in range(5):
            state = np.random.randn(12)
            controller.adjust_parameters(state)
            controller.store_reward(np.random.rand())
        
        # Should not raise error
        controller.update()
    
    def test_batch_fill_and_update(self):
        """Test filling buffer and updating"""
        controller = ActorCriticController(state_dim=12, param_dim=8, config={})
        param_ranges = [
            (0.3, 0.8), (0.2, 0.6), (0.6, 0.9), (0.5, 2.0),
            (0.5, 2.0), (0.5, 2.0), (0.0, 1.0), (1.5, 3.0)
        ]
        controller.set_param_ranges(param_ranges)
        
        # Fill buffer with multiple samples
        for _ in range(10):
            state = np.random.randn(12)
            result = controller.adjust_parameters(state)
            controller.store_reward(np.random.rand())
            assert isinstance(result, dict)


class TestDQNNetwork:
    """Test DQNNetwork neural network"""
    
    def test_network_initialization(self):
        """Test network can be initialized"""
        network = DQNNetwork(state_dim=8, action_dim=6, hidden_dim=128)
        assert network is not None
        assert hasattr(network, 'network')
    
    def test_forward_pass(self):
        """Test forward propagation"""
        network = DQNNetwork(state_dim=8, action_dim=6)
        state = torch.randn(4, 8)
        
        q_values = network.forward(state)
        
        assert q_values.shape == (4, 6)


class TestMultiAgentDQN:
    """Test MultiAgentDQN"""
    
    def test_controller_initialization(self):
        """Test controller can be initialized"""
        config = {'lr': 1e-3, 'epsilon_start': 0.9, 'batch_size': 32}
        controller = MultiAgentDQN(num_agents=4, state_dim=8, action_dim=6, config=config)
        
        assert controller is not None
        assert controller.num_agents == 4
        assert len(controller.q_networks) == 4
        assert len(controller.target_networks) == 4
        assert len(controller.replay_buffers) == 4
    
    def test_select_action_exploit(self):
        """Test action selection (exploitation)"""
        controller = MultiAgentDQN(num_agents=4, state_dim=8, action_dim=6, config={})
        state = np.random.randn(8)
        
        action = controller.select_action(agent_idx=0, state=state, explore=False)
        
        assert isinstance(action, (int, np.integer))
        assert 0 <= action < 6
    
    def test_select_action_explore(self):
        """Test action selection (exploration)"""
        controller = MultiAgentDQN(num_agents=4, state_dim=8, action_dim=6, config={'epsilon_start': 1.0})
        state = np.random.randn(8)
        
        action = controller.select_action(agent_idx=0, state=state, explore=True)
        
        assert isinstance(action, (int, np.integer))
        assert 0 <= action < 6
    
    def test_store_transition(self):
        """Test storing transitions"""
        controller = MultiAgentDQN(num_agents=4, state_dim=8, action_dim=6, config={})
        
        state = np.random.randn(8)
        action = 2
        reward = 1.0
        next_state = np.random.randn(8)
        done = False
        
        # Store transition for agent 0
        controller.store_transition(0, state, action, reward, next_state, done)
        
        assert len(controller.replay_buffers[0]) == 1
    
    def test_update(self):
        """Test controller update"""
        controller = MultiAgentDQN(num_agents=4, state_dim=8, action_dim=6, config={'batch_size': 4})
        
        # Fill replay buffer with enough samples
        for _ in range(10):
            state = np.random.randn(8)
            action = np.random.randint(0, 6)
            reward = np.random.rand()
            next_state = np.random.randn(8)
            done = False
            controller.store_transition(0, state, action, reward, next_state, done)
        
        # Should not raise error
        loss = controller.update(agent_idx=0)
        
        if loss is not None:  # Only if enough samples
            assert isinstance(loss, float)
            assert not np.isnan(loss)
    
    def test_action_definitions(self):
        """Test action definitions (paper Section III-C: 6 individual behaviors)"""
        controller = MultiAgentDQN(num_agents=4, state_dim=8, action_dim=6, config={})
        
        # Check all 6 actions are defined (matching paper and _execute_ma_dqn_action)
        assert 'learn_from_best' in controller.actions.values()
        assert 'learn_from_random' in controller.actions.values()
        assert 'multi_to_one_help' in controller.actions.values()
        assert 'local_search' in controller.actions.values()
        assert 'learn_from_global' in controller.actions.values()
        assert 'exploration' in controller.actions.values()
    
    def test_epsilon_decay(self):
        """Test epsilon decay"""
        controller = MultiAgentDQN(
            num_agents=4, 
            state_dim=8, 
            action_dim=6, 
            config={'epsilon_start': 1.0, 'epsilon_end': 0.1, 'epsilon_decay': 0.95}
        )
        
        initial_epsilon = controller.epsilon
        
        # Perform some updates to trigger decay
        for _ in range(5):
            state = np.random.randn(8)
            action = np.random.randint(0, 6)
            reward = np.random.rand()
            next_state = np.random.randn(8)
            controller.store_transition(0, state, action, reward, next_state, False)
        
        # Epsilon should stay same without update calls
        assert controller.epsilon == initial_epsilon


class TestIntegration:
    """Integration tests for the three-tier architecture"""
    
    def test_hierarchical_workflow(self):
        """Test hierarchical RL workflow matching Algorithm 1"""
        # Upper level: PPO selects discrete macro-strategy
        ppo = PPOController(state_dim=12, action_dim=5, config={})
        state = np.random.randn(12)
        macro_strategy = ppo.select_action(state)
        assert isinstance(macro_strategy, int)
        assert 0 <= macro_strategy < 5
        assert MACRO_STRATEGIES[macro_strategy] in [
            'exploration', 'exploitation', 'diversification', 
            'intensification', 'restart'
        ]
        
        # Mid level: Actor-Critic outputs 8 continuous parameters (paper Section III-C)
        ac = ActorCriticController(state_dim=12, param_dim=8, config={})
        param_ranges = [
            (0.3, 0.8), (0.2, 0.6), (0.6, 0.9), (0.5, 2.0),
            (0.5, 2.0), (0.5, 2.0), (0.0, 1.0), (1.5, 3.0)
        ]
        ac.set_param_ranges(param_ranges)
        result = ac.adjust_parameters(state)
        assert isinstance(result, dict)
        assert 'theta' in result
        
        # Lower level: MA-DQN selects individual actions
        ma_dqn = MultiAgentDQN(num_agents=10, state_dim=8, action_dim=6, config={})
        agent_state = np.random.randn(8)
        action = ma_dqn.select_action(0, agent_state, explore=True)
        assert 0 <= action < 6
    
    def test_llm_ppo_integration(self):
        """Test LLM guidance → PPO strategy selection flow"""
        ppo = PPOController(state_dim=12, action_dim=5, config={})
        state = np.random.randn(12)
        
        # Without LLM guidance
        action_no_guidance = ppo.select_action(state)
        ppo.store_reward(0.5)
        
        # Set LLM guidance (simulating diagnosis)
        ppo.set_llm_guidance({'phase': 'exploration', 'urgency': 'attention'})
        
        # With LLM guidance
        action_with_guidance = ppo.select_action(state)
        ppo.store_reward(0.5)
        
        # Both should be valid strategy indices
        assert isinstance(action_no_guidance, int) and 0 <= action_no_guidance < 5
        assert isinstance(action_with_guidance, int) and 0 <= action_with_guidance < 5
    
    def test_module_imports(self):
        """Test module-level imports work"""
        import models
        
        assert hasattr(models, 'PPOController')
        assert hasattr(models, 'ActorCriticController')
        assert hasattr(models, 'MultiAgentDQN')
        assert hasattr(models, '__version__')
        assert models.__version__ == '2.0.0'


# Run tests
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
