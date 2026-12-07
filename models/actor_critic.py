"""
Actor-Critic Network

Used for lower-level parameter fine-tuning in hierarchical RL.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Dict


class ActorCriticNetwork(nn.Module):
    """Actor-Critic Network"""
    
    def __init__(self, state_dim: int, param_dim: int = 8, hidden_dim: int = 64):
        """
        Args:
            state_dim: State dimensionality (12 for SLIM-SACCCA state vector)
            param_dim: Parameter dimensionality (8 per paper specification)
            hidden_dim: Hidden layer dimensionality (config-driven; experiments use 128, i.e. 128-64)
            
        Paper specification: Actor-Critic network outputs 8 continuous parameters:
        - learning ability bounds [ω_min, ω_max] ∈ [0.1, 0.9]
        - self-learning threshold θ ∈ [0, 1] 
        - perturbation magnitude σ ∈ ℝ+
        - learning rate η ∈ [0, 1]
        - competition intensity k_scale ∈ ℝ+  
        - help radius scale R_scale ∈ ℝ+
        - elimination threshold z_max ∈ ℤ+
        """
        super(ActorCriticNetwork, self).__init__()
        
        # Ensure exactly 8 parameters as per paper
        assert param_dim == 8, f"Paper specifies 8 parameters, got {param_dim}"
        self.param_dim = param_dim
        
        # Independent actor for each parameter (2-layer FC, hidden_dim -> hidden_dim//2;
        # experiments use hidden_dim=128, i.e. a 128-64 architecture)
        self.param_actors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(state_dim, hidden_dim),       # hidden_dim units (128)
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),  # hidden_dim//2 units (64)
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid()  # Output [0, 1]
            ) for _ in range(param_dim)
        ])

        # Global critic (matching architecture: hidden_dim -> hidden_dim//2, i.e. 128-64)
        self.critic = nn.Sequential(
            nn.Linear(state_dim + param_dim, hidden_dim),       # hidden_dim units (128)
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),              # hidden_dim//2 units (64)
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward propagation
        
        Returns:
            normalized_params (0-1 range), value
        """
        # Get all parameters
        params = []
        for actor in self.param_actors:
            param = actor(state)
            params.append(param)
        
        params_tensor = torch.cat(params, dim=-1)
        
        # Compute value
        critic_input = torch.cat([state, params_tensor], dim=-1)
        value = self.critic(critic_input)
        
        return params_tensor, value


class ActorCriticController:
    """
    Actor-Critic Parameter Controller - Hierarchical Lower-Level Control
    
    Fine-tunes optimization parameters based on current state.
    """
    
    def __init__(self, state_dim: int, param_dim: int, config: Dict):
        """
        Args:
            state_dim: State dimensionality
            param_dim: Parameter dimensionality
            config: Configuration dictionary
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Network — hidden_size is read from config; experiments use 128 (i.e. 128-64)
        hidden_dim = config.get('hidden_size', 64)
        self.network = ActorCriticNetwork(state_dim, param_dim, hidden_dim).to(self.device)
        
        # Optimizers — support both key formats for config compatibility
        lr_actor = config.get('actor_lr', config.get('lr_actor', 1e-4))
        lr_critic = config.get('critic_lr', config.get('lr_critic', 1e-3))
        self.actor_optimizer = optim.Adam(
            self.network.param_actors.parameters(), lr=lr_actor
        )
        self.critic_optimizer = optim.Adam(
            self.network.critic.parameters(), lr=lr_critic
        )
        
        # Parameters
        self.gamma = config.get('gamma', 0.95)
        self.update_interval = config.get('update_interval', 10)
        
        # Parameter ranges (needs external setup)
        self.param_ranges = None
        
        # Buffer
        self.buffer = {
            'states': [],
            'params': [],
            'rewards': [],
            'values': [],
            'dones': []
        }
        
        # Hierarchical coordination (with size limits to prevent memory growth)
        self.max_history_size = 200
        self.param_adjustment_history = []  # Parameter adjustment history
        self.upper_layer_guidance = None  # Upper layer guidance
        self.performance_feedback = []  # Performance feedback
        
    def set_param_ranges(self, param_ranges: list):
        """
        Set parameter ranges
        
        Args:
            param_ranges: [(min, max), ...] range for each parameter
        """
        self.param_ranges = param_ranges
    
    def set_upper_layer_guidance(self, global_strategy: np.ndarray):
        """
        Receive guidance from upper PPO layer
        
        Args:
            global_strategy: Global strategy action from upper layer
        """
        self.upper_layer_guidance = global_strategy
    
    def adjust_parameters(self, state: np.ndarray, global_strategy: np.ndarray = None) -> Dict:
        """
        Adjust parameters (hierarchical enhanced version)
        
        Args:
            state: Current state
            global_strategy: Upper layer global strategy (optional)
            
        Returns:
            Parameter dictionary
        """
        neural_state = np.clip(np.nan_to_num(state, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        state_tensor = torch.FloatTensor(neural_state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            normalized_params, value = self.network(state_tensor)
        
        normalized_params = normalized_params.cpu().numpy()[0]
        
        # If upper layer guidance exists, fine-tune
        if global_strategy is not None:
            self.upper_layer_guidance = global_strategy
            # Adjust parameters based on upper strategy
            # Example: if upper layer requires enhanced exploration, adjust omega range
            exploration_weight = global_strategy[0] if len(global_strategy) > 0 else 0
            if exploration_weight > 0.5:  # Enhance exploration
                # Fine-tune parameters to increase exploration
                normalized_params[0] = max(0, normalized_params[0] - 0.1)
                normalized_params[1] = min(1, normalized_params[1] + 0.1)
        
        # Map to actual range
        if self.param_ranges is None:
            actual_params = normalized_params
        else:
            actual_params = []
            for i, (min_val, max_val) in enumerate(self.param_ranges):
                actual_param = min_val + normalized_params[i] * (max_val - min_val)
                actual_params.append(actual_param)
            actual_params = np.array(actual_params)
        
        # Store
        self.buffer['states'].append(neural_state.copy())
        self.buffer['params'].append(normalized_params)
        self.buffer['values'].append(value.cpu().item())
        
        # Record adjustment history (paper order: ω_min, ω_max, θ, σ, η, k_scale, R_scale, z_max)
        param_names = ['omega_min', 'omega_max', 'theta', 'sigma', 'eta',
                      'k_scale', 'R_scale', 'z_max']
        param_dict = {name: float(actual_params[i])
                      for i, name in enumerate(param_names[:len(actual_params)])}
        
        self.param_adjustment_history.append({
            'params': param_dict.copy(),
            'state': state.copy(),
            'upper_guidance': self.upper_layer_guidance.copy() if self.upper_layer_guidance is not None else None
        })
        
        # Enforce history size limit
        if len(self.param_adjustment_history) > self.max_history_size:
            self.param_adjustment_history = self.param_adjustment_history[-self.max_history_size:]
        
        return param_dict
    
    def store_reward(self, reward: float, done: bool = False):
        """Store reward"""
        self.buffer['rewards'].append(reward)
        self.buffer['dones'].append(done)
        
        # Record performance feedback (for upper layer)
        self.performance_feedback.append({
            'reward': reward,
            'done': done
        })
    
    def get_feedback_for_upper_layer(self) -> Dict:
        """
        Provide feedback for upper PPO layer
        
        Returns:
            Feedback information dictionary
        """
        if not self.performance_feedback:
            return {'avg_reward': 0, 'stability': 0}
        
        recent_rewards = [f['reward'] for f in self.performance_feedback[-20:]]
        return {
            'avg_reward': np.mean(recent_rewards),
            'std_reward': np.std(recent_rewards),
            'stability': 1.0 / (np.std(recent_rewards) + 1e-6),  # Stability metric
            'param_adjustments': len(self.param_adjustment_history)
        }
    
    def update(self):
        """Update network"""
        if len(self.buffer['states']) < 2:
            return
        
        # Convert to tensor
        states = torch.FloatTensor(np.array(self.buffer['states'])).to(self.device)
        params = torch.FloatTensor(np.array(self.buffer['params'])).to(self.device)
        rewards = self.buffer['rewards']
        values = self.buffer['values']
        dones = self.buffer['dones']
        
        # Compute returns
        returns = []
        R = 0
        for r, done in zip(reversed(rewards), reversed(dones)):
            if done:
                R = 0
            R = r + self.gamma * R
            returns.insert(0, R)
        
        returns = torch.FloatTensor(returns).to(self.device)
        values = torch.FloatTensor(values).to(self.device)
        
        # Compute advantages
        advantages = returns - values
        
        # Update critic
        _, new_values = self.network(states)
        new_values = new_values.squeeze()
        
        critic_loss = nn.MSELoss()(new_values, returns)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.critic.parameters(), 0.5)
        self.critic_optimizer.step()
        
        # Update actor
        new_params, _ = self.network(states)
        
        # Fix: Correct dimension alignment
        # advantages shape: (batch_size,) -> (batch_size, 1)
        # new_params shape: (batch_size, param_dim)
        advantages_expanded = advantages.detach().unsqueeze(1)  # Expand dimension
        
        # Legacy deterministic, reward-weighted parameter-head objective.
        # This is not a stochastic log-policy gradient or TD(0) update.
        actor_loss = -(advantages_expanded * new_params).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.param_actors.parameters(), 0.5)
        self.actor_optimizer.step()
        
        # Clear buffer
        self.clear_buffer()
    
    def clear_buffer(self):
        """Clear buffer"""
        self.buffer = {
            'states': [],
            'params': [],
            'rewards': [],
            'values': [],
            'dones': []
        }
    
    def save(self, path: str):
        """Save model"""
        torch.save(self.network.state_dict(), path)
    
    def load(self, path: str):
        """Load model"""
        self.network.load_state_dict(torch.load(path))


if __name__ == "__main__":
    # Test
    state_dim = 12
    param_dim = 8
    config = {'actor_lr': 1e-4, 'critic_lr': 1e-3, 'gamma': 0.99}

    controller = ActorCriticController(state_dim, param_dim, config)

    # Set parameter ranges (Paper Section III-C, L347)
    # Paper order: [ω_min, ω_max, θ, σ, η, k_scale, R_scale, z_max]
    param_ranges = [
        (0.1, 0.9),   # omega_min ∈ [0.1, 0.9]
        (0.1, 0.9),   # omega_max ∈ [0.1, 0.9]
        (0.0, 1.0),   # theta ∈ [0, 1]
        (0.05, 1.0),  # sigma ∈ ℝ+ (practical bound)
        (0.0, 1.0),   # eta ∈ [0, 1]
        (0.5, 2.0),   # k_scale ∈ ℝ+
        (0.5, 2.0),   # R_scale ∈ ℝ+
        (1.0, 50.0),  # z_max ∈ ℝ+ (absolute restart threshold)
    ]
    controller.set_param_ranges(param_ranges)
    
    # Test
    state = np.random.randn(state_dim)
    params = controller.adjust_parameters(state)
    print("Adjusted parameters:", params)

