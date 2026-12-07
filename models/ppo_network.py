"""
PPO (Proximal Policy Optimization) Network

Used for upper-level global strategy control in hierarchical RL.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, List
from collections import deque
import random


# Macro-strategy names (Paper Section III-C)
MACRO_STRATEGIES = [
    'exploration',       # 0: Increase mutation strength, expand search radius
    'exploitation',      # 1: Focus on elite solutions, reduced perturbation
    'diversification',   # 2: Trigger population restart for diversity injection
    'intensification',   # 3: Refine current best through local search emphasis
    'restart'            # 4: Complete population reinitialization
]


class PPONetwork(nn.Module):
    """PPO Actor-Critic Network for Discrete Macro-Strategy Selection
    
    Paper specification (Section III-C):
        "The PPO network employs a two-layer fully connected structure
        (128-64 hidden units) with ReLU activation, outputting discrete
        action probabilities over five macro-strategies."
    
    The actor outputs logits over 5 discrete strategies, and the critic
    estimates the state value.  ``PPONetwork`` keeps an optional guidance
    argument for backwards-compatible low-level use; the paper protocol uses
    ``PPOController`` below, which concatenates a one-hot LLM guidance vector
    to the 12-dimensional state before it reaches this network.
    """
    
    def __init__(self, state_dim: int, action_dim: int = 5, hidden_dim: int = 128):
        """
        Args:
            state_dim: State space dimensionality (paper: 12)
            action_dim: Number of discrete macro-strategies (paper: 5)
            hidden_dim: Hidden layer dimensionality (paper: 128)
        """
        super(PPONetwork, self).__init__()
        
        self.action_dim = action_dim
        
        # Actor network (policy network)
        # Paper specification: "two-layer fully connected structure (128-64 hidden units)"
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),      # 128 units
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), # 64 units  
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)  # Logits for 5 strategies
        )
        
        # Critic network (value network)
        # Matching architecture for consistency
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),      # 128 units
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), # 64 units
            nn.ReLU(), 
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward propagation
        
        Returns:
            logits (over 5 strategies), value
        """
        logits = self.actor(state)
        value = self.critic(state)
        return logits, value
    
    def get_action(self, state: torch.Tensor, 
                   llm_guidance: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get discrete macro-strategy action from policy.
        Implements Algorithm 1: a_macro <- pi_PPO(s_t, G_llm)
        
        Args:
            state: Current state tensor
            llm_guidance: Optional logit bias from LLM diagnosis (shape: [batch, action_dim])
        
        Returns:
            action (int index), log_prob, value
        """
        logits, value = self.forward(state)
        
        # Protect against NaN in network output
        if torch.isnan(logits).any():
            logits = torch.zeros_like(logits)
        if torch.isnan(value).any():
            value = torch.zeros_like(value)
        
        # Apply LLM guidance as logit bias (Algorithm 1: G_llm influences strategy selection)
        if llm_guidance is not None:
            logits = logits + llm_guidance
        
        # Categorical distribution for discrete strategy selection
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        return action, log_prob, value
    
    def evaluate_actions(self, state: torch.Tensor, action: torch.Tensor,
                         llm_guidance: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update
        
        Args:
            state: Batch of states
            action: Batch of discrete action indices (long tensor)
            llm_guidance: Optional logit biases
        
        Returns:
            log_prob, value, entropy
        """
        logits, value = self.forward(state)
        
        if llm_guidance is not None:
            logits = logits + llm_guidance
        
        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return log_prob, value, entropy
    
    def get_strategy_probs(self, state: torch.Tensor,
                           llm_guidance: torch.Tensor = None) -> np.ndarray:
        """
        Get probability distribution over macro-strategies (for logging/analysis).
        
        Returns:
            numpy array of probabilities for each strategy
        """
        with torch.no_grad():
            logits, _ = self.forward(state)
            if llm_guidance is not None:
                logits = logits + llm_guidance
            probs = torch.softmax(logits, dim=-1)
            return probs.cpu().numpy().flatten()


class PPOController:
    """
    PPO Controller - Hierarchical Upper-Level Macro-Strategy Selection
    
    Implements PPO algorithm for discrete macro-strategy selection over
    five strategies as specified in the paper (Section III-C):
        0: Exploration     - Increase mutation strength, expand search radius
        1: Exploitation    - Focus on elite solutions, reduced perturbation
        2: Diversification - Trigger population restart for diversity injection
        3: Intensification - Refine current best through local search emphasis
        4: Restart         - Complete population reinitialization
    
    The paper protocol represents ``G_llm`` as a one-hot feature vector
    concatenated to the 12-dimensional state.  This makes the input consumed
    by PPO explicit and auditable instead of changing action probabilities
    after the policy head.
    Policy gradient updates occur every 10 iterations with clip ratio eps_clip=0.2.
    """
    
    def __init__(self, state_dim: int, action_dim: int = 5, config: dict = None):
        """
        Args:
            state_dim: State dimensionality (paper: 12)
            action_dim: Number of discrete macro-strategies (paper: 5)
            config: Configuration parameters
        """
        if config is None:
            config = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.action_dim = action_dim
        
        # The manuscript specifies a 12-D state plus a one-hot guidance vector
        # over the five macro-strategies.  Keep the original state dimension
        # public while making the actual policy input explicit.
        self.state_dim = state_dim
        self.guidance_dim = action_dim
        self.network = PPONetwork(
            state_dim + self.guidance_dim, action_dim
        ).to(self.device)
        
        # Optimizer (supports adaptive learning rate)
        self.lr = config.get('lr', config.get('learning_rate', 3e-4))
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)
        
        # PPO parameters (paper: eps_clip=0.2, gamma=0.99)
        self.clip = config.get('clip', config.get('clip_epsilon', 0.2))
        self.gamma = config.get('gamma', 0.99)
        self.epochs = config.get('epochs', 10)
        self.batch_size = config.get('batch_size', 64)
        
        # Experience buffer (stores discrete actions as int)
        self.buffer = {
            'states': [],
            'actions': [],       # int indices (0-4)
            'rewards': [],
            'log_probs': [],
            'values': [],
            'dones': [],
            'llm_guidances': []  # One-hot features used with each stored state
        }
        
        # Hierarchical coordination (with size limits to prevent memory growth)
        self.max_history_size = 200
        self.action_history = []  # Action history
        self.reward_history = []  # Reward history
        self.lower_layer_feedback = []  # Lower layer feedback
        
        # Policy performance tracking
        self.total_updates = 0
        self.avg_reward_window = deque(maxlen=100)
        self.best_avg_reward = -float('inf')
        
        # Current guidance scores are retained for diagnostics and backwards
        # compatibility.  ``_guidance_features`` converts them to the exact
        # one-hot feature consumed by PPO.
        self._current_llm_guidance = None
        
    def set_llm_guidance(self, diagnosis: dict):
        """
        Convert an LLM diagnosis into guidance scores.  At action selection,
        the highest-scoring macro-strategy is converted to a one-hot feature
        and concatenated to the 12-D state, matching the paper protocol.
        
        Paper Reference: Section III-B, III-C.
        LLM outputs recommended_strategy (one of 5 macro-strategies),
        which determines the one-hot guidance feature for PPO.
        
        Args:
            diagnosis: LLM diagnosis dictionary with 'recommended_strategy', 'phase', 'urgency', etc.
        """
        if diagnosis is None:
            self._current_llm_guidance = None
            return
        
        # Map LLM diagnosis to scores over the five strategies.  The scores
        # are not added to policy logits; they are reduced to one-hot input
        # features by _guidance_features().
        # [exploration, exploitation, diversification, intensification, restart]
        bias = np.zeros(self.action_dim, dtype=np.float32)
        
        # Paper: use recommended_strategy field directly (primary path)
        recommended = diagnosis.get('recommended_strategy', '')
        strategy_map = {
            'Exploration': 0,
            'Exploitation': 1,
            'Diversification': 2,
            'Intensification': 3,
            'Restart': 4,
        }
        if recommended in strategy_map:
            bias[strategy_map[recommended]] += 2.0
        
        # Fallback: phase-based heuristic (when recommended_strategy not available)
        phase = diagnosis.get('phase', 'balanced')
        urgency = diagnosis.get('urgency', 'normal')
        
        if not recommended:
            if phase in ('exploration', 'early'):
                bias[0] += 1.5
                bias[2] += 0.5
            elif phase in ('exploitation', 'late', 'converging'):
                bias[1] += 1.5
                bias[3] += 0.5
            elif phase == 'stagnation':
                bias[2] += 1.0
                bias[4] += 1.0
            elif phase == 'converged':
                bias[3] += 1.5
        
        # Urgency-based amplification
        urgency_scale = {'normal': 0.5, 'attention': 1.0, 'critical': 2.0}.get(urgency, 0.5)
        bias *= urgency_scale
        
        # Specific recommendation handling (supplementary)
        recommendations = diagnosis.get('recommendations', [])
        if isinstance(recommendations, list):
            for rec in recommendations:
                rec_lower = rec.lower() if isinstance(rec, str) else ''
                if 'explor' in rec_lower:
                    bias[0] += 0.5
                if 'exploit' in rec_lower:
                    bias[1] += 0.5
                if 'divers' in rec_lower:
                    bias[2] += 0.5
                if 'intensif' in rec_lower or 'local' in rec_lower:
                    bias[3] += 0.5
                if 'restart' in rec_lower or 'reinitial' in rec_lower:
                    bias[4] += 0.5
        
        self._current_llm_guidance = bias

    def _guidance_features(self) -> np.ndarray:
        """Return the one-hot ``G_llm`` feature consumed by PPO."""
        features = np.zeros(self.guidance_dim, dtype=np.float32)
        if self._current_llm_guidance is not None:
            scores = np.asarray(self._current_llm_guidance, dtype=np.float32)
            if scores.size:
                features[int(np.argmax(scores))] = 1.0
        return features

    def _augment_state(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sanitize a state and concatenate the paper's one-hot guidance."""
        state_clean = np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        state_clean = np.clip(state_clean, -10.0, 10.0).astype(np.float32)
        guidance = self._guidance_features()
        return np.concatenate([state_clean, guidance]), guidance
    
    def select_action(self, state: np.ndarray, exploration_bonus: float = 0.0) -> int:
        """
        Select discrete macro-strategy action.
        
        Args:
            state: Current 12-dimensional state vector
            exploration_bonus: Exploration bonus (from lower layer feedback)
            
        Returns:
            Action index (int, 0-4) representing the selected macro-strategy
        """
        # Protect against NaN/Inf in state and append one-hot G_llm.
        augmented_state, guidance = self._augment_state(state)
        
        state_tensor = torch.FloatTensor(augmented_state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, log_prob, value = self.network.get_action(
                state_tensor
            )
        
        action_idx = action.cpu().item()  # int index
        
        # Store in buffer
        self.buffer['states'].append(augmented_state.copy())
        self.buffer['actions'].append(action_idx)
        self.buffer['log_probs'].append(log_prob.cpu().item())
        self.buffer['values'].append(value.cpu().item())
        self.buffer['llm_guidances'].append(
            guidance.copy()
        )
        
        # Record action history (for hierarchical coordination and LLM analysis)
        self.action_history.append({
            'action': action_idx,
            'strategy_name': MACRO_STRATEGIES[action_idx],
            'state': augmented_state[:self.state_dim].copy(),
            'llm_guidance': guidance.copy(),
            'exploration_bonus': exploration_bonus
        })
        
        # Enforce history size limit
        if len(self.action_history) > self.max_history_size:
            self.action_history = self.action_history[-self.max_history_size:]
        
        return action_idx
    
    def store_reward(self, reward: float, done: bool = False, lower_feedback: dict = None):
        """
        Store reward (hierarchical enhanced version)
        
        Args:
            reward: Reward value
            done: Whether episode is done
            lower_feedback: Feedback information from lower RL layer
        """
        self.buffer['rewards'].append(reward)
        self.buffer['dones'].append(done)
        self.reward_history.append(reward)
        self.avg_reward_window.append(reward)
        
        # Store lower layer feedback
        if lower_feedback:
            self.lower_layer_feedback.append(lower_feedback)
    
    def update(self):
        """Update PPO network with discrete action PPO loss"""
        if len(self.buffer['states']) < self.batch_size:
            return
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(self.buffer['states'])).to(self.device)
        actions = torch.LongTensor(self.buffer['actions']).to(self.device)  # Discrete indices
        old_log_probs = torch.FloatTensor(self.buffer['log_probs']).to(self.device)
        rewards = self.buffer['rewards']
        values = self.buffer['values']
        dones = self.buffer['dones']
        
        # Compute advantages and returns
        advantages, returns = self._compute_gae(rewards, values, dones)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # PPO update (paper: clip ratio eps_clip=0.2)
        for _ in range(self.epochs):
            # Evaluate current policy on stored actions
            log_probs, state_values, entropy = self.network.evaluate_actions(
                states, actions
            )
            state_values = state_values.squeeze()
            
            # Compute ratio
            ratio = torch.exp(log_probs - old_log_probs)
            
            # Clipped surrogate loss
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            critic_loss = nn.MSELoss()(state_values, returns)
            
            # Entropy bonus (encourage exploration over strategies)
            entropy_loss = -entropy.mean() * 0.01
            
            # Total loss
            loss = actor_loss + 0.5 * critic_loss + entropy_loss
            
            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
            self.optimizer.step()
        
        # Clear buffer
        self.clear_buffer()
    
    def _compute_gae(self, rewards: List[float], values: List[float], 
                     dones: List[bool], gae_lambda: float = 0.95) -> Tuple[List, List]:
        """
        Compute GAE (Generalized Advantage Estimation)
        
        Returns:
            advantages, returns
        """
        advantages = []
        returns = []
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * gae_lambda * (1 - dones[t]) * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
        
        # Normalize advantages
        advantages = np.array(advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages.tolist(), returns
    
    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                    next_values: torch.Tensor, dones: torch.Tensor,
                    gae_lambda: float = 0.95) -> torch.Tensor:
        """
        Compute GAE from tensors (for testing compatibility).
        
        Returns:
            advantages tensor
        """
        advantages = torch.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nv = next_values[t] if t < len(next_values) else 0.0
            delta = rewards[t] + self.gamma * nv * (1 - dones[t]) - values[t].squeeze()
            gae = delta + self.gamma * gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        return advantages
    
    def get_action_history(self) -> List[dict]:
        """
        Get action history (for LLM analysis)
        
        Returns:
            Action history list with strategy names
        """
        return self.action_history[-50:]  # Return last 50 actions
    
    def adapt_learning_rate(self):
        """Adaptively adjust learning rate"""
        if len(self.avg_reward_window) >= 100:
            current_avg = np.mean(list(self.avg_reward_window))
            
            # If performance improves, maintain or slightly increase learning rate
            if current_avg > self.best_avg_reward:
                self.best_avg_reward = current_avg
                # Slightly increase learning rate
                self.lr = min(self.lr * 1.05, 1e-3)
            else:
                # Performance degraded, decrease learning rate
                self.lr = max(self.lr * 0.95, 1e-5)
            
            # Update optimizer learning rate
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.lr
    
    def evaluate_policy_performance(self) -> dict:
        """
        Evaluate policy performance
        
        Returns:
            Performance metrics dictionary
        """
        recent_rewards = list(self.avg_reward_window) if self.avg_reward_window else [0]
        
        # Compute strategy distribution from recent history
        strategy_counts = np.zeros(self.action_dim)
        for entry in self.action_history[-100:]:
            strategy_counts[entry['action']] += 1
        strategy_dist = strategy_counts / (strategy_counts.sum() + 1e-10)
        
        return {
            'avg_reward': np.mean(recent_rewards),
            'std_reward': np.std(recent_rewards),
            'max_reward': np.max(recent_rewards),
            'min_reward': np.min(recent_rewards),
            'total_updates': self.total_updates,
            'learning_rate': self.lr,
            'trend': 'improving' if np.mean(recent_rewards) > self.best_avg_reward * 0.9 else 'declining',
            'strategy_distribution': {MACRO_STRATEGIES[i]: strategy_dist[i] for i in range(self.action_dim)}
        }
    
    def clear_buffer(self):
        """Clear experience buffer"""
        self.buffer = {
            'states': [],
            'actions': [],
            'rewards': [],
            'log_probs': [],
            'values': [],
            'dones': [],
            'llm_guidances': []
        }
        self.total_updates += 1
    
    def save(self, path: str):
        """Save model"""
        torch.save(self.network.state_dict(), path)
    
    def load(self, path: str):
        """Load model"""
        self.network.load_state_dict(torch.load(path))


if __name__ == "__main__":
    # Test PPO with discrete macro-strategy selection
    state_dim = 12
    action_dim = 5
    config = {'lr': 3e-4, 'clip': 0.2, 'gamma': 0.99, 'epochs': 10, 'batch_size': 32}
    
    controller = PPOController(state_dim, action_dim, config)
    
    # Simulate training with discrete strategies
    for episode in range(50):
        state = np.random.randn(state_dim)
        action = controller.select_action(state)
        reward = np.random.randn()
        controller.store_reward(reward)
        
        strategy_name = MACRO_STRATEGIES[action]
        print(f"Episode {episode}: Strategy = {strategy_name} ({action}), Reward = {reward:.4f}")
    
    controller.update()
    print("PPO update completed")
    
    # Test with LLM guidance
    controller.set_llm_guidance({'phase': 'stagnation', 'urgency': 'critical'})
    action = controller.select_action(np.random.randn(state_dim))
    print(f"With LLM guidance (stagnation/critical): Strategy = {MACRO_STRATEGIES[action]}")

