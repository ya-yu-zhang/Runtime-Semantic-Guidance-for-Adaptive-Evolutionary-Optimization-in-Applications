"""
Multi-Agent DQN

Used for candidate cooperation/competition decision-making in CCCA.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import List, Tuple


class DQNNetwork(nn.Module):
    """DQN Network"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super(DQNNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),       # 64 units (Paper)
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),  # 32 units (Paper)
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class MultiAgentDQN:
    """
    Multi-Agent DQN System
    
    Implements coordinated learning for multiple agents in CCCA optimization.
    """
    
    def __init__(self, num_agents: int, state_dim: int, action_dim: int = 6, config: dict = None):
        """
        Args:
            num_agents: Number of agents (population size)
            state_dim: State dimensionality (12 for SLIM-SACCCA state vector)
            action_dim: Action dimensionality (6 per paper specification)
            config: Configuration dictionary
            
        Paper specification (Section III-C): MA-DQN assigns 6 heterogeneous behaviors:
        - 0: learn from best elite (directed movement toward population leader)
        - 1: learn from random elite (stochastic elite-guided search)
        - 2: multi-to-one cooperative help (averaged guidance from multiple elites)
        - 3: local search (small Gaussian perturbation around current position)
        - 4: learn from global best (directed movement toward historical optimum)
        - 5: random exploration (uniform perturbation across search space)
        """
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Create network for each agent
        self.q_networks = [
            DQNNetwork(state_dim, action_dim).to(self.device) 
            for _ in range(num_agents)
        ]
        self.target_networks = [
            DQNNetwork(state_dim, action_dim).to(self.device) 
            for _ in range(num_agents)
        ]
        
        # Copy parameters to target networks
        for i in range(num_agents):
            self.target_networks[i].load_state_dict(self.q_networks[i].state_dict())
        
        # Optimizers
        lr = config.get('lr', 1e-3)
        self.optimizers = [
            optim.Adam(self.q_networks[i].parameters(), lr=lr)
            for i in range(num_agents)
        ]
        
        # DQN parameters
        self.epsilon = config.get('epsilon_start', 0.9)
        self.epsilon_end = config.get('epsilon_end', 0.05)
        self.epsilon_decay = config.get('epsilon_decay', 0.995)
        self.gamma = config.get('gamma', 0.99)
        self.batch_size = config.get('batch_size', 32)
        self.target_update = config.get('target_update', 100)
        # Paper Section III-C: soft-update rate τ_target=0.01 every C=100 iterations
        self.tau_target = config.get('tau_target', 0.01)
        
        # Experience replay
        self.replay_buffers = [
            deque(maxlen=config.get('replay_size', 2000))
            for _ in range(num_agents)
        ]
        
        self.update_counter = 0
        
        # Action definitions (synchronized with integration.py implementation)
        self.actions = {
            0: 'learn_from_best',     # Learn from best elite
            1: 'learn_from_random',   # Learn from random elite
            2: 'multi_to_one_help',   # Get help from multiple elites
            3: 'local_search',        # Local search (small perturbation)
            4: 'learn_from_global',   # Learn from global best
            5: 'exploration'          # Random exploration
        }
    
    def get_agent_state(self, agent_idx: int, population: np.ndarray, 
                       fitness: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """
        Get agent state
        
        Args:
            agent_idx: Agent index
            population: Population array
            fitness: Fitness values
            omega: Learning capability
            
        Returns:
            State vector
        """
        # Rank (with protection against empty fitness)
        n_agents = len(fitness) if len(fitness) > 0 else 1
        rank = np.argsort(np.argsort(fitness))[agent_idx] if len(fitness) > 0 else 0
        rank_normalized = rank / n_agents
        
        # Self fitness (normalized)
        fitness_normalized = (fitness[agent_idx] - fitness.min()) / (fitness.max() - fitness.min() + 1e-10)
        
        # Learning capability
        omega_normalized = omega[agent_idx] / 2.0  # Assume range [0,2]
        
        # Neighbor information (nearest 5).  Keep the feature finite for
        # singleton/small populations as well; those cases are useful in
        # smoke tests and during population-size reduction.
        distances = np.linalg.norm(population - population[agent_idx], axis=1)
        nearest_indices = np.argsort(distances)[1:6]  # Exclude self
        if len(nearest_indices) > 0:
            neighbor_fitness = fitness[nearest_indices]
            neighbor_fitness_mean = float(neighbor_fitness.mean())
            neighbor_fitness_std = float(neighbor_fitness.std())
            neighbor_distance_mean = float(distances[nearest_indices].mean())
        else:
            neighbor_fitness_mean = float(fitness[agent_idx])
            neighbor_fitness_std = 0.0
            neighbor_distance_mean = 0.0
        
        # Relative position (whether in elite group)
        is_elite = 1.0 if rank < len(fitness) // 2 else 0.0
        
        # The optimizer's formal MA-DQN observation is 12-dimensional.  The
        # previous implementation returned only 10 values, so the first real
        # MA-DQN call failed with a matrix-shape error (1x10 vs 12x64).  The
        # two additional local-geometry features make the observation match
        # the declared state space while remaining deterministic.
        population_center = population.mean(axis=0) if len(population) else np.zeros(1)
        agent_center_distance = float(np.linalg.norm(population[agent_idx] - population_center))

        # Construct state
        state = np.array([
            rank_normalized,
            fitness_normalized,
            omega_normalized,
            neighbor_fitness_mean,
            neighbor_fitness_std,
            is_elite,
            fitness.std(),  # Global fitness standard deviation
            len(fitness),   # Population size
            fitness.mean(), # Average fitness
            (fitness[agent_idx] - fitness.min()) / (fitness.max() - fitness.min() + 1e-10),  # Improvement potential
            neighbor_distance_mean,
            agent_center_distance,
        ], dtype=np.float32)

        # Preserve support for custom state dimensions while making the
        # declared 12-dimensional configuration the default contract.
        if len(state) < self.state_dim:
            state = np.pad(state, (0, self.state_dim - len(state)))
        elif len(state) > self.state_dim:
            state = state[:self.state_dim]
        return np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
    
    def select_action(self, agent_idx: int, state: np.ndarray, explore: bool = True) -> int:
        """
        Select action
        
        Args:
            agent_idx: Agent index
            state: Current state
            explore: Whether to explore
            
        Returns:
            Action index
        """
        # Epsilon-greedy
        if explore and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_networks[agent_idx](state_tensor)
        
        return q_values.argmax().item()
    
    def store_transition(self, agent_idx: int, state: np.ndarray, action: int,
                        reward: float, next_state: np.ndarray, done: bool):
        """
        Store transition
        
        Args:
            agent_idx: Agent index
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        self.replay_buffers[agent_idx].append((state, action, reward, next_state, done))
    
    def update(self, agent_idx: int):
        """
        Update agent network
        
        Args:
            agent_idx: Agent index
        """
        if len(self.replay_buffers[agent_idx]) < self.batch_size:
            return
        
        # Sample batch
        batch = random.sample(self.replay_buffers[agent_idx], self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Current Q values
        current_q = self.q_networks[agent_idx](states).gather(1, actions.unsqueeze(1))
        
        # Target Q values
        with torch.no_grad():
            next_q = self.target_networks[agent_idx](next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Compute loss
        loss = nn.MSELoss()(current_q.squeeze(), target_q)
        
        # Optimize
        self.optimizers[agent_idx].zero_grad()
        loss.backward()
        self.optimizers[agent_idx].step()
    
    def update_all(self):
        """Update all agents"""
        for i in range(self.num_agents):
            self.update(i)

        # Update target networks via SOFT update (Paper Section III-C):
        # θ_target ← τ_target * θ_online + (1 - τ_target) * θ_target, with τ_target=0.01.
        # This is applied EVERY C=100 iterations (paper: target_update=100).
        self.update_counter += 1
        if self.update_counter % self.target_update == 0:
            for i in range(self.num_agents):
                online_params = self.q_networks[i].state_dict()
                target_params = self.target_networks[i].state_dict()
                for key in target_params:
                    target_params[key] = (
                        self.tau_target * online_params[key]
                        + (1.0 - self.tau_target) * target_params[key]
                    )
                self.target_networks[i].load_state_dict(target_params)

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def compute_cooperation_reward(self, agent_idx: int, action: int,
                                   old_fitness: float, new_fitness: float) -> float:
        """
        Compute cooperation reward (synchronized with integration.py actions)
        
        Args:
            agent_idx: Agent index
            action: Action taken
            old_fitness: Old fitness value
            new_fitness: New fitness value
            
        Returns:
            Reward value
        """
        # Base reward: fitness improvement (minimization problem)
        improvement = old_fitness - new_fitness
        reward = improvement * 10.0
        
        # Action-specific rewards (matching integration.py actions)
        if action == 0:  # learn_from_best
            if improvement > 0:
                reward += 2.0  # Successfully learned from best
            else:
                reward -= 0.3  # Small penalty for no improvement
        elif action == 1:  # learn_from_random
            if improvement > 0:
                reward += 1.5  # Good learning from random elite
        elif action == 2:  # multi_to_one_help
            if improvement > 0:
                reward += 2.5  # Higher reward for multi-helper success
            else:
                reward -= 0.2  # Small cost for computation
        elif action == 3:  # local_search
            if improvement > 0:
                reward += 1.0  # Local refinement success
        elif action == 4:  # learn_from_global
            if improvement > 0:
                reward += 1.8  # Good global guidance
        elif action == 5:  # exploration
            if improvement > 0:
                reward += 3.0  # High reward for successful exploration
            else:
                reward += 0.1  # Small encouragement for exploration attempts
        
        return reward


if __name__ == "__main__":
    # Test
    num_agents = 40
    state_dim = 12  # Paper: 12-dim state vector
    action_dim = 6
    config = {
        'lr': 5e-4,  # Paper: 5e-4
        'epsilon_start': 0.9,
        'epsilon_end': 0.05,
        'epsilon_decay': 0.995,
        'batch_size': 32,
        'replay_size': 2000,  # Paper: replay buffer size 2,000
        'target_update': 100,
        'tau_target': 0.01,  # Paper: soft-update rate
    }
    
    ma_dqn = MultiAgentDQN(num_agents, state_dim, action_dim, config)
    
    # Test
    pop = np.random.randn(num_agents, 30)
    fit = np.random.rand(num_agents)
    omega = np.random.rand(num_agents) * 2
    
    for i in range(5):
        state = ma_dqn.get_agent_state(i, pop, fit, omega)
        action = ma_dqn.select_action(i, state)
        print(f"Agent {i}: State shape = {state.shape}, Action = {action} ({ma_dqn.actions[action]})")

