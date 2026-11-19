"""
CCCA Base Algorithm Implementation

Candidates Cooperation and Competition Algorithm (CCCA)
A population-based optimization algorithm featuring cooperation,
competition, and elimination mechanisms.
"""

import numpy as np
from typing import Callable, Tuple, Dict, Optional
import copy
from functools import lru_cache
from multiprocessing import Pool


class CCCABase:
    """
    Base CCCA Algorithm Class
    
    Implements the core Candidates Cooperation and Competition Algorithm
    with self-learning, cooperation, competition, and elimination phases.
    """
    
    def __init__(self, 
                 objective_func: Callable,
                 dim: int,
                 bounds: Tuple[float, float],
                 config: Dict,
                 random_state: Optional[int] = None):
        """
        Args:
            objective_func: Objective function to minimize
            dim: Problem dimensionality
            bounds: Search space bounds (lower, upper)
            config: Configuration parameters dictionary
            random_state: Random seed for reproducibility (None = random)
        """
        self.objective_func = objective_func
        self.dim = dim
        self.bounds = bounds
        self.config = config
        
        # CCCA parameters
        self.N = config.get('N_pop', 40)
        self.max_iter = config.get('max_iter', 1000)
        self.k = config.get('k_help', 20)
        self.S = config.get('S_threshold', 10)
        self.R = config.get('R_helpers', 5)
        self.sigma = config.get('sigma', 0.4)
        self.eta = config.get('eta', 0.8)
        self.theta = config.get('theta', 0.6)
        self.z = config.get('z_elimination', 10)
        self.omega_range = config.get('omega_range', [0.1, 0.9])
        
        # Initialize population
        self.population = None
        self.fitness = None
        self.omega = None  # Learning ability
        self.best_position = None
        self.best_fitness = float('inf')
        self.worst_fitness = float('inf')
        
        # History tracking
        self.fitness_history = []
        self.diversity_history = []
        
        # Random state for reproducibility
        self.random_state = np.random.RandomState(random_state)
        
        # Performance optimization
        self.use_parallel = config.get('parallel_fitness', False)
        self.num_workers = config.get('num_workers', 4)
        self.use_cache = config.get('cache_fitness', True)
        self.fitness_cache = {} if self.use_cache else None
        
        # Function evaluation counter
        self.n_evals = 0
        # Optional external budget set by the integrated optimizer.  Keeping
        # the guard here ensures every CCCA variant shares the same FE limit.
        self.max_fes = None
        
    def _evaluate_fitness(self, individual: np.ndarray) -> float:
        """
        Evaluate fitness with caching support.
        
        Args:
            individual: Solution vector
            
        Returns:
            Fitness value
        """
        if self.use_cache:
            key = tuple(np.round(individual, decimals=10))  # Round for cache key
            if key not in self.fitness_cache:
                if self.max_fes is not None and self.n_evals >= self.max_fes:
                    return float('inf')
                self.fitness_cache[key] = self.objective_func(individual)
                self.n_evals += 1
            return self.fitness_cache[key]
        else:
            if self.max_fes is not None and self.n_evals >= self.max_fes:
                return float('inf')
            self.n_evals += 1
            return self.objective_func(individual)
    
    def _evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate fitness for entire population with optional parallelization.
        
        Args:
            population: Population matrix (N x dim)
            
        Returns:
            Fitness array (N,)
        """
        if self.use_parallel and len(population) > 10:
            # Use parallel evaluation for larger populations
            with Pool(self.num_workers) as pool:
                fitness = np.array(pool.map(self._evaluate_fitness, population))
        else:
            # Sequential evaluation
            fitness = np.array([self._evaluate_fitness(ind) for ind in population])
        
        return fitness
    
    def initialize(self):
        """Initialize candidate population"""
        lb, ub = self.bounds
        
        # Initialize positions using random_state
        self.population = lb + (ub - lb) * self.random_state.rand(self.N, self.dim)
        
        # Evaluate fitness
        self.fitness = self._evaluate_population(self.population)
        
        # Initialize learning ability using random_state
        omega_min, omega_max = self.omega_range
        self.omega = omega_min + (omega_max - omega_min) * self.random_state.rand(self.N)
        
        # Record best solution
        best_idx = np.argmin(self.fitness)
        self.best_position = self.population[best_idx].copy()
        self.best_fitness = self.fitness[best_idx]
        self.worst_fitness = np.max(self.fitness)
        
    def update_learning_ability(self, iteration: int):
        """
        Update learning ability for all candidates
        
        Formula: ω_i^{iter+1} = 1 - ω_i^{iter} · e^{-θ · (iter/T_max)}
        
        Uses normalized iteration ratio so that omega evolves gradually
        over the full optimization run, not saturating within ~5 iterations.
        
        Args:
            iteration: Current iteration number
        """
        iter_ratio = iteration / max(self.max_iter, 1)
        self.omega = 1 - self.omega * np.exp(-self.theta * iter_ratio)
        
        # Clip to valid range
        omega_min, omega_max = self.omega_range
        self.omega = np.clip(self.omega, omega_min, omega_max)
        
    def compute_improvement_space(self, fitness: float) -> float:
        """
        Compute improvement space a_i for a candidate
        
        Formula: a_i = |(F_global - F_i) / (F_global - F_worst)|
        
        Args:
            fitness: Fitness value of the candidate
            
        Returns:
            Improvement space value
        """
        if abs(self.best_fitness - self.worst_fitness) < 1e-10:
            return 0.0
        
        a = abs((self.best_fitness - fitness) / (self.best_fitness - self.worst_fitness))
        return a
        
    def self_learning(self):
        """
        Self-learning phase
        
        Formula: X_i^{iter+1} = r_1 · ω_i · a_i · (X_best - X_i) + X_i
        
        Returns:
            New population after self-learning
        """
        # Use random_state for reproducibility
        r1 = self.random_state.rand(self.N)
        
        # Vectorized computation of improvement space
        if abs(self.best_fitness - self.worst_fitness) < 1e-10:
            a_i = np.zeros(self.N)
        else:
            a_i = np.abs((self.best_fitness - self.fitness) / 
                        (self.best_fitness - self.worst_fitness))
        
        # Vectorized self-learning update
        new_population = (r1[:, np.newaxis] * self.omega[:, np.newaxis] * 
                         a_i[:, np.newaxis] * (self.best_position - self.population) + 
                         self.population)
        
        # Boundary handling
        new_population = np.clip(new_population, self.bounds[0], self.bounds[1])
        
        return new_population
        
    def one_to_one_help(self, helper_idx: int, learner_idx: int) -> np.ndarray:
        """
        One-to-one helping mechanism
        
        Formula: X_{i2}^{new} = r_2 · ω_{i2} · a_{i2} · (X_{i1} - X_{i2}) + X_{i2}
        
        Args:
            helper_idx: Index of the helping candidate
            learner_idx: Index of the learning candidate
            
        Returns:
            New position for the learner (1D array)
        """
        r2 = self.random_state.rand()
        a_learner = self.compute_improvement_space(self.fitness[learner_idx])
        
        new_pos = (r2 * self.omega[learner_idx] * a_learner * 
                  (self.population[helper_idx] - self.population[learner_idx]) + 
                  self.population[learner_idx])
        
        # Ensure result is 1D array and apply bounds
        new_pos = np.asarray(new_pos).flatten()
        return np.clip(new_pos, self.bounds[0], self.bounds[1])
        
    def multi_to_one_help(self, learner_idx: int, num_helpers: int = None) -> np.ndarray:
        """
        Multi-to-one helping mechanism
        
        Selects the best helping result from multiple helpers.
        
        Args:
            learner_idx: Index of the learning candidate
            num_helpers: Number of helpers to use (default: R)
            
        Returns:
            Best new position from all helpers
        """
        if num_helpers is None:
            num_helpers = self.R
            
        # Select elite candidates as helpers (top 50%)
        elite_size = self.N // 2
        sorted_indices = np.argsort(self.fitness)
        elite_indices = sorted_indices[:elite_size]
        
        # Randomly select R helpers
        if len(elite_indices) < num_helpers:
            num_helpers = len(elite_indices)
            
        helper_indices = self.random_state.choice(elite_indices, num_helpers, replace=False)
        
        # Try each helper
        candidates = []
        for helper_idx in helper_indices:
            r3 = self.random_state.rand()
            a_learner = self.compute_improvement_space(self.fitness[learner_idx])
            
            new_pos = (r3 * self.omega[learner_idx] * a_learner * 
                      (self.population[helper_idx] - self.population[learner_idx]) + 
                      self.population[learner_idx])
            
            # Ensure 1D array
            new_pos = np.asarray(new_pos).flatten()
            new_pos = np.clip(new_pos, self.bounds[0], self.bounds[1])
            candidates.append(new_pos)
        
        # If no candidates, return the learner's current position
        if not candidates:
            return self.population[learner_idx].copy()
        
        # Select the best (use cached evaluation)
        best_candidate = candidates[0]  # Default to first candidate
        best_fitness = float('inf')
        for candidate in candidates:
            fitness = self._evaluate_fitness(candidate)  # Use cache
            if fitness < best_fitness:
                best_fitness = fitness
                best_candidate = candidate
        
        # Ensure return value is 1D array
        best_candidate = np.asarray(best_candidate).flatten()
                
        return best_candidate
        
    def cooperation_phase(self, iteration: int):
        """
        Cooperation phase with one-to-one and multi-to-one helping
        
        Args:
            iteration: Current iteration number
        """
        new_population = self.population.copy()
        
        # Divide into elite and ordinary groups
        elite_size = self.N // 2
        sorted_indices = np.argsort(self.fitness)
        
        # One-to-one help (ordinary group learns from elite)
        for i in range(elite_size, self.N):
            learner_idx = sorted_indices[i]
            # Select a better candidate
            helper_idx = sorted_indices[self.random_state.randint(0, elite_size)]
            
            new_pos = self.one_to_one_help(helper_idx, learner_idx)
            new_fitness = self._evaluate_fitness(new_pos)
            
            # Greedy selection
            if new_fitness < self.fitness[learner_idx]:
                new_population[learner_idx] = new_pos
                self.fitness[learner_idx] = new_fitness
        
        # Multi-to-one help (every k iterations)
        if iteration % self.k == 0:
            for i in range(elite_size, self.N):
                learner_idx = sorted_indices[i]
                new_pos = self.multi_to_one_help(learner_idx)
                new_fitness = self._evaluate_fitness(new_pos)
                
                if new_fitness < self.fitness[learner_idx]:
                    new_population[learner_idx] = new_pos
                    self.fitness[learner_idx] = new_fitness
        
        # Elite candidates discussion (random dimension exchange)
        for i in range(elite_size - 1):
            idx1 = sorted_indices[i]
            idx2 = sorted_indices[i + 1]
            
            # Randomly select J dimensions
            max_dims = max(1, self.dim // 2)  # At least 1 dimension
            J = self.random_state.randint(1, max_dims + 1) if max_dims > 1 else 1
            dims = self.random_state.choice(self.dim, min(J, self.dim), replace=False)
            
            # Exchange better values
            for d in dims:
                if self.fitness[idx1] < self.fitness[idx2]:
                    new_population[idx2, d] = new_population[idx1, d]
                else:
                    new_population[idx1, d] = new_population[idx2, d]
        
        self.population = new_population
        
    def competition_phase(self):
        """
        Competition phase to prevent premature convergence
        
        Applies competition penalty when population similarity is high.
        """
        # Compute similarity density
        from utils.metrics import compute_similarity
        G = compute_similarity(self.population, self.fitness, self.sigma)
        
        if G >= self.eta and getattr(self, "greedy_competition", False):
            self._greedy_competition()
            return
        if G >= self.eta:
            # Elite candidates competition
            elite_size = self.N // 2
            sorted_indices = np.argsort(self.fitness)

            for i in range(elite_size - 1):
                idx1 = sorted_indices[i]
                idx2 = sorted_indices[i + 1]
                
                # Apply competition penalty on random dimensions
                max_dims = max(1, self.dim // 2)  # At least 1 dimension
                J = self.random_state.randint(1, max_dims + 1) if max_dims > 1 else 1
                dims = self.random_state.choice(self.dim, min(J, self.dim), replace=False)
                
                for d in dims:
                    # Penalize the better performer
                    if self.fitness[idx1] < self.fitness[idx2]:
                        worse_idx = idx1
                    else:
                        worse_idx = idx2
                    
                    # Penalty formula: max{x_i, x_{i+1}} - Δx · e^{-ω·rand}
                    # Paper: Δx = σ · (ub - lb), where σ is the current adaptive parameter
                    max_val = max(self.population[idx1, d], self.population[idx2, d])
                    delta_x = (self.bounds[1] - self.bounds[0]) * self.sigma
                    penalty = delta_x * np.exp(-self.omega[worse_idx] * self.random_state.rand())
                    
                    self.population[worse_idx, d] = max_val - penalty
                    
                # Boundary handling
                self.population[idx1] = np.clip(self.population[idx1], 
                                                self.bounds[0], self.bounds[1])
                self.population[idx2] = np.clip(self.population[idx2], 
                                                self.bounds[0], self.bounds[1])
                
                # Re-evaluate fitness
                self.fitness[idx1] = self._evaluate_fitness(self.population[idx1])
                self.fitness[idx2] = self._evaluate_fitness(self.population[idx2])
                
    def _greedy_competition(self):
        """Competition with the same penalty move, but elitist.

        The moved candidate is evaluated once and kept only if it is not worse,
        so the competition can no longer destroy the elite solutions.
        """
        order = np.argsort(self.fitness)
        lb, ub = self.bounds
        for i in range(self.N // 2 - 1):
            idx1, idx2 = order[i], order[i + 1]
            w = idx1 if self.fitness[idx1] < self.fitness[idx2] else idx2
            max_dims = max(1, self.dim // 2)
            J = self.random_state.randint(1, max_dims + 1) if max_dims > 1 else 1
            dims = self.random_state.choice(self.dim, min(J, self.dim), replace=False)
            y = self.population[w].copy()
            for d in dims:
                max_val = max(self.population[idx1, d], self.population[idx2, d])
                penalty = (ub - lb) * self.sigma * np.exp(-self.omega[w] * self.random_state.rand())
                y[d] = max_val - penalty
            y = np.clip(y, lb, ub)
            fy = self._evaluate_fitness(y)
            if fy <= self.fitness[w]:
                self.population[w], self.fitness[w] = y, fy

    def elimination_phase(self):
        """
        Elimination mechanism
        
        Replaces the worst z candidates with new random ones.
        """
        # Eliminate the worst z candidates
        sorted_indices = np.argsort(self.fitness)
        worst_indices = sorted_indices[-self.z:]
        
        # Generate new candidates for replacement
        lb, ub = self.bounds
        for idx in worst_indices:
            self.population[idx] = lb + (ub - lb) * self.random_state.rand(self.dim)
            self.fitness[idx] = self._evaluate_fitness(self.population[idx])
            
            # Re-initialize learning ability
            omega_min, omega_max = self.omega_range
            self.omega[idx] = omega_min + (omega_max - omega_min) * self.random_state.rand()
            
    def optimize(self, verbose: bool = True) -> Tuple[np.ndarray, float, Dict]:
        """
        Execute the CCCA optimization process
        
        Args:
            verbose: Whether to display progress information
            
        Returns:
            best_position: Optimal solution position
            best_fitness: Best fitness value achieved
            history: Optimization history dictionary
        """
        self.initialize()
        
        for iteration in range(self.max_iter):
            # 1. Self-learning phase
            new_population = self.self_learning()
            new_fitness = np.array([self._evaluate_fitness(ind) for ind in new_population])
            
            # Greedy selection
            improved = new_fitness < self.fitness
            self.population[improved] = new_population[improved]
            self.fitness[improved] = new_fitness[improved]
            
            # 2. Cooperation phase
            self.cooperation_phase(iteration)
            
            # 3. Competition phase
            self.competition_phase()
            
            # 4. Elimination mechanism
            if iteration > 0 and iteration % max(1, self.max_iter // 10) == 0:
                self.elimination_phase()
            
            # 5. Update learning ability
            self.update_learning_ability(iteration)
            
            # 6. Update global best
            current_best_idx = np.argmin(self.fitness)
            if self.fitness[current_best_idx] < self.best_fitness:
                self.best_fitness = self.fitness[current_best_idx]
                self.best_position = self.population[current_best_idx].copy()
            
            self.worst_fitness = np.max(self.fitness)
            
            # 7. Record history
            self.fitness_history.append(self.best_fitness)
            from utils.metrics import compute_diversity
            diversity = compute_diversity(self.population)
            self.diversity_history.append(diversity)
            
            # 8. Display progress
            if verbose and iteration % 100 == 0:
                print(f"Iter {iteration}: Best = {self.best_fitness:.6e}, "
                      f"Diversity = {diversity:.4f}")
        
        # Return results
        history = {
            'fitness_history': self.fitness_history,  # Use fitness_history for consistency with integration.py
            'diversity_history': self.diversity_history,
            # Keep old key names for backward compatibility
            'fitness': self.fitness_history,
            'diversity': self.diversity_history
        }
        
        return self.best_position, self.best_fitness, history


if __name__ == "__main__":
    # Test CCCA
    from utils.benchmark_functions import get_function
    
    func = get_function('sphere', 30)
    config = {
        'N_pop': 40,
        'max_iter': 500,
        'k_help': 20,
        'S_threshold': 10,
        'R_helpers': 5,
        'sigma': 0.4,
        'eta': 0.8,
        'theta': 0.6,
        'z_elimination': 10,
        'omega_range': [0.1, 0.9]
    }
    
    ccca = CCCABase(func, 30, func.bounds, config)
    best_pos, best_fit, history = ccca.optimize()
    
    print(f"\nFinal Best Fitness: {best_fit:.6e}")
