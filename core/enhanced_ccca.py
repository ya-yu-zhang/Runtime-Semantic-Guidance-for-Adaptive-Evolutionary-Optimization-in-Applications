"""
SACCCA Executor (Self-Adaptive CCCA)
Enhanced CCCA with SHADE-style Self-Adaptive Mechanisms

This module implements the SACCCA executor layer, which combines:
1. CCCA Social Learning Framework (Cooperation, Competition, Elimination)
2. SHADE-style success history adaptation
3. Linear Population Size Reduction (LPSR)
4. Archive mechanism for diversity maintenance
5. Smart restart mechanism for escaping local optima

Paper Reference:
    "LLM-Driven Semantic Diagnosis for Hierarchical Adaptive Optimization"
    (Expert Systems with Applications submission package)
    Section III-D: SACCCA Executor Layer

Abbreviation:
    SACCCA = Self-Adaptive Candidates Cooperation and Competition Algorithm
"""

import numpy as np
from typing import Callable, Tuple, Dict, Optional, List
from .ccca_base import CCCABase


class EnhancedCCCA(CCCABase):
    """
    SACCCA Executor: Semantic-Adaptive CCCA with SHADE-style Enhancements
    
    This class implements the execution layer of the SLIM-SACCCA framework,
    combining CCCA's social learning paradigm with state-of-the-art adaptive
    mechanisms from differential evolution.
    
    Core Components:
        - CCCA Social Learning: Self-learning, cooperation, competition phases
        - SHADE-style Adaptation: Success-history based F/CR adaptation
        - Linear Population Size Reduction (LPSR): Dynamic population sizing
        - Archive Mechanism: External archive for diversity maintenance
        - Smart Restart: Intelligent restart to escape local optima
    
    Key Innovation:
        SACCCA integrates differential evolution's adaptive parameter control
        with CCCA's social learning paradigm, creating a hybrid algorithm that
        maintains CCCA's conceptual framework while leveraging SHADE's proven
        parameter adaptation mechanisms.
    
    Paper Reference:
        "SLIM-SACCCA: A General-Purpose Optimization Framework"
        Section 4.4: SACCCA Executor Detailed Design
    
    Attributes:
        enable_shade: Whether to use SHADE-style parameter adaptation
        enable_lpsr: Whether to use linear population size reduction
        enable_archive: Whether to use archive for diversity
        enable_restart: Whether to use smart restart mechanism
        H: History memory size for SHADE adaptation
    
    Example:
        >>> from core.enhanced_ccca import EnhancedCCCA
        >>> # Or use the alias:
        >>> from core.enhanced_ccca import SACCCAExecutor
        >>> 
        >>> executor = SACCCAExecutor(func, dim, bounds, config)
        >>> best_pos, best_fit, history = executor.optimize()
    """
    
    def __init__(self, 
                 objective_func: Callable,
                 dim: int,
                 bounds: Tuple[float, float],
                 config: Dict,
                 random_state: Optional[int] = None):
        """
        Initialize AS-CCCA (Adaptive SHADE-style CCCA).
        
        This class combines CCCA's social learning with SHADE's adaptive mechanisms.
        
        Additional config options:
        - enable_shade_adaptation: Use SHADE-style parameter adaptation
        - enable_lpsr: Use linear population size reduction
        - enable_archive: Use archive for diversity
        - enable_smart_restart: Use smart restart mechanism
        - H: History memory size (default: 6)
        - arc_rate: Archive size ratio (default: 1.4)
        """
        super().__init__(objective_func, dim, bounds, config, random_state)
        
        # Feature flags
        self.enable_shade = config.get('enable_shade_adaptation', True)
        self.enable_lpsr = config.get('enable_lpsr', True)
        self.enable_archive = config.get('enable_archive', True)
        self.enable_restart = config.get('enable_smart_restart', True)
        self.greedy_competition = config.get('greedy_competition', False)
        self.enable_self_adaptation = config.get('enable_self_adaptation', True)
        
        # SHADE parameters
        self.H = config.get('H', 6)  # History memory size
        self.M_sigma = np.full(self.H, self.sigma)  # Memory for sigma
        self.M_theta = np.full(self.H, self.theta)  # Memory for theta
        self.M_F = np.full(self.H, 0.5)  # Memory for scaling factor
        self.memory_index = 0
        
        # Archive
        self.arc_rate = config.get('arc_rate', 1.4)
        self.archive: List[np.ndarray] = []
        self.max_archive_size = int(self.arc_rate * self.N)
        
        # LPSR parameters
        self.N_init = self.N
        self.N_min = max(4, config.get('N_min', 4))
        
        # Restart tracking
        self.stagnation_count = 0
        self.last_best_fitness = float('inf')
        self.restart_threshold = config.get('restart_threshold', 20)
        
        # Success tracking
        self.success_sigma = []
        self.success_theta = []
        self.success_delta = []
        
    def initialize(self):
        """Initialize with enhanced tracking."""
        super().initialize()
        self.last_best_fitness = self.best_fitness
        self.stagnation_count = 0
        self.archive = []
        
    def _weighted_lehmer_mean(self, values: np.ndarray, weights: np.ndarray) -> float:
        """
        Compute weighted Lehmer mean (used in SHADE).
        
        Formula: sum(w*v^2) / sum(w*v)
        """
        if len(values) == 0:
            return 0.5
        weights = np.array(weights) / (np.sum(weights) + 1e-10)
        values = np.array(values)
        numerator = np.sum(weights * values ** 2)
        denominator = np.sum(weights * values)
        if denominator < 1e-10:
            return 0.5
        return numerator / denominator
    
    def _weighted_mean(self, values: np.ndarray, weights: np.ndarray) -> float:
        """Compute weighted arithmetic mean."""
        if len(values) == 0:
            return 0.5
        weights = np.array(weights) / (np.sum(weights) + 1e-10)
        return np.sum(weights * np.array(values))
    
    def _generate_parameter(self, memory: np.ndarray, use_cauchy: bool = True) -> float:
        """
        Generate parameter value from memory using SHADE mechanism.
        
        Args:
            memory: Historical memory of parameter values
            use_cauchy: Use Cauchy distribution (True) or Normal (False)
            
        Returns:
            Generated parameter value
        """
        r = self.random_state.randint(0, self.H)
        mu = memory[r]
        
        if use_cauchy:
            # Cauchy distribution for F-like parameters
            value = mu + 0.1 * np.tan(np.pi * (self.random_state.rand() - 0.5))
        else:
            # Normal distribution for CR-like parameters
            value = self.random_state.normal(mu, 0.1)
        
        # Clip to valid range
        return np.clip(value, 0.1, 1.0)
    
    def _update_memory(self):
        """Update parameter memory based on success history."""
        if not self.enable_self_adaptation:
            return
        if len(self.success_sigma) > 0 and len(self.success_delta) > 0:
            # Ensure arrays have same length
            min_len = min(len(self.success_sigma), len(self.success_delta))
            sigma_arr = np.array(self.success_sigma[:min_len])
            delta_arr = np.array(self.success_delta[:min_len])
            
            # Normalize improvement deltas as weights
            weights = delta_arr / (np.sum(delta_arr) + 1e-10)
            
            # Update sigma memory
            self.M_sigma[self.memory_index] = self._weighted_lehmer_mean(
                sigma_arr, weights
            )
            
            # Update theta memory
            if len(self.success_theta) > 0:
                theta_len = min(len(self.success_theta), min_len)
                theta_arr = np.array(self.success_theta[:theta_len])
                theta_weights = weights[:theta_len]
                theta_weights = theta_weights / (np.sum(theta_weights) + 1e-10)
                self.M_theta[self.memory_index] = self._weighted_mean(
                    theta_arr, theta_weights
                )
            
            self.memory_index = (self.memory_index + 1) % self.H
        
        # Clear success records
        self.success_sigma = []
        self.success_theta = []
        self.success_delta = []
    
    def _add_to_archive(self, individual: np.ndarray):
        """Add inferior solution to archive."""
        if not self.enable_archive:
            return
            
        self.archive.append(individual.copy())
        
        # Trim archive if too large
        while len(self.archive) > self.max_archive_size:
            idx = self.random_state.randint(0, len(self.archive))
            self.archive.pop(idx)
    
    def _apply_lpsr(self, iteration: int):
        """Apply Linear Population Size Reduction."""
        if not self.enable_lpsr:
            return
            
        # Calculate new population size
        N_new = round(self.N_init - (self.N_init - self.N_min) * (iteration / self.max_iter))
        
        if N_new < self.N:
            # Remove worst individuals
            sorted_indices = np.argsort(self.fitness)
            keep_indices = sorted_indices[:N_new]
            
            self.population = self.population[keep_indices]
            self.fitness = self.fitness[keep_indices]
            self.omega = self.omega[keep_indices]
            self.N = N_new
            
            # Update archive size
            self.max_archive_size = int(self.arc_rate * self.N)
    
    def _check_restart(self) -> bool:
        """Check if restart is needed and perform if necessary."""
        if not self.enable_restart:
            return False
            
        # Check for stagnation
        if abs(self.best_fitness - self.last_best_fitness) < 1e-10:
            self.stagnation_count += 1
        else:
            self.stagnation_count = 0
            self.last_best_fitness = self.best_fitness
        
        # Restart if stagnated too long
        if self.stagnation_count >= self.restart_threshold:
            self._perform_restart()
            return True
        
        return False
    
    def _perform_restart(self):
        """Perform smart restart - keep elite, reinitialize rest."""
        # Keep top 20% as elite
        elite_ratio = 0.2
        elite_size = max(2, int(self.N * elite_ratio))
        
        sorted_indices = np.argsort(self.fitness)
        elite_indices = sorted_indices[:elite_size]
        
        # Store elite
        elite_pop = self.population[elite_indices].copy()
        elite_fit = self.fitness[elite_indices].copy()
        elite_omega = self.omega[elite_indices].copy()
        
        # Reinitialize rest
        lb, ub = self.bounds
        rest_size = self.N - elite_size
        new_pop = lb + (ub - lb) * self.random_state.rand(rest_size, self.dim)
        new_fit = self._evaluate_population(new_pop)
        omega_min, omega_max = self.omega_range
        new_omega = omega_min + (omega_max - omega_min) * self.random_state.rand(rest_size)
        
        # Combine
        self.population = np.vstack([elite_pop, new_pop])
        self.fitness = np.concatenate([elite_fit, new_fit])
        self.omega = np.concatenate([elite_omega, new_omega])
        
        # Reset stagnation
        self.stagnation_count = 0
        self.last_best_fitness = self.best_fitness
    
    def _get_adaptive_sigma(self) -> float:
        """Get adaptive sigma using SHADE mechanism."""
        if self.enable_shade and self.enable_self_adaptation:
            return self._generate_parameter(self.M_sigma, use_cauchy=True)
        return self.sigma
    
    def _get_adaptive_theta(self) -> float:
        """Get adaptive theta using SHADE mechanism."""
        if self.enable_shade and self.enable_self_adaptation:
            return self._generate_parameter(self.M_theta, use_cauchy=False)
        return self.theta
    
    def enhanced_self_learning(self) -> np.ndarray:
        """
        Enhanced self-learning - uses base formula with success tracking.
        
        Original Formula: X_i^{new} = r1 * omega_i * a_i * (X_best - X_i) + X_i
        Enhancement: Track successful parameters for SHADE-style adaptation.
        """
        # Use vectorized base self-learning first
        new_population = self.self_learning()
        
        # Evaluate and track success
        new_fitness = self._evaluate_population(new_population)
        
        for i in range(self.N):
            if new_fitness[i] < self.fitness[i]:
                # Record success with current sigma
                improvement = self.fitness[i] - new_fitness[i]
                self.success_sigma.append(self.sigma)
                self.success_delta.append(improvement)
                
                # Add old to archive
                self._add_to_archive(self.population[i])
                
                # Update
                self.fitness[i] = new_fitness[i]
            else:
                # Keep old position
                new_population[i] = self.population[i]
        
        return new_population
    
    def _bounce_back(self, position: np.ndarray) -> np.ndarray:
        """Bounce-back boundary handling."""
        lb, ub = self.bounds
        
        for i in range(len(position)):
            if position[i] < lb:
                position[i] = lb + self.random_state.rand() * (self.population[0, i] - lb)
            elif position[i] > ub:
                position[i] = ub - self.random_state.rand() * (ub - self.population[0, i])
        
        return np.clip(position, lb, ub)
    
    def shade_mutation_phase(self, F_bias: float = 0.0, CR_bias: float = 0.0,
                            coop_w: float = 0.5, comp_w: float = 0.5,
                            iter_ratio: float = 0.5,
                            fe_callback: Callable = None) -> int:
        """
        SHADE-style current-to-pbest/1 mutation with external archive.
        Paper Reference: Section III-D, Eq.(2).
        
        V_i = X_i + F_w * (X_pbest - X_i) + F * (X_r1 - X_r2)
        
        Args:
            F_bias: Bias for mutation factor from macro-strategy
            CR_bias: Bias for crossover rate from macro-strategy
            coop_w: Cooperation weight from strategy adjustments
            comp_w: Competition weight from strategy adjustments
            iter_ratio: Current iteration ratio (t/T_max)
            fe_callback: Optional callback(count) for FEs tracking
            
        Returns:
            Number of function evaluations consumed
        """
        fe_consumed = 0
        sorted_indices = np.argsort(self.fitness)
        
        # Map macro-strategy to DE parameters
        # Paper L736: default p=0.10; when comp_w=0.5 (default) this formula gives p=0.10.
        p = 0.05 + 0.10 * comp_w  # [0.05, 0.15], default 0.10
        pbest_size = max(2, int(p * self.N))
        F_base = 0.4 + 0.3 * comp_w + F_bias
        CR_base = 0.5 + 0.4 * coop_w + CR_bias
        
        # Initialize SHADE memory if not present
        if not hasattr(self, '_M_F'):
            _H = getattr(self, 'H', 6)
            self._M_F = [np.clip(F_base, 0.1, 1.0)] * _H
            self._M_CR = [np.clip(CR_base, 0.0, 1.0)] * _H
            self._mem_idx = 0
        
        S_F, S_CR, S_delta = [], [], []
        
        for i in range(self.N):
            old_fitness = self.fitness[i]
            x_i = self.population[i]
            
            # Adaptive F and CR (from memory, like SHADE/jSO)
            r_mem = self.random_state.randint(0, len(self._M_F))
            F = self.random_state.standard_cauchy() * 0.1 + self._M_F[r_mem]
            F = np.clip(F, 0.1, 1.0)
            CR = np.clip(self.random_state.normal(self._M_CR[r_mem], 0.1), 0.0, 1.0)
            
            # jSO weight (iteration dependent)
            w = 0.7 if iter_ratio < 0.2 else (0.8 if iter_ratio < 0.4 else 1.2)
            F_w = min(F * w, 1.0)
            
            # Select pbest
            pbest_idx = sorted_indices[self.random_state.randint(0, pbest_size)]
            x_pbest = self.population[pbest_idx]
            
            # Select r1 from population, r2 from population + archive
            candidates = [j for j in range(self.N) if j != i]
            r1 = self.random_state.choice(candidates)
            
            combined = list(self.population) + self.archive
            r2_candidates = [j for j in range(len(combined)) if j != i and j != r1]
            r2 = self.random_state.choice(r2_candidates) if r2_candidates else r1
            x_r2 = combined[r2] if r2 < len(combined) else self.population[r1]
            
            # Current-to-pbest/1 mutation with weighted F (Paper Eq.2)
            mutant = x_i + F_w * (x_pbest - x_i) + F * (self.population[r1] - x_r2)
            mutant = np.clip(mutant, self.bounds[0], self.bounds[1])
            
            # Binomial crossover
            trial = x_i.copy()
            j_rand = self.random_state.randint(0, self.dim)
            for j in range(self.dim):
                if self.random_state.rand() < CR or j == j_rand:
                    trial[j] = mutant[j]
            
            # Greedy selection.  A cached fitness is not a new function
            # evaluation; count only the actual objective call so the
            # executor and the integration-level FE counter cannot diverge.
            _n_before = self.n_evals
            trial_fit = self._evaluate_fitness(trial)
            _n_new = self.n_evals - _n_before
            fe_consumed += _n_new
            if fe_callback and _n_new:
                fe_callback(_n_new)
            
            if trial_fit < old_fitness:
                self._add_to_archive(x_i.copy())
                S_F.append(F)
                S_CR.append(CR)
                S_delta.append(old_fitness - trial_fit)
                self.population[i] = trial
                self.fitness[i] = trial_fit
        
        # Update memory (weighted Lehmer mean like jSO)
        if S_F:
            weights = np.array(S_delta) / (sum(S_delta) + 1e-10)
            new_M_F = sum(weights * np.array(S_F)**2) / (sum(weights * np.array(S_F)) + 1e-10)
            new_M_CR = sum(weights * np.array(S_CR))
            self._M_F[self._mem_idx] = np.clip(new_M_F, 0.1, 1.0)
            self._M_CR[self._mem_idx] = np.clip(new_M_CR, 0.0, 1.0)
            self._mem_idx = (self._mem_idx + 1) % len(self._M_F)
        
        return fe_consumed
    
    def saccca_step(self, iteration: int, F_bias: float = 0.0, CR_bias: float = 0.0,
                     coop_w: float = 0.5, comp_w: float = 0.5,
                     fe_callback: Callable = None) -> int:
        """
        Execute one complete SACCCA iteration (four phases).
        Paper Reference: Section III-D, Algorithm 1 line 10.
        
        Phases:
            1. Self-Learning: X_i' = X_i + r1 * omega_i * a_i * (X_best - X_i)
            2. Cooperative (SHADE): V_i = X_i + F_w*(X_pbest-X_i) + F*(X_r1-X_r2)
            3. Competition: pairwise perturbation when G >= eta
            4. Elimination & Restart: reinitialize bottom fraction after stagnation
        
        Args:
            iteration: Current iteration number
            F_bias: Mutation factor bias from macro-strategy
            CR_bias: Crossover rate bias from macro-strategy
            coop_w: Cooperation weight
            comp_w: Competition weight
            fe_callback: Callback for FEs counting
            
        Returns:
            Total function evaluations consumed in this step
        """
        fe_total = 0
        iter_ratio = iteration / self.max_iter
        
        # Phase 1: Self-Learning
        _n_before = self.n_evals
        new_population = self.self_learning()
        new_fitness = self._evaluate_population(new_population)
        fe_sl = self.n_evals - _n_before
        fe_total += fe_sl
        if fe_callback:
            fe_callback(fe_sl)
        
        improved = new_fitness < self.fitness
        if hasattr(self, 'success_sigma'):
            for i in np.where(improved)[0]:
                self.success_sigma.append(self.sigma)
                self.success_theta.append(self.theta)
                self.success_delta.append(float(self.fitness[i] - new_fitness[i]))
        self.population[improved] = new_population[improved]
        self.fitness[improved] = new_fitness[improved]
        
        # Phase 2: Cooperative (SHADE-style mutation)
        fe_total += self.shade_mutation_phase(
            F_bias=F_bias, CR_bias=CR_bias,
            coop_w=coop_w, comp_w=comp_w,
            iter_ratio=iter_ratio,
            fe_callback=fe_callback
        )
        
        # Phase 3: Competition
        _n_before = self.n_evals
        self.competition_phase()
        fe_comp = self.n_evals - _n_before
        fe_total += fe_comp
        if fe_callback:
            fe_callback(fe_comp)
        
        # Phase 4: Elimination & Restart (periodic)
        if iteration > 0 and iteration % max(1, self.max_iter // 10) == 0:
            _n_before = self.n_evals
            self.elimination_phase()
            fe_elim = self.n_evals - _n_before
            fe_total += fe_elim
            if fe_callback:
                fe_callback(fe_elim)
        
        # Update learning ability (Paper Eq. omega evolution)
        self.update_learning_ability(iteration)
        
        # SHADE memory update (every 5 iterations)
        if iteration > 0 and iteration % 5 == 0:
            self._update_memory()
        
        # LPSR (every 10 iterations)
        if iteration > 0 and iteration % 10 == 0:
            self._apply_lpsr(iteration)
        
        # Smart restart check
        _n_before = self.n_evals
        self._check_restart()
        fe_restart = self.n_evals - _n_before
        fe_total += fe_restart
        if fe_callback:
            fe_callback(fe_restart)
        
        # Phase 5: SBX + Polynomial Mutation (periodic structural diversity)
        # Paper Section III-D: "periodic simulated binary crossover (SBX) and
        # polynomial mutation to introduce structural diversity"
        ga_interval = 10 if iter_ratio < 0.7 else 20
        if iteration > 0 and iteration % ga_interval == 0:
            _n_before = self.n_evals
            self._sbx_pm_phase()
            fe_ga = self.n_evals - _n_before
            fe_total += fe_ga
            if fe_callback:
                fe_callback(fe_ga)
        
        # Update global best
        current_best_idx = np.argmin(self.fitness)
        if self.fitness[current_best_idx] < self.best_fitness:
            self.best_fitness = self.fitness[current_best_idx]
            self.best_position = self.population[current_best_idx].copy()
        self.worst_fitness = np.max(self.fitness)
        
        return fe_total

    def _sbx_pm_phase(self, crossover_prob: float = 0.85, sbx_eta: float = 15.0,
                      pm_eta: float = 20.0, elite_ratio: float = 0.15):
        """
        SBX + Polynomial Mutation phase for structural diversity.
        Paper Section III-D: periodic SBX and polynomial mutation.
        
        Args:
            crossover_prob: Probability of SBX crossover
            sbx_eta: SBX distribution index
            pm_eta: Polynomial mutation distribution index
            elite_ratio: Fraction of elite individuals to preserve
        """
        N = len(self.population)
        n_elites = max(1, int(N * elite_ratio))
        elite_indices = np.argsort(self.fitness)[:n_elites]
        
        lb, ub = self.bounds[0], self.bounds[1]
        mutation_prob = 1.0 / self.dim if self.dim > 0 else 0.1
        
        for i in range(0, N - 1, 2):
            if i in elite_indices or i + 1 in elite_indices:
                continue
            p1, p2 = self.population[i], self.population[i + 1]
            if np.random.rand() < crossover_prob:
                u = np.random.rand(self.dim)
                beta = np.where(u <= 0.5,
                    (2.0 * u) ** (1.0 / (sbx_eta + 1.0)),
                    (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (sbx_eta + 1.0)))
                c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
                c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
            else:
                c1, c2 = p1.copy(), p2.copy()
            
            for child in (c1, c2):
                mask = np.random.rand(self.dim) < mutation_prob
                if mask.any():
                    delta = np.where(mask,
                        (2.0 * np.random.rand(self.dim)) ** (1.0 / (pm_eta + 1.0)) - 1.0,
                        0.0)
                    child += delta * (ub - lb) * 0.1
            self.population[i] = np.clip(c1, lb, ub)
            self.population[i + 1] = np.clip(c2, lb, ub)
        
        self.fitness = self._evaluate_population(self.population)
        current_best_idx = np.argmin(self.fitness)
        if self.fitness[current_best_idx] < self.best_fitness:
            self.best_fitness = self.fitness[current_best_idx]
            self.best_position = self.population[current_best_idx].copy()

    def enhanced_cooperation_phase(self, iteration: int):
        """
        Enhanced cooperation - uses base cooperation with success tracking.
        """
        # Use base cooperation phase
        self.cooperation_phase(iteration)
        
        # Track theta success if improvements happened
        if len(self.success_delta) > 0:
            self.success_theta.append(self.theta)
    
    def optimize(self, verbose: bool = True) -> Tuple[np.ndarray, float, Dict]:
        """
        Run enhanced optimization.
        
        Args:
            verbose: Print progress
            
        Returns:
            best_position, best_fitness, history_dict
        """
        self.initialize()
        
        if verbose:
            print(f"\nEnhanced CCCA Optimization")
            print(f"  Dim: {self.dim}, Pop: {self.N}, Max Iter: {self.max_iter}")
            print(f"  SHADE: {self.enable_shade}, LPSR: {self.enable_lpsr}")
            print(f"  Archive: {self.enable_archive}, Restart: {self.enable_restart}")
        
        for iteration in range(self.max_iter):
            # 1. Enhanced self-learning
            self.population = self.enhanced_self_learning()
            
            # 2. Enhanced cooperation
            self.enhanced_cooperation_phase(iteration)
            
            # 3. Competition (from base)
            self.competition_phase()
            
            # 4. Elimination (from base)
            if iteration > 0 and iteration % max(1, self.max_iter // 10) == 0:
                self.elimination_phase()
            
            # 5. Update learning ability (use base theta for stability)
            self.update_learning_ability(iteration)
            
            # 6. Update memory
            if iteration % 5 == 0:
                self._update_memory()
            
            # 7. Apply LPSR
            if iteration % 10 == 0:
                self._apply_lpsr(iteration)
            
            # 8. Check restart
            self._check_restart()
            
            # 9. Update best
            current_best_idx = np.argmin(self.fitness)
            if self.fitness[current_best_idx] < self.best_fitness:
                self.best_fitness = self.fitness[current_best_idx]
                self.best_position = self.population[current_best_idx].copy()
            
            self.worst_fitness = np.max(self.fitness)
            
            # Record history
            self.fitness_history.append(self.best_fitness)
            
            # Progress report
            if verbose and (iteration + 1) % 100 == 0:
                print(f"  Iter {iteration+1}: Best = {self.best_fitness:.6f}, Pop = {self.N}")
        
        history = {
            'fitness_history': self.fitness_history,
            'diversity_history': self.diversity_history,
            'final_population_size': self.N,
            'restarts': self.stagnation_count
        }
        
        return self.best_position, self.best_fitness, history


# Unified naming alias (following paper convention)
SACCCAExecutor = EnhancedCCCA

# Module exports
__all__ = [
    'EnhancedCCCA',
    'SACCCAExecutor'  # Paper-compliant naming
]
