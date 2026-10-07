"""
SLIM-SACCCA Integration Framework
(Semantic LLM Integrated Meta-heuristic with
Self-Adaptive Candidates Cooperation and Competition Algorithm)

Integrates LLM, RL, and SACCCA into a complete optimization system
with intelligent adaptive control and multi-level decision making.

Paper Reference: Expert Systems with Applications (ESWA) submission package
    Section III-A: Algorithm 1 (main optimization loop)
    Section III-B: Eq.(1) 12D state vector, TriggerCondition
    Section III-C: PPO (128-64), Actor-Critic (128-64), MA-DQN (64-32)
    Section III-D: Eq.(2) SHADE current-to-pbest/1, SACCCA four phases
    Section III-E: Knowledge Graph SAKR tuples
    Section III-F: CLSD trajectory-level contrastive distillation

Abbreviations:
    - SLIM: Semantic LLM Integrated Meta-heuristic
    - SACCCA: Self-Adaptive Candidates Cooperation and Competition Algorithm

The release protocol records LLM calls, cost, parsing outcomes, and fallback
events per run. Historical draft targets are retained below only for backwards
compatibility with diagnostic reports; they are not evidence and must not be
quoted without a matching raw archive.

These quantities are measured through:
    - Smart diagnosis triggering (stagnation, diversity, milestones)
    - Maximum diagnosis calls limit per run
    - Minimum interval between diagnoses
    - Intelligent caching and reuse of strategies
"""

# Legacy diagnostic targets; empirical claims must come from per-run manifests.
EXPECTED_AVG_LLM_CALLS_PER_RUN = 9.5
EXPECTED_AVG_COST_PER_RUN = 0.002  # USD
EXPECTED_JSON_PARSE_SUCCESS_RATE = 0.982  # 98.2%
EXPECTED_API_SAVINGS_RANGE = (0.70, 0.90)  # 70-90%

import numpy as np
from typing import Dict, Tuple, Callable, Optional
import sys
import os
import copy
from pathlib import Path

from .ccca_base import CCCABase
from .enhanced_ccca import EnhancedCCCA
from .llm_orchestrator import LLMOrchestrator
from .knowledge_graph_memory import EvolutionaryKnowledgeGraph
from .contrastive_distillation import ContrastiveStrategyDistillation
from .advanced_features import (
    AdaptiveLandscapeAnalyzer,
    MultiStrategyEnsemble,
    CrossProblemTransfer,
    OnlinePerformancePredictor
)
from utils.metrics import compute_diversity, compute_similarity
from .ga_operators import GAOperatorsMixin

# Optional RL imports
try:
    from models.ppo_network import PPOController, MACRO_STRATEGIES
    from models.actor_critic import ActorCriticController
    from models.ma_dqn import MultiAgentDQN
    RL_AVAILABLE = True
except ImportError:
    RL_AVAILABLE = False
    MACRO_STRATEGIES = ['exploration', 'exploitation', 'diversification', 'intensification', 'restart']


# Paper Section III-C: Five macro-strategies with distinct parameter configurations
# Each strategy defines SACCCA executor parameters and DE (jSO) biases
MACRO_STRATEGY_PARAMS = {
    0: {  # Exploration - increase mutation strength, expand search radius
        'cooperation_weight': 0.3,
        'competition_weight': 0.7,
        'elimination_intensity': 1.2,
        'help_frequency_scale': 0.8,
        'F_bias': 0.15,
        'CR_bias': -0.1,
    },
    1: {  # Exploitation - focus on elite solutions, reduced perturbation
        'cooperation_weight': 0.7,
        'competition_weight': 0.3,
        'elimination_intensity': 0.8,
        'help_frequency_scale': 1.2,
        'F_bias': -0.1,
        'CR_bias': 0.15,
    },
    2: {  # Diversification - trigger population restart for diversity injection
        'cooperation_weight': 0.3,
        'competition_weight': 0.5,
        'elimination_intensity': 1.8,
        'help_frequency_scale': 0.5,
        'F_bias': 0.2,
        'CR_bias': -0.15,
        'reinit_ratio': 0.3,
    },
    3: {  # Intensification - refine current best through local search emphasis
        'cooperation_weight': 0.8,
        'competition_weight': 0.2,
        'elimination_intensity': 0.6,
        'help_frequency_scale': 1.5,
        'F_bias': -0.15,
        'CR_bias': 0.2,
    },
    4: {  # Restart - complete population reinitialization
        'cooperation_weight': 0.5,
        'competition_weight': 0.5,
        'elimination_intensity': 1.0,
        'help_frequency_scale': 1.0,
        'F_bias': 0.0,
        'CR_bias': 0.0,
        'reinit_ratio': 0.8,
    },
}


class LLMRLCCCAOptimizer(GAOperatorsMixin):
    """
    SLIM-SACCCA Integrated Optimizer

    Semantic LLM Integrated Meta-heuristic with
    Self-Adaptive Candidates Cooperation and Competition Algorithm.
    
    This is the core optimizer class implementing a three-layer hierarchical
    intelligent architecture:
    
    Layer 1: LLM Orchestrator (Strategic Reasoning)
        - Semantic state analysis and problem understanding
        - Strategic diagnosis and bottleneck identification
        - High-level instruction generation
        - Knowledge graph management for cross-domain transfer
    
    Layer 2: RL Controller (Tactical Adaptation)
        - PPO Controller: High-level strategy selection
        - Actor-Critic Controller: Dynamic parameter adjustment
        - Multi-Agent DQN: Population coordination
    
    Layer 3: SACCCA Executor (Population Search)
        - SHADE-style parameter adaptation
        - Linear Population Size Reduction (LPSR)
        - Diversity archive mechanism
        - Smart restart for escaping local optima
    
    Paper Reference:
        "SLIM-SACCCA: A General-Purpose Optimization Framework Integrating 
        Large Language Models and Reinforcement Learning for Cross-Domain Optimization"
    
    Attributes:
        objective_func: Objective function to minimize
        dim: Problem dimensionality
        bounds: Search space bounds (lower, upper)
        config: Complete configuration dictionary
        llm_enabled: Whether LLM orchestrator is enabled
        rl_enabled: Whether RL controllers are enabled
    
    Example:
        >>> from core.integration import LLMRLCCCAOptimizer
        >>> # Or use the unified naming:
        >>> from core.slim_saccca_optimizer import SLIMSACCCAOptimizer
        >>> 
        >>> optimizer = SLIMSACCCAOptimizer(func, dim, bounds, config)
        >>> best_pos, best_fit, history = optimizer.optimize()
    """
    
    def __init__(self, 
                 objective_func: Callable,
                 dim: int,
                 bounds: Tuple[float, float],
                 config: Dict,
                 knowledge_graph: Optional[EvolutionaryKnowledgeGraph] = None):
        """
        Args:
            objective_func: Objective function to minimize
            dim: Problem dimensionality
            bounds: Search space bounds (lower, upper)
            config: Complete configuration dictionary
        """
        self.objective_func = objective_func
        self.dim = dim
        self.bounds = bounds
        self.config = config
        
        # Get function name and global optimum (if available)
        problem = getattr(objective_func, '__self__', objective_func)
        func_name = getattr(problem, 'name', type(problem).__name__)
        self.global_optimum = getattr(objective_func, 'global_optimum', 
                                       getattr(objective_func, 'f_global', None))
        
        # Initialize LLM
        self.llm_enabled = config['llm'].get('enabled', True)
        self.llm = LLMOrchestrator(config['llm'])
        
        # Initialize RL
        self.rl_enabled = config['rl'].get('enabled', True)
        
        if self.rl_enabled and not RL_AVAILABLE:
            print("  RL enabled in config but modules not available. Disabling RL.")
            self.rl_enabled = False
        
        # Store original configuration for LLM-RL coordination
        self.original_config = copy.deepcopy(config['ccca'])
        self.llm_recommendations = {}
        
        # LLM problem analysis (only provides initial suggestions)
        # Use class variable to limit verbose output during batch experiments
        if not hasattr(LLMRLCCCAOptimizer, '_analysis_count'):
            LLMRLCCCAOptimizer._analysis_count = 0
        LLMRLCCCAOptimizer._analysis_count += 1
        
        if self.llm_enabled:
            problem_analysis = self.llm.analyze_problem(func_name, dim, bounds)
            
            # Only print detailed analysis for first few runs to reduce log spam
            if LLMRLCCCAOptimizer._analysis_count <= 3:
                print(f"\nLLM Problem Analysis:")
                print(f"  Type: {problem_analysis.get('function_type', 'unknown')}")
                print(f"  Difficulty: {problem_analysis.get('difficulty', 'unknown')}")
            
            # Store LLM recommendations without applying immediately
            self.llm_recommendations = problem_analysis.get('recommendations', {})
            
            # Apply LLM recommendations as INITIAL values only if RL is disabled
            if not self.rl_enabled and self.llm_recommendations:
                if LLMRLCCCAOptimizer._analysis_count <= 3:
                    print("  Applying LLM recommendations (RL disabled)")
                if 'N_pop' in self.llm_recommendations:
                    config['ccca']['N_pop'] = self.llm_recommendations['N_pop']
                if 'omega_range' in self.llm_recommendations:
                    config['ccca']['omega_range'] = self.llm_recommendations['omega_range']
                if 'z_elimination' in self.llm_recommendations:
                    config['ccca']['z_elimination'] = self.llm_recommendations['z_elimination']
            elif self.rl_enabled and self.llm_recommendations:
                if LLMRLCCCAOptimizer._analysis_count <= 3:
                    print("  LLM recommendations stored for RL initialization")
        
        # Get random seed from config
        random_seed = config.get('experiment', {}).get('random_seed', None)
        
        # Choose CCCA variant: Enhanced (with SHADE/LPSR) or Base
        use_enhanced = config.get('ccca', {}).get('use_enhanced', True)
        
        if use_enhanced:
            if LLMRLCCCAOptimizer._analysis_count <= 3:
                print("  Using AS-CCCA (SHADE + LPSR + Archive + Restart)")
            self.ccca = EnhancedCCCA(objective_func, dim, bounds, config['ccca'], random_seed)
        else:
            if LLMRLCCCAOptimizer._analysis_count <= 3:
                print("  Using Base CCCA")
            self.ccca = CCCABase(objective_func, dim, bounds, config['ccca'], random_seed)
        
        # Initialize RL controllers
        if self.rl_enabled:
            # State dimension: 12 features
            state_dim = 12
            
            # PPO upper-level control (5 actions)
            action_dim = 5
            self.rl_global = PPOController(state_dim, action_dim, config['rl']['ppo'])
            
            # Actor-Critic lower-level control (8 parameters)
            param_dim = 8
            self.rl_param = ActorCriticController(state_dim, param_dim, config['rl']['actor_critic'])
            
            # Set parameter ranges (Paper Section III-C, L347)
            # 8 continuous params: [ω_min, ω_max] ∈ [0.1, 0.9], θ ∈ [0, 1],
            # σ ∈ ℝ+, η ∈ [0, 1], k_scale ∈ ℝ+, R_scale ∈ ℝ+, z_max ∈ ℝ+
            param_ranges = [
                (0.1, 0.9),   # omega_min ∈ [0.1, 0.9]  (paper order: ω_min)
                (0.1, 0.9),   # omega_max ∈ [0.1, 0.9]  (paper order: ω_max)
                (0.0, 1.0),   # theta ∈ [0, 1]          (paper order: θ)
                (0.05, 1.0),  # sigma ∈ ℝ+              (paper order: σ)
                (0.0, 1.0),   # eta ∈ [0, 1]            (paper order: η)
                (0.5, 2.0),   # k_scale ∈ ℝ+            (paper order: k_scale)
                (0.5, 2.0),   # R_scale ∈ ℝ+            (paper order: R_scale)
                (1.0, 50.0),  # z_max ∈ ℝ+              (paper order: z_max, absolute threshold)
            ]
            self.rl_param.set_param_ranges(param_ranges)
            
            # Multi-agent DQN
            self.ma_dqn = MultiAgentDQN(
                num_agents=config['ccca'].get('N_pop', config['ccca'].get('N', 40)),
                state_dim=config['rl']['ma_dqn'].get('state_dim', 12),  # paper: 12-dim state
                action_dim=6,
                config=config['rl']['ma_dqn']
            )
        
        # History tracking (with max size to prevent memory issues)
        self.fitness_history = []
        self.fe_history = []
        self.max_history_size = 10000  # Prevent unlimited growth
        self.diversity_history = []
        self.mean_fitness_history = []  # Paper Eq.10: f_bar(P), f_bar(P')
        self.strategy_history = []
        self.parameter_history = []
        # Paper Eq.(1): historical min/max fitness for normalization (excluding init outliers > 3σ)
        self.fitness_all_history = []  # all best fitness values for computing f_min^hist, f_max^hist
        
        # Advanced features initialization
        # Note: Knowledge graph is a CORE INNOVATION and should be enabled by default
        self.enable_kg = config.get('enable_knowledge_graph', True)
        self.enable_distill = config.get('enable_distillation', True)
        self.enable_landscape = config.get('enable_landscape_analysis', True)
        self.enable_ensemble = config.get('enable_ensemble', False)
        self.enable_transfer = config.get('enable_transfer', True)
        self.enable_prediction = config.get('enable_prediction', False)
        
        # Initialize knowledge graph
        if self.enable_kg:
            if knowledge_graph is not None:
                self.knowledge_graph = knowledge_graph
                print("  [INFO] Injected pre-trained Knowledge Graph.")
            else:
                self.knowledge_graph = EvolutionaryKnowledgeGraph(self.llm if self.llm_enabled else None)
        else:
            self.knowledge_graph = None
        
        # Initialize contrastive distillation
        if self.enable_distill:
            self.distiller = ContrastiveStrategyDistillation(self.llm if self.llm_enabled else None)
        else:
            self.distiller = None
        
        # Initialize landscape analyzer
        if self.enable_landscape:
            self.landscape_analyzer = AdaptiveLandscapeAnalyzer(dim, bounds)
        else:
            self.landscape_analyzer = None
        
        # Initialize multi-strategy ensemble
        if self.enable_ensemble:
            self.strategy_ensemble = MultiStrategyEnsemble()
        else:
            self.strategy_ensemble = None
        
        # Initialize cross-problem transfer
        if self.enable_transfer:
            self.knowledge_transfer = CrossProblemTransfer()
        else:
            self.knowledge_transfer = None
        
        # Initialize performance predictor
        if self.enable_prediction:
            self.performance_predictor = OnlinePerformancePredictor()
        else:
            self.performance_predictor = None
        
        # Diagnosis intervals (base values - actual calls controlled by smart logic)
        self.diagnosis_interval = config['llm'].get('diagnosis_interval', 50)  # Base interval
        self.strategy_interval = config['llm'].get('strategy_update_interval', 100)  # Base interval
        
        # ===== SMART DIAGNOSIS LOGIC (API-SAVING) =====
        # Only call LLM when truly necessary to save API costs
        self.smart_diagnosis_enabled = config['llm'].get('smart_diagnosis', True)
        self.last_diagnosis_iter = -100  # Track last diagnosis iteration
        self.last_best_fitness = float('inf')  # Track fitness for change detection
        self.stagnation_threshold = config['llm'].get('stagnation_threshold', 15)
        self.diversity_threshold = config['llm'].get('diversity_threshold', 0.1)
        self.milestone_ratios = [0.25, 0.50, 0.75, 0.90]  # Key milestones for diagnosis
        self.diagnosed_milestones = set()  # Track which milestones have been diagnosed
        
        # ===== HYBRID MODE: Prevent over-triggering =====
        # Maximum diagnosis calls per optimization run
        self.max_diagnosis_calls = config['llm'].get('max_diagnosis_calls', 20)
        self.diagnosis_call_count = 0
        # Minimum interval even when conditions are met
        self.min_diagnosis_interval = config['llm'].get('min_diagnosis_interval', 5)
        
        # ===== LOCAL OPTIMA ESCAPE MECHANISM =====
        # Track historical local optima to avoid repeated convergence
        self.local_optima_history = []  # List of (fitness_value, iteration) tuples
        self.local_optima_tolerance = 1e-4  # Tolerance for considering same local optimum
        self.last_escape_iter = -100  # Track when last escape was triggered
        self.escape_cooldown = 200  # Minimum iterations between escapes
        self.repeated_convergence_count = 0  # Count of repeated convergences to same optimum
        
        # Current strategy
        self.current_strategy = {
            'cooperation_weight': 0.5,
            'competition_weight': 0.5,
            'elimination_intensity': 1.0,
            'help_frequency_scale': 1.0
        }
        
        # ===== FEs COUNTER (Paper: fair comparison under same budget) =====
        self.fe_counter = 0
        self.max_fes = config.get('experiment', {}).get('max_fes', 50000)
        # Propagate the common FE budget into the executor so evaluations
        # performed inside EnhancedCCCA cannot overshoot the experiment cap.
        if hasattr(self, 'ccca'):
            self.ccca.max_fes = self.max_fes
        
        # Current macro-strategy index (for logging)
        self.current_macro_strategy = 0
        
    def _extract_state_features(self, iteration: int) -> np.ndarray:
        """
        Extract state features for RL controllers.
        
        Paper Reference: Section III-B, Eq.(1).
        s_t = [r_iter, tilde_f_best, CV_f, sigma_div, Delta_f_rate, n_stag,
               rho_sim, bar_omega, sigma_omega, tilde_N, tilde_f_med, R_f]
        
        Args:
            iteration: Current iteration number
            
        Returns:
            12-dimensional state vector matching paper specification
        """
        # Basic statistics
        iter_ratio = iteration / self.ccca.max_iter
        f_best = self.ccca.best_fitness
        f_worst = self.ccca.worst_fitness
        f_mean = np.mean(self.ccca.fitness)
        f_std = np.std(self.ccca.fitness)
        
        # Diversity (Paper: search-space-based, avg pairwise Euclidean / L_diag)
        diversity = compute_diversity(self.ccca.population, self.bounds)
        
        # Delta_f_rate: sliding window k = max(5, floor(0.01 * T_max))
        k = max(5, int(0.01 * self.ccca.max_iter))
        if len(self.fitness_history) > k:
            f_past = self.fitness_history[-k]
            f_curr = self.fitness_history[-1]
            denom = abs(f_past - f_worst)
            convergence_rate = (f_past - f_curr) / (denom + 1e-10) if denom > 1e-10 else 0.0
        else:
            convergence_rate = 0.0
        
        # n_stag: raw stagnation count (consecutive iterations without f_best improvement)
        stagnation_count = 0
        if len(self.fitness_history) > 1:
            for i in range(len(self.fitness_history) - 1, 0, -1):
                if abs(self.fitness_history[i] - self.fitness_history[i-1]) < 1e-8:
                    stagnation_count += 1
                else:
                    break
        
        # rho_sim: max cosine similarity with KG SAKR contexts (Paper Eq. state_vector)
        rho_sim = 0.0
        
        # Average learning ability
        omega_avg = np.mean(self.ccca.omega)
        omega_std = np.std(self.ccca.omega)
        
        # Historical min/max fitness for normalization (Paper: excluding init outliers > 3σ)
        if len(self.fitness_all_history) > 0:
            f_hist = np.array(self.fitness_all_history)
            if len(f_hist) > 1:
                f_mean_hist = np.mean(f_hist)
                f_std_hist = np.std(f_hist)
                # Exclude outliers beyond 3σ
                inlier_mask = np.abs(f_hist - f_mean_hist) <= 3.0 * f_std_hist
                if np.sum(inlier_mask) >= 2:
                    f_hist_inlier = f_hist[inlier_mask]
                    f_min_hist = np.min(f_hist_inlier)
                    f_max_hist = np.max(f_hist_inlier)
                else:
                    f_min_hist = np.min(f_hist)
                    f_max_hist = np.max(f_hist)
            else:
                f_min_hist = f_hist[0]
                f_max_hist = f_hist[0]
        else:
            f_min_hist = f_best
            f_max_hist = f_worst
        
        f_hist_range = abs(f_max_hist - f_min_hist)
        
        # tilde_f_best = (f_best - f_min^hist) / (f_max^hist - f_min^hist)
        tilde_f_best = (f_best - f_min_hist) / (f_hist_range + 1e-10) if f_hist_range > 1e-10 else 0.0
        
        # tilde_f_med: median fitness normalized by same historical range
        f_med = np.median(self.ccca.fitness)
        tilde_f_med = (f_med - f_min_hist) / (f_hist_range + 1e-10) if f_hist_range > 1e-10 else 0.0
        
        # CV_f = sigma_f / |mean_f|
        cv_f = f_std / (abs(f_mean) + 1e-10) if abs(f_mean) > 1e-10 else 0.0
        
        # tilde_N: effective population size normalized by initial N_max
        tilde_N = len(self.ccca.population) / max(1, self.ccca.N_init if hasattr(self.ccca, 'N_init') else self.ccca.N)
        
        # R_f = |tilde_f_best - tilde_f_med| / (tilde_f_med + 1e-8)
        R_f = abs(tilde_f_best - tilde_f_med) / (tilde_f_med + 1e-8)
        
        state = np.array([
            iter_ratio,                                # r_iter
            tilde_f_best,                             # tilde_f_best  
            cv_f,                                     # CV_f
            diversity,                                # sigma_div
            convergence_rate,                         # Delta_f_rate
            float(stagnation_count),                  # n_stag (raw count, per paper)
            rho_sim,                                  # rho_sim (KG cosine similarity)
            omega_avg,                                # bar_omega 
            omega_std,                                # sigma_omega
            tilde_N,                                  # tilde_N
            tilde_f_med,                              # tilde_f_med
            R_f                                       # R_f
        ])
        
        # Clean NaN/Inf values - critical for RL stability
        state = np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        state = np.clip(state, -10.0, 10.0)
        # This is an execution counter, not a neural-network normalization.
        # Clipping it to 10 made the configured threshold of 15 unreachable.
        state[5] = float(stagnation_count)
        if self.enable_kg and self.knowledge_graph is not None:
            state[6] = self.knowledge_graph.max_state_similarity(state)
        
        return state
    
    def _counted_evaluate(self, individual: np.ndarray) -> float:
        """
        Evaluate fitness with centralized FEs counting.
        All objective function calls MUST go through this method to ensure
        fair comparison under the same FEs budget.
        
        Args:
            individual: Solution vector
            
        Returns:
            Fitness value
        """
        if self.fe_counter >= self.max_fes:
            return float('inf')
        self.fe_counter += 1
        return self.objective_func(individual)

    def _add_fe_count(self, count: int) -> None:
        """Advance the integration counter without crossing the hard cap."""
        self.fe_counter = min(self.max_fes, self.fe_counter + max(0, int(count)))

    def _sync_ccca_fe_budget(self) -> None:
        """Give CCCA only the remaining share of the run-wide FE budget.

        ``EnhancedCCCA`` keeps its own evaluation counter, while the
        integration layer also evaluates candidates for macro-actions and
        the individual RL controller.  A fixed ``ccca.max_fes`` therefore
        lets CCCA consume the full cap and causes the outer counter to
        overshoot.  Translating the remaining global budget into CCCA's
        local absolute limit keeps both counters aligned.
        """
        remaining = max(0, int(self.max_fes - self.fe_counter))
        self.ccca.max_fes = int(self.ccca.n_evals + remaining)
    
    def _counted_evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate fitness for entire population with FEs counting.
        
        Args:
            population: Population matrix (N x dim)
            
        Returns:
            Fitness array (N,)
        """
        fitness = np.array([self._counted_evaluate(ind) for ind in population])
        return fitness
    
    def _rule_based_fallback_strategy(self, iter_ratio: float, stagnation: int, 
                                       diversity: float) -> int:
        """
        Rule-based fallback for macro-strategy selection when RL is disabled.
        Maps optimization phase to one of the 5 discrete macro-strategies.
        
        Args:
            iter_ratio: Current iteration ratio (0-1)
            stagnation: Number of stagnation iterations
            diversity: Population diversity metric
            
        Returns:
            Macro-strategy index (0-4)
        """
        # Restart if deeply stuck
        if stagnation > 30 and diversity < 0.01:
            return 4  # Restart
        
        # Diversification if diversity collapsed
        if diversity < 0.05 and stagnation > 15:
            return 2  # Diversification
        
        # Phase-based selection
        if iter_ratio < 0.3:
            return 0  # Exploration (early phase)
        elif iter_ratio < 0.7:
            # Middle: alternate between exploration and exploitation based on stagnation
            if stagnation > 10:
                return 2  # Diversification
            return 0 if diversity > 0.3 else 1  # Exploration if diverse, else Exploitation
        else:
            # Late phase: intensification or exploitation
            if stagnation > 10:
                return 2  # Diversification to escape
            return 3 if diversity < 0.1 else 1  # Intensification if converging, else Exploitation
    
    def _execute_macro_strategy_action(self, macro_strategy: int, iteration: int, 
                                        verbose: bool = False):
        """
        Execute special actions for Diversification and Restart macro-strategies.
        These strategies involve population-level operations beyond parameter tuning.
        
        Args:
            macro_strategy: Selected macro-strategy index (0-4)
            iteration: Current iteration
            verbose: Whether to print progress
        """
        strategy_params = MACRO_STRATEGY_PARAMS[macro_strategy]
        reinit_ratio = strategy_params.get('reinit_ratio', 0.0)
        
        if reinit_ratio <= 0:
            return  # No reinitialization needed for this strategy
        
        num_reinit = int(self.ccca.N * reinit_ratio)
        if num_reinit <= 0:
            return
        
        sorted_indices = np.argsort(self.ccca.fitness)
        reinit_indices = sorted_indices[self.ccca.N - num_reinit:]
        
        if macro_strategy == 4:  # Restart - opposite quadrant strategy
            best_idx = np.argmin(self.ccca.fitness)
            best_pos = self.ccca.population[best_idx].copy()
            center = (self.bounds[0] + self.bounds[1]) / 2
            
            for idx in reinit_indices:
                reflected = 2 * center - best_pos
                noise = np.random.uniform(-0.3, 0.3, self.dim) * (self.bounds[1] - self.bounds[0])
                new_pos = np.clip(reflected + noise, self.bounds[0], self.bounds[1])
                self.ccca.population[idx] = new_pos
                self.ccca.fitness[idx] = self._counted_evaluate(new_pos)
                self.ccca.omega[idx] = np.random.uniform(0.5, 0.9)
        else:  # Diversification - random reinitialization
            for idx in reinit_indices:
                new_pos = np.random.uniform(self.bounds[0], self.bounds[1], self.dim)
                self.ccca.population[idx] = new_pos
                self.ccca.fitness[idx] = self._counted_evaluate(new_pos)
                self.ccca.omega[idx] = np.random.uniform(0.1, 0.7)
        
        if verbose:
            strategy_name = MACRO_STRATEGIES[macro_strategy]
            print(f"  [{strategy_name.upper()}] Reinitialized {num_reinit}/{self.ccca.N} individuals")
    
    def _apply_strategy(self, strategy_adjustments: Dict, parameter_adjustments=None):
        """
        Apply strategy adjustments to CCCA parameters
        
        Args:
            strategy_adjustments: Strategy adjustment parameters dictionary
        """
        # Update current strategy
        self.current_strategy.update(strategy_adjustments)
        
        # Adjust CCCA parameters
        coop_weight = self.current_strategy['cooperation_weight']
        comp_weight = self.current_strategy['competition_weight']
        elim_intensity = self.current_strategy['elimination_intensity']
        help_scale = self.current_strategy['help_frequency_scale']
        
        # Adjust elimination intensity
        parameter_adjustments = parameter_adjustments or {}
        base_z = parameter_adjustments.get('z_max', self.config['ccca'].get('z_elimination', 10))
        self.ccca.z = max(1, int(round(base_z * elim_intensity)))
        
        # Adjust competition threshold (eta) based on help_frequency_scale
        # Higher help_scale → more cooperative → lower competition threshold
        base_eta = parameter_adjustments.get('eta', self.config['ccca'].get('eta', 0.8))
        self.ccca.eta = np.clip(base_eta / help_scale, 0.3, 1.0)

    def _diagnosis_trigger(self, iteration: int, state: np.ndarray):
        """Evaluate raw runtime counters; consume a milestone only on acceptance."""
        if not self.llm_enabled or iteration <= 0:
            return False, ""
        if not self.smart_diagnosis_enabled:
            return iteration % self.diagnosis_interval == 0, "interval"
        if iteration - self.last_diagnosis_iter < self.min_diagnosis_interval:
            return False, "cooldown"
        if self.diagnosis_call_count >= self.max_diagnosis_calls:
            return False, "diagnosis_cap"
        stagnation, diversity, progress = int(state[5]), float(state[3]), float(state[0])
        reason = ""
        if stagnation >= self.stagnation_threshold:
            reason = f"stagnation={stagnation}>={self.stagnation_threshold}"
        elif diversity < self.diversity_threshold:
            reason = f"diversity={diversity:.3f}<{self.diversity_threshold}"
        milestone = next((m for m in self.milestone_ratios
                          if m not in self.diagnosed_milestones and progress >= m), None)
        if milestone is not None:
            reason = f"milestone={int(milestone*100)}%"
        if np.isfinite(self.last_best_fitness):
            gain = (self.last_best_fitness - self.ccca.best_fitness) / (abs(self.last_best_fitness) + 1e-10)
            if gain > 0.1:
                reason = f"improvement={gain:.1%}"
        if reason and milestone is not None:
            self.diagnosed_milestones.add(milestone)
        return bool(reason), reason
    
    def _execute_ma_dqn_action(self, agent_idx: int, action: int) -> np.ndarray:
        """
        Execute MA-DQN selected action for individual cooperation
        
        Args:
            agent_idx: Index of the agent
            action: Action index from MA-DQN (paper Section III-C)
                0: aggressive exploration - Learn from best elite with high mutation
                1: conservative refinement - Learn from random elite (local search)
                2: cooperative helping - Get help from multiple elites (information sharing)
                3: competitive challenging - Local search (direct competition)
                4: idle observation - Learn from global best (monitoring)
                5: forced elimination - Random exploration (removal trigger)
        
        Returns:
            New individual position after executing action
        """
        x_i = self.ccca.population[agent_idx].copy()
        omega = self.ccca.omega[agent_idx]
        sorted_indices = np.argsort(self.ccca.fitness)
        
        try:
            if action == 0:  # learn_from_best
                # Learn from the best individual
                best_idx = sorted_indices[0]
                if best_idx != agent_idx:
                    direction = self.ccca.population[best_idx] - x_i
                    new_x = x_i + omega * np.random.rand() * direction
                else:
                    new_x = x_i
                    
            elif action == 1:  # learn_from_random
                # Learn from a random elite (top 30%)
                elite_size = max(2, int(0.3 * self.ccca.N))
                elite_indices = sorted_indices[:elite_size]
                random_elite = np.random.choice(elite_indices)
                if random_elite != agent_idx:
                    direction = self.ccca.population[random_elite] - x_i
                    new_x = x_i + omega * np.random.rand() * direction
                else:
                    new_x = x_i
                    
            elif action == 2:  # multi_to_one_help
                # Get help from multiple elites (average direction)
                elite_size = max(3, int(0.2 * self.ccca.N))
                elite_indices = sorted_indices[:elite_size]
                elite_center = np.mean(self.ccca.population[elite_indices], axis=0)
                direction = elite_center - x_i
                new_x = x_i + omega * np.random.rand() * direction
                
            elif action == 3:  # local_search
                # Small perturbation around current position
                perturbation = np.random.normal(0, 0.1, self.dim)
                search_range = (self.bounds[1] - self.bounds[0]) * 0.05
                new_x = x_i + perturbation * search_range
                
            elif action == 4:  # learn_from_global
                # Learn from global best
                direction = self.ccca.best_position - x_i
                new_x = x_i + omega * np.random.rand() * direction
                
            elif action == 5:  # exploration
                # Random exploration in search space
                range_scale = 0.2 * (self.bounds[1] - self.bounds[0])
                new_x = x_i + np.random.uniform(-range_scale, range_scale, self.dim)
                
            else:
                new_x = x_i
            
            # Clip to bounds
            new_x = np.clip(new_x, self.bounds[0], self.bounds[1])
            return new_x
            
        except Exception:
            return None
    
    # GA operators (_sbx_crossover, _polynomial_mutation, _ga_hybrid_phase)
    # are inherited from GAOperatorsMixin in core/ga_operators.py
    
    def optimize(self, verbose: bool = True) -> Tuple[np.ndarray, float, Dict]:
        """
        Execute the integrated SLIM-SACCCA optimization process.
        
        Implements Algorithm 1 from the paper:
            for t = 1 to T_max:
                s_t ← EncodeState(P, f_best, t/T_max)
                if TriggerCondition(s_t): G_llm ← LLMDiagnose(s_t, KGQuery(K, s_t))
                a_macro ← π_PPO(s_t, G_llm)           # Discrete macro-strategy
                θ_params ← π_AC(s_t, a_macro)          # Continuous parameter tuning
                a_indiv ← Q_DQN(s_t)                   # Individual coordination
                P' ← SACCCAStep(P, θ_params, a_macro, a_indiv)
                r_t ← ComputeReward(P, P', f_best)
                UpdateRL(π_PPO, π_AC, Q_DQN, s_t, a, r_t)
        
        Args:
            verbose: Whether to display progress information
            
        Returns:
            best_position: Optimal solution position
            best_fitness: Best fitness value achieved
            history: Optimization history dictionary
        """
        # Initialize CCCA
        self.ccca.initialize()
        self.fe_counter = self.ccca.N  # Count initial population evaluations
        
        if verbose:
            print(f"\nStarting SLIM-SACCCA Optimization")
            print(f"  Dim: {self.dim}, Pop: {self.ccca.N}, Iter: {self.ccca.max_iter}, MaxFEs: {self.max_fes}")
        
        # Initialize diagnosis for LLM strategy generation
        diagnosis = None
        
        for iteration in range(self.ccca.max_iter):
            # ===== FEs BUDGET CHECK =====
            if self.fe_counter >= self.max_fes:
                if verbose:
                    print(f"\n[FEs Budget] Exhausted at iteration {iteration} ({self.fe_counter}/{self.max_fes} FEs)")
                break
            
            # ============ Step 1: s_t ← EncodeState(P, f_best, t/T_max) ============
            state = self._extract_state_features(iteration)
            
            # Extract metrics from state vector (Paper: state[3]=sigma_div, state[5]=n_stag, state[0]=r_iter)
            diversity = state[3]  # sigma_div from state vector
            stagnation = int(state[5])  # n_stag: raw stagnation count from state vector
            iter_ratio = state[0]  # r_iter from state vector
            
            # Track fitness_all_history for historical normalization (Paper Eq.1)
            self.fitness_all_history.append(self.ccca.best_fitness)
            if len(self.fitness_all_history) > self.max_history_size:
                self.fitness_all_history = self.fitness_all_history[-self.max_history_size:]
            
            # ============ Step 2: TriggerCondition → LLMDiagnose ============
            should_diagnose, diagnosis_reason = self._diagnosis_trigger(iteration, state)
            
            # Execute LLM diagnosis when triggered
            if should_diagnose:
                self.last_diagnosis_iter = iteration
                self.last_best_fitness = self.ccca.best_fitness
                self.diagnosis_call_count += 1
                
                # I_kg ← KGQuery(K, s_t)
                kg_context = None
                if self.enable_kg and self.knowledge_graph:
                    current_state = {
                        'phase': 'exploration' if iteration < self.ccca.max_iter * 0.5 else 'exploitation',
                        'diversity': diversity,
                        'urgency': 'critical' if stagnation > 15 else ('attention' if stagnation > 5 else 'normal'),
                        'stagnation': stagnation,
                        'state_vector': state.tolist(),
                    }
                    kg_context = self.knowledge_graph.get_context_for_llm(current_state)

                landscape_context = None
                if self.enable_landscape and self.landscape_analyzer and self.max_fes - self.fe_counter >= 3:
                    best_idx = np.argmin(self.ccca.fitness)
                    landscape_info = self.landscape_analyzer.analyze_local_landscape(
                        self.ccca.population[best_idx],
                        self._counted_evaluate,
                        sample_size=min(20, self.max_fes - self.fe_counter - 1)
                    )
                    landscape_context = {
                        'ruggedness': landscape_info.get('ruggedness', 0),
                        'is_local_optimum': landscape_info.get('is_local_optimum', False),
                        'modality_score': landscape_info.get('modality_score', 0)
                    }
                
                # G_llm ← LLMDiagnose(s_t, I_kg)
                diagnosis = self.llm.diagnose_state(
                    self.ccca.population, self.ccca.fitness,
                    iteration, self.ccca.max_iter,
                    self.ccca.best_fitness, diversity, stagnation,
                    kg_context=kg_context,
                    landscape_context=landscape_context,
                    global_optimum=self.global_optimum
                )
                
                # Set LLM guidance on PPO (Algorithm 1: G_llm influences π_PPO)
                if self.rl_enabled:
                    self.rl_global.set_llm_guidance(diagnosis)
                
                if verbose:
                    print(f"\n[Iter {iteration}] LLM Diagnosis (reason: {diagnosis_reason})")
                    print(f"  Diagnosis: {diagnosis['diagnosis']}")
                    print(f"  Phase: {diagnosis['phase']}, Urgency: {diagnosis['urgency']}")
                
                # Early Stopping Check
                if diagnosis.get('trend') == 'optimal' or diagnosis.get('phase') == 'converged':
                    if self.global_optimum is not None:
                        relative_error = abs(self.ccca.best_fitness - self.global_optimum) / (abs(self.global_optimum) + 1e-10)
                        if relative_error < 0.001:
                            if verbose:
                                print(f"\n[Early Stop] Global optimum reached at iteration {iteration}")
                                print(f"  Best fitness: {self.ccca.best_fitness:.6e}, Global optimum: {self.global_optimum}")
                            break
            
            # ============ Step 3: a_macro ← π_PPO(s_t, G_llm) ============
            # PPO selects discrete macro-strategy (paper: 5 strategies)
            if self.rl_enabled:
                macro_strategy = self.rl_global.select_action(state)
            else:
                macro_strategy = self._rule_based_fallback_strategy(iter_ratio, stagnation, diversity)
            
            self.current_macro_strategy = macro_strategy
            
            # Get base parameters from selected macro-strategy
            strategy_adjustments = {
                k: v for k, v in MACRO_STRATEGY_PARAMS[macro_strategy].items()
                if k in ('cooperation_weight', 'competition_weight', 
                         'elimination_intensity', 'help_frequency_scale')
            }
            
            # LLM Strategy Generation (supplements PPO with semantic guidance)
            if self.llm_enabled and iteration % self.strategy_interval == 0 and iteration > 0 and diagnosis is not None:
                llm_strategy = self.llm.generate_strategy(diagnosis, self.current_strategy)
                llm_adjustments = llm_strategy.get('parameter_adjustments', {})
                # Blend macro-strategy base with LLM fine-tuning (60/40 split)
                for key in strategy_adjustments:
                    if key in llm_adjustments:
                        strategy_adjustments[key] = (strategy_adjustments[key] * 0.6 + 
                                                    llm_adjustments[key] * 0.4)
                if verbose:
                    print(f"  LLM Strategy: {llm_strategy['strategy']}")
            
            # ============ Step 4: θ_params ← π_AC(s_t, a_macro) ============
            # Paper Section III-C: AC outputs 8 continuous parameters
            param_adjustments = {}
            if self.rl_enabled:
                param_adjustments = self.rl_param.adjust_parameters(state)
                if 'theta' in param_adjustments:
                    self.ccca.theta = param_adjustments['theta']
                if 'sigma' in param_adjustments:
                    self.ccca.sigma = param_adjustments['sigma']
                if 'eta' in param_adjustments:
                    self.ccca.eta = param_adjustments['eta']
                if 'omega_min' in param_adjustments and 'omega_max' in param_adjustments:
                    o_min = param_adjustments['omega_min']
                    o_max = param_adjustments['omega_max']
                    if o_min < o_max:
                        self.ccca.omega_range = (o_min, o_max)
                if 'R_scale' in param_adjustments:
                    base_R = self.config['ccca'].get('R_helpers', 5)
                    self.ccca.R = max(1, int(base_R * param_adjustments['R_scale']))
                if 'k_scale' in param_adjustments:
                    base_k = self.original_config.get('k_help', 20)
                    self.ccca.k = max(1, int(round(base_k * param_adjustments['k_scale'])))
                if 'z_max' in param_adjustments:
                    # Paper: z_max is an absolute restart threshold (in # of stagnant iterations)
                    self.ccca.z = max(1, int(round(param_adjustments['z_max'])))
            
            # Apply strategy adjustments to CCCA
            if strategy_adjustments:
                self._apply_strategy(strategy_adjustments, param_adjustments)
            
            # ============ Step 5: Execute macro-strategy special actions ============
            # Diversification and Restart require population-level operations
            if macro_strategy in (2, 4):
                self._execute_macro_strategy_action(macro_strategy, iteration, verbose)
            
            # ============ Step 6: P' ← SACCCAStep(P, θ_params, a_macro, a_indiv) ============
            # Paper: SACCCA Executor four-phase step (self-learning, cooperative, competition, elimination/restart)
            strategy_params = MACRO_STRATEGY_PARAMS[macro_strategy]
            F_bias = strategy_params.get('F_bias', 0.0)
            CR_bias = strategy_params.get('CR_bias', 0.0)
            coop_w = strategy_adjustments.get('cooperation_weight', 0.5)
            comp_w = strategy_adjustments.get('competition_weight', 0.5)
            
            if hasattr(self.ccca, 'saccca_step'):
                # Unified SACCCA step (EnhancedCCCA)
                # fe_callback handles centralized FEs counting internally;
                # return value is informational only, not added to fe_counter
                self._sync_ccca_fe_budget()
                self.ccca.saccca_step(
                    iteration, F_bias=F_bias, CR_bias=CR_bias,
                    coop_w=coop_w, comp_w=comp_w,
                    fe_callback=self._add_fe_count
                )
            else:
                # Fallback: manual phase execution for Base CCCA
                self._sync_ccca_fe_budget()
                new_population = self.ccca.self_learning()
                new_fitness = self._counted_evaluate_population(new_population)
                improved = new_fitness < self.ccca.fitness
                self.ccca.population[improved] = new_population[improved]
                self.ccca.fitness[improved] = new_fitness[improved]
                if self.fe_counter >= self.max_fes:
                    break
                _n_before = self.ccca.n_evals
                self.ccca.cooperation_phase(iteration)
                self.fe_counter += self.ccca.n_evals - _n_before
                _n_before = self.ccca.n_evals
                self.ccca.competition_phase()
                self.fe_counter += self.ccca.n_evals - _n_before
                if iteration > 0 and iteration % max(1, self.ccca.max_iter // 10) == 0:
                    _n_before = self.ccca.n_evals
                    self.ccca.elimination_phase()
                    self.fe_counter += self.ccca.n_evals - _n_before
                self.ccca.update_learning_ability(iteration)
                current_best_idx = np.argmin(self.ccca.fitness)
                if self.ccca.fitness[current_best_idx] < self.ccca.best_fitness:
                    self.ccca.best_fitness = self.ccca.fitness[current_best_idx]
                    self.ccca.best_position = self.ccca.population[current_best_idx].copy()
                self.ccca.worst_fitness = np.max(self.ccca.fitness)
            
            # ============ Step 7: a_indiv ← Q_DQN(s_t) — MA-DQN Individual Coordination ============
            if self.rl_enabled and hasattr(self, 'ma_dqn') and iteration > 0:
                ma_dqn_interval = 10
                if iteration % ma_dqn_interval == 0:
                    for i in range(min(self.ccca.N, self.ma_dqn.num_agents)):
                        if self.fe_counter >= self.max_fes:
                            break
                        agent_state = self.ma_dqn.get_agent_state(
                            i, self.ccca.population, self.ccca.fitness, self.ccca.omega
                        )
                        action = self.ma_dqn.select_action(i, agent_state, explore=True)
                        old_fitness = self.ccca.fitness[i]
                        new_individual = self._execute_ma_dqn_action(i, action)
                        if new_individual is not None:
                            new_fitness = self._counted_evaluate(new_individual)
                            if new_fitness < old_fitness:
                                self.ccca.population[i] = new_individual
                                self.ccca.fitness[i] = new_fitness
                            reward = self.ma_dqn.compute_cooperation_reward(
                                i, action, old_fitness, new_fitness
                            )
                            next_state = self.ma_dqn.get_agent_state(
                                i, self.ccca.population, self.ccca.fitness, self.ccca.omega
                            )
                            self.ma_dqn.store_transition(
                                i, agent_state, action, reward, next_state, False
                            )
                    if iteration % (ma_dqn_interval * 5) == 0:
                        self.ma_dqn.update_all()
            
            # Note: SBX + Polynomial Mutation is now integrated into
            # EnhancedCCCA.saccca_step() as Phase 5 (Paper Section III-D)
            
            # ============ Step 8: r_t ← ComputeReward; UpdateRL ============
            # Paper Eq.(10), L262-264:
            # r_t = α_r * (f_best^old - f_best^new) / (|f_best^old| + ε)
            #     + β_r * (f_bar(P') - f_bar(P))_+ / |f_bar(P)|
            #     - γ_r * 1[stagnation]
            # with α_r=1.0, β_r=0.3, γ_r=0.05, ε=1e-8
            if self.rl_enabled:
                # α_r * (f_best^old - f_best^new) / (|f_best^old| + ε)
                if len(self.fitness_history) > 0:
                    f_best_old = self.fitness_history[-1]
                    f_best_new = self.ccca.best_fitness
                    alpha_r = 1.0
                    eps_r = 1e-8
                    term1 = alpha_r * (f_best_old - f_best_new) / (abs(f_best_old) + eps_r)
                else:
                    term1 = 0.0

                # β_r * (f_bar(P') - f_bar(P))_+ / |f_bar(P)|.
                # For minimization, a positive value means temporary
                # population-level degradation; it is an exploration bonus,
                # not an average-fitness improvement.
                f_mean_new = float(np.mean(self.ccca.fitness))
                if len(self.mean_fitness_history) > 0:
                    f_mean_old = self.mean_fitness_history[-1]
                    f_mean_exploration = max(0.0, f_mean_new - f_mean_old)
                    denom = abs(f_mean_old) + 1e-12
                    beta_r = 0.3
                    term2 = beta_r * f_mean_exploration / denom
                else:
                    term2 = 0.0

                # γ_r * 1[stagnation]  (stagnation indicator from n_stag in state)
                n_stag = float(state[5])  # paper position [5]
                gamma_r = 0.05
                stag_threshold = float(self.stagnation_threshold)
                term3 = gamma_r * (1.0 if n_stag >= stag_threshold else 0.0)

                reward = term1 + term2 - term3

                self.rl_global.store_reward(reward)
                self.rl_param.store_reward(reward)
                
                # Policy gradient updates every 10 iterations (paper: Section III-C)
                if iteration % 10 == 0 and iteration > 0:
                    try:
                        states_len = len(self.rl_global.buffer['states'])
                        rewards_len = len(self.rl_global.buffer['rewards'])
                        values_len = len(self.rl_global.buffer['values'])
                        
                        if states_len >= self.rl_global.batch_size and \
                           states_len == rewards_len == values_len:
                            self.rl_global.update()
                    except Exception as e:
                        if verbose:
                            print(f"  [PPO Update Warning] {e}")
                    
                    try:
                        if len(self.rl_param.buffer['states']) >= 2:
                            self.rl_param.update()
                    except Exception as e:
                        if verbose:
                            print(f"  [AC Update Warning] {e}")
            
            # ============ Step 9: KGUpdate if significant change ============
            self.fitness_history.append(self.ccca.best_fitness)
            self.fe_history.append(int(self.fe_counter))
            self.mean_fitness_history.append(float(np.mean(self.ccca.fitness)))
            diversity = compute_diversity(self.ccca.population, self.bounds)
            self.diversity_history.append(diversity)
            strategy_record = self.current_strategy.copy()
            strategy_record['macro_strategy'] = macro_strategy
            strategy_record['macro_strategy_name'] = MACRO_STRATEGIES[macro_strategy]
            self.strategy_history.append(strategy_record)
            
            # Algorithm 1, Lines 13-15: if SignificantChange(r_t): KGUpdate(K, s_t, a, r_t)
            if self.enable_kg and self.knowledge_graph and iteration > 0:
                fitness_improvement = self.fitness_history[-2] - self.fitness_history[-1] if len(self.fitness_history) > 1 else 0
                # Significant change: improvement > 0.1% of current best or diversity shift > 5%
                significant = (fitness_improvement > abs(self.ccca.best_fitness) * 0.001) or \
                              (len(self.diversity_history) > 1 and 
                               abs(self.diversity_history[-1] - self.diversity_history[-2]) > 0.05)
                if significant:
                    self.knowledge_graph.add_optimization_trajectory({
                        'state': {
                            'phase': MACRO_STRATEGIES[macro_strategy],
                            'diversity': diversity,
                            'urgency': 'attention' if stagnation > 5 else 'normal',
                            'stagnation': stagnation,
                            # Paper SAKR: store full 12D state vector for cosine similarity retrieval
                            'iter_ratio': float(state[0]),
                            'tilde_f_best': float(state[1]),
                            'cv_f': float(state[2]),
                            'sigma_div': float(state[3]),
                            'delta_f_rate': float(state[4]),
                            'n_stag': float(state[5]),
                            'rho_sim': float(state[6]),
                            'omega_avg': float(state[7]),
                            'omega_std': float(state[8]),
                            'tilde_N': float(state[9]),
                            'tilde_f_med': float(state[10]),
                            'R_f': float(state[11]),
                        },
                        'action': strategy_record,
                        'outcome': {'fitness_improvement': fitness_improvement},
                        'context': {'iteration': iteration, 'fe_counter': self.fe_counter}
                    })
            
            # Truncate history if too long
            if len(self.fitness_history) > self.max_history_size:
                self.fitness_history = self.fitness_history[-self.max_history_size:]
                self.fe_history = self.fe_history[-self.max_history_size:]
                self.mean_fitness_history = self.mean_fitness_history[-self.max_history_size:]
                self.diversity_history = self.diversity_history[-self.max_history_size:]
                self.strategy_history = self.strategy_history[-self.max_history_size:]
            
            # Record strategy outcomes for LLM learning
            if self.llm_enabled and iteration > 0:
                outcome = {
                    'fitness_improvement': self.fitness_history[-2] - self.fitness_history[-1] if len(self.fitness_history) > 1 else 0,
                    'diversity': diversity,
                    'context': {
                        'phase': MACRO_STRATEGIES[macro_strategy],
                        'iteration': iteration
                    }
                }
                self.llm.record_strategy_outcome(self.current_strategy, outcome)
            
            # Display progress
            if verbose and iteration % 100 == 0:
                strategy_name = MACRO_STRATEGIES[macro_strategy]
                print(f"Iter {iteration}: Best = {self.ccca.best_fitness:.6e}, "
                      f"Diversity = {diversity:.4f}, Strategy = {strategy_name}, "
                      f"FEs = {self.fe_counter}/{self.max_fes}")
            
            # Early Stopping (Independent Check)
            if iteration > 0 and iteration % 50 == 0 and self.global_optimum is not None:
                relative_error = abs(self.ccca.best_fitness - self.global_optimum) / (abs(self.global_optimum) + 1e-10)
                if relative_error < 0.001:
                    if len(self.fitness_history) >= 50:
                        recent_improvement = abs(self.fitness_history[-50] - self.ccca.best_fitness)
                        if recent_improvement < 1e-8:
                            if verbose:
                                print(f"\n[Early Stop] Converged to global optimum at iteration {iteration}")
                                print(f"  Best: {self.ccca.best_fitness:.6e}, Optimum: {self.global_optimum}, "
                                      f"Error: {relative_error*100:.4f}%, FEs: {self.fe_counter}")
                            break
        
        # ============ Generate Final Report (Decision Point 4 - Enhanced) ============
        if self.llm_enabled:
            report = self.llm.generate_report(
                self.ccca.best_fitness,
                self.fitness_history,
                self.strategy_history,
                self.ccca.max_iter
            )
            if verbose:
                print(report)
        
        # Return results
        history = {
            'fitness_history': self.fitness_history,
            'fe_history': self.fe_history,
            'diversity_history': self.diversity_history,
            'strategy_history': self.strategy_history,
            'steps': []  # Detailed trajectory for knowledge graph
        }
        # Per-run provenance used by the release archive.  The usage block
        # contains counts and hashes only; prompts and responses are never
        # serialized into experiment artifacts.
        history['llm_usage'] = self.llm.get_usage_statistics()
        
        # Construct detailed trajectory (for knowledge graph)
        for i in range(len(self.fitness_history)):
            if i < len(self.diversity_history) and i < len(self.strategy_history):
                step = {
                    'iteration': i,
                    'fitness': self.fitness_history[i],
                    'diversity': self.diversity_history[i],
                    'strategy': self.strategy_history[i],
                    'fitness_improvement': self.fitness_history[i-1] - self.fitness_history[i] if i > 0 else 0
                }
                history['steps'].append(step)
        
        # ============ Algorithm 1, Line 18: R_rules ← CLSD(H); KGStore(K, R_rules) ============
        if self.distiller is not None and len(history['steps']) > 0:
            # Classify overall run as successful or failed
            run_data = {
                'trajectory': self.fitness_history,
                'key_decisions': self.strategy_history,
                'final_result': {
                    'fitness': self.ccca.best_fitness,
                    'fitness_improvement': (self.fitness_history[0] - self.ccca.best_fitness) 
                                           if self.fitness_history else 0
                },
                'problem_features': {'dimension': self.dim, 'bounds': self.bounds}
            }
            
            # Auto-classify based on improvement ratio
            initial_fitness = self.fitness_history[0] if self.fitness_history else self.ccca.best_fitness
            improvement_ratio = (initial_fitness - self.ccca.best_fitness) / (abs(initial_fitness) + 1e-10)
            is_successful = improvement_ratio > self.distiller.tau_success
            
            self.distiller.add_run_case(run_data, is_successful=is_successful)
            
            # Distill rules if enough cases accumulated
            if len(self.distiller.successful_runs) >= 1 and len(self.distiller.failed_runs) >= 1:
                distilled_rules = self.distiller.distill_from_experience(
                    num_pairs=min(3, len(self.distiller.successful_runs))
                )
                
                # Store distilled rules in knowledge graph
                if self.enable_kg and self.knowledge_graph and distilled_rules:
                    for rule in distilled_rules:
                        self.knowledge_graph.add_optimization_trajectory({
                            'state': {'phase': 'distilled_rule', 'diversity': 0, 
                                      'urgency': 'normal', 'stagnation': 0},
                            'action': {'rule_condition': rule.get('condition', ''),
                                       'rule_action': rule.get('action', '')},
                            'outcome': {'confidence': rule.get('confidence', 0),
                                        'effectiveness': rule.get('validated_effectiveness', 0)},
                            'context': {'source': 'clsd', 'iteration': len(self.fitness_history)}
                        })
                
                if verbose and distilled_rules:
                    print(f"\n[CLSD] Distilled {len(distilled_rules)} rules from optimization history")
        
        return self.ccca.best_position, self.ccca.best_fitness, history


if __name__ == "__main__":
    # Test integration framework
    import yaml
    from utils.benchmark_functions import get_function
    
    # Load configuration
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                               'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Test function
    func = get_function('sphere', 30)
    
    # Create optimizer
    optimizer = LLMRLCCCAOptimizer(func, 30, func.bounds, config)
    
    # Run optimization
    best_pos, best_fit, history = optimizer.optimize(verbose=True)
    
    print(f"\n=== Final Results ===")
    print(f"Best Fitness: {best_fit:.6e}")
    if 'diversity_history' in history and history['diversity_history']:
        print(f"Final Diversity: {history['diversity_history'][-1]:.4f}")
