"""
Unified Experiment Runner for Plan B (Refactored)
==================================================

This script has been refactored to use the new modular SLIM-SACCCA framework.
It coordinates the execution of benchmark suites by:
1. Loading a master configuration.
2. Instantiating problems using a dedicated factory.
3. Running trials for different algorithms, including the integrated LLMRLCCCAOptimizer.
4. Aggregating and printing results.
"""

import numpy as np
import sys
import copy
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to sys.path to allow for absolute imports from the new package
# This makes the script runnable from the project root directory.
sys.path.insert(0, str(Path(__file__).parent.parent))

# Imports from project modules
from core.integration import LLMRLCCCAOptimizer
from core.knowledge_graph_memory import EvolutionaryKnowledgeGraph as KnowledgeGraphMemory
from utils.benchmark_functions import get_function
import logging
import random

def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        # Cover CUDA RNGs too — GPU runs (RTX 5070 in our setup) need this
        # for full reproducibility; without it, cpu/gpu results can diverge.
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def setup_logger(name):
    """Create a simple logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

# Keep AlgorithmFactory for running baseline algorithms
from experiments.algorithm_registry import AlgorithmFactory
from utils.result_manager import ExperimentResultManager, RunResult

logger = setup_logger(__name__)

def _create_problem_instance(problem_suite: str, scale_config: Dict[str, Any], config: Dict[str, Any]):
    """
    Create a problem instance based on suite name and scale config.
    
    For CEC suites: constructs 'cec2020_f1' style name and calls get_function.
    For UAV/WSN: creates application-specific problem objects.
    For trap/other: creates simple benchmark function objects.
    
    Returns:
        (objective_func, dim, bounds, problem) tuple
    """
    dim = scale_config['dim']
    
    if 'cec' in problem_suite:
        # CEC benchmark: scale_config['name'] is like 'F1', 'F2', etc.
        func_num = scale_config['name']  # e.g. 'F1'
        func_name = f"{problem_suite}_{func_num.lower()}"  # e.g. 'cec2020_f1'
        problem = get_function(func_name, dim)
        objective_func = problem  # BenchmarkFunction is callable
        bounds = problem.bounds
        return objective_func, dim, bounds, problem
    
    elif problem_suite == 'uav':
        # Multi-UAV Task Assignment
        from uav.uav_model import UAVSwarm
        from uav.task_environment import TaskEnvironment
        from uav.uav_optimizer import UAVTaskAssignmentProblem
        
        num_uavs = scale_config.get('uavs', 5)
        num_targets = scale_config.get('targets', 20)
        area = scale_config.get('area', [1000, 1000])
        
        swarm = UAVSwarm(num_uavs=num_uavs)
        env = TaskEnvironment(
            area_size=tuple(area),
            num_targets=num_targets
        )
        problem = UAVTaskAssignmentProblem(swarm, env)
        objective_func = problem.evaluate
        bounds = problem.bounds
        dim = problem.dim
        return objective_func, dim, bounds, problem
    
    elif problem_suite == 'wsn':
        # WSN Deployment (Paper Section V-C, with high-risk zones)
        from wsn.wsn_optimizer import ForestFireWSNOptimizer
        
        num_nodes = scale_config.get('nodes', 30)
        sensing_r = scale_config.get('sensing_r', 50)
        comm_r = scale_config.get('comm_r', 100)
        area = scale_config.get('area', [1000, 1000])
        
        # Extract high-risk zones from suite-level config (paper: Zone A & B)
        suite_cfg = config.get('problems', {}).get('wsn', {})
        raw_zones = suite_cfg.get('high_risk_zones', [
            {'x': 200, 'y': 200, 'radius': 120, 'priority': 'high'},
            {'x': 800, 'y': 800, 'radius': 100, 'priority': 'high'},
        ])
        fire_risk_zones = [
            {'x': z['x'], 'y': z['y'], 'radius': z['radius'],
             'priority': z.get('priority', 'high')}
            for z in raw_zones
        ]
        
        forest_area = {'width': area[0], 'height': area[1],
                       'terrain': 'mountainous', 'vegetation': 'dense'}
        wsn_config = {
            'num_nodes': num_nodes,
            'sensing_range': sensing_r,
            'communication_range': comm_r,
            'sampling': {'seed': config.get('experiment', {}).get('random_seed') or 42,
                         'coverage_points': 500, 'risk_points_per_zone': 50},
            'optimization': {
                'max_iterations': config.get('experiment', {}).get('max_iter', 500),
                'population_size': config.get('experiment', {}).get('pop_size', 100)
            }
        }
        
        wsn_opt = ForestFireWSNOptimizer(
            forest_area=forest_area,
            fire_risk_zones=fire_risk_zones,
            config=wsn_config
        )
        objective_func = wsn_opt.enhanced_objective_function
        dim = num_nodes * 2
        bounds = (0, max(area[0], area[1]))
        return objective_func, dim, bounds, wsn_opt
    
    elif problem_suite == 'trap':
        # Deceptive trap function
        a = scale_config.get('a', 5.0)
        b = scale_config.get('b', 4.8)
        z = scale_config.get('z', 4.0)
        
        class TrapFunction:
            def __init__(self, dim, a, b, z):
                self.dim = dim
                self.name = 'DeceptiveTrap'
                self.bounds = (0.0, 1.0)
                self.global_optimum = 0.0
                self.a, self.b, self.z = a, b, z
            def __call__(self, x):
                total = 0.0
                for xi in x:
                    if xi <= self.z / self.dim:
                        total += self.a * (1 - xi * self.dim / self.z)
                    else:
                        total += self.b * (xi * self.dim - self.z) / (self.dim - self.z)
                return -total  # Minimize (negate for maximization trap)
        
        problem = TrapFunction(dim, a, b, z)
        return problem, dim, problem.bounds, problem
    
    else:
        # Generic benchmark function (sphere_ablation, etc.)
        problem = get_function('sphere', dim)
        return problem, dim, problem.bounds, problem


def run_single_trial(
    alg_name: str,
    problem_suite: str,
    scale_config: Dict[str, Any],
    run_id: int,
    config: Dict[str, Any],
    knowledge_graph: Optional[KnowledgeGraphMemory] = None
) -> Dict[str, Any]:
    """Runs a single trial of a given algorithm on a given problem."""
    import time
    
    # Ensure reproducibility for each trial
    trial_seed = (config['experiment'].get('seed') or config['experiment'].get('random_seed') or 42) + run_id * 100
    config = copy.deepcopy(config)
    config['experiment']['random_seed'] = trial_seed
    set_seed(trial_seed)

    # Get problem instance from the factory
    objective_func, dim, bounds, problem = _create_problem_instance(problem_suite, scale_config, config)
    set_seed(trial_seed)
    objective_spec = {
        'problem_suite': problem_suite, 'dimension': dim, 'bounds': list(bounds),
        'instance_seed': trial_seed, 'optimization_seed': trial_seed,
        'version': 'eswa-alignment-v2', 'scale_config': copy.deepcopy(scale_config),
    }
    if hasattr(problem, 'objective_specification'):
        objective_spec.update(problem.objective_specification())
    elif problem_suite == 'uav':
        objective_spec.update({
            'version': 'uav-assignment-v2', 'weights': dict(problem.weights),
            'targets': [{'position': t.position.tolist(), 'priority': float(t.priority.value)}
                        for t in problem.environment.targets],
        })

    # Record start time
    start_time = time.time()
    
    if alg_name == 'SLIM-SACCCA':
        optimizer = LLMRLCCCAOptimizer(
            objective_func=objective_func,
            dim=dim,
            bounds=bounds,
            config=config,
            knowledge_graph=knowledge_graph
        )
        _, best_fit, history_dict = optimizer.optimize()
        
        # LLMRLCCCAOptimizer returns history as a Dict with keys:
        #   fitness_history, diversity_history, strategy_history, steps
        # Extract the fitness_history list for downstream use.
        if isinstance(history_dict, dict):
            fitness_history = history_dict.get('fitness_history', [best_fit])
        else:
            fitness_history = history_dict if history_dict else [best_fit]
        
        # Subtract global_optimum for fair comparison (same as baselines)
        if hasattr(problem, 'global_optimum') and problem.global_optimum is not None:
            best_fit -= problem.global_optimum
            fitness_history = [f - problem.global_optimum for f in fitness_history]
        
        # Record computation time
        computation_time = time.time() - start_time
        
        target_fit = config.get('experiment', {}).get('target_fitness', 1e-8)
        
        # Use the optimizer's actual FEs counter for accurate tracking
        actual_fes = getattr(optimizer, 'fe_counter', len(fitness_history))
        
        # Create comprehensive run result
        run_result = RunResult(
            run_id=run_id,
            seed=trial_seed,
            best_fitness=best_fit,
            final_fitness=fitness_history[-1] if fitness_history else best_fit,
            convergence_history=fitness_history.copy(),
            computation_time=computation_time,
            function_evaluations=actual_fes,
            success=best_fit < target_fit,
            additional_metrics={
                'algorithm': alg_name,
                'macro_strategy_history': [s.get('macro_strategy_name', 'unknown') 
                                           for s in history_dict.get('strategy_history', [])],
                'llm_usage': history_dict.get('llm_usage', {}),
                'fe_history': history_dict.get('fe_history', []),
                'objective_specification': objective_spec,
            }
        )
        
        # Return both legacy format and new run result
        return {
            'fitness': best_fit, 
            'history': fitness_history, 
            'optimizer_instance': optimizer,
            'run_result': run_result,
            'computation_time': computation_time,
            'function_evaluations': actual_fes
        }
    else:
        # For baseline algorithms, use the old factory
        try:
            alg = AlgorithmFactory.get_algorithm(alg_name, dim, bounds, config)
            _, best_fit, history = alg.optimize(objective_func)
            if hasattr(problem, 'global_optimum') and problem.global_optimum is not None:
                best_fit -= problem.global_optimum
                history = [f - problem.global_optimum for f in history] if history else history
                
            # Record computation time
            computation_time = time.time() - start_time
            
            # Record the optimizer counter, not the length of the history.
            # Histories are normally per-generation, whereas the comparison
            # budget is defined in objective-function evaluations (FEs).
            actual_fes = int(getattr(alg, 'n_evals', 0) or 0)
            max_fes = config.get('experiment', {}).get('max_fes')
            if max_fes is not None and actual_fes > int(max_fes):
                raise RuntimeError(
                    f"Baseline {alg_name} exceeded the FE cap: "
                    f"{actual_fes} > {int(max_fes)}"
                )

            # Create run result for baseline algorithms
            run_result = RunResult(
                run_id=run_id,
                seed=trial_seed,
                best_fitness=best_fit,
                final_fitness=history[-1] if history else best_fit,
                convergence_history=history.copy() if history else [best_fit],
                computation_time=computation_time,
                function_evaluations=actual_fes,
                success=best_fit < config.get('experiment', {}).get('target_fitness', 1e-8),
                additional_metrics={
                    'algorithm': alg_name,
                    'fe_history': list(getattr(alg, 'history_fes', [])),
                    'objective_specification': objective_spec,
                    'llm_usage': {
                        'api_calls': 0,
                        'total_tokens': 0,
                        'estimated_cost_usd': 0.0,
                        'use_api': False,
                    },
                }
            )
            
            return {
                'fitness': best_fit, 
                'history': history,
                'run_result': run_result,
                'computation_time': computation_time,
                'function_evaluations': actual_fes
            }
        except Exception as e:
            logger.error(f"Failed to run baseline {alg_name}: {e}")
            computation_time = time.time() - start_time
            
            # Create failure run result
            run_result = RunResult(
                run_id=run_id,
                seed=trial_seed,
                best_fitness=float('inf'),
                final_fitness=float('inf'),
                convergence_history=[float('inf')],
                computation_time=computation_time,
                function_evaluations=0,
                success=False,
                additional_metrics={
                    'algorithm': alg_name,
                    'error': str(e)
                }
            )
            
            return {
                'fitness': float('inf'), 
                'history': [],
                'run_result': run_result,
                'computation_time': computation_time,
                'function_evaluations': 0
            }

def run_benchmark_suite(
    suite_name: str, 
    config: Dict[str, Any], 
    knowledge_graph: Optional[KnowledgeGraphMemory] = None
) -> Dict[str, Any]:
    """Runs a full suite of experiments (e.g., 'cec2020', 'uav')."""
    logger.info(f"Running Benchmark Suite: {suite_name.upper()}")
    if knowledge_graph:
        logger.info("Mode: Knowledge Transfer")

    n_runs = config['experiment']['n_runs']
    suite_config = config['problems'][suite_name]
    algorithms = suite_config['algorithms']
    
    # Initialize result manager
    result_manager = ExperimentResultManager()
    
    suite_results = {}
    experiment_data = {}  # Store structured results for saving
    raw_records = []      # Scalar, per-run provenance for release archives

    if 'cec' in suite_name:
        num_funcs = 10 if suite_name == 'cec2020' else 12
        scales = [{'name': f'F{i}', 'dim': suite_config['dim']} for i in range(1, num_funcs + 1)]
    else:
        scales = [{'name': name, **s_config} for name, s_config in suite_config['scales'].items()]

    for scale_config in scales:
        scale_name = scale_config['name']
        logger.info(f"  Problem: {scale_name} (Dim: {scale_config['dim']}, Runs: {n_runs})...")

        scale_results = {}
        scale_experiment_data = {}
        
        for alg in algorithms:
            fits, histories, run_results = [], [], []
            final_opt_instance = None
            computation_times = []
            
            for run in range(n_runs):
                try:
                    res = run_single_trial(alg, suite_name, scale_config, run, config, knowledge_graph)
                    fits.append(res.get('fitness', float('inf')))
                    if 'history' in res: histories.append(res['history'])
                    if 'optimizer_instance' in res: final_opt_instance = res['optimizer_instance']
                    if 'run_result' in res: run_results.append(res['run_result'])
                    if 'computation_time' in res: computation_times.append(res['computation_time'])
                    rr = res.get('run_result')
                    if rr is not None:
                        raw_records.append({
                            'algorithm': alg,
                            'suite': suite_name,
                            'problem': scale_name,
                            'run_id': int(rr.run_id),
                            'seed': int(rr.seed),
                            'best_fitness': float(rr.best_fitness),
                            'final_fitness': float(rr.final_fitness),
                            'fes': int(rr.function_evaluations),
                            'computation_time': float(rr.computation_time),
                            'success': bool(rr.success),
                            'error': str(rr.additional_metrics.get('error', '')),
                            'llm_usage': rr.additional_metrics.get('llm_usage', {}),
                            'convergence_history': list(rr.convergence_history),
                            'fe_history': rr.additional_metrics.get('fe_history', []),
                            'objective_specification': rr.additional_metrics.get('objective_specification', {}),
                        })
                except Exception as e:
                    logger.error(f"    Trial failed for {alg} on run {run}: {e}")
                    fits.append(float('inf'))
                    computation_times.append(0.0)
                    raw_records.append({
                        'algorithm': alg,
                        'suite': suite_name,
                        'problem': scale_name,
                        'run_id': int(run),
                        'seed': int((config['experiment'].get('seed') or config['experiment'].get('random_seed') or 42) + run * 100),
                        'best_fitness': float('inf'),
                        'final_fitness': float('inf'),
                        'fes': 0,
                        'computation_time': 0.0,
                        'success': False,
                        'error': str(e),
                        'llm_usage': {},
                    })
            
            # Compute comprehensive statistics
            scale_results[alg] = {
                'mean': np.mean(fits), 'std': np.std(fits, ddof=1),
                'best': np.min(fits), 'worst': np.max(fits),
                'median': np.median(fits),
                'q25': np.percentile(fits, 25), 'q75': np.percentile(fits, 75),
                'histories': histories,
                'success_rate': sum(1 for f in fits if f < config.get('experiment', {}).get('target_fitness', 1e-8)) / len(fits),
                'avg_time': np.mean(computation_times),
                'total_time': np.sum(computation_times),
                'raw_fitness_values': fits.copy()  # For statistical tests
            }
            if final_opt_instance and alg == 'SLIM-SACCCA':
                scale_results[alg]['optimizer_instance'] = final_opt_instance
                
            # Store structured data for result management
            if run_results:
                # Create experiment metadata
                metadata = result_manager.create_metadata(
                    algorithm_name=alg,
                    problem_suite=suite_name,
                    problem_name=scale_name,
                    dimension=scale_config['dim'],
                    config=config,
                    num_runs=n_runs
                )
                
                # Save detailed results
                results_file = result_manager.save_experiment_results(
                    metadata=metadata,
                    run_results=run_results,
                    config=config,
                    additional_data={
                        'suite_name': suite_name,
                        'knowledge_transfer': knowledge_graph is not None
                    }
                )
                
                scale_experiment_data[alg] = {
                    'results_file': str(results_file),
                    'experiment_id': metadata.experiment_id,
                    'run_results': run_results
                }

        suite_results[scale_name] = scale_results
        experiment_data[scale_name] = scale_experiment_data

        # Print summary for the scale
        sorted_algs = sorted(scale_results.items(), key=lambda x: x[1]['mean'])
        logger.info(f"    {'Rank':<5} {'Algorithm':<15} {'Mean':>12} {'Std':>12} {'Best':>12} {'Success%':>9}")
        logger.info(f"    {'-'*5} {'-'*15} {'-'*12} {'-'*12} {'-'*12} {'-'*9}")
        for rank, (alg, r) in enumerate(sorted_algs, 1):
            marker = " *" if alg == 'SLIM-SACCCA' else ""
            success_pct = r['success_rate'] * 100
            logger.info(f"    #{rank:<4} {alg:<15} {r['mean']:>12.2e} {r['std']:>12.2e} {r['best']:>12.2e} {success_pct:>8.1f}%{marker}")

    # Store experiment tracking data in suite results
    suite_results['_experiment_data'] = experiment_data
    
    suite_results['_raw_runs'] = raw_records
    return suite_results

def run_transfer_learning_suite(
    source_domain: str, 
    target_domain: str, 
    config: Dict[str, Any],
    source_scale_for_kg: str
) -> Dict[str, Any]:
    """Runs the full transfer learning experiment suite."""
    logger.info(f"Running Transfer Learning: {source_domain.upper()} -> {target_domain.upper()}")

    # --- 1. Train on Source Domain to get the Knowledge Graph ---
    logger.info("--- Phase 1: Training on Source Domain ---")
    source_config = copy.deepcopy(config)
    source_config['experiment']['n_runs'] = 1 # A single deep run is enough
    source_config['problems'][source_domain]['algorithms'] = ['SLIM-SACCCA']
    source_results = run_benchmark_suite(source_domain, source_config)
    
    try:
        # Extract KG from the specified scale run (e.g., 'medium' for UAV, 'F4' for CEC)
        logger.info(f"Attempting to extract Knowledge Graph from source scale: '{source_scale_for_kg}'")
        trained_kg = source_results[source_scale_for_kg]['SLIM-SACCCA']['optimizer_instance'].knowledge_graph
        logger.info(f"Knowledge Graph extracted. Contains {trained_kg.summary['num_nodes']} nodes.")
    except KeyError:
        logger.error(f"Could not extract Knowledge Graph from scale '{source_scale_for_kg}'. Available scales: {list(source_results.keys())}. Aborting transfer learning.")
        return {}

    # --- 2. Run on Target Domain (Cold Start) ---
    logger.info("--- Phase 2: Running on Target Domain (Cold Start) ---")
    target_config_cold = copy.deepcopy(config)
    target_config_cold['problems'][target_domain]['algorithms'] = ['SLIM-SACCCA']
    results_cold_start = run_benchmark_suite(target_domain, target_config_cold, knowledge_graph=None)

    # --- 3. Map Knowledge and Run on Target Domain (With Knowledge Transfer) ---
    logger.info("--- Phase 3: Mapping knowledge and running on Target Domain (With Knowledge Transfer) ---")
    
    # Instantiate the specific mapper for this transfer task
    # In a more general system, you might select a mapper based on source/target domains.
    if source_domain == 'uav' and target_domain == 'wsn':
        try:
            from core.knowledge_mapper import UAVToWSNKnowledgeMapper
            mapper = UAVToWSNKnowledgeMapper()
            mapped_kg = mapper.map(trained_kg)
            logger.info(f"Knowledge mapped. Original nodes: {trained_kg.summary['num_nodes']}, Mapped nodes: {mapped_kg.summary['num_nodes']}")
        except ImportError:
            logger.warning("UAVToWSNKnowledgeMapper not available. Using direct transfer.")
            mapped_kg = trained_kg
    elif 'cec' in source_domain and 'cec' in target_domain:
        try:
            from core.knowledge_mapper import CECTransferMapper
            # Use function type hints if available; default to 'unknown'
            mapper = CECTransferMapper(
                source_func_type='unimodal' if source_scale_for_kg in ('F1', 'F2', 'F3') else 'multimodal',
                target_func_type='multimodal'
            )
            mapped_kg = mapper.map(trained_kg)
            logger.info(f"CEC knowledge mapped. rho={mapper.compute_structural_similarity(trained_kg):.3f}")
        except ImportError:
            logger.warning("CECTransferMapper not available. Using direct transfer.")
            mapped_kg = trained_kg
    else:
        logger.warning(f"No specific knowledge mapper found for {source_domain} -> {target_domain}. Using direct transfer.")
        mapped_kg = trained_kg

    target_config_transfer = copy.deepcopy(config)
    target_config_transfer['problems'][target_domain]['algorithms'] = ['SLIM-SACCCA']
    results_transfer = run_benchmark_suite(target_domain, target_config_transfer, knowledge_graph=mapped_kg)

    # --- 4. Consolidate and Compare Results ---
    logger.info("--- Phase 4: Consolidating Results ---")
    comparison_results = {}
    for scale in results_cold_start:
        if scale.startswith('_'):
            continue
        cold_metrics = results_cold_start[scale]['SLIM-SACCCA']
        transfer_metrics = results_transfer[scale]['SLIM-SACCCA']
        mean_improvement = (cold_metrics['mean'] - transfer_metrics['mean']) / abs(cold_metrics['mean'] + 1e-9) * 100
        
        comparison_results[scale] = {
            'cold_start': cold_metrics,
            'transfer': transfer_metrics,
            'improvement_percent': mean_improvement
        }
        logger.info(f"  Scale: {scale.upper()} | Improvement: {mean_improvement:.2f}%")

    return comparison_results
