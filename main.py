"""
SLIM-SACCCA Main Program

Semantic LLM Integrated Meta-heuristic with
Self-Adaptive Candidates Cooperation and Competition Algorithm

This is the main entry point for running SLIM-SACCCA optimization experiments.

Paper Reference:
    "LLM-Driven Semantic Diagnosis for Hierarchical Adaptive Optimization:
    A Multidisciplinary Framework Integrating Large Language Models,
    Reinforcement Learning, and Evolutionary Computation"
    (Springer Applied Intelligence, under review)

Usage:
    python main.py --function sphere --dim 30 --runs 30
    python main.py --function rastrigin --dim 30 --runs 30 --no-llm
    python main.py --function ackley --dim 30 --runs 30 --no-rl
    python main.py --function sphere --dim 30 --seed 42 --runs 30
"""

import os
import sys
import yaml
import numpy as np
import argparse
import json
import copy
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.integration import LLMRLCCCAOptimizer
from core.ccca_base import CCCABase
from utils.benchmark_functions import get_function
from utils.visualization import save_all_plots, plot_comparison
from utils.metrics import statistical_comparison


def run_single_experiment(func_name: str, config: dict, verbose: bool = True):
    """
    Run a single optimization experiment using SLIM-SACCCA optimizer.
    
    Args:
        func_name: Benchmark function name. Supported functions include:
            - Traditional: 'sphere', 'ackley', 'rastrigin', 'rosenbrock', etc.
            - CEC: 'cec2020_f5', 'cec2022_f1', etc.
        config: Configuration dictionary loaded from YAML. Must contain:
            - experiment.problem_dim: Problem dimensionality
            - llm: LLM controller configuration
            - rl: RL controller configuration
            - ccca: CCCA algorithm parameters
        verbose: Whether to display detailed progress information
        
    Returns:
        tuple: A tuple containing:
            - best_position (np.ndarray): Optimal solution position
            - best_fitness (float): Best fitness value achieved
            - history (dict): Optimization history with convergence data
            
    Raises:
        KeyError: If func_name is not a valid benchmark function
        ValueError: If config is missing required keys
    
    Example:
        >>> config = yaml.safe_load(open('configs/default.yaml'))
        >>> best_pos, best_fit, history = run_single_experiment('sphere', config)
        >>> print(f"Best fitness: {best_fit:.6e}")
    """
    # Get benchmark function
    dim = config['experiment']['problem_dim']
    func = get_function(func_name, dim)
    
    print(f"\n{'='*60}")
    print(f"Function: {func.name}")
    print(f"Dimension: {dim}")
    print(f"Bounds: {func.bounds}")
    print(f"Global Optimum: {func.global_optimum}")
    print(f"{'='*60}")
    
    # Create optimizer
    optimizer = LLMRLCCCAOptimizer(func, dim, func.bounds, config)
    
    # Run optimization
    best_pos, best_fit, history = optimizer.optimize(verbose=verbose)
    
    return best_pos, best_fit, history


def run_multiple_experiments(func_name: str, config: dict, num_runs: int = 30):
    """
    Run multiple independent experiments for statistical analysis.
    
    Args:
        func_name: Benchmark function name
        config: Configuration dictionary
        num_runs: Number of independent runs (default: 30 for statistical significance)
        
    Returns:
        dict: Results dictionary containing:
            - 'best_fitness': List of best fitness values from each run
            - 'histories': List of optimization histories from each run
            
    Note:
        For SCI journal papers, num_runs should be at least 30 to ensure
        statistical significance in Wilcoxon and Friedman tests.
    """
    print(f"\n{'='*60}")
    print(f"Running {num_runs} independent experiments on {func_name}")
    print(f"{'='*60}")
    
    results = {
        'best_fitness': [],
        'histories': []
    }
    
    for run in range(num_runs):
        print(f"\n--- Run {run + 1}/{num_runs} ---")
        
        _, best_fit, history = run_single_experiment(func_name, config, verbose=False)
        
        results['best_fitness'].append(best_fit)
        results['histories'].append(history)
        
        print(f"Run {run + 1} completed: Best Fitness = {best_fit:.6e}")
    
    # Compute statistics
    best_fitness = np.array(results['best_fitness'])
    print(f"\n{'='*60}")
    print(f"Statistics for {func_name}:")
    print(f"  Mean: {best_fitness.mean():.6e}")
    print(f"  Std:  {best_fitness.std():.6e}")
    print(f"  Best: {best_fitness.min():.6e}")
    print(f"  Worst: {best_fitness.max():.6e}")
    print(f"  Median: {np.median(best_fitness):.6e}")
    print(f"{'='*60}")
    
    return results


def compare_algorithms(func_name: str, config: dict, num_runs: int = 30):
    """
    Compare different algorithm variants with statistical significance tests.
    
    Args:
        func_name: Benchmark function name
        config: Configuration dictionary (will not be modified)
        num_runs: Number of independent runs per algorithm (default: 30)
        
    Returns:
        tuple: A tuple containing:
            - all_results (dict): Dictionary of results for each algorithm
            - comparison_histories (dict): History data for visualization
            
    Note:
        Uses deep copy to prevent configuration pollution. Each algorithm
        variant gets an independent configuration copy.
    """
    dim = config['experiment']['problem_dim']
    func = get_function(func_name, dim)
    
    print(f"\n{'='*60}")
    print(f"Comparing Algorithms on {func_name}")
    print(f"Runs per algorithm: {num_runs}")
    print(f"{'='*60}")
    
    # Store results
    all_results = {}
    comparison_histories = {}
    
    # 1. SLIM-SACCCA (Full version)
    print("\n[1/4] Running SLIM-SACCCA (Full)...")
    config_full = copy.deepcopy(config)
    config_full['llm']['enabled'] = True
    config_full['rl']['enabled'] = True
    results_full = run_multiple_experiments(func_name, config_full, num_runs=num_runs)
    all_results['SLIM-SACCCA'] = np.array(results_full['best_fitness'])
    comparison_histories['SLIM-SACCCA'] = results_full['histories'][0]
    
    # 2. CCCA-RL (RL only)
    print("\n[2/4] Running CCCA-RL (RL only)...")
    config_rl = copy.deepcopy(config)
    config_rl['llm']['enabled'] = False
    config_rl['rl']['enabled'] = True
    results_rl = run_multiple_experiments(func_name, config_rl, num_runs=num_runs)
    all_results['CCCA-RL'] = np.array(results_rl['best_fitness'])
    comparison_histories['CCCA-RL'] = results_rl['histories'][0]
    
    # 3. CCCA-LLM (LLM only)
    print("\n[3/4] Running CCCA-LLM (LLM only)...")
    config_llm = copy.deepcopy(config)
    config_llm['llm']['enabled'] = True
    config_llm['rl']['enabled'] = False
    results_llm = run_multiple_experiments(func_name, config_llm, num_runs=num_runs)
    all_results['CCCA-LLM'] = np.array(results_llm['best_fitness'])
    comparison_histories['CCCA-LLM'] = results_llm['histories'][0]
    
    # 4. Base CCCA (Enhanced features disabled)
    print("\n[4/4] Running Base CCCA (Enhanced features disabled)...")
    config_base = copy.deepcopy(config)
    config_base['llm']['enabled'] = False
    config_base['rl']['enabled'] = False
    config_base['ccca']['use_enhanced'] = False
    results_base = run_multiple_experiments(func_name, config_base, num_runs=num_runs)
    all_results['Base CCCA'] = np.array(results_base['best_fitness'])
    comparison_histories['Base CCCA'] = results_base['histories'][0]
    
    # Statistical comparison
    print(f"\n{'='*60}")
    print("Algorithm Comparison Results:")
    print(f"{'='*60}")
    print(f"{'Algorithm':<20} {'Mean':<15} {'Std':<15} {'Best':<15}")
    print("-" * 65)
    for algo_name, results in all_results.items():
        print(f"{algo_name:<20} {results.mean():.6e}  {results.std():.6e}  {results.min():.6e}")
    
    # Statistical significance tests
    print(f"\n{'='*60}")
    print("Statistical Tests (vs SLIM-SACCCA):")
    print(f"{'='*60}")
    for algo_name, results in all_results.items():
        if algo_name != 'SLIM-SACCCA':
            comparison = statistical_comparison(all_results['SLIM-SACCCA'], results)
            sig = "✓" if comparison['significant'] else "✗"
            better = "✓" if comparison['better'] == 'results1' else "✗"
            print(f"{algo_name:<20}: p-value={comparison['p_value']:.4f} "
                  f"Significant={sig} Better={better}")
    
    return all_results, comparison_histories


def main():
    """
    Main entry point for the SLIM-SACCCA optimizer.
    
    Handles command-line arguments and orchestrates optimization runs,
    including single runs, multiple runs, and algorithm comparisons.
    
    Command-line Arguments:
        --config: Path to YAML configuration file (default: configs/default.yaml)
        --function: Benchmark function name (default: sphere)
        --runs: Number of independent runs (default: 1, recommend 30 for comparison)
        --compare: Enable algorithm comparison mode
        --output: Output directory for results (default: results)
        
    Examples:
        # Single run
        python main.py --function sphere --runs 1
        
        # Multiple runs for statistical analysis
        python main.py --function ackley --runs 30
        
        # Algorithm comparison (30 runs each)
        python main.py --function rastrigin --compare --runs 30
    """
    parser = argparse.ArgumentParser(
        description='SLIM-SACCCA Optimizer - Advanced Optimization Framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single run:     python main.py --function sphere --runs 1
  Multiple runs:  python main.py --function ackley --runs 30
  Comparison:     python main.py --function rastrigin --compare --runs 30
        """
    )
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Configuration file path')
    parser.add_argument('--function', type=str, default='sphere',
                       help='Benchmark function name')
    parser.add_argument('--runs', type=int, default=1,
                       help='Number of independent runs (30+ recommended for statistics)')
    parser.add_argument('--compare', action='store_true',
                       help='Compare with other algorithm variants')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--dim', type=int, default=None,
                       help='Problem dimensionality (overrides config)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')
    parser.add_argument('--no-llm', action='store_true',
                       help='Disable LLM orchestrator (RL+SACCCA only)')
    parser.add_argument('--no-rl', action='store_true',
                       help='Disable RL controller (LLM+SACCCA only)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.runs < 1:
        print("Error: Number of runs must be at least 1")
        sys.exit(1)
    
    if args.compare and args.runs < 5:
        print("Warning: Comparison mode with less than 5 runs may not be statistically significant")
        print("Recommendation: Use --runs 30 for reliable statistical analysis")
    
    # Load configuration with error handling
    try:
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Configuration file not found: {args.config}")
        print("Please ensure the config file exists or specify a different path with --config")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error: Invalid YAML in configuration file: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading configuration: {e}")
        sys.exit(1)
    
    # Apply CLI overrides to config
    if args.dim is not None:
        config['experiment']['problem_dim'] = args.dim
    if args.seed is not None:
        config['experiment']['random_seed'] = args.seed
    if args.no_llm:
        config['llm']['enabled'] = False
    if args.no_rl:
        config['rl']['enabled'] = False
    
    # Create output directory with error handling
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output, f"{args.function}_{timestamp}")
    try:
        os.makedirs(output_dir, exist_ok=True)
    except PermissionError:
        print(f"Error: No permission to create directory: {output_dir}")
        sys.exit(1)
    except Exception as e:
        print(f"Error creating output directory: {e}")
        sys.exit(1)
    
    print(f"\nOutput directory: {output_dir}")
    
    # Validate function name
    try:
        test_func = get_function(args.function, config['experiment']['problem_dim'])
    except KeyError:
        print(f"Error: Unknown benchmark function '{args.function}'")
        print("Available functions: sphere, ackley, rastrigin, rosenbrock, griewank, etc.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    if args.compare:
        # Comparison mode
        all_results, comparison_histories = compare_algorithms(
            args.function, config, num_runs=args.runs
        )
        
        # Save comparison plot
        plot_comparison(comparison_histories,
                       save_path=os.path.join(output_dir, "comparison.png"),
                       show=False)
        
        # Save results
        with open(os.path.join(output_dir, "comparison_results.json"), 'w') as f:
            json.dump({k: v.tolist() for k, v in all_results.items()}, f, indent=2)
        
    elif args.runs > 1:
        # Multiple runs mode
        results = run_multiple_experiments(args.function, config, args.runs)
        
        # Save plots from best run
        best_run_idx = np.argmin(results['best_fitness'])
        best_history = results['histories'][best_run_idx]
        save_all_plots(best_history, output_dir, prefix=f"{args.function}_")
        
        # Save complete results
        results_dict = {
            'function': args.function,
            'dimension': config['experiment']['problem_dim'],
            'num_runs': args.runs,
            'best_fitness': [float(x) for x in results['best_fitness']],
            'statistics': {
                'mean': float(np.mean(results['best_fitness'])),
                'std': float(np.std(results['best_fitness'])),
                'median': float(np.median(results['best_fitness'])),
                'min': float(np.min(results['best_fitness'])),
                'max': float(np.max(results['best_fitness']))
            },
            'timestamp': timestamp,
            'config': {
                'llm_enabled': config.get('llm', {}).get('enabled', True),
                'rl_enabled': config.get('rl', {}).get('enabled', True)
            }
        }
        
        # Save JSON results
        results_file = os.path.join(output_dir, "results.json")
        with open(results_file, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        # Save numpy array for further analysis
        fitness_file = os.path.join(output_dir, "all_fitness.npy")
        np.save(fitness_file, np.array(results['best_fitness']))
        
        print(f"\nResults saved:")
        print(f"  - Summary: {results_file}")
        print(f"  - Raw data: {fitness_file}")
        print(f"  - Plots: {output_dir}/*.png")
        
    else:
        # Single run mode
        best_pos, best_fit, history = run_single_experiment(args.function, config)
        
        # Save plots
        save_all_plots(history, output_dir, prefix=f"{args.function}_")
        
        # Save results
        np.save(os.path.join(output_dir, "best_position.npy"), best_pos)
        print(f"\nBest position saved to {output_dir}/best_position.npy")
    
    print(f"\n{'='*60}")
    print(f"Experiment completed successfully!")
    print(f"All results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
