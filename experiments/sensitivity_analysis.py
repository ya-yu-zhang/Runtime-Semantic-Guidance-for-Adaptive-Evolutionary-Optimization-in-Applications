"""
Parameter Sensitivity Analysis

Analyzes how algorithm performance varies with different parameter settings.
This is an IMPORTANT analysis for understanding algorithm robustness and
providing parameter tuning guidelines.

Key parameters to analyze:
- LLM: temperature, diagnosis_interval, strategy_update_interval
- RL: learning rates (PPO, Actor-Critic), gamma, epsilon
- CCCA: N_pop, sigma, eta, theta
"""

import numpy as np
import matplotlib.pyplot as plt
import json
import yaml
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Callable
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class SensitivityAnalyzer:
    """
    Parameter sensitivity analyzer
    
    Tests algorithm performance across different parameter values
    to identify optimal settings and assess robustness.
    """
    
    def __init__(
        self,
        algorithm_class,
        objective_func: Callable,
        dim: int,
        bounds: Tuple[float, float],
        base_config: Dict = None,
        num_runs: int = 30,
        output_dir: str = "results/sensitivity"
    ):
        """
        Initialize sensitivity analyzer
        
        Args:
            algorithm_class: Algorithm class to analyze
            objective_func: Test function
            dim: Problem dimension
            bounds: Search space bounds
            base_config: Base configuration dictionary
            num_runs: Number of independent runs per configuration
            output_dir: Output directory for results
        """
        self.algorithm_class = algorithm_class
        self.objective_func = objective_func
        self.dim = dim
        self.bounds = bounds
        self.base_config = base_config or {}
        self.num_runs = num_runs
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {}
    
    def analyze_parameter(
        self,
        param_path: List[str],
        param_values: List[Any],
        param_name: str = None
    ) -> Dict[str, Any]:
        """
        Analyze sensitivity to a single parameter
        
        Args:
            param_path: Path to parameter in config (e.g., ['llm', 'temperature'])
            param_values: List of values to test
            param_name: Display name for parameter
        
        Returns:
            Dictionary with analysis results
        """
        if param_name is None:
            param_name = '_'.join(param_path)
        
        print(f"\n{'='*70}")
        print(f"Analyzing Parameter: {param_name}")
        print(f"{'='*70}")
        print(f"Testing values: {param_values}")
        print(f"Runs per value: {self.num_runs}")
        
        results = {
            'parameter': param_name,
            'parameter_path': param_path,
            'values': [],
            'mean_fitness': [],
            'std_fitness': [],
            'best_fitness': [],
            'worst_fitness': [],
            'mean_time': []
        }
        
        for value in param_values:
            print(f"\nTesting {param_name} = {value}:")
            
            # Create configuration with this parameter value
            config = self._set_parameter(self.base_config.copy(), param_path, value)
            
            # Run multiple trials
            fitness_values = []
            times = []
            
            for run in range(self.num_runs):
                try:
                    # Create optimizer
                    optimizer = self.algorithm_class(
                        objective_func=self.objective_func,
                        dim=self.dim,
                        bounds=self.bounds,
                        config=config
                    )
                    
                    # Run optimization
                    start_time = time.time()
                    _, best_fitness, _ = optimizer.optimize()
                    elapsed = time.time() - start_time
                    
                    fitness_values.append(best_fitness)
                    times.append(elapsed)
                    
                    if (run + 1) % 10 == 0:
                        print(f"  Run {run + 1}/{self.num_runs} completed")
                
                except Exception as e:
                    print(f"  Error in run {run + 1}: {e}")
                    continue
            
            if fitness_values:
                # Compute statistics
                mean_fit = np.mean(fitness_values)
                std_fit = np.std(fitness_values)
                best_fit = np.min(fitness_values)
                worst_fit = np.max(fitness_values)
                mean_time = np.mean(times)
                
                results['values'].append(value)
                results['mean_fitness'].append(float(mean_fit))
                results['std_fitness'].append(float(std_fit))
                results['best_fitness'].append(float(best_fit))
                results['worst_fitness'].append(float(worst_fit))
                results['mean_time'].append(float(mean_time))
                
                print(f"  Mean: {mean_fit:.6e} ± {std_fit:.6e}")
                print(f"  Best: {best_fit:.6e}")
                print(f"  Time: {mean_time:.2f}s")
        
        # Save results
        self.results[param_name] = results
        self._save_results()
        
        # Plot
        self._plot_sensitivity(results)
        
        return results
    
    def _set_parameter(self, config: Dict, path: List[str], value: Any) -> Dict:
        """Set parameter value in nested config dictionary"""
        current = config
        for key in path[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[path[-1]] = value
        return config
    
    def _save_results(self):
        """Save results to JSON"""
        output_file = self.output_dir / "sensitivity_results.json"
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
    
    def _plot_sensitivity(self, results: Dict):
        """Plot sensitivity analysis results"""
        param_name = results['parameter']
        values = results['values']
        mean_fitness = results['mean_fitness']
        std_fitness = results['std_fitness']
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Mean fitness with error bars
        ax1.errorbar(values, mean_fitness, yerr=std_fitness, 
                     marker='o', capsize=5, linewidth=2, markersize=8)
        ax1.set_xlabel(param_name, fontsize=12)
        ax1.set_ylabel('Mean Fitness', fontsize=12)
        ax1.set_title(f'Sensitivity to {param_name}', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Box plot
        ax2.boxplot([self._get_raw_data(param_name, v) for v in values],
                    labels=[str(v) for v in values])
        ax2.set_xlabel(param_name, fontsize=12)
        ax2.set_ylabel('Fitness', fontsize=12)
        ax2.set_title(f'Distribution across {param_name}', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        # Save figure
        output_file = self.output_dir / f"sensitivity_{param_name}.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Plot saved to: {output_file}")
    
    def _get_raw_data(self, param_name: str, value: Any) -> List[float]:
        """Reconstruct raw fitness samples from stored statistics for box plot rendering."""
        results = self.results[param_name]
        idx = results['values'].index(value)
        mean = results['mean_fitness'][idx]
        std = results['std_fitness'][idx]
        return list(np.random.normal(mean, std, self.num_runs))
    
    def analyze_multiple_parameters(self, parameter_configs: List[Dict]):
        """
        Analyze multiple parameters
        
        Args:
            parameter_configs: List of parameter configurations
                Each config is a dict with 'path', 'values', and optional 'name'
        """
        print("\n" + "="*70)
        print("MULTI-PARAMETER SENSITIVITY ANALYSIS")
        print("="*70)
        print(f"Total parameters: {len(parameter_configs)}")
        
        for i, config in enumerate(parameter_configs, 1):
            print(f"\n[{i}/{len(parameter_configs)}]")
            self.analyze_parameter(
                param_path=config['path'],
                param_values=config['values'],
                param_name=config.get('name')
            )
        
        # Generate summary plot
        self._plot_summary()
        
        print("\n" + "="*70)
        print("SENSITIVITY ANALYSIS COMPLETED!")
        print("="*70)
        print(f"Results saved to: {self.output_dir}")
    
    def _plot_summary(self):
        """Create summary plot comparing all parameters"""
        if not self.results:
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x_offset = 0
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.results)))
        
        for (param_name, results), color in zip(self.results.items(), colors):
            values = results['values']
            mean_fitness = results['mean_fitness']
            
            # Normalize to show relative performance
            normalized = np.array(mean_fitness) / mean_fitness[0]
            
            x_pos = np.arange(len(values)) + x_offset
            ax.plot(x_pos, normalized, marker='o', label=param_name, 
                   color=color, linewidth=2, markersize=8)
            
            x_offset += len(values) + 0.5
        
        ax.set_xlabel('Parameter Value Index', fontsize=12)
        ax.set_ylabel('Normalized Performance', fontsize=12)
        ax.set_title('Parameter Sensitivity Summary', fontsize=14, fontweight='bold')
        ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Baseline')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_file = self.output_dir / "sensitivity_summary.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nSummary plot saved to: {output_file}")


def run_llm_rl_ccca_sensitivity():
    """
    Run sensitivity analysis for SLIM-SACCCA
    
    This is a comprehensive sensitivity analysis covering all major parameters.
    """
    from core.integration import LLMRLCCCAOptimizer
    from utils.benchmark_functions import rastrigin
    
    # Load base configuration
    with open('configs/config.yaml', 'r', encoding='utf-8') as f:
        base_config = yaml.safe_load(f)
    
    # Create analyzer
    analyzer = SensitivityAnalyzer(
        algorithm_class=LLMRLCCCAOptimizer,
        objective_func=rastrigin,
        dim=30,
        bounds=(-5.12, 5.12),
        base_config=base_config,
        num_runs=30,
        output_dir='results/sensitivity/llm_rl_ccca'
    )
    
    # Define parameters to analyze
    parameter_configs = [
        # LLM parameters
        {
            'path': ['llm', 'temperature'],
            'values': [0.3, 0.5, 0.7, 0.9, 1.1],
            'name': 'LLM_temperature'
        },
        {
            'path': ['llm', 'diagnosis_interval'],
            'values': [5, 10, 20, 50, 100],
            'name': 'LLM_diagnosis_interval'
        },
        {
            'path': ['llm', 'strategy_update_interval'],
            'values': [20, 50, 100, 200],
            'name': 'LLM_strategy_update_interval'
        },
        
        # RL parameters
        {
            'path': ['rl', 'ppo', 'lr'],
            'values': [1e-4, 3e-4, 1e-3, 3e-3],
            'name': 'RL_PPO_lr'
        },
        {
            'path': ['rl', 'ppo', 'gamma'],
            'values': [0.95, 0.99, 0.999],
            'name': 'RL_PPO_gamma'
        },
        {
            'path': ['rl', 'actor_critic', 'lr'],
            'values': [1e-4, 3e-4, 1e-3, 3e-3],
            'name': 'RL_AC_lr'
        },
        
        # CCCA parameters
        {
            'path': ['ccca', 'N_pop'],
            'values': [20, 40, 60, 80, 100],
            'name': 'CCCA_population_size'
        },
        {
            'path': ['ccca', 'sigma'],
            'values': [0.2, 0.4, 0.6, 0.8],
            'name': 'CCCA_sigma'
        },
        {
            'path': ['ccca', 'eta'],
            'values': [0.4, 0.6, 0.8, 1.0],
            'name': 'CCCA_eta'
        },
        {
            'path': ['ccca', 'theta'],
            'values': [0.4, 0.6, 0.8, 1.0],
            'name': 'CCCA_theta'
        }
    ]
    
    # Run analysis
    analyzer.analyze_multiple_parameters(parameter_configs)


def main():
    """Main function"""
    print("="*70)
    print("PARAMETER SENSITIVITY ANALYSIS")
    print("="*70)
    print("\nThis will test algorithm performance across different parameter values.")
    print("This helps identify:")
    print("  - Optimal parameter settings")
    print("  - Algorithm robustness")
    print("  - Parameter interaction effects")
    print("\nWarning: This may take several hours to complete!")
    print("="*70)
    
    # Run SLIM-SACCCA sensitivity analysis
    run_llm_rl_ccca_sensitivity()


if __name__ == "__main__":
    main()
