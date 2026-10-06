"""
Deceptive Function Experiments for RQ1 Validation
==================================================

This module implements experiments on deceptive optimization landscapes to
validate Research Question 1 (RQ1):

"Can LLM's semantic guidance overcome the inherent limitations of numerical
adaptation methods when facing deceptive landscapes?"

Deceptive functions are designed to mislead gradient-based and fitness-based
search methods toward local optima that are far from the global optimum.

Key Insight:
- Traditional numerical adaptation (like SHADE) follows fitness gradients
- LLM semantic guidance can recognize deceptive patterns and suggest escaping
- This experiment quantifies the difference

References:
- Goldberg, D.E. (1987) "Simple genetic algorithms and the minimal deceptive problem"
- Whitley, D. (1991) "Fundamental principles of deception in genetic search"
"""

import numpy as np
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Callable, Optional
from dataclasses import dataclass
import time

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging

def setup_logger(name):
    """Create a simple logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

logger = setup_logger(__name__)


# =============================================================================
# Deceptive Benchmark Functions
# =============================================================================

@dataclass
class DeceptiveFunctionResult:
    """Result container for deceptive function optimization."""
    name: str
    global_optimum: float
    deceptive_optimum: float
    found_global: bool
    final_fitness: float
    convergence_history: List[float]
    time_to_escape: Optional[int]  # Iteration when escaped deceptive basin
    total_time: float


class DeceptiveTrap:
    """
    Deceptive Trap Function (Goldberg, 1987)
    
    A classic deceptive function where the fitness gradient leads away from
    the global optimum. The function has:
    - Global optimum at x = 0 with f(0) = a (high fitness)
    - Deceptive optimum at x = z with f(z) = b (slightly lower)
    - Linear slope from x=z toward x=1 that misleads search
    
    For minimization, we negate the function.
    """
    
    def __init__(self, dim: int = 10, a: float = 5.0, b: float = 4.8, z: float = 4.0):
        """
        Args:
            dim: Problem dimension
            a: Global optimum value (at x=0)
            b: Deceptive optimum value (at x=z)
            z: Location of deceptive optimum
        """
        self.dim = dim
        self.a = a
        self.b = b
        self.z = z
        self.bounds = (0.0, 5.0)
        self.global_optimum = -a * dim  # Negated for minimization
        self.deceptive_optimum = -b * dim
        self.name = f"DeceptiveTrap_{dim}D"
    
    def _trap(self, x: float) -> float:
        """Single-variable trap function."""
        if x <= 0:
            return self.a
        elif x <= self.z:
            return self.b - (self.b / self.z) * x
        else:
            return self.b * (x - self.z) / (5.0 - self.z)
    
    def evaluate(self, x: np.ndarray) -> float:
        """Evaluate the trap function (negated for minimization)."""
        x = np.clip(x, self.bounds[0], self.bounds[1])
        return -np.sum([self._trap(xi) for xi in x])
    
    def is_in_deceptive_basin(self, x: np.ndarray, threshold: float = 0.5) -> bool:
        """Check if solution is in the deceptive basin (near x=z)."""
        return np.mean(np.abs(x - self.z)) < threshold
    
    def is_near_global(self, x: np.ndarray, threshold: float = 0.5) -> bool:
        """Check if solution is near global optimum (x=0)."""
        return np.mean(np.abs(x)) < threshold


class TwoMaxFunction:
    """
    Two-Max Deceptive Function
    
    A function with two maxima where the global maximum is surrounded by
    a smaller basin of attraction than the local maximum.
    
    f(x) = max(f1(x), f2(x)) where:
    - f1 has a narrow, deep global optimum
    - f2 has a wide, shallow local optimum
    """
    
    def __init__(self, dim: int = 10):
        self.dim = dim
        self.bounds = (-5.0, 5.0)
        self.global_optimum = 0.0  # At origin
        self.deceptive_center = np.ones(dim) * 3.0
        self.name = f"TwoMax_{dim}D"
    
    def evaluate(self, x: np.ndarray) -> float:
        """Evaluate (for minimization)."""
        x = np.clip(x, self.bounds[0], self.bounds[1])
        
        # Global optimum basin (narrow but deep)
        dist_global = np.sum(x ** 2)
        f_global = dist_global  # Minimum at origin
        
        # Deceptive basin (wide but shallow)
        dist_deceptive = np.sum((x - self.deceptive_center) ** 2)
        f_deceptive = 0.5 * dist_deceptive + 5.0  # Minimum at (3,3,...) but higher
        
        # The deceptive basin has larger attraction region
        return min(f_global, f_deceptive)
    
    def is_in_deceptive_basin(self, x: np.ndarray, threshold: float = 1.0) -> bool:
        """Check if in deceptive basin."""
        return np.linalg.norm(x - self.deceptive_center) < np.linalg.norm(x)


class CompositeDeceptive:
    """
    Composite Deceptive Function
    
    Combines multiple deceptive components with rotation and shifting
    to create a challenging landscape that tests semantic understanding.
    """
    
    def __init__(self, dim: int = 10, n_deceptive_basins: int = 5):
        self.dim = dim
        self.n_basins = n_deceptive_basins
        self.bounds = (-10.0, 10.0)
        self.name = f"CompositeDeceptive_{dim}D"
        
        # Generate random deceptive basin centers
        np.random.seed(42)  # Reproducibility
        self.basin_centers = np.random.uniform(-8, 8, (n_deceptive_basins, dim))
        self.basin_depths = np.random.uniform(5, 15, n_deceptive_basins)
        self.basin_widths = np.random.uniform(1, 3, n_deceptive_basins)
        
        # Global optimum at origin
        self.global_optimum = 0.0
    
    def evaluate(self, x: np.ndarray) -> float:
        """Evaluate composite deceptive function."""
        x = np.clip(x, self.bounds[0], self.bounds[1])
        
        # Base Rastrigin-like function (many local optima)
        base = 10 * self.dim + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))
        
        # Add deceptive basins
        for i in range(self.n_basins):
            dist = np.linalg.norm(x - self.basin_centers[i])
            # Gaussian-shaped deceptive basin
            basin_contribution = -self.basin_depths[i] * np.exp(-dist**2 / (2 * self.basin_widths[i]**2))
            base += basin_contribution
        
        return base


class MassivelyMultimodalDeceptive:
    """
    Massively Multimodal Deceptive Function
    
    A function with exponentially many local optima where most lead to
    deceptive regions. Tests the ability to recognize global structure.
    """
    
    def __init__(self, dim: int = 10):
        self.dim = dim
        self.bounds = (-5.12, 5.12)
        self.global_optimum = 0.0
        self.name = f"MassiveMultimodal_{dim}D"
    
    def evaluate(self, x: np.ndarray) -> float:
        """Evaluate function."""
        x = np.clip(x, self.bounds[0], self.bounds[1])
        
        # Modified Rastrigin with deceptive gradient
        A = 10
        
        # Standard Rastrigin term
        rastrigin = A * self.dim + np.sum(x**2 - A * np.cos(2 * np.pi * x))
        
        # Add deceptive gradient that points away from origin
        deceptive_gradient = -0.5 * np.sum(x)  # Encourages moving to positive values
        
        # Add false global minimum region
        false_min_center = np.ones(self.dim) * 4.0
        false_min_attraction = -20 * np.exp(-np.sum((x - false_min_center)**2) / 10)
        
        return rastrigin + deceptive_gradient + false_min_attraction


# =============================================================================
# Experiment Runner
# =============================================================================

class DeceptiveFunctionExperiment:
    """
    Experiment runner for deceptive function benchmarks.
    
    Compares SLIM-SACCCA against numerical adaptation methods to validate
    the hypothesis that semantic guidance can overcome deceptive landscapes.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.results = {}
    
    def _default_config(self) -> Dict:
        return {
            'n_runs': 30,
            'max_iter': 500,
            'pop_size': 50,
            'dim': 10,
            'seed': 42
        }
    
    def run_single_optimizer(self, 
                            optimizer_class,
                            problem: object,
                            run_id: int) -> DeceptiveFunctionResult:
        """Run a single optimizer on a deceptive problem."""
        np.random.seed(self.config['seed'] + run_id)
        
        start_time = time.time()
        
        # Initialize optimizer
        optimizer = optimizer_class(
            objective_func=problem.evaluate,
            dim=problem.dim,
            bounds=problem.bounds,
            config=self.config
        )
        
        # Run optimization
        best_pos, best_fit, history = optimizer.optimize(verbose=False)
        
        total_time = time.time() - start_time
        
        # Analyze results
        found_global = best_fit < (problem.global_optimum + 1.0) if hasattr(problem, 'global_optimum') else False
        
        # Find when escaped deceptive basin (if applicable)
        time_to_escape = None
        if hasattr(problem, 'is_in_deceptive_basin'):
            fitness_history = history.get('fitness_history', [best_fit])
            # This is simplified - in practice would track position history
        
        return DeceptiveFunctionResult(
            name=problem.name,
            global_optimum=getattr(problem, 'global_optimum', 0.0),
            deceptive_optimum=getattr(problem, 'deceptive_optimum', float('inf')),
            found_global=found_global,
            final_fitness=best_fit,
            convergence_history=history.get('fitness_history', [best_fit]),
            time_to_escape=time_to_escape,
            total_time=total_time
        )
    
    def run_comparison_experiment(self, 
                                  problems: List[object] = None,
                                  algorithms: Dict[str, type] = None) -> Dict:
        """
        Run full comparison experiment on deceptive functions.
        
        Args:
            problems: List of deceptive problem instances
            algorithms: Dictionary mapping algorithm names to classes
            
        Returns:
            Dictionary containing all experimental results
        """
        if problems is None:
            dim = self.config['dim']
            problems = [
                DeceptiveTrap(dim=dim),
                TwoMaxFunction(dim=dim),
                CompositeDeceptive(dim=dim),
                MassivelyMultimodalDeceptive(dim=dim)
            ]
        
        if algorithms is None:
            # Import available algorithms
            try:
                from core.integration import LLMRLCCCAOptimizer
                from core.enhanced_ccca import EnhancedCCCA
                from baselines.de import DE
                from baselines.pso import PSO
                
                algorithms = {
                    'SLIM-SACCCA': LLMRLCCCAOptimizer,
                    'EnhancedCCCA': EnhancedCCCA,
                    'DE': DE,
                    'PSO': PSO
                }
            except ImportError as e:
                logger.warning(f"Could not import all algorithms: {e}")
                algorithms = {}
        
        results = {}
        n_runs = self.config['n_runs']
        
        for problem in problems:
            logger.info(f"\n{'='*60}")
            logger.info(f"Testing: {problem.name}")
            logger.info(f"{'='*60}")
            
            problem_results = {}
            
            for alg_name, alg_class in algorithms.items():
                logger.info(f"  Running {alg_name}...")
                
                run_results = []
                found_global_count = 0
                
                for run in range(n_runs):
                    try:
                        result = self.run_single_optimizer(alg_class, problem, run)
                        run_results.append(result)
                        if result.found_global:
                            found_global_count += 1
                    except Exception as e:
                        logger.error(f"    Run {run} failed: {e}")
                
                if run_results:
                    fitness_values = [r.final_fitness for r in run_results]
                    
                    problem_results[alg_name] = {
                        'mean': np.mean(fitness_values),
                        'std': np.std(fitness_values),
                        'best': np.min(fitness_values),
                        'worst': np.max(fitness_values),
                        'success_rate': found_global_count / len(run_results),
                        'avg_time': np.mean([r.total_time for r in run_results])
                    }
                    
                    logger.info(f"    Mean: {problem_results[alg_name]['mean']:.4f}")
                    logger.info(f"    Success Rate: {problem_results[alg_name]['success_rate']:.2%}")
            
            results[problem.name] = problem_results
        
        self.results = results
        return results
    
    def analyze_deception_resistance(self) -> Dict:
        """
        Analyze how well each algorithm resists deceptive landscapes.
        
        Returns:
            Dictionary containing deception resistance metrics
        """
        if not self.results:
            raise ValueError("No results to analyze. Run experiment first.")
        
        analysis = {}
        
        for problem_name, problem_results in self.results.items():
            if 'SLIM-SACCCA' not in problem_results:
                continue
            
            llm_result = problem_results['SLIM-SACCCA']
            
            for alg_name, alg_result in problem_results.items():
                if alg_name == 'SLIM-SACCCA':
                    continue
                
                # Calculate relative improvement
                if alg_result['mean'] != 0:
                    improvement = (alg_result['mean'] - llm_result['mean']) / abs(alg_result['mean'])
                else:
                    improvement = 0
                
                # Success rate difference
                success_diff = llm_result['success_rate'] - alg_result['success_rate']
                
                key = f"{problem_name}_{alg_name}"
                analysis[key] = {
                    'llm_mean': llm_result['mean'],
                    'baseline_mean': alg_result['mean'],
                    'improvement': improvement,
                    'llm_success_rate': llm_result['success_rate'],
                    'baseline_success_rate': alg_result['success_rate'],
                    'success_rate_improvement': success_diff
                }
        
        return analysis
    
    def generate_report(self, output_path: str = None) -> str:
        """Generate a detailed report of the deceptive function experiments."""
        if not self.results:
            return "No results to report."
        
        report = []
        report.append("=" * 70)
        report.append("DECEPTIVE FUNCTION EXPERIMENT REPORT")
        report.append("Validation of RQ1: Semantic Guidance vs Numerical Adaptation")
        report.append("=" * 70)
        report.append("")
        
        for problem_name, problem_results in self.results.items():
            report.append(f"\n{'─'*50}")
            report.append(f"Problem: {problem_name}")
            report.append(f"{'─'*50}")
            
            # Sort by mean fitness
            sorted_results = sorted(problem_results.items(), key=lambda x: x[1]['mean'])
            
            report.append(f"{'Algorithm':<20} {'Mean':>12} {'Std':>12} {'Success':>10}")
            report.append("-" * 56)
            
            for rank, (alg, res) in enumerate(sorted_results, 1):
                marker = " ★" if alg == 'SLIM-SACCCA' else ""
                report.append(
                    f"{alg:<20} {res['mean']:>12.4f} {res['std']:>12.4f} "
                    f"{res['success_rate']:>9.1%}{marker}"
                )
        
        # Summary
        report.append("\n" + "=" * 70)
        report.append("SUMMARY: Deception Resistance Analysis")
        report.append("=" * 70)
        
        analysis = self.analyze_deception_resistance()
        
        total_improvement = 0
        total_success_improvement = 0
        count = 0
        
        for key, metrics in analysis.items():
            report.append(f"\n{key}:")
            report.append(f"  Fitness Improvement: {metrics['improvement']:+.2%}")
            report.append(f"  Success Rate Improvement: {metrics['success_rate_improvement']:+.2%}")
            
            total_improvement += metrics['improvement']
            total_success_improvement += metrics['success_rate_improvement']
            count += 1
        
        if count > 0:
            report.append(f"\n{'─'*50}")
            report.append(f"Average Fitness Improvement: {total_improvement/count:+.2%}")
            report.append(f"Average Success Rate Improvement: {total_success_improvement/count:+.2%}")
        
        report.append("\n" + "=" * 70)
        report.append("CONCLUSION")
        report.append("=" * 70)
        
        if total_improvement > 0 and total_success_improvement > 0:
            report.append(
                "✅ SLIM-SACCCA demonstrates superior deception resistance.\n"
                "   Semantic guidance successfully helps escape deceptive basins\n"
                "   where numerical adaptation methods get trapped."
            )
        else:
            report.append(
                "⚠️ Results are mixed. Further investigation needed on\n"
                "   the conditions under which semantic guidance provides benefits."
            )
        
        report_text = "\n".join(report)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Report saved to {output_path}")
        
        return report_text
    
    def save_results(self, output_path: str):
        """Save results to JSON file."""
        # Convert to serializable format
        serializable = {}
        for prob, algs in self.results.items():
            serializable[prob] = {}
            for alg, metrics in algs.items():
                serializable[prob][alg] = {
                    k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                    for k, v in metrics.items()
                }
        
        with open(output_path, 'w') as f:
            json.dump(serializable, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")


# =============================================================================
# Standalone Deceptive Function Implementations for Testing
# =============================================================================

def create_deceptive_benchmark_suite(dim: int = 10) -> List[object]:
    """Create a suite of deceptive benchmark functions."""
    return [
        DeceptiveTrap(dim=dim, a=5.0, b=4.8, z=4.0),
        TwoMaxFunction(dim=dim),
        CompositeDeceptive(dim=dim, n_deceptive_basins=5),
        MassivelyMultimodalDeceptive(dim=dim)
    ]


# =============================================================================
# Main Execution
# =============================================================================

def main():
    """Run deceptive function experiments."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Deceptive Function Experiments')
    parser.add_argument('--dim', type=int, default=10, help='Problem dimension')
    parser.add_argument('--runs', type=int, default=30, help='Number of runs')
    parser.add_argument('--output', type=str, default='results/deceptive',
                       help='Output directory')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure experiment
    config = {
        'n_runs': args.runs,
        'max_iter': 500,
        'pop_size': 50,
        'dim': args.dim,
        'seed': 42
    }
    
    # Run experiment
    experiment = DeceptiveFunctionExperiment(config)
    
    logger.info("Starting Deceptive Function Experiments...")
    logger.info(f"Configuration: {config}")
    
    # Create problems
    problems = create_deceptive_benchmark_suite(args.dim)
    
    # Log created benchmark suite
    logger.info(f"\nCreated {len(problems)} deceptive benchmark functions:")
    for p in problems:
        logger.info(f"  - {p.name}")
        logger.info(f"    Bounds: {p.bounds}")
        if hasattr(p, 'global_optimum'):
            logger.info(f"    Global Optimum: {p.global_optimum}")
    
    # Save problem definitions
    problem_info = {
        p.name: {
            'dim': p.dim,
            'bounds': p.bounds,
            'global_optimum': getattr(p, 'global_optimum', None),
            'deceptive_optimum': getattr(p, 'deceptive_optimum', None)
        }
        for p in problems
    }
    
    with open(output_dir / 'deceptive_problems.json', 'w') as f:
        json.dump(problem_info, f, indent=2)
    
    logger.info(f"\nProblem definitions saved to {output_dir / 'deceptive_problems.json'}")
    logger.info("\nTo run full experiments, use:")
    logger.info("  python experiments/run_planB_experiments.py --mode trap")


if __name__ == '__main__':
    main()

