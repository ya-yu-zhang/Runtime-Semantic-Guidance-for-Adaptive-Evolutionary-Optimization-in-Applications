"""
Bayesian Statistical Analysis for Evolutionary Algorithm Comparison

Based on MIT Press Evolutionary Computation 2024 recommendations.
Provides probabilistic interpretation of algorithm performance.

References:
    Benavoli et al. (2016). Time for a Change: A Tutorial for 
    Comparing Multiple Classifiers Through Bayesian Analysis.
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

# Try to import baycomp
try:
    import baycomp
    BAYCOMP_AVAILABLE = True
except ImportError:
    BAYCOMP_AVAILABLE = False
    warnings.warn(
        "baycomp not available. Install with: pip install baycomp\n"
        "Bayesian analysis will be skipped.",
        ImportWarning
    )


class BayesianAnalyzer:
    """
    Bayesian Statistical Analysis for Algorithm Comparison
    
    Provides:
    - Bayesian signed-rank test
    - Probability of superiority
    - Region of Practical Equivalence (ROPE) analysis
    """
    
    def __init__(self, rope: float = 0.01):
        """
        Args:
            rope: Region of Practical Equivalence threshold
                  Default 0.01 means differences < 1% are considered equivalent
        """
        self.rope = rope
        
        if not BAYCOMP_AVAILABLE:
            print("Warning: baycomp not available. Bayesian analysis disabled.")
    
    def compare_two_algorithms(
        self,
        alg1_results: np.ndarray,
        alg2_results: np.ndarray,
        alg1_name: str = "Algorithm 1",
        alg2_name: str = "Algorithm 2"
    ) -> Dict:
        """
        Bayesian comparison of two algorithms
        
        Args:
            alg1_results: Results from algorithm 1 (n_runs,)
            alg2_results: Results from algorithm 2 (n_runs,)
            alg1_name: Name of algorithm 1
            alg2_name: Name of algorithm 2
        
        Returns:
            Dictionary with:
            - p_worse: P(alg1 worse than alg2)
            - p_equivalent: P(practically equivalent)
            - p_better: P(alg1 better than alg2)
            - conclusion: Textual interpretation
        """
        if not BAYCOMP_AVAILABLE:
            return {
                'error': 'baycomp not available',
                'p_worse': None,
                'p_equivalent': None,
                'p_better': None,
                'conclusion': 'N/A'
            }
        
        # Ensure arrays
        alg1_results = np.asarray(alg1_results).flatten()
        alg2_results = np.asarray(alg2_results).flatten()
        
        # Bayesian signed-rank test
        # Note: For minimization, we compare alg1 vs alg2
        # p_left = P(alg1 < alg2) = P(alg1 better)
        # p_right = P(alg1 > alg2) = P(alg1 worse)
        
        p_left, p_rope, p_right = baycomp.two_on_single(
            alg1_results,
            alg2_results,
            rope=self.rope,
            runs=100000  # MCMC samples
        )
        
        # For minimization problems:
        # p_left = P(alg1 better)
        # p_right = P(alg1 worse)
        
        result = {
            'alg1_name': alg1_name,
            'alg2_name': alg2_name,
            'p_worse': float(p_right),
            'p_equivalent': float(p_rope),
            'p_better': float(p_left),
            'rope_threshold': self.rope,
            'conclusion': self._interpret_probabilities(p_left, p_rope, p_right),
            'recommendation': self._get_recommendation(p_left, p_rope, p_right)
        }
        
        return result
    
    def _interpret_probabilities(
        self,
        p_better: float,
        p_equivalent: float,
        p_worse: float
    ) -> str:
        """
        Interpret Bayesian probabilities
        
        Args:
            p_better: P(algorithm 1 better than algorithm 2)
            p_equivalent: P(practically equivalent)
            p_worse: P(algorithm 1 worse than algorithm 2)
        
        Returns:
            Textual interpretation
        """
        if p_better > 0.95:
            return "Very likely better (>95% probability)"
        elif p_better > 0.90:
            return "Highly likely better (>90% probability)"
        elif p_better > 0.75:
            return "Likely better (>75% probability)"
        elif p_equivalent > 0.50:
            return "Practically equivalent (>50% probability)"
        elif p_worse > 0.75:
            return "Likely worse (>75% probability)"
        elif p_worse > 0.90:
            return "Highly likely worse (>90% probability)"
        elif p_worse > 0.95:
            return "Very likely worse (>95% probability)"
        else:
            return "Inconclusive (no clear winner)"
    
    def _get_recommendation(
        self,
        p_better: float,
        p_equivalent: float,
        p_worse: float
    ) -> str:
        """Get actionable recommendation"""
        if p_better > 0.90:
            return "✓ Recommend Algorithm 1"
        elif p_worse > 0.90:
            return "✓ Recommend Algorithm 2"
        elif p_equivalent > 0.50:
            return "≈ Either algorithm acceptable"
        else:
            return "? Requires more data"
    
    def compare_multiple_algorithms(
        self,
        results_dict: Dict[str, np.ndarray],
        reference_algorithm: str = None
    ) -> Dict:
        """
        Compare multiple algorithms against a reference
        
        Args:
            results_dict: Dictionary mapping algorithm names to result arrays
            reference_algorithm: Name of reference (if None, uses first)
        
        Returns:
            Dictionary with pairwise comparisons
        """
        if not BAYCOMP_AVAILABLE:
            return {'error': 'baycomp not available'}
        
        algorithms = list(results_dict.keys())
        
        if reference_algorithm is None:
            reference_algorithm = algorithms[0]
        
        if reference_algorithm not in algorithms:
            raise ValueError(f"Reference {reference_algorithm} not in results")
        
        ref_results = results_dict[reference_algorithm]
        
        comparisons = {}
        
        for alg_name in algorithms:
            if alg_name == reference_algorithm:
                continue
            
            comparison = self.compare_two_algorithms(
                ref_results,
                results_dict[alg_name],
                alg1_name=reference_algorithm,
                alg2_name=alg_name
            )
            
            comparisons[alg_name] = comparison
        
        return {
            'reference': reference_algorithm,
            'comparisons': comparisons
        }
    
    def analyze_experiment_results(
        self,
        results_file: str,
        output_file: str = None
    ) -> Dict:
        """
        Analyze experiment results from JSON file
        
        Args:
            results_file: Path to results JSON file
            output_file: Path to save analysis (optional)
        
        Returns:
            Analysis results dictionary
        """
        if not BAYCOMP_AVAILABLE:
            print("Bayesian analysis skipped (baycomp not available)")
            return {'error': 'baycomp not available'}
        
        # Load results
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        # Organize by algorithm
        algorithm_results = {}
        
        for result in results:
            alg_name = result['algorithm']
            fitness = result['best_fitness']
            
            if alg_name not in algorithm_results:
                algorithm_results[alg_name] = []
            
            algorithm_results[alg_name].append(fitness)
        
        # Convert to arrays
        for alg in algorithm_results:
            algorithm_results[alg] = np.array(algorithm_results[alg])
        
        # Perform comparisons (assuming first algorithm is our method)
        algorithms = list(algorithm_results.keys())
        our_method = algorithms[0]  # Typically SLIM-SACCCA
        
        analysis = self.compare_multiple_algorithms(
            algorithm_results,
            reference_algorithm=our_method
        )
        
        # Save if requested
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(analysis, f, indent=2)
        
        return analysis
    
    def print_comparison_table(self, analysis: Dict):
        """
        Print formatted comparison table
        
        Args:
            analysis: Analysis results from compare_multiple_algorithms
        """
        if 'error' in analysis:
            print(f"Error: {analysis['error']}")
            return
        
        reference = analysis['reference']
        comparisons = analysis['comparisons']
        
        print("="*80)
        print(f"Bayesian Analysis: {reference} vs Other Algorithms")
        print("="*80)
        print(f"ROPE threshold: {self.rope} (practical equivalence)")
        print()
        
        print(f"{'Algorithm':<20} {'P(Worse)':<12} {'P(Equal)':<12} {'P(Better)':<12} {'Conclusion':<30}")
        print("-"*80)
        
        for alg_name, comp in comparisons.items():
            print(f"{alg_name:<20} "
                  f"{comp['p_worse']:<12.4f} "
                  f"{comp['p_equivalent']:<12.4f} "
                  f"{comp['p_better']:<12.4f} "
                  f"{comp['conclusion']:<30}")
        
        print("="*80)
        print()
        print("Interpretation:")
        print("  P(Worse): Probability that reference is worse than compared algorithm")
        print("  P(Equal): Probability of practical equivalence (within ROPE)")
        print("  P(Better): Probability that reference is better than compared algorithm")
        print()


def main():
    """
    Bayesian analysis entry point.

    Requires real experiment results.  Run the experiment pipeline first:
        python experiments/run_planB_experiments.py

    Then call BayesianAnalyzer programmatically with the actual result arrays.
    """
    print("Bayesian Statistical Analysis")
    print("=" * 70)

    if not BAYCOMP_AVAILABLE:
        print("ERROR: baycomp not installed")
        print("Install with: pip install baycomp")
        return

    print("Usage:")
    print("  1. Run experiments:  python experiments/run_planB_experiments.py")
    print("  2. Load real results from results/planB/planB_results.json")
    print("  3. Call BayesianAnalyzer.compare_multiple_algorithms(results, ref)")
    print()
    print("API example:")
    print("  analyzer = BayesianAnalyzer(rope=0.01)")
    print("  analysis = analyzer.compare_multiple_algorithms(results, 'SLIM-SACCCA')")
    print("  analyzer.print_comparison_table(analysis)")


if __name__ == "__main__":
    main()
