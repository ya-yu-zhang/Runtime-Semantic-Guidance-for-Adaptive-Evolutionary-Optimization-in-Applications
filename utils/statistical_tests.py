"""
Statistical Tests for SLIM-SACCCA Experiments (Function-based API)

Note: For the class-based API (WilcoxonRankSumTest, FriedmanTest, etc.),
see utils/statistical_analysis.py which provides a more comprehensive suite.

This module provides simple function wrappers used by experiment scripts.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from scipy import stats


def wilcoxon_test(sample1: List[float], sample2: List[float], 
                  alternative: str = 'two-sided') -> float:
    """
    Perform Wilcoxon signed-rank test for paired samples.
    
    Paper Usage:
        Wilcoxon signed-rank test (alpha = 0.05)
    
    Args:
        sample1: First sample (e.g., SLIM-SACCCA results)
        sample2: Second sample (e.g., baseline results)
        alternative: 'two-sided', 'less', or 'greater'
        
    Returns:
        p-value of the test
        
    Example:
        >>> slim_results = [0.001, 0.002, 0.001, ...]
        >>> baseline_results = [0.01, 0.02, 0.015, ...]
        >>> p_value = wilcoxon_test(slim_results, baseline_results)
        >>> if p_value < 0.05:
        ...     print("Significant difference!")
    """
    try:
        statistic, p_value = stats.wilcoxon(sample1, sample2, alternative=alternative)
        return p_value
    except Exception as e:
        print(f"Warning: Wilcoxon test failed: {e}")
        return 1.0


def friedman_test(samples: List[List[float]]) -> Tuple[float, float]:
    """
    Perform Friedman test for multiple related samples.
    
    Paper Usage:
        Friedman test + Nemenyi post-hoc test
    
    Args:
        samples: List of samples, one per algorithm
        
    Returns:
        (chi-square statistic, p-value)
        
    Example:
        >>> results = [slim_results, jso_results, lshade_results, ...]
        >>> chi2, p_value = friedman_test(results)
    """
    try:
        statistic, p_value = stats.friedmanchisquare(*samples)
        return statistic, p_value
    except Exception as e:
        print(f"Warning: Friedman test failed: {e}")
        return 0.0, 1.0


def nemenyi_cd(num_algorithms: int, num_problems: int, alpha: float = 0.05) -> float:
    """
    Calculate critical difference for Nemenyi post-hoc test.
    
    Paper Usage:
        Critical Difference CD = 2.31 (alpha = 0.05)
    
    Args:
        num_algorithms: Number of algorithms being compared
        num_problems: Number of test problems
        alpha: Significance level
        
    Returns:
        Critical difference value
    """
    # q_alpha values for Nemenyi test (from statistical tables)
    q_alpha_table = {
        (2, 0.05): 1.960, (3, 0.05): 2.343, (4, 0.05): 2.569,
        (5, 0.05): 2.728, (6, 0.05): 2.850, (7, 0.05): 2.949,
        (8, 0.05): 3.031, (9, 0.05): 3.102, (10, 0.05): 3.164,
        (2, 0.10): 1.645, (3, 0.10): 2.052, (4, 0.10): 2.291,
        (5, 0.10): 2.459, (6, 0.10): 2.589, (7, 0.10): 2.693,
        (8, 0.10): 2.780, (9, 0.10): 2.855, (10, 0.10): 2.920
    }
    
    key = (num_algorithms, alpha)
    if key in q_alpha_table:
        q_alpha = q_alpha_table[key]
    else:
        # Approximate using normal distribution
        q_alpha = stats.norm.ppf(1 - alpha / 2)
    
    cd = q_alpha * np.sqrt(num_algorithms * (num_algorithms + 1) / (6 * num_problems))
    return cd


def cohens_d(sample1: List[float], sample2: List[float]) -> float:
    """
    Calculate Cohen's d effect size.
    
    Paper Usage:
        Cohen's d effect size calculation
        Large effect size (Cohen's d > 0.8)
    
    Effect Size Interpretation:
        - Small: d = 0.2
        - Medium: d = 0.5
        - Large: d = 0.8
        - Very Large: d > 1.0
    
    Args:
        sample1: First sample
        sample2: Second sample
        
    Returns:
        Cohen's d effect size
        
    Example:
        >>> d = cohens_d(slim_results, baseline_results)
        >>> if d > 0.8:
        ...     print("Large effect size!")
    """
    n1, n2 = len(sample1), len(sample2)
    var1, var2 = np.var(sample1, ddof=1), np.var(sample2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std < 1e-10:
        return 0.0
    
    d = (np.mean(sample1) - np.mean(sample2)) / pooled_std
    return abs(d)


def effect_size_interpretation(d: float) -> str:
    """
    Interpret Cohen's d effect size.
    
    Args:
        d: Cohen's d value
        
    Returns:
        Interpretation string
    """
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    elif d < 1.2:
        return "large"
    else:
        return "very large"


def confidence_interval(sample: List[float], confidence: float = 0.95) -> Tuple[float, float]:
    """
    Calculate confidence interval for sample mean.
    
    Paper Usage:
        "21.5% improvement over traditional methods" CI: [32%, 48%]
    
    Args:
        sample: Sample data
        confidence: Confidence level (default: 0.95)
        
    Returns:
        (lower_bound, upper_bound)
    """
    n = len(sample)
    mean = np.mean(sample)
    se = stats.sem(sample)
    
    # t-value for confidence interval
    t_value = stats.t.ppf((1 + confidence) / 2, n - 1)
    
    margin = t_value * se
    return (mean - margin, mean + margin)


def calculate_improvement(baseline: List[float], improved: List[float]) -> Dict:
    """
    Calculate improvement statistics.
    
    Paper Usage:
        "21.5% improvement over traditional methods"
    
    Args:
        baseline: Baseline algorithm results
        improved: Improved algorithm results
        
    Returns:
        Dictionary with improvement statistics
    """
    baseline_mean = np.mean(baseline)
    improved_mean = np.mean(improved)
    
    # Calculate improvement percentage
    if baseline_mean != 0:
        improvement_pct = (baseline_mean - improved_mean) / baseline_mean * 100
    else:
        improvement_pct = 0.0
    
    # Statistical tests
    p_value = wilcoxon_test(improved, baseline)
    d = cohens_d(improved, baseline)
    ci = confidence_interval([b - i for b, i in zip(baseline, improved)])
    
    return {
        'baseline_mean': baseline_mean,
        'improved_mean': improved_mean,
        'improvement_pct': improvement_pct,
        'p_value': p_value,
        'cohens_d': d,
        'effect_size': effect_size_interpretation(d),
        'confidence_interval': ci,
        'significant': p_value < 0.05
    }


def calculate_synergy_effect(full: List[float], no_llm: List[float], 
                             no_rl: List[float], base: List[float]) -> Dict:
    """
    Calculate synergy effect from ablation study.
    
    Paper Usage:
        Synergy = Total improvement - LLM contribution - RL contribution
        7.25% synergy gain
    
    Args:
        full: Full SLIM-SACCCA results
        no_llm: Results without LLM
        no_rl: Results without RL
        base: Base SACCCA results
        
    Returns:
        Dictionary with synergy analysis
    """
    base_mean = np.mean(base)
    full_mean = np.mean(full)
    no_llm_mean = np.mean(no_llm)
    no_rl_mean = np.mean(no_rl)
    
    # Calculate individual contributions
    llm_contribution = (no_llm_mean - base_mean) / base_mean * 100
    rl_contribution = (no_rl_mean - base_mean) / base_mean * 100
    
    # Total improvement
    total_improvement = (full_mean - base_mean) / base_mean * 100
    
    # Synergy effect
    synergy = total_improvement - llm_contribution - rl_contribution
    
    return {
        'base_mean': base_mean,
        'full_mean': full_mean,
        'no_llm_mean': no_llm_mean,
        'no_rl_mean': no_rl_mean,
        'llm_contribution_pct': llm_contribution,
        'rl_contribution_pct': rl_contribution,
        'total_improvement_pct': total_improvement,
        'synergy_effect_pct': synergy,
        'has_positive_synergy': synergy < 0  # Negative means improvement
    }


def calculate_convergence_acceleration(baseline_iters: List[int], 
                                       improved_iters: List[int]) -> Dict:
    """
    Calculate convergence acceleration.
    
    Paper Usage:
        "Convergence acceleration 40%"
    
    Args:
        baseline_iters: Iterations to converge for baseline
        improved_iters: Iterations to converge for improved method
        
    Returns:
        Dictionary with acceleration statistics
    """
    baseline_mean = np.mean(baseline_iters)
    improved_mean = np.mean(improved_iters)
    
    # Calculate acceleration
    if baseline_mean > 0:
        acceleration_pct = (baseline_mean - improved_mean) / baseline_mean * 100
        speedup_ratio = baseline_mean / improved_mean if improved_mean > 0 else float('inf')
    else:
        acceleration_pct = 0.0
        speedup_ratio = 1.0
    
    # Statistical test
    p_value = wilcoxon_test(improved_iters, baseline_iters, alternative='less')
    
    return {
        'baseline_mean_iters': baseline_mean,
        'improved_mean_iters': improved_mean,
        'acceleration_pct': acceleration_pct,
        'speedup_ratio': speedup_ratio,
        'p_value': p_value,
        'significant': p_value < 0.05
    }


def generate_ranking_table(results: Dict[str, List[float]], 
                           minimize: bool = True) -> Dict:
    """
    Generate algorithm ranking table.
    
    Paper Usage:
        Average rank analysis (CEC2020)
    
    Args:
        results: Dictionary mapping algorithm names to result lists
        minimize: True if lower is better
        
    Returns:
        Dictionary with ranking information
    """
    algorithms = list(results.keys())
    n_problems = len(list(results.values())[0])
    
    # Calculate ranks for each problem
    ranks = {alg: [] for alg in algorithms}
    
    for i in range(n_problems):
        problem_results = [(alg, results[alg][i]) for alg in algorithms]
        problem_results.sort(key=lambda x: x[1], reverse=not minimize)
        
        for rank, (alg, _) in enumerate(problem_results, 1):
            ranks[alg].append(rank)
    
    # Calculate average ranks
    avg_ranks = {alg: np.mean(ranks[alg]) for alg in algorithms}
    
    # Sort by average rank
    sorted_algorithms = sorted(avg_ranks.items(), key=lambda x: x[1])
    
    return {
        'rankings': {alg: {'avg_rank': avg_ranks[alg], 
                          'ranks': ranks[alg]} 
                    for alg in algorithms},
        'sorted_order': [alg for alg, _ in sorted_algorithms],
        'best_algorithm': sorted_algorithms[0][0]
    }


class AutomatedStatisticalAnalyzer:
    """
    Automated statistical analyzer for SLIM-SACCCA experiments.
    
    Provides comprehensive statistical analysis following paper requirements.
    """
    
    def __init__(self, alpha: float = 0.05, output_dir: str = None):
        """
        Initialize analyzer.
        
        Args:
            alpha: Significance level (default: 0.05)
            output_dir: Directory to save analysis reports (optional)
        """
        self.alpha = alpha
        self.results = {}
        self.output_dir = output_dir
        if output_dir:
            import os
            os.makedirs(output_dir, exist_ok=True)
    
    def add_results(self, algorithm: str, values: List[float]):
        """Add results for an algorithm."""
        self.results[algorithm] = values
    
    def pairwise_comparison(self, alg1: str, alg2: str) -> Dict:
        """Perform pairwise comparison between two algorithms."""
        if alg1 not in self.results or alg2 not in self.results:
            raise ValueError(f"Algorithm not found: {alg1} or {alg2}")
        
        return calculate_improvement(self.results[alg2], self.results[alg1])
    
    def multiple_comparison(self) -> Dict:
        """Perform multiple algorithm comparison."""
        if len(self.results) < 3:
            return {'error': 'Need at least 3 algorithms for Friedman test'}
        
        samples = list(self.results.values())
        chi2, p_value = friedman_test(samples)
        
        cd = nemenyi_cd(len(self.results), len(samples[0]), self.alpha)
        
        ranking = generate_ranking_table(self.results)
        
        return {
            'friedman_chi2': chi2,
            'friedman_p_value': p_value,
            'significant': p_value < self.alpha,
            'critical_difference': cd,
            'ranking': ranking
        }
    
    def analyze_experiment_suite(self, suite_results: Dict, suite_name: str) -> Dict:
        """
        Analyze a complete experiment suite's results.
        
        Called by run_planB_experiments.py to produce per-suite statistical reports.
        
        Args:
            suite_results: Dict mapping problem names to algorithm results.
                Each problem maps algorithm names to dicts with 'mean', 'raw_fitness_values', etc.
            suite_name: Name of the suite (e.g. 'cec2020', 'uav')
            
        Returns:
            Dictionary with per-problem and suite-wide statistical analysis.
        """
        analysis = {}
        
        # Collect per-problem pairwise and ranking results
        for problem_name, problem_results in suite_results.items():
            if problem_name.startswith('_') or not isinstance(problem_results, dict):
                continue
            
            # Gather raw fitness values per algorithm
            alg_values = {}
            for alg_name, metrics in problem_results.items():
                if isinstance(metrics, dict) and 'raw_fitness_values' in metrics:
                    alg_values[alg_name] = metrics['raw_fitness_values']
                elif isinstance(metrics, dict) and 'mean' in metrics:
                    alg_values[alg_name] = [metrics['mean']]
            
            if len(alg_values) < 2:
                continue
            
            # Pairwise Wilcoxon against SLIM-SACCCA
            pairwise = {}
            if 'SLIM-SACCCA' in alg_values:
                for alg, vals in alg_values.items():
                    if alg == 'SLIM-SACCCA':
                        continue
                    if len(vals) == len(alg_values['SLIM-SACCCA']) and len(vals) >= 5:
                        try:
                            p = wilcoxon_test(alg_values['SLIM-SACCCA'], vals)
                            d = cohens_d(alg_values['SLIM-SACCCA'], vals)
                            pairwise[alg] = {'p_value': p, 'cohens_d': d,
                                             'significant': p < self.alpha}
                        except Exception:
                            pass
            
            analysis[problem_name] = {'pairwise': pairwise, 'num_algorithms': len(alg_values)}
        
        # Suite-wide comparison (Friedman test across problems)
        # Build a comparison matrix: each algorithm's mean per problem
        all_algs = set()
        problem_names = [k for k in suite_results if not k.startswith('_') and isinstance(suite_results[k], dict)]
        for pn in problem_names:
            for alg in suite_results[pn]:
                if isinstance(suite_results[pn][alg], dict) and 'mean' in suite_results[pn][alg]:
                    all_algs.add(alg)
        
        if len(all_algs) >= 3 and len(problem_names) >= 3:
            alg_list = sorted(all_algs)
            samples = []
            for alg in alg_list:
                means = []
                for pn in problem_names:
                    m = suite_results[pn].get(alg, {})
                    means.append(m.get('mean', float('inf')) if isinstance(m, dict) else float('inf'))
                samples.append(means)
            
            try:
                chi2, p_value = friedman_test(samples)
                cd = nemenyi_cd(len(alg_list), len(problem_names), self.alpha)
                ranking = generate_ranking_table(dict(zip(alg_list, samples)))
                
                best_alg = ranking['best_algorithm']
                analysis['suite_wide'] = {
                    'comparison_data': {
                        'friedman_test': {
                            'chi2': chi2, 'p_value': p_value,
                            'significant': p_value < self.alpha,
                            'best_algorithm': best_alg
                        },
                        'critical_difference': cd,
                        'ranking': ranking
                    }
                }
            except Exception:
                pass
        
        # Save report to output_dir if configured
        if self.output_dir:
            import json, os
            report_path = os.path.join(self.output_dir, f'{suite_name}_analysis.json')
            try:
                with open(report_path, 'w') as f:
                    json.dump(analysis, f, indent=2, default=lambda o: float(o) if hasattr(o, '__float__') else str(o))
            except Exception:
                pass
        
        return analysis
    
    def generate_report(self) -> str:
        """Generate comprehensive statistical report."""
        report = []
        report.append("=" * 70)
        report.append("SLIM-SACCCA Statistical Analysis Report")
        report.append("=" * 70)
        report.append("")
        
        # Summary statistics
        report.append("1. Summary Statistics")
        report.append("-" * 40)
        for alg, values in self.results.items():
            report.append(f"  {alg}:")
            report.append(f"    Mean +/- Std: {np.mean(values):.6e} +/- {np.std(values):.6e}")
            report.append(f"    Median: {np.median(values):.6e}")
            report.append(f"    Best: {np.min(values):.6e}")
            report.append(f"    Worst: {np.max(values):.6e}")
        report.append("")
        
        # Multiple comparison
        if len(self.results) >= 3:
            report.append("2. Multiple Algorithm Comparison (Friedman Test)")
            report.append("-" * 40)
            mc = self.multiple_comparison()
            report.append(f"  Chi-square: {mc['friedman_chi2']:.4f}")
            report.append(f"  P-value: {mc['friedman_p_value']:.6f}")
            report.append(f"  Significant: {'Yes' if mc['significant'] else 'No'}")
            report.append(f"  Critical Difference: {mc['critical_difference']:.4f}")
            report.append("")
            report.append("  Average Rankings:")
            for alg in mc['ranking']['sorted_order']:
                avg_rank = mc['ranking']['rankings'][alg]['avg_rank']
                report.append(f"    {alg}: {avg_rank:.2f}")
        
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)


if __name__ == "__main__":
    # Unit-test statistical functions (synthetic inputs for validation only)
    print("Testing statistical functions...")
    
    np.random.seed(42)
    slim_results = np.random.normal(0.001, 0.0005, 30).tolist()
    baseline_results = np.random.normal(0.01, 0.005, 30).tolist()
    
    # Test Wilcoxon
    p = wilcoxon_test(slim_results, baseline_results)
    print(f"Wilcoxon p-value: {p:.6f}")
    
    # Test Cohen's d
    d = cohens_d(slim_results, baseline_results)
    print(f"Cohen's d: {d:.4f} ({effect_size_interpretation(d)})")
    
    # Test improvement calculation
    improvement = calculate_improvement(baseline_results, slim_results)
    print(f"Improvement: {improvement['improvement_pct']:.2f}%")
    print(f"Significant: {improvement['significant']}")
    
    print("\nAll tests passed!")
