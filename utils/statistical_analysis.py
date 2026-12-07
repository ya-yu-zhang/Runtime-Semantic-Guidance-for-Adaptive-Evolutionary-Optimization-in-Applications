"""
Statistical Analysis Framework for SCI Publications
====================================================

Comprehensive statistical analysis tools meeting IEEE TEVC standards:
1. Wilcoxon Rank-Sum Test (Mann-Whitney U)
2. Friedman Test with Nemenyi Post-Hoc
3. Effect Size (Cohen's d, Cliff's delta)
4. Win/Tie/Loss Analysis
5. Critical Difference Diagram
6. Bootstrap Confidence Intervals

All tests follow the guidelines in:
- Derrac et al. (2011) "A practical tutorial on the use of nonparametric 
  statistical tests as a methodology for comparing evolutionary and swarm 
  intelligence algorithms"
- IEEE CEC Competition guidelines

Author: SLIM-SACCCA Research Team
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
from dataclasses import dataclass
import warnings


@dataclass
class StatisticalTestResult:
    """Result of a statistical test"""
    test_name: str
    statistic: float
    p_value: float
    significant: bool  # At alpha=0.05
    effect_size: float = None
    effect_interpretation: str = None
    
    def __str__(self) -> str:
        sig = "✓ Significant" if self.significant else "✗ Not significant"
        effect = f", Effect: {self.effect_interpretation}" if self.effect_interpretation else ""
        return f"{self.test_name}: stat={self.statistic:.4f}, p={self.p_value:.4e} ({sig}{effect})"


class WilcoxonRankSumTest:
    """
    Wilcoxon Rank-Sum Test (Mann-Whitney U Test)
    
    Non-parametric test for comparing two independent samples.
    Recommended for algorithm comparison when normality cannot be assumed.
    
    Reference:
        Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of 
        two random variables is stochastically larger than the other.
    """
    
    @staticmethod
    def test(
        sample1: np.ndarray, 
        sample2: np.ndarray,
        alternative: str = 'two-sided',
        alpha: float = 0.05
    ) -> StatisticalTestResult:
        """
        Perform Wilcoxon rank-sum test
        
        Args:
            sample1: First sample (e.g., proposed algorithm results)
            sample2: Second sample (e.g., baseline algorithm results)
            alternative: 'two-sided', 'less', or 'greater'
            alpha: Significance level
            
        Returns:
            StatisticalTestResult with test details
        """
        try:
            statistic, p_value = stats.mannwhitneyu(
                sample1, sample2, 
                alternative=alternative,
                method='auto'
            )
            
            # Calculate effect size (Cliff's delta)
            effect_size = CliffsDelta.calculate(sample1, sample2)
            effect_interp = CliffsDelta.interpret(effect_size)
            
            return StatisticalTestResult(
                test_name="Wilcoxon Rank-Sum",
                statistic=float(statistic),
                p_value=float(p_value),
                significant=p_value < alpha,
                effect_size=effect_size,
                effect_interpretation=effect_interp
            )
        except Exception as e:
            warnings.warn(f"Wilcoxon test failed: {e}")
            return StatisticalTestResult(
                test_name="Wilcoxon Rank-Sum",
                statistic=0.0,
                p_value=1.0,
                significant=False
            )


class FriedmanTest:
    """
    Friedman Test with Nemenyi Post-Hoc Analysis
    
    Non-parametric test for comparing multiple algorithms across multiple problems.
    Standard in evolutionary computation algorithm comparison.
    
    Reference:
        Friedman, M. (1940). A comparison of alternative tests of significance 
        for the problem of m rankings.
    """
    
    @staticmethod
    def test(
        data: Dict[str, List[float]],
        alpha: float = 0.05
    ) -> Tuple[StatisticalTestResult, np.ndarray, float]:
        """
        Perform Friedman test
        
        Args:
            data: Dictionary of algorithm_name -> list of results
                  Each list should have the same length (one per problem)
            alpha: Significance level
            
        Returns:
            (test_result, mean_ranks, critical_difference)
        """
        # Convert to matrix format (problems x algorithms)
        algorithms = list(data.keys())
        n_algorithms = len(algorithms)
        n_problems = len(data[algorithms[0]])
        
        # Build data matrix
        matrix = np.zeros((n_problems, n_algorithms))
        for j, alg in enumerate(algorithms):
            matrix[:, j] = data[alg]
        
        # Rank each row (problem) - lower is better
        ranks = np.zeros_like(matrix)
        for i in range(n_problems):
            ranks[i] = stats.rankdata(matrix[i])
        
        # Mean ranks
        mean_ranks = np.mean(ranks, axis=0)
        
        # Friedman statistic
        try:
            stat, p_value = stats.friedmanchisquare(*[matrix[:, j] for j in range(n_algorithms)])
        except Exception:
            stat, p_value = 0.0, 1.0
        
        # Nemenyi critical difference
        q_alpha = {
            2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
            7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
            12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391
        }
        
        q = q_alpha.get(n_algorithms, 2.569)  # Default conservative
        cd = q * np.sqrt((n_algorithms * (n_algorithms + 1)) / (6.0 * n_problems))
        
        result = StatisticalTestResult(
            test_name="Friedman",
            statistic=float(stat),
            p_value=float(p_value),
            significant=p_value < alpha
        )
        
        return result, dict(zip(algorithms, mean_ranks)), cd
    
    @staticmethod
    def nemenyi_comparison(
        mean_ranks: Dict[str, float],
        critical_difference: float
    ) -> Dict[Tuple[str, str], bool]:
        """
        Perform pairwise Nemenyi comparisons
        
        Args:
            mean_ranks: Dictionary of algorithm -> mean rank
            critical_difference: Critical difference value
            
        Returns:
            Dictionary of (alg1, alg2) -> significantly_different
        """
        algorithms = list(mean_ranks.keys())
        comparisons = {}
        
        for i, alg1 in enumerate(algorithms):
            for alg2 in algorithms[i+1:]:
                diff = abs(mean_ranks[alg1] - mean_ranks[alg2])
                comparisons[(alg1, alg2)] = diff > critical_difference
        
        return comparisons


class CohensD:
    """
    Cohen's d Effect Size
    
    Measures the standardized difference between two means.
    Commonly used in meta-analysis and algorithm comparison.
    """
    
    @staticmethod
    def calculate(sample1: np.ndarray, sample2: np.ndarray) -> float:
        """
        Calculate Cohen's d
        
        Args:
            sample1: First sample
            sample2: Second sample
            
        Returns:
            Cohen's d value
        """
        n1, n2 = len(sample1), len(sample2)
        var1, var2 = np.var(sample1, ddof=1), np.var(sample2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        if pooled_std == 0:
            return 0.0
        
        return (np.mean(sample1) - np.mean(sample2)) / pooled_std
    
    @staticmethod
    def interpret(d: float) -> str:
        """
        Interpret Cohen's d magnitude
        
        Following Cohen (1988) guidelines:
        - Small: |d| < 0.5
        - Medium: 0.5 <= |d| < 0.8
        - Large: |d| >= 0.8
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


class CliffsDelta:
    """
    Cliff's Delta Effect Size
    
    Non-parametric effect size measure, more robust than Cohen's d.
    Recommended for algorithm comparison in evolutionary computation.
    
    Reference:
        Cliff, N. (1993). Dominance statistics: Ordinal analyses to answer 
        ordinal questions.
    """
    
    @staticmethod
    def calculate(sample1: np.ndarray, sample2: np.ndarray) -> float:
        """
        Calculate Cliff's delta
        
        Args:
            sample1: First sample
            sample2: Second sample
            
        Returns:
            Cliff's delta value in [-1, 1]
        """
        n1, n2 = len(sample1), len(sample2)
        
        if n1 == 0 or n2 == 0:
            return 0.0
        
        # Count dominance
        more = sum(1 for x in sample1 for y in sample2 if x > y)
        less = sum(1 for x in sample1 for y in sample2 if x < y)
        
        return (more - less) / (n1 * n2)
    
    @staticmethod
    def interpret(delta: float) -> str:
        """
        Interpret Cliff's delta magnitude
        
        Following Romano et al. (2006) guidelines:
        - Negligible: |delta| < 0.147
        - Small: 0.147 <= |delta| < 0.33
        - Medium: 0.33 <= |delta| < 0.474
        - Large: |delta| >= 0.474
        """
        d = abs(delta)
        if d < 0.147:
            return "negligible"
        elif d < 0.33:
            return "small"
        elif d < 0.474:
            return "medium"
        else:
            return "large"


class WinTieLoss:
    """
    Win/Tie/Loss Analysis
    
    Simple comparison counting wins, ties, and losses across problems.
    """
    
    @staticmethod
    def analyze(
        results1: np.ndarray,
        results2: np.ndarray,
        tolerance: float = 1e-10
    ) -> Dict[str, int]:
        """
        Count wins, ties, and losses
        
        Args:
            results1: Results of algorithm 1 (lower is better)
            results2: Results of algorithm 2
            tolerance: Tolerance for tie detection
            
        Returns:
            Dictionary with 'wins', 'ties', 'losses' counts
        """
        wins = 0
        ties = 0
        losses = 0
        
        for r1, r2 in zip(results1, results2):
            if r1 < r2 - tolerance:
                wins += 1
            elif r1 > r2 + tolerance:
                losses += 1
            else:
                ties += 1
        
        return {'wins': wins, 'ties': ties, 'losses': losses}
    
    @staticmethod
    def sign_test(wins: int, losses: int, alpha: float = 0.05) -> StatisticalTestResult:
        """
        Perform sign test on W/L counts
        
        Args:
            wins: Number of wins
            losses: Number of losses
            alpha: Significance level
            
        Returns:
            Statistical test result
        """
        n = wins + losses
        if n == 0:
            return StatisticalTestResult(
                test_name="Sign Test",
                statistic=0,
                p_value=1.0,
                significant=False
            )
        
        # Two-tailed binomial test
        p_value = 2 * min(
            stats.binom.cdf(min(wins, losses), n, 0.5),
            1 - stats.binom.cdf(max(wins, losses) - 1, n, 0.5)
        )
        
        return StatisticalTestResult(
            test_name="Sign Test",
            statistic=wins - losses,
            p_value=p_value,
            significant=p_value < alpha
        )


class BootstrapCI:
    """
    Bootstrap Confidence Intervals
    
    Non-parametric method for constructing confidence intervals.
    """
    
    @staticmethod
    def calculate(
        sample: np.ndarray,
        statistic: callable = np.mean,
        confidence: float = 0.95,
        n_bootstrap: int = 10000
    ) -> Tuple[float, float]:
        """
        Calculate bootstrap confidence interval
        
        Args:
            sample: Data sample
            statistic: Statistic function (default: mean)
            confidence: Confidence level
            n_bootstrap: Number of bootstrap samples
            
        Returns:
            (lower_bound, upper_bound)
        """
        bootstrap_stats = []
        n = len(sample)
        
        for _ in range(n_bootstrap):
            boot_sample = np.random.choice(sample, size=n, replace=True)
            bootstrap_stats.append(statistic(boot_sample))
        
        alpha = 1 - confidence
        lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
        upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))
        
        return lower, upper


class ComprehensiveAnalysis:
    """
    Comprehensive Statistical Analysis Suite
    
    Performs all recommended statistical tests for algorithm comparison.
    """
    
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.results = {}
    
    def compare_two_algorithms(
        self,
        name1: str,
        results1: np.ndarray,
        name2: str,
        results2: np.ndarray
    ) -> Dict:
        """
        Compare two algorithms with full statistical analysis
        
        Args:
            name1: Name of algorithm 1
            results1: Results of algorithm 1 (lower is better)
            name2: Name of algorithm 2
            results2: Results of algorithm 2
            
        Returns:
            Complete analysis results
        """
        analysis = {
            'comparison': f"{name1} vs {name2}",
            'n_samples': len(results1)
        }
        
        # Descriptive statistics
        analysis['descriptive'] = {
            name1: {
                'mean': float(np.mean(results1)),
                'std': float(np.std(results1)),
                'median': float(np.median(results1)),
                'min': float(np.min(results1)),
                'max': float(np.max(results1))
            },
            name2: {
                'mean': float(np.mean(results2)),
                'std': float(np.std(results2)),
                'median': float(np.median(results2)),
                'min': float(np.min(results2)),
                'max': float(np.max(results2))
            }
        }
        
        # Wilcoxon test
        wilcoxon = WilcoxonRankSumTest.test(results1, results2, alpha=self.alpha)
        analysis['wilcoxon'] = {
            'statistic': wilcoxon.statistic,
            'p_value': wilcoxon.p_value,
            'significant': wilcoxon.significant,
            'effect_size': wilcoxon.effect_size,
            'effect_interpretation': wilcoxon.effect_interpretation
        }
        
        # Cohen's d
        cohens_d = CohensD.calculate(results1, results2)
        analysis['cohens_d'] = {
            'value': cohens_d,
            'interpretation': CohensD.interpret(cohens_d)
        }
        
        # Win/Tie/Loss
        wtl = WinTieLoss.analyze(results1, results2)
        sign_test = WinTieLoss.sign_test(wtl['wins'], wtl['losses'])
        analysis['win_tie_loss'] = {
            **wtl,
            'sign_test_p': sign_test.p_value,
            'sign_test_significant': sign_test.significant
        }
        
        # Bootstrap CI for difference
        diff = results1 - results2
        ci_lower, ci_upper = BootstrapCI.calculate(diff)
        analysis['bootstrap_ci'] = {
            'mean_difference': float(np.mean(diff)),
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'confidence': 0.95
        }
        
        return analysis
    
    def compare_multiple_algorithms(
        self,
        data: Dict[str, List[float]],
        reference_algorithm: str = None
    ) -> Dict:
        """
        Compare multiple algorithms
        
        Args:
            data: Dictionary of algorithm_name -> list of results per problem
            reference_algorithm: Reference algorithm for pairwise comparisons
            
        Returns:
            Complete multi-algorithm analysis
        """
        algorithms = list(data.keys())
        
        if reference_algorithm is None:
            # Use algorithm with lowest mean rank
            mean_results = {alg: np.mean(data[alg]) for alg in algorithms}
            reference_algorithm = min(mean_results, key=mean_results.get)
        
        analysis = {
            'algorithms': algorithms,
            'reference': reference_algorithm,
            'n_problems': len(data[algorithms[0]])
        }
        
        # Friedman test
        friedman, mean_ranks, cd = FriedmanTest.test(data, self.alpha)
        analysis['friedman'] = {
            'statistic': friedman.statistic,
            'p_value': friedman.p_value,
            'significant': friedman.significant,
            'mean_ranks': mean_ranks,
            'critical_difference': cd
        }
        
        # Nemenyi comparisons
        nemenyi = FriedmanTest.nemenyi_comparison(mean_ranks, cd)
        analysis['nemenyi_significant_pairs'] = {
            f"{k[0]} vs {k[1]}": v for k, v in nemenyi.items()
        }
        
        # Pairwise comparisons with reference
        analysis['pairwise_vs_reference'] = {}
        ref_results = np.array(data[reference_algorithm])
        
        for alg in algorithms:
            if alg == reference_algorithm:
                continue
            
            alg_results = np.array(data[alg])
            comparison = self.compare_two_algorithms(
                reference_algorithm, ref_results,
                alg, alg_results
            )
            analysis['pairwise_vs_reference'][alg] = comparison
        
        # Ranking summary
        sorted_algs = sorted(mean_ranks.items(), key=lambda x: x[1])
        analysis['ranking'] = [
            {'rank': i+1, 'algorithm': alg, 'mean_rank': rank}
            for i, (alg, rank) in enumerate(sorted_algs)
        ]
        
        return analysis
    
    def generate_latex_table(
        self,
        data: Dict[str, List[float]],
        function_names: List[str] = None
    ) -> str:
        """
        Generate LaTeX table for publication
        
        Args:
            data: Dictionary of algorithm_name -> list of results
            function_names: Names for each problem/function
            
        Returns:
            LaTeX table string
        """
        algorithms = list(data.keys())
        n_problems = len(data[algorithms[0]])
        
        if function_names is None:
            function_names = [f"F{i+1}" for i in range(n_problems)]
        
        # Calculate mean and std for each algorithm
        stats_data = {}
        for alg in algorithms:
            results = np.array(data[alg])
            stats_data[alg] = {
                'mean': np.mean(results),
                'std': np.std(results)
            }
        
        # Build LaTeX table
        latex = "\\begin{table}[htbp]\n"
        latex += "\\centering\n"
        latex += "\\caption{Statistical Comparison Results}\n"
        latex += "\\label{tab:results}\n"
        
        # Column format
        col_format = "l" + "c" * len(algorithms)
        latex += f"\\begin{{tabular}}{{{col_format}}}\n"
        latex += "\\hline\n"
        
        # Header
        latex += "Function & " + " & ".join(algorithms) + " \\\\\n"
        latex += "\\hline\n"
        
        # Find best for each problem
        for i, func_name in enumerate(function_names):
            row_data = [data[alg][i] for alg in algorithms]
            best_idx = np.argmin(row_data)
            
            row = func_name + " & "
            for j, alg in enumerate(algorithms):
                val = data[alg][i]
                if j == best_idx:
                    row += f"\\textbf{{{val:.2e}}} & "
                else:
                    row += f"{val:.2e} & "
            
            latex += row[:-2] + " \\\\\n"
        
        latex += "\\hline\n"
        
        # Summary row
        latex += "Mean Rank & "
        _, mean_ranks, _ = FriedmanTest.test(data)
        for alg in algorithms:
            rank = mean_ranks[alg]
            latex += f"{rank:.2f} & "
        latex = latex[:-2] + " \\\\\n"
        
        latex += "\\hline\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"
        
        return latex


def run_comprehensive_analysis(
    proposed_name: str,
    proposed_results: Dict[str, np.ndarray],  # function_name -> results array
    baseline_results: Dict[str, Dict[str, np.ndarray]],  # alg_name -> {func_name -> results}
    alpha: float = 0.05
) -> Dict:
    """
    Run comprehensive analysis for paper publication
    
    Args:
        proposed_name: Name of proposed algorithm
        proposed_results: {function -> results_array}
        baseline_results: {algorithm -> {function -> results_array}}
        alpha: Significance level
        
    Returns:
        Complete analysis suitable for paper
    """
    analyzer = ComprehensiveAnalysis(alpha=alpha)
    
    # Collect all results
    all_algorithms = [proposed_name] + list(baseline_results.keys())
    functions = list(proposed_results.keys())
    
    # Build data matrix for Friedman test
    friedman_data = {alg: [] for alg in all_algorithms}
    
    for func in functions:
        friedman_data[proposed_name].append(np.mean(proposed_results[func]))
        for alg in baseline_results:
            friedman_data[alg].append(np.mean(baseline_results[alg][func]))
    
    # Multi-algorithm comparison
    multi_analysis = analyzer.compare_multiple_algorithms(
        friedman_data, 
        reference_algorithm=proposed_name
    )
    
    # Generate LaTeX
    latex_table = analyzer.generate_latex_table(friedman_data, functions)
    
    return {
        'multi_algorithm_analysis': multi_analysis,
        'latex_table': latex_table,
        'summary': {
            'proposed_algorithm': proposed_name,
            'n_baselines': len(baseline_results),
            'n_problems': len(functions),
            'friedman_p_value': multi_analysis['friedman']['p_value'],
            'proposed_rank': multi_analysis['friedman']['mean_ranks'][proposed_name]
        }
    }


# =============================================================================
# Multiple Comparison Correction (SCI Standard)
# =============================================================================

class MultipleComparisonCorrection:
    """
    Multiple comparison correction methods for SCI publications.
    
    References:
        - Holm, S. (1979). "A simple sequentially rejective multiple test procedure"
        - García et al. (2010). "Advanced nonparametric tests for multiple comparisons"
    """
    
    @staticmethod
    def bonferroni(p_values: List[float], alpha: float = 0.05) -> Dict:
        """
        Bonferroni correction (most conservative).
        
        Adjusted α = α / k (k = number of comparisons)
        """
        k = len(p_values)
        adjusted_alpha = alpha / k
        adjusted_p = [min(p * k, 1.0) for p in p_values]
        significant = [p < adjusted_alpha for p in p_values]
        
        return {
            'method': 'Bonferroni',
            'original_alpha': alpha,
            'adjusted_alpha': adjusted_alpha,
            'adjusted_p_values': adjusted_p,
            'significant': significant,
            'num_significant': sum(significant)
        }
    
    @staticmethod
    def holm(p_values: List[float], alpha: float = 0.05) -> Dict:
        """
        Holm's step-down procedure (less conservative than Bonferroni).
        
        Recommended for EA algorithm comparison (Derrac et al., 2011).
        """
        k = len(p_values)
        sorted_indices = np.argsort(p_values)
        sorted_p = np.array(p_values)[sorted_indices]
        
        adjusted_p = np.zeros(k)
        significant = [False] * k
        
        # Holm step-down procedure
        for i, idx in enumerate(sorted_indices):
            adjusted = sorted_p[i] * (k - i)
            adjusted_p[idx] = min(adjusted, 1.0)
            
            # Check significance sequentially
            if sorted_p[i] < alpha / (k - i):
                significant[idx] = True
            else:
                # Stop rejecting once we fail to reject
                break
        
        return {
            'method': 'Holm',
            'original_alpha': alpha,
            'adjusted_p_values': adjusted_p.tolist(),
            'significant': significant,
            'num_significant': sum(significant)
        }
    
    @staticmethod
    def hochberg(p_values: List[float], alpha: float = 0.05) -> Dict:
        """
        Hochberg's step-up procedure.
        
        More powerful than Holm when tests are independent.
        """
        k = len(p_values)
        sorted_indices = np.argsort(p_values)[::-1]  # Descending
        sorted_p = np.array(p_values)[sorted_indices]
        
        adjusted_p = np.zeros(k)
        significant = [False] * k
        
        # Hochberg step-up procedure
        reject_all = False
        for i, idx in enumerate(sorted_indices):
            if reject_all or sorted_p[i] <= alpha / (i + 1):
                reject_all = True
                significant[idx] = True
            adjusted_p[idx] = min(sorted_p[i] * (i + 1), 1.0)
        
        return {
            'method': 'Hochberg',
            'original_alpha': alpha,
            'adjusted_p_values': adjusted_p.tolist(),
            'significant': significant,
            'num_significant': sum(significant)
        }


class CriticalDifferenceDiagram:
    """
    Generate Critical Difference (CD) diagram for algorithm comparison.
    
    Reference:
        Demšar, J. (2006). "Statistical Comparisons of Classifiers over Multiple Data Sets"
    """
    
    @staticmethod
    def calculate_cd(n_algorithms: int, n_problems: int, alpha: float = 0.05) -> float:
        """
        Calculate Critical Difference for Nemenyi test.
        
        CD = q_α * sqrt(k(k+1) / (6N))
        
        where k = number of algorithms, N = number of problems
        """
        # q_alpha values from Nemenyi test tables (α = 0.05)
        q_values = {
            2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
            6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
            10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313,
            14: 3.354, 15: 3.391
        }
        
        if n_algorithms > 15:
            # Approximate for large k using normal distribution
            q_alpha = 2.569 + 0.1 * (n_algorithms - 4)
        else:
            q_alpha = q_values.get(n_algorithms, 2.569)
        
        cd = q_alpha * np.sqrt(n_algorithms * (n_algorithms + 1) / (6 * n_problems))
        return cd
    
    @staticmethod
    def generate_diagram(
        mean_ranks: Dict[str, float],
        cd: float,
        save_path: Optional[str] = None,
        title: str = "Critical Difference Diagram"
    ):
        """
        Generate publication-quality CD diagram.
        
        Args:
            mean_ranks: Dict mapping algorithm names to mean ranks
            cd: Critical difference value
            save_path: Path to save figure (PDF recommended)
            title: Figure title
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
        except ImportError:
            print("matplotlib required for CD diagram generation")
            return None
        
        # Sort by rank
        sorted_algs = sorted(mean_ranks.items(), key=lambda x: x[1])
        n_algs = len(sorted_algs)
        
        # Figure setup
        fig, ax = plt.subplots(figsize=(12, 3 + 0.3 * n_algs))
        
        # Draw rank axis
        min_rank, max_rank = 1, n_algs
        ax.hlines(1, min_rank, max_rank, colors='black', linewidth=2)
        
        # Tick marks
        for i in range(1, n_algs + 1):
            ax.vlines(i, 0.95, 1.05, colors='black', linewidth=1)
            ax.text(i, 0.85, str(i), ha='center', fontsize=10)
        
        # CD bar at top
        cd_left = (min_rank + max_rank) / 2 - cd / 2
        cd_right = (min_rank + max_rank) / 2 + cd / 2
        ax.hlines(1.4, cd_left, cd_right, colors='black', linewidth=3)
        ax.text((cd_left + cd_right) / 2, 1.5, f'CD = {cd:.3f}', ha='center', fontsize=10)
        
        # Plot algorithms
        y_positions = np.linspace(0.3, -0.8, n_algs)
        
        for i, (alg, rank) in enumerate(sorted_algs):
            # Determine side (left or right of center)
            if i < n_algs // 2:
                # Left side
                ax.hlines(y_positions[i], min_rank - 0.5, rank, colors='gray', linewidth=1)
                ax.text(min_rank - 0.6, y_positions[i], alg, ha='right', va='center', fontsize=10)
            else:
                # Right side
                ax.hlines(y_positions[i], rank, max_rank + 0.5, colors='gray', linewidth=1)
                ax.text(max_rank + 0.6, y_positions[i], alg, ha='left', va='center', fontsize=10)
            
            # Mark position on axis
            ax.plot(rank, 1, 'ko', markersize=8)
        
        # Draw cliques (groups of statistically equivalent algorithms)
        clique_y = -1.2
        for i, (alg1, rank1) in enumerate(sorted_algs):
            for j, (alg2, rank2) in enumerate(sorted_algs[i+1:], i+1):
                if abs(rank1 - rank2) < cd:
                    # These two are not significantly different
                    ax.hlines(clique_y, rank1, rank2, colors='black', linewidth=4)
                    clique_y -= 0.15
        
        ax.set_xlim(min_rank - 2, max_rank + 2)
        ax.set_ylim(clique_y - 0.3, 1.7)
        ax.axis('off')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight',
                       format=save_path.split('.')[-1] if '.' in save_path else 'pdf')
            print(f"CD diagram saved to {save_path}")
        
        plt.close()
        return fig


def generate_publication_statistics(
    algorithm_results: Dict[str, Dict[str, np.ndarray]],
    reference_algorithm: str,
    alpha: float = 0.05,
    output_dir: str = 'results/statistics'
) -> Dict:
    """
    Generate complete statistical analysis for SCI publication.
    
    Args:
        algorithm_results: {algorithm -> {function -> results_array}}
        reference_algorithm: Name of proposed/reference algorithm
        alpha: Significance level
        output_dir: Directory to save outputs
        
    Returns:
        Complete analysis with LaTeX tables, CD diagram, and summary
    """
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    algorithms = list(algorithm_results.keys())
    functions = list(algorithm_results[algorithms[0]].keys())
    
    # 1. Friedman test
    friedman_data = {alg: [np.mean(algorithm_results[alg][f]) for f in functions]
                     for alg in algorithms}
    
    friedman_result, mean_ranks, _ = FriedmanTest.test(friedman_data)
    
    # 2. Pairwise comparisons with reference
    pairwise_results = {}
    p_values = []
    
    for alg in algorithms:
        if alg != reference_algorithm:
            ref_means = [np.mean(algorithm_results[reference_algorithm][f]) for f in functions]
            alg_means = [np.mean(algorithm_results[alg][f]) for f in functions]
            
            result = WilcoxonRankSumTest.test(
                np.array(ref_means), np.array(alg_means), alternative='less'
            )
            pairwise_results[alg] = result
            p_values.append(result.p_value)
    
    # 3. Multiple comparison correction
    bonferroni = MultipleComparisonCorrection.bonferroni(p_values, alpha)
    holm = MultipleComparisonCorrection.holm(p_values, alpha)
    
    # 4. Critical Difference
    cd = CriticalDifferenceDiagram.calculate_cd(len(algorithms), len(functions), alpha)
    
    # 5. Generate CD diagram
    CriticalDifferenceDiagram.generate_diagram(
        mean_ranks, cd,
        save_path=f"{output_dir}/cd_diagram.pdf",
        title=f"Critical Difference Diagram (CD = {cd:.3f})"
    )
    
    # 6. Win/Tie/Loss
    wtl = WinTieLoss()
    wtl_results = {}
    for alg in algorithms:
        if alg != reference_algorithm:
            ref_vals = [np.mean(algorithm_results[reference_algorithm][f]) for f in functions]
            alg_vals = [np.mean(algorithm_results[alg][f]) for f in functions]
            wtl_results[alg] = wtl.compute(ref_vals, alg_vals)
    
    return {
        'friedman': {
            'statistic': friedman_result.statistic,
            'p_value': friedman_result.p_value,
            'significant': friedman_result.significant,
            'mean_ranks': mean_ranks
        },
        'critical_difference': cd,
        'pairwise_tests': {alg: str(r) for alg, r in pairwise_results.items()},
        'bonferroni_correction': bonferroni,
        'holm_correction': holm,
        'win_tie_loss': wtl_results,
        'output_files': {
            'cd_diagram': f"{output_dir}/cd_diagram.pdf"
        }
    }
