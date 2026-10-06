"""Statistical Tests for SLIM-SACCCA Paper (Section V)."""
import numpy as np
from scipy import stats
from typing import Dict, List

def friedman_test(results: Dict[str, np.ndarray]) -> Dict:
    """Friedman test across algorithms. Returns {chi2, p_value, ranks}."""
    names = list(results.keys())
    chi2, p = stats.friedmanchisquare(*[results[n] for n in names])
    ranks = {}
    for i in range(len(results[names[0]])):
        row_ranks = stats.rankdata([results[n][i] for n in names])
        for j, n in enumerate(names):
            ranks[n] = ranks.get(n, 0) + row_ranks[j]
    ranks = {n: r / len(results[names[0]]) for n, r in ranks.items()}
    return {'chi2': float(chi2), 'p_value': float(p), 'ranks': ranks, 'n_algorithms': len(names)}

def nemenyi_cd(n_algorithms: int, n_runs: int, alpha: float = 0.05) -> float:
    """Nemenyi Critical Difference. CD = q_alpha * sqrt(k*(k+1)/(6*N))."""
    q_table = {0.05: {2:2.77,3:3.31,4:3.63,5:3.86,6:4.03,7:4.17,8:4.29,9:4.39,10:4.47}}
    q = q_table.get(alpha, {}).get(n_algorithms, 4.0)
    return q * np.sqrt(n_algorithms * (n_algorithms + 1) / (6.0 * n_runs))

def wilcoxon_test(a: np.ndarray, b: np.ndarray) -> Dict:
    """Wilcoxon rank-sum test between two algorithms."""
    stat, p = stats.wilcoxon(a, b) if len(a) == len(b) else stats.mannwhitneyu(a, b, alternative='two-sided')
    return {'statistic': float(stat), 'p_value': float(p)}

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size."""
    pooled_std = np.sqrt((np.var(a) + np.var(b)) / 2)
    return float(abs(np.mean(a) - np.mean(b)) / (pooled_std + 1e-10))

def compute_wtl(results: Dict[str, np.ndarray], reference: str = None) -> Dict:
    """Win/Tie/Loss counts. For minimization: lower fitness = win."""
    if reference is None:
        reference = list(results.keys())[0]
    ref = results[reference]
    wtl = {}
    for name, vals in results.items():
        if name == reference:
            continue
        w = sum(1 for i in range(len(ref)) if ref[i] < vals[i])
        t = sum(1 for i in range(len(ref)) if abs(ref[i] - vals[i]) < 1e-10)
        l = sum(1 for i in range(len(ref)) if ref[i] > vals[i])
        wtl[name] = {'W': w, 'T': t, 'L': l}
    return wtl

def friedman_ranks_per_function(results_matrix: Dict[str, Dict[str, np.ndarray]]) -> Dict:
    """Per-function Friedman ranks. results_matrix[func][algo] = array_of_runs."""
    all_ranks = {}
    for func, algo_results in results_matrix.items():
        fr = friedman_test(algo_results)
        all_ranks[func] = fr['ranks']
    # Average across functions
    avg = {}
    for func_ranks in all_ranks.values():
        for algo, rank in func_ranks.items():
            avg[algo] = avg.get(algo, 0) + rank
    avg = {a: r / len(all_ranks) for a, r in avg.items()}
    return {'per_function': all_ranks, 'average': avg}
