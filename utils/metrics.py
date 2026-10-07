"""
Evaluation Metrics Computation
"""

import numpy as np
from typing import List, Dict


def compute_diversity(population: np.ndarray, bounds=None) -> float:
    """
    Compute population diversity
    
    Args:
        population: Population position matrix (N, dim)
        
    Returns:
        Average pairwise distance. If bounds are supplied, divide by the
        search-box diagonal so the score and thresholds are scale independent.
    """
    N = len(population)
    if N <= 1:
        return 0.0
    
    # Compute average distance between all individuals
    distances = []
    for i in range(N):
        for j in range(i + 1, N):
            dist = np.linalg.norm(population[i] - population[j])
            distances.append(dist)
    
    diversity = float(np.mean(distances)) if distances else 0.0
    if bounds is not None:
        lower, upper = (np.asarray(value, dtype=float) for value in bounds)
        widths = np.broadcast_to(upper - lower, (population.shape[1],))
        diagonal = float(np.linalg.norm(widths))
        if diagonal <= 0 or not np.isfinite(diagonal):
            raise ValueError("Diversity normalization requires finite, positive bounds")
        diversity /= diagonal
    return diversity


# Alias for compatibility
calculate_diversity = compute_diversity


def compute_convergence_rate(fitness_history: List[float], window: int = 10) -> float:
    """
    Compute convergence rate
    
    Args:
        fitness_history: Historical best fitness list
        window: Computation window
        
    Returns:
        Convergence rate (negative value indicates improvement)
    """
    if len(fitness_history) < window:
        return 0.0
    
    recent = fitness_history[-window:]
    if len(recent) < 2:
        return 0.0
    
    # Linear fit slope
    x = np.arange(len(recent))
    slope = np.polyfit(x, recent, 1)[0]
    return slope


def compute_similarity(population: np.ndarray, fitness: np.ndarray, sigma: float = 0.4) -> float:
    """
    Compute population similarity density G
    
    Based on formula from CCCA paper:
    A(X_i) = 1/F(X_i) / sqrt(sum|a(X_i)-a(X_{i+1})|)
    G = sum(G(X_i))/m, where G(X_i)=1 if A(X_i)>=sigma else 0
    
    Args:
        population: Population positions
        fitness: Fitness values
        sigma: Similarity constant
        
    Returns:
        Similarity density G
    """
    N = len(population)
    if N <= 1:
        return 0.0
    
    # Sort by fitness
    sorted_indices = np.argsort(fitness)
    sorted_pop = population[sorted_indices]
    sorted_fit = fitness[sorted_indices]
    
    # Compute improvement space a_i
    f_global = sorted_fit[0]  # Best
    f_worst = sorted_fit[-1]  # Worst
    
    if abs(f_global - f_worst) < 1e-10:
        return 1.0  # All similar
    
    a_values = np.abs((f_global - sorted_fit) / (f_global - f_worst + 1e-10))
    
    # Compute similarity measure A(X_i)
    A_values = []
    for i in range(N - 1):
        diff = np.abs(a_values[i] - a_values[i + 1])
        if sorted_fit[i] > 1e-10:
            A_i = (1.0 / sorted_fit[i]) / np.sqrt(diff + 1e-10)
        else:
            A_i = 0.0
        A_values.append(A_i)
    
    # Compute density G
    if A_values:
        threshold = sigma
        similar_count = sum(1 for A in A_values if A >= threshold)
        G = similar_count / len(A_values)
    else:
        G = 0.0
    
    return G


def statistical_comparison(results1: np.ndarray, results2: np.ndarray) -> Dict:
    """
    Statistical comparison of two result sets
    
    Args:
        results1: Results from algorithm 1 (multiple runs)
        results2: Results from algorithm 2 (multiple runs)
        
    Returns:
        Statistical comparison results dictionary
    """
    from scipy import stats
    
    # Wilcoxon rank-sum test
    statistic, p_value = stats.ranksums(results1, results2)
    
    # Basic statistics
    comparison = {
        'mean1': np.mean(results1),
        'mean2': np.mean(results2),
        'std1': np.std(results1),
        'std2': np.std(results2),
        'median1': np.median(results1),
        'median2': np.median(results2),
        'p_value': p_value,
        'statistic': statistic,
        'significant': p_value < 0.05,
        'better': 'results1' if np.mean(results1) < np.mean(results2) else 'results2'
    }
    
    return comparison


def compute_effect_size(results1: np.ndarray, results2: np.ndarray) -> float:
    """
    Compute Cohen's d effect size for algorithm comparison
    
    Effect size interpretation:
    - Small: 0.2
    - Medium: 0.5
    - Large: 0.8
    
    Args:
        results1: Results from algorithm 1 (multiple runs)
        results2: Results from algorithm 2 (multiple runs)
    
    Returns:
        Effect size value (positive if results1 is better)
        
    Example:
        >>> results1 = np.array([1.2, 1.5, 1.3, 1.4, 1.6])
        >>> results2 = np.array([2.1, 2.3, 2.0, 2.4, 2.2])
        >>> effect_size = compute_effect_size(results1, results2)
        >>> print(f"Effect size: {effect_size:.3f}")  # Large negative (results1 better)
    """
    mean1 = np.mean(results1)
    mean2 = np.mean(results2)
    var1 = np.var(results1, ddof=1)
    var2 = np.var(results2, ddof=1)
    
    # Pooled standard deviation
    n1, n2 = len(results1), len(results2)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std < 1e-10:
        return 0.0
    
    # Cohen's d (negative if results1 is better for minimization)
    effect_size = (mean1 - mean2) / pooled_std
    
    return effect_size


def compute_success_rate(fitness_values: np.ndarray, threshold: float = 1e-8) -> float:
    """
    Compute success rate: percentage of runs achieving target precision
    
    Args:
        fitness_values: Array of best fitness from multiple runs
        threshold: Success threshold (default: 1e-8)
    
    Returns:
        Success rate in range [0, 1]
        
    Example:
        >>> fitness = np.array([1e-9, 1e-7, 1e-10, 1e-6, 1e-9])
        >>> success_rate = compute_success_rate(fitness, threshold=1e-8)
        >>> print(f"Success rate: {success_rate:.1%}")  # 60%
    """
    if len(fitness_values) == 0:
        return 0.0
    
    successful_runs = np.sum(fitness_values < threshold)
    return successful_runs / len(fitness_values)


def compute_relative_error(best_fitness: float, global_optimum: float = 0.0) -> float:
    """
    Compute relative error from global optimum
    
    Args:
        best_fitness: Achieved fitness value
        global_optimum: Known global optimum (default: 0.0)
    
    Returns:
        Relative error
        
    Example:
        >>> best_fitness = 0.001
        >>> global_optimum = 0.0
        >>> rel_error = compute_relative_error(best_fitness, global_optimum)
        >>> print(f"Relative error: {rel_error:.6f}")
    """
    denominator = abs(global_optimum) if abs(global_optimum) > 1e-10 else 1.0
    return abs(best_fitness - global_optimum) / denominator


def compute_avg_ranking(all_results: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Compute average ranking across multiple benchmark functions
    
    Used in Friedman test and Nemenyi post-hoc test for algorithm comparison.
    
    Args:
        all_results: Dictionary mapping algorithm names to result arrays
                    Each array contains results from multiple runs
    
    Returns:
        Dictionary mapping algorithm names to average rankings
        
    Example:
        >>> results = {
        ...     'Alg1': np.array([1.2, 1.5, 1.3]),
        ...     'Alg2': np.array([2.1, 2.3, 2.0]),
        ...     'Alg3': np.array([1.8, 1.9, 1.7])
        ... }
        >>> rankings = compute_avg_ranking(results)
        >>> print(rankings)  # {'Alg1': 1.0, 'Alg3': 2.0, 'Alg2': 3.0}
    """
    # Compute mean for each algorithm
    means = {name: np.mean(results) for name, results in all_results.items()}
    
    # Sort by mean (ascending for minimization)
    sorted_algs = sorted(means.items(), key=lambda x: x[1])
    
    # Assign rankings
    rankings = {}
    for rank, (name, _) in enumerate(sorted_algs, start=1):
        rankings[name] = float(rank)
    
    return rankings


def compute_convergence_speed(fitness_history: List[float], target: float = 1e-6) -> int:
    """
    Compute convergence speed: number of iterations to reach target fitness
    
    Args:
        fitness_history: Historical best fitness list
        target: Target fitness value
    
    Returns:
        Number of iterations to reach target (-1 if not reached)
        
    Example:
        >>> history = [100, 50, 10, 1, 0.1, 1e-7, 1e-8]
        >>> speed = compute_convergence_speed(history, target=1e-6)
        >>> print(f"Converged in {speed} iterations")  # 5
    """
    for i, fitness in enumerate(fitness_history):
        if fitness <= target:
            return i + 1
    return -1  # Not reached


if __name__ == "__main__":
    # Test
    print("="*70)
    print("Testing Metrics Module")
    print("="*70)
    
    # Test 1: Diversity and Similarity
    print("\n1. Testing diversity and similarity:")
    pop = np.random.randn(40, 10)
    fitness = np.random.rand(40)
    
    div = compute_diversity(pop)
    sim = compute_similarity(pop, fitness)
    
    print(f"   Diversity: {div:.4f}")
    print(f"   Similarity: {sim:.4f}")
    
    # Test 2: Effect Size
    print("\n2. Testing effect size:")
    results1 = np.array([1.2, 1.5, 1.3, 1.4, 1.6])
    results2 = np.array([2.1, 2.3, 2.0, 2.4, 2.2])
    effect_size = compute_effect_size(results1, results2)
    interpretation = "Large" if abs(effect_size) > 0.8 else ("Medium" if abs(effect_size) > 0.5 else "Small")
    print(f"   Effect size: {effect_size:.3f} ({interpretation})")
    
    # Test 3: Success Rate
    print("\n3. Testing success rate:")
    fitness_vals = np.array([1e-9, 1e-7, 1e-10, 1e-6, 1e-9, 5e-9])
    success_rate = compute_success_rate(fitness_vals, threshold=1e-8)
    print(f"   Success rate: {success_rate:.1%}")
    
    # Test 4: Relative Error
    print("\n4. Testing relative error:")
    rel_error = compute_relative_error(0.001, global_optimum=0.0)
    print(f"   Relative error: {rel_error:.6f}")
    
    # Test 5: Average Ranking
    print("\n5. Testing average ranking:")
    all_results = {
        'Algorithm1': np.array([1.2, 1.5, 1.3]),
        'Algorithm2': np.array([2.1, 2.3, 2.0]),
        'Algorithm3': np.array([1.8, 1.9, 1.7])
    }
    rankings = compute_avg_ranking(all_results)
    for alg, rank in sorted(rankings.items(), key=lambda x: x[1]):
        print(f"   {alg}: Rank {rank:.1f}")
    
    # Test 6: Convergence Speed
    print("\n6. Testing convergence speed:")
    history = [100, 50, 10, 1, 0.1, 1e-7, 1e-8, 1e-9]
    speed = compute_convergence_speed(history, target=1e-6)
    print(f"   Converged in {speed} iterations")
    
    # Test 7: Statistical Comparison
    print("\n7. Testing statistical comparison:")
    comparison = statistical_comparison(results1, results2)
    print(f"   p-value: {comparison['p_value']:.4f}")
    print(f"   Significant: {comparison['significant']}")
    print(f"   Better: {comparison['better']}")
    
    print("\n" + "="*70)
    print("All tests completed!")
    print("="*70)

