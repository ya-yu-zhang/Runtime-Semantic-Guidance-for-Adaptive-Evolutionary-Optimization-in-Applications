"""
Adaptive Parameter Calculator

Provides dimension-adaptive and problem-adaptive parameter calculation
for optimal algorithm performance across different problem sizes.
"""

import math
from typing import Dict, Any, Tuple
import warnings


class AdaptiveParameterCalculator:
    """
    Calculate adaptive parameters based on problem characteristics
    
    Adapts CCCA parameters to problem dimension and characteristics
    for optimal performance.
    """
    
    def __init__(self):
        """Initialize parameter calculator"""
        pass
    
    @staticmethod
    def calculate_population_size(dim: int, 
                                   min_size: int = 30, 
                                   max_size: int = 100) -> int:
        """
        Calculate adaptive population size based on dimension
        
        Theory: N_pop ≈ 2 * dim for good exploration-exploitation balance
        Rule of thumb from literature: 10√d to 20√d
        
        Args:
            dim: Problem dimension
            min_size: Minimum population size
            max_size: Maximum population size
        
        Returns:
            Optimal population size
        
        Examples:
            >>> calc = AdaptiveParameterCalculator()
            >>> calc.calculate_population_size(10)
            30
            >>> calc.calculate_population_size(30)
            60
            >>> calc.calculate_population_size(100)
            100
        """
        # Base formula: 2 * dim
        adaptive_size = 2 * dim
        
        # Clamp to reasonable range
        population_size = max(min_size, min(max_size, adaptive_size))
        
        return int(population_size)
    
    @staticmethod
    def calculate_max_iterations(dim: int,
                                  population_size: int,
                                  max_FEs: int = None) -> int:
        """
        Calculate adaptive maximum iterations
        
        Theory: Total function evaluations = max_iter * N_pop
        Standard benchmark: 10,000 * dim function evaluations
        
        Args:
            dim: Problem dimension
            population_size: Population size
            max_FEs: Maximum function evaluations (default: 10000 * dim)
        
        Returns:
            Maximum iterations
        
        Examples:
            >>> calc = AdaptiveParameterCalculator()
            >>> calc.calculate_max_iterations(30, 60)
            5000
        """
        if max_FEs is None:
            # Standard benchmark allocation
            max_FEs = 10000 * dim
        
        # Calculate iterations needed
        max_iterations = max_FEs // population_size
        
        # Ensure reasonable minimum
        max_iterations = max(100, max_iterations)
        
        return int(max_iterations)
    
    @staticmethod
    def calculate_helper_count(population_size: int,
                               helper_ratio: float = 0.15) -> int:
        """
        Calculate adaptive helper count
        
        Theory: 10-20% of population should be helpers
        
        Args:
            population_size: Total population size
            helper_ratio: Ratio of helpers to population (default: 0.15)
        
        Returns:
            Number of helpers
        
        Examples:
            >>> calc = AdaptiveParameterCalculator()
            >>> calc.calculate_helper_count(40)
            6
            >>> calc.calculate_helper_count(100)
            15
        """
        helper_count = int(helper_ratio * population_size)
        
        # Ensure minimum of 3 helpers
        helper_count = max(3, helper_count)
        
        return helper_count
    
    @staticmethod
    def calculate_elimination_count(population_size: int,
                                     elimination_ratio: float = 0.25) -> int:
        """
        Calculate adaptive elimination count
        
        Theory: 20-30% elimination rate is optimal
        
        Args:
            population_size: Total population size
            elimination_ratio: Ratio of candidates to eliminate (default: 0.25)
        
        Returns:
            Number of candidates to eliminate
        
        Examples:
            >>> calc = AdaptiveParameterCalculator()
            >>> calc.calculate_elimination_count(40)
            10
            >>> calc.calculate_elimination_count(100)
            25
        """
        elimination_count = int(elimination_ratio * population_size)
        
        # Ensure minimum of 5
        elimination_count = max(5, elimination_count)
        
        return elimination_count
    
    @staticmethod
    def calculate_k_help(max_iterations: int) -> int:
        """
        Calculate k_help (cooperation interval)
        
        Theory: Should occur around midpoint of optimization
        
        Args:
            max_iterations: Maximum iterations
        
        Returns:
            Cooperation interval
        
        Examples:
            >>> calc = AdaptiveParameterCalculator()
            >>> calc.calculate_k_help(1000)
            500
            >>> calc.calculate_k_help(5000)
            2500
        """
        # Cooperation at roughly 50% of iterations
        k_help = max_iterations // 2
        
        # Ensure reasonable range
        k_help = max(10, min(k_help, 5000))
        
        return k_help
    
    @staticmethod
    def calculate_s_threshold(population_size: int) -> int:
        """
        Calculate S_threshold (patience threshold)
        
        Theory: Should be proportional to population size
        
        Args:
            population_size: Total population size
        
        Returns:
            Patience threshold
        
        Examples:
            >>> calc = AdaptiveParameterCalculator()
            >>> calc.calculate_s_threshold(40)
            10
            >>> calc.calculate_s_threshold(100)
            25
        """
        # 25% of population or minimum 5
        s_threshold = max(5, population_size // 4)
        
        return s_threshold
    
    def get_adaptive_config(self, 
                           dim: int,
                           base_config: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Get complete adaptive configuration
        
        Args:
            dim: Problem dimension
            base_config: Base configuration (optional)
        
        Returns:
            Complete adaptive configuration
        
        Example:
            >>> calc = AdaptiveParameterCalculator()
            >>> config = calc.get_adaptive_config(30)
            >>> config['ccca']['N_pop']
            60
        """
        # Calculate adaptive parameters
        N_pop = self.calculate_population_size(dim)
        max_iter = self.calculate_max_iterations(dim, N_pop)
        R_helpers = self.calculate_helper_count(N_pop)
        z_elimination = self.calculate_elimination_count(N_pop)
        k_help = self.calculate_k_help(max_iter)
        S_threshold = self.calculate_s_threshold(N_pop)
        
        # Build configuration
        adaptive_config = {
            'ccca': {
                'N_pop': N_pop,
                'max_iter': max_iter,
                'k_help': k_help,
                'S_threshold': S_threshold,
                'R_helpers': R_helpers,
                'z_elimination': z_elimination,
                # Keep original values for these
                'sigma': 0.4,
                'eta': 0.8,
                'theta': 0.6,
                'omega_range': [0.1, 0.9]
            }
        }
        
        # Merge with base config if provided
        if base_config:
            # Deep merge
            result = {**base_config}
            if 'ccca' in result:
                result['ccca'].update(adaptive_config['ccca'])
            else:
                result['ccca'] = adaptive_config['ccca']
            return result
        
        return adaptive_config
    
    def print_adaptive_params(self, dim: int):
        """
        Print adaptive parameters for given dimension
        
        Args:
            dim: Problem dimension
        """
        config = self.get_adaptive_config(dim)
        ccca = config['ccca']
        
        print(f"\n{'='*60}")
        print(f"Adaptive Parameters for {dim}D Problem")
        print(f"{'='*60}")
        print(f"  Population Size (N_pop):       {ccca['N_pop']}")
        print(f"  Max Iterations (max_iter):     {ccca['max_iter']}")
        print(f"  Cooperation Interval (k_help): {ccca['k_help']}")
        print(f"  Patience Threshold (S):        {ccca['S_threshold']}")
        print(f"  Helper Count (R_helpers):      {ccca['R_helpers']}")
        print(f"  Elimination Count (z):         {ccca['z_elimination']}")
        print(f"\nTotal Function Evaluations:      {ccca['N_pop'] * ccca['max_iter']:,}")
        print(f"{'='*60}\n")


def apply_adaptive_parameters(config: Dict[str, Any], dim: int) -> Dict[str, Any]:
    """
    Apply adaptive parameters to configuration
    
    Convenience function to apply dimension-adaptive parameters
    to an existing configuration.
    
    Args:
        config: Base configuration
        dim: Problem dimension
    
    Returns:
        Updated configuration with adaptive parameters
    
    Example:
        >>> config = load_config()
        >>> adaptive_config = apply_adaptive_parameters(config, 50)
    """
    calculator = AdaptiveParameterCalculator()
    return calculator.get_adaptive_config(dim, config)


if __name__ == "__main__":
    # Test adaptive parameter calculator
    print("="*70)
    print("Adaptive Parameter Calculator Test")
    print("="*70)
    
    calculator = AdaptiveParameterCalculator()
    
    # Test for different dimensions
    test_dimensions = [10, 30, 50, 100]
    
    for dim in test_dimensions:
        calculator.print_adaptive_params(dim)
    
    # Test specific calculations
    print("\n" + "="*70)
    print("Specific Calculation Tests")
    print("="*70)
    
    print(f"\nPopulation sizes:")
    for dim in test_dimensions:
        N_pop = calculator.calculate_population_size(dim)
        print(f"  {dim}D: {N_pop} individuals")
    
    print(f"\nHelper counts (for N_pop=60):")
    helper_count = calculator.calculate_helper_count(60)
    print(f"  Helpers: {helper_count} (15% of population)")
    
    print(f"\nElimination counts (for N_pop=60):")
    elim_count = calculator.calculate_elimination_count(60)
    print(f"  Eliminate: {elim_count} (25% of population)")
    
    print("\n" + "="*70)
    print("Adaptive parameter calculator test completed")
    print("="*70)
