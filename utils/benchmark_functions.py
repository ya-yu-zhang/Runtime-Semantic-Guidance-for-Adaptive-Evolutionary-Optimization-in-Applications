"""
Benchmark Test Functions

Contains commonly used optimization test functions.
Supports traditional functions and CEC competition functions via opfunu.
"""

import numpy as np
from typing import Callable, Tuple
import warnings

# Try to import opfunu for CEC functions
try:
    from opfunu.cec_based import cec2020, cec2022
    OPFUNU_AVAILABLE = True
except ImportError:
    OPFUNU_AVAILABLE = False
    warnings.warn(
        "opfunu not available. CEC functions will not be accessible. "
        "Install with: pip install opfunu",
        ImportWarning
    )


class BenchmarkFunction:
    """Base class for benchmark functions"""
    def __init__(self, dim: int):
        self.dim = dim
        self.name = "Unknown"
        self.bounds = (-100, 100)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        """Evaluate function value"""
        raise NotImplementedError
        
    def get_bounds(self) -> Tuple[float, float]:
        """Get search bounds"""
        return self.bounds


class Sphere(BenchmarkFunction):
    """Sphere function - Unimodal"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Sphere"
        self.bounds = (-100, 100)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        return np.sum(x ** 2)


class Rastrigin(BenchmarkFunction):
    """Rastrigin function - Multimodal"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Rastrigin"
        self.bounds = (-5.12, 5.12)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        A = 10
        return A * self.dim + np.sum(x**2 - A * np.cos(2 * np.pi * x))


class Ackley(BenchmarkFunction):
    """Ackley function - Multimodal"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Ackley"
        self.bounds = (-32, 32)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        a, b, c = 20, 0.2, 2 * np.pi
        sum1 = np.sum(x ** 2)
        sum2 = np.sum(np.cos(c * x))
        term1 = -a * np.exp(-b * np.sqrt(sum1 / self.dim))
        term2 = -np.exp(sum2 / self.dim)
        return term1 + term2 + a + np.e


class Rosenbrock(BenchmarkFunction):
    """Rosenbrock function - Unimodal but difficult to optimize"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Rosenbrock"
        self.bounds = (-30, 30)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)


class Griewank(BenchmarkFunction):
    """Griewank function - Multimodal"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Griewank"
        self.bounds = (-600, 600)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        sum_term = np.sum(x ** 2) / 4000
        prod_term = np.prod(np.cos(x / np.sqrt(np.arange(1, self.dim + 1))))
        return sum_term - prod_term + 1


class Schwefel(BenchmarkFunction):
    """Schwefel function - Multimodal deceptive"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Schwefel"
        self.bounds = (-500, 500)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        return 418.9829 * self.dim - np.sum(x * np.sin(np.sqrt(np.abs(x))))


class Zakharov(BenchmarkFunction):
    """Zakharov function - Unimodal asymmetric"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Zakharov"
        self.bounds = (-5, 10)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        sum1 = np.sum(x ** 2)
        sum2 = np.sum(0.5 * np.arange(1, self.dim + 1) * x)
        return sum1 + sum2**2 + sum2**4


class Levy(BenchmarkFunction):
    """Levy function - Multimodal steep terrain"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Levy"
        self.bounds = (-10, 10)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        w = 1 + (x - 1) / 4
        term1 = np.sin(np.pi * w[0])**2
        term2 = np.sum((w[:-1] - 1)**2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1)**2))
        term3 = (w[-1] - 1)**2 * (1 + np.sin(2 * np.pi * w[-1])**2)
        return term1 + term2 + term3


class Elliptic(BenchmarkFunction):
    """Elliptic function - Unimodal high condition number"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Elliptic"
        self.bounds = (-100, 100)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        coefficients = 10 ** (6 * np.arange(self.dim) / (self.dim - 1))
        return np.sum(coefficients * x**2)


class BentCigar(BenchmarkFunction):
    """Bent Cigar function - Unimodal highly asymmetric"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "BentCigar"
        self.bounds = (-100, 100)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        return x[0]**2 + 1e6 * np.sum(x[1:]**2)


class HGBat(BenchmarkFunction):
    """HGBat function - CEC2022 multimodal function"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "HGBat"
        self.bounds = (-15, 15)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        sum_sq = np.sum(x**2)
        sum_x = np.sum(x)
        return np.abs(sum_sq**2 - sum_x**2)**0.5 + (0.5 * sum_sq + sum_x) / self.dim + 0.5


class Weierstrass(BenchmarkFunction):
    """Weierstrass function - Continuous but nowhere differentiable"""
    def __init__(self, dim: int):
        super().__init__(dim)
        self.name = "Weierstrass"
        self.bounds = (-0.5, 0.5)
        self.global_optimum = 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        a, b, kmax = 0.5, 3, 20
        sum1 = 0
        for i in range(self.dim):
            for k in range(kmax + 1):
                sum1 += a**k * np.cos(2 * np.pi * b**k * (x[i] + 0.5))
        sum2 = 0
        for k in range(kmax + 1):
            sum2 += a**k * np.cos(2 * np.pi * b**k * 0.5)
        return sum1 - self.dim * sum2


class CECFunction(BenchmarkFunction):
    """Wrapper for CEC Competition Functions from opfunu"""
    def __init__(self, opfunu_func, dim: int, func_name: str):
        super().__init__(dim)
        self.opfunu_func = opfunu_func(ndim=dim)
        self.name = func_name
        self.bounds = (float(self.opfunu_func.lb[0]), float(self.opfunu_func.ub[0]))
        self.global_optimum = float(self.opfunu_func.f_global) if hasattr(self.opfunu_func, 'f_global') else 0.0
        
    def __call__(self, x: np.ndarray) -> float:
        return float(self.opfunu_func.evaluate(x))
    
    def get_bounds(self) -> Tuple[float, float]:
        return self.bounds


def get_function(name: str, dim: int) -> BenchmarkFunction:
    """
    Get specified benchmark function
    
    Args:
        name: Function name (e.g., 'sphere', 'ackley', 'cec2020_f1')
        dim: Problem dimensionality
        
    Returns:
        Benchmark function object
        
    Examples:
        >>> # Traditional functions
        >>> func1 = get_function('sphere', dim=30)
        >>> func2 = get_function('ackley', dim=30)
        >>> 
        >>> # CEC functions (requires opfunu)
        >>> func3 = get_function('cec2020_f5', dim=20)
        >>> func4 = get_function('cec2022_f1', dim=10)
    """
    # Traditional functions
    functions = {
        # Unimodal functions
        'sphere': Sphere,
        'rosenbrock': Rosenbrock,
        'zakharov': Zakharov,
        'elliptic': Elliptic,
        'bentcigar': BentCigar,
        # Multimodal functions
        'rastrigin': Rastrigin,
        'ackley': Ackley,
        'griewank': Griewank,
        'schwefel': Schwefel,
        'levy': Levy,
        'hgbat': HGBat,
        'weierstrass': Weierstrass
    }
    
    name_lower = name.lower()
    
    # Check for CEC functions (format: cec2020_f1)
    if name_lower.startswith('cec'):
        if not OPFUNU_AVAILABLE:
            raise ImportError(
                f"CEC function '{name}' requires opfunu library. "
                "Install with: pip install opfunu"
            )
        
        # Parse CEC function name
        parts = name_lower.split('_')
        if len(parts) != 2 or not parts[0].startswith('cec') or not parts[1].startswith('f'):
            raise ValueError(f"Invalid CEC function name: {name}. Use format: cec2020_f1")
        
        year = parts[0][3:]  # Extract year (e.g., '2020')
        func_num = parts[1][1:]  # Extract function number (e.g., '1')
        
        # Map to opfunu modules
        cec_mapping = {
            '2020': (cec2020, 10),
            '2022': (cec2022, 12),
        }
        
        if year not in cec_mapping:
            raise ValueError(f"Unsupported CEC year: {year}. Supported: 2020, 2022")
        
        cec_module, max_funcs = cec_mapping[year]
        
        try:
            func_num_int = int(func_num)
            if func_num_int < 1 or func_num_int > max_funcs:
                raise ValueError(f"CEC{year} has only F1-F{max_funcs}")
        except ValueError:
            raise ValueError(f"Invalid function number: {func_num}")
        
        # Get function class (e.g., F12020)
        func_class_name = f"F{func_num}{year}"
        if not hasattr(cec_module, func_class_name):
            raise ValueError(f"Function {func_class_name} not found in CEC{year}")
        
        func_class = getattr(cec_module, func_class_name)
        return CECFunction(func_class, dim, f"CEC{year} F{func_num}")
    
    # Traditional functions
    if name_lower not in functions:
        available = list(functions.keys())
        if OPFUNU_AVAILABLE:
            available.append('cec2020_f1-f10')
            available.append('cec2022_f1-f12')
        raise ValueError(f"Unknown function: {name}. Available: {available}")
    
    return functions[name_lower](dim)


def get_all_functions(dim: int, include_cec: bool = False) -> dict:
    """
    Get all benchmark functions
    
    Args:
        dim: Problem dimensionality
        include_cec: Whether to include CEC functions (requires opfunu)
        
    Returns:
        Dictionary mapping function name to function object
    """
    traditional_funcs = {
        name: get_function(name, dim)
        for name in ['sphere', 'rosenbrock', 'zakharov', 'elliptic', 'bentcigar',
                     'rastrigin', 'ackley', 'griewank', 'schwefel', 'levy', 
                     'hgbat', 'weierstrass']
    }
    
    if include_cec and OPFUNU_AVAILABLE:
        # Add commonly used CEC functions
        cec_funcs = {}
        for year, funcs in [('2020', [1, 5, 10]),
                           ('2022', [1, 6, 12])]:
            for f in funcs:
                name = f'cec{year}_f{f}'
                try:
                    cec_funcs[name] = get_function(name, dim)
                except Exception as e:
                    warnings.warn(f"Failed to load {name}: {e}")
        traditional_funcs.update(cec_funcs)
    
    return traditional_funcs


# Alias for compatibility
get_benchmark_function = get_function


def list_available_functions(include_cec: bool = False) -> list:
    """
    List all available benchmark function names
    
    Args:
        include_cec: Whether to include CEC functions
        
    Returns:
        List of function names
    """
    traditional = ['sphere', 'rosenbrock', 'zakharov', 'elliptic', 'bentcigar',
                  'rastrigin', 'ackley', 'griewank', 'schwefel', 'levy', 
                  'hgbat', 'weierstrass']
    
    if include_cec and OPFUNU_AVAILABLE:
        cec = []
        cec += [f'cec2020_f{i}' for i in range(1, 11)]  # F1-F10
        cec += [f'cec2022_f{i}' for i in range(1, 13)]  # F1-F12
        return traditional + cec
    
    return traditional


if __name__ == "__main__":
    # Test all functions
    print("="*60)
    print("Testing All 12 Benchmark Functions")
    print("="*60)
    
    dim = 30
    x = np.zeros(dim)  # Test at origin
    
    functions = get_all_functions(dim)
    
    print(f"\nDimension: {dim}")
    print(f"Test point: x = zeros({dim})\n")
    
    print("Function Type Analysis:")
    print("-" * 60)
    print(f"{'Function':<15} {'Type':<12} {'Bounds':<20} {'f(0)':>12}")
    print("-" * 60)
    
    for name, func in functions.items():
        func_type = "Unimodal" if name in ['sphere', 'rosenbrock', 'zakharov', 'elliptic', 'bentcigar'] else "Multimodal"
        bounds_str = f"[{func.bounds[0]}, {func.bounds[1]}]"
        value = func(x)
        print(f"{func.name:<15} {func_type:<12} {bounds_str:<20} {value:>12.6f}")
    
    print("\n" + "="*60)
    print(f"Total: {len(functions)} benchmark functions")
    print("="*60)

