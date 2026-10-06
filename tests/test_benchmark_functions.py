"""
Test Benchmark Functions
"""

import pytest
import numpy as np

from utils.benchmark_functions import (
    get_function,
    get_all_functions,
    Sphere,
    Rastrigin,
    Ackley,
    Rosenbrock
)


class TestBenchmarkFunctions:
    """Benchmark functions test class"""
    
    def test_get_function(self):
        """Test getting single function"""
        func = get_function('sphere', dim=10)
        
        assert func is not None, "Should return function object"
        assert func.name == 'Sphere', "Function name should be Sphere"
        assert func.dim == 10, "Dimension should be 10"
    
    def test_get_all_functions(self):
        """Test getting all functions"""
        functions = get_all_functions(dim=30)
        
        assert len(functions) == 12, "Should have 12 benchmark functions"
        assert 'sphere' in functions, "Should contain sphere function"
        assert 'rastrigin' in functions, "Should contain rastrigin function"
        assert 'ackley' in functions, "Should contain ackley function"
    
    def test_sphere_optimum(self):
        """Test Sphere function value at optimum"""
        func = Sphere(dim=10)
        optimum = np.zeros(10)
        
        value = func(optimum)
        assert value < 1e-10, "Should be close to 0 at optimum"
    
    def test_sphere_bounds(self):
        """Test Sphere function bounds"""
        func = Sphere(dim=5)
        bounds = func.get_bounds()
        
        # Bounds are returned as a scalar (lower, upper) tuple
        assert isinstance(bounds, tuple), "Bounds should be a tuple"
        assert bounds[0] == -100, "Lower bound should be -100"
        assert bounds[1] == 100, "Upper bound should be 100"
    
    def test_rastrigin_optimum(self):
        """Test Rastrigin function value at optimum"""
        func = Rastrigin(dim=10)
        optimum = np.zeros(10)
        
        value = func(optimum)
        assert value < 1e-10, "Should be close to 0 at optimum"
    
    def test_ackley_optimum(self):
        """Test Ackley function value at optimum"""
        func = Ackley(dim=10)
        optimum = np.zeros(10)
        
        value = func(optimum)
        assert value < 1e-10, "Should be close to 0 at optimum"
    
    def test_rosenbrock_optimum(self):
        """Test Rosenbrock function value at optimum"""
        func = Rosenbrock(dim=10)
        optimum = np.ones(10)
        
        value = func(optimum)
        assert value < 1e-10, "Should be close to 0 at optimum"
    
    def test_function_callable(self):
        """Test function callability"""
        func = get_function('sphere', dim=5)
        x = np.random.randn(5)
        
        value = func(x)
        assert isinstance(value, (int, float, np.number)), "Should return numeric value"
        assert value >= 0, "Sphere function value should be non-negative"
    
    def test_different_dimensions(self):
        """Test different dimensions"""
        for dim in [10, 30, 50]:
            func = get_function('sphere', dim=dim)
            assert func.dim == dim, f"Dimension should be {dim}"
            
            x = np.random.randn(dim)
            value = func(x)
            assert isinstance(value, (int, float, np.number)), "Should return numeric value"
    
    @pytest.mark.parametrize("func_name", [
        'sphere', 'rastrigin', 'ackley', 'rosenbrock', 
        'griewank', 'schwefel', 'levy', 'zakharov',
        'elliptic', 'bentcigar', 'hgbat', 'weierstrass'
    ])
    def test_all_functions_work(self, func_name):
        """Test all functions work properly"""
        func = get_function(func_name, dim=10)
        x = np.random.randn(10)
        
        value = func(x)
        assert isinstance(value, (int, float, np.number)), f"{func_name} should return numeric value"
        assert not np.isnan(value), f"{func_name} should not return NaN"
        assert not np.isinf(value), f"{func_name} should not return Inf"


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
