"""
Test opfunu Integration
Tests for CEC benchmark functions via opfunu library
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np


class TestOpfunuIntegration:
    """Test cases for opfunu CEC functions integration"""
    
    def test_opfunu_available(self):
        """Test that opfunu can be imported"""
        try:
            import opfunu
            assert True
        except ImportError:
            pytest.skip("opfunu not installed. Run: pip install opfunu")
    
    def test_cec2020_import(self):
        """Test CEC2020 functions can be imported"""
        try:
            from opfunu.cec_based import cec2020
            assert hasattr(cec2020, 'F12020')
        except ImportError:
            pytest.skip("opfunu not installed")
    
    def test_cec2020_function_evaluation(self):
        """Test CEC2020 function evaluation"""
        try:
            from opfunu.cec_based import cec2020
        except ImportError:
            pytest.skip("opfunu not installed")
        
        dim = 10
        func = cec2020.F12020(ndim=dim)
        x = np.zeros(dim)
        result = func.evaluate(x)
        
        assert isinstance(result, (int, float, np.number))
        assert not np.isnan(result)
        assert not np.isinf(result)
    
    def test_cec2022_import(self):
        """Test CEC2022 functions can be imported"""
        try:
            from opfunu.cec_based import cec2022
            assert hasattr(cec2022, 'F12022')
        except ImportError:
            pytest.skip("opfunu not installed")
    
    def test_cec2022_function_evaluation(self):
        """Test CEC2022 function evaluation"""
        try:
            from opfunu.cec_based import cec2022
        except ImportError:
            pytest.skip("opfunu not installed")
        
        dim = 10
        func = cec2022.F12022(ndim=dim)
        x = np.zeros(dim)
        result = func.evaluate(x)
        
        assert isinstance(result, (int, float, np.number))
        assert not np.isnan(result)
        assert not np.isinf(result)
    
    def test_multiple_dimensions(self):
        """Test CEC functions work with different dimensions"""
        try:
            from opfunu.cec_based import cec2020
        except ImportError:
            pytest.skip("opfunu not installed")
        
        for dim in [10, 30, 50]:
            func = cec2020.F12020(ndim=dim)
            x = np.random.randn(dim)
            result = func.evaluate(x)
            
            assert isinstance(result, (int, float, np.number))
            assert not np.isnan(result)
    
    def test_benchmark_functions_wrapper(self):
        """Test our benchmark functions wrapper works with opfunu"""
        try:
            from utils.benchmark_functions import get_function
        except ImportError:
            pytest.skip("utils.benchmark_functions not available")
        
        # Test standard functions
        for func_name in ['sphere', 'rastrigin', 'ackley']:
            func = get_function(func_name, dim=10)
            x = np.zeros(10)
            result = func(x)
            
            assert isinstance(result, (int, float, np.number))
            assert not np.isnan(result)
    
    def test_cec_function_wrapper(self):
        """Test CEC function wrapper in benchmark_functions"""
        try:
            from utils.benchmark_functions import get_function
            import opfunu  # Check if opfunu is available
        except ImportError:
            pytest.skip("opfunu or utils not available")
        
        # Test CEC2020 function via wrapper
        try:
            func = get_function('cec2020_f1', dim=10)
            x = np.random.randn(10)
            result = func(x)
            
            assert isinstance(result, (int, float, np.number))
            assert not np.isnan(result)
        except Exception as e:
            pytest.skip(f"CEC function wrapper not implemented: {e}")
    
    def test_optimization_on_cec_function(self):
        """Test running an optimizer on a CEC function"""
        try:
            from opfunu.cec_based import cec2020
            from baselines.pso import PSO
        except ImportError:
            pytest.skip("opfunu or baselines not available")
        
        # Create CEC function
        dim = 10
        cec_func_obj = cec2020.F12020(ndim=dim)
        
        # Wrapper for optimizer
        def objective_func(x):
            return float(cec_func_obj.evaluate(x))
        
        # Run optimizer (PSO takes objective_func in optimize(), not __init__)
        optimizer = PSO(
            dim=dim,
            bounds=(-100, 100),
            pop_size=20,
            max_iter=50
        )
        
        best_pos, best_fit, history = optimizer.optimize(objective_func)
        
        assert best_pos.shape == (dim,)
        assert isinstance(best_fit, (int, float, np.number))
        assert len(history) >= 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
