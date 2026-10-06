"""
Unit Tests for CCCA Base Algorithm
"""

import unittest
import numpy as np
from core.ccca_base import CCCABase


class TestCCCABase(unittest.TestCase):
    """Test cases for CCCABase class"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Simple sphere function for testing
        def sphere(x):
            return np.sum(x ** 2)
        
        self.objective_func = sphere
        self.dim = 10
        self.bounds = (-100, 100)
        self.config = {
            'N_pop': 20,
            'max_iter': 50,
            'k_help': 10,
            'S_threshold': 5,
            'R_helpers': 3,
            'sigma': 0.4,
            'eta': 0.8,
            'theta': 0.6,
            'z_elimination': 5,
            'omega_range': [0.1, 0.9],
            'parallel_fitness': False,
            'cache_fitness': True
        }
    
    def test_initialization(self):
        """Test CCCA initialization"""
        ccca = CCCABase(
            self.objective_func,
            self.dim,
            self.bounds,
            self.config,
            random_state=42
        )
        
        self.assertEqual(ccca.dim, self.dim)
        self.assertEqual(ccca.N, 20)
        self.assertEqual(ccca.max_iter, 50)
        self.assertIsNone(ccca.population)
        self.assertEqual(ccca.best_fitness, float('inf'))
    
    def test_population_initialization(self):
        """Test population initialization"""
        ccca = CCCABase(
            self.objective_func,
            self.dim,
            self.bounds,
            self.config,
            random_state=42
        )
        
        ccca.initialize()
        
        self.assertIsNotNone(ccca.population)
        self.assertEqual(ccca.population.shape, (20, 10))
        self.assertTrue(np.all(ccca.population >= -100))
        self.assertTrue(np.all(ccca.population <= 100))
    
    def test_fitness_evaluation(self):
        """Test fitness evaluation"""
        ccca = CCCABase(
            self.objective_func,
            self.dim,
            self.bounds,
            self.config,
            random_state=42
        )
        
        individual = np.zeros(self.dim)
        fitness = ccca._evaluate_fitness(individual)
        
        self.assertEqual(fitness, 0.0)
        self.assertEqual(ccca.n_evals, 1)
    
    def test_fitness_caching(self):
        """Test fitness caching mechanism"""
        ccca = CCCABase(
            self.objective_func,
            self.dim,
            self.bounds,
            self.config,
            random_state=42
        )
        
        individual = np.ones(self.dim)
        
        # First evaluation
        fitness1 = ccca._evaluate_fitness(individual)
        evals1 = ccca.n_evals
        
        # Second evaluation (should use cache)
        fitness2 = ccca._evaluate_fitness(individual)
        evals2 = ccca.n_evals
        
        self.assertEqual(fitness1, fitness2)
        self.assertEqual(evals1, evals2)  # No additional evaluation
    
    def test_optimize_runs(self):
        """Test that optimization runs without errors"""
        ccca = CCCABase(
            self.objective_func,
            self.dim,
            self.bounds,
            self.config,
            random_state=42
        )
        
        best_pos, best_fit, history = ccca.optimize(verbose=False)
        
        self.assertEqual(best_pos.shape, (self.dim,))
        self.assertIsInstance(best_fit, float)
        self.assertLess(best_fit, 10000)  # Should find something reasonable
        self.assertIn('fitness_history', history)
        self.assertEqual(len(history['fitness_history']), 50)
    
    def test_reproducibility(self):
        """Test reproducibility with fixed random seed"""
        ccca1 = CCCABase(
            self.objective_func,
            self.dim,
            self.bounds,
            self.config,
            random_state=42
        )
        
        ccca2 = CCCABase(
            self.objective_func,
            self.dim,
            self.bounds,
            self.config,
            random_state=42
        )
        
        best_pos1, best_fit1, _ = ccca1.optimize(verbose=False)
        best_pos2, best_fit2, _ = ccca2.optimize(verbose=False)
        
        np.testing.assert_array_almost_equal(best_pos1, best_pos2)
        self.assertAlmostEqual(best_fit1, best_fit2)


if __name__ == '__main__':
    unittest.main()
