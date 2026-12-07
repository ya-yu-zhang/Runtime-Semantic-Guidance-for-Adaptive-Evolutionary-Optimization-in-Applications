"""
Unit Tests for Exception Classes
"""

import unittest
from core.exceptions import (
    CCCAException,
    ConfigurationError,
    OptimizationError,
    ConvergenceError,
    LLMAPIError,
    RLTrainingError,
    ConstraintViolationError
)


class TestExceptions(unittest.TestCase):
    """Test cases for custom exception classes"""
    
    def test_base_exception(self):
        """Test base CCCAException"""
        exc = CCCAException("Test error", details={'param': 'value'})
        
        self.assertEqual(exc.message, "Test error")
        self.assertEqual(exc.details['param'], 'value')
        self.assertIn('Test error', str(exc))
    
    def test_configuration_error(self):
        """Test ConfigurationError"""
        exc = ConfigurationError('N_pop', -10, "Must be positive")
        
        self.assertIn('N_pop', str(exc))
        self.assertIn('Must be positive', str(exc))
        self.assertEqual(exc.details['parameter'], 'N_pop')
        self.assertEqual(exc.details['value'], -10)
    
    def test_convergence_error(self):
        """Test ConvergenceError"""
        exc = ConvergenceError(100, 1e10, "Fitness exploded")
        
        self.assertIn('100', str(exc))
        self.assertEqual(exc.details['iteration'], 100)
        self.assertEqual(exc.details['fitness'], 1e10)
    
    def test_llm_api_error(self):
        """Test LLMAPIError"""
        exc = LLMAPIError("Rate limit exceeded", status_code=429)
        
        self.assertIn('Rate limit', str(exc))
        self.assertEqual(exc.details['status_code'], 429)
    
    def test_rl_training_error(self):
        """Test RLTrainingError"""
        exc = RLTrainingError("PPO", "Gradient explosion", epoch=42)
        
        self.assertIn('PPO', str(exc))
        self.assertIn('Gradient explosion', str(exc))
        self.assertEqual(exc.details['epoch'], 42)
    
    def test_constraint_violation_error(self):
        """Test ConstraintViolationError"""
        exc = ConstraintViolationError('temperature', 200, 'max', 150)
        
        self.assertIn('temperature', str(exc))
        self.assertIn('200', str(exc))
        self.assertEqual(exc.details['value'], 200)
        self.assertEqual(exc.details['constraint_value'], 150)


class TestExceptionHierarchy(unittest.TestCase):
    """Test exception hierarchy"""
    
    def test_inheritance(self):
        """Test that all exceptions inherit from CCCAException"""
        exceptions = [
            ConfigurationError('param', 'val', 'reason'),
            OptimizationError("Test"),
            ConvergenceError(1, 1.0, "Test"),
            LLMAPIError("Test"),
            RLTrainingError("model", "reason"),
        ]
        
        for exc in exceptions:
            self.assertIsInstance(exc, CCCAException)
            self.assertIsInstance(exc, Exception)


if __name__ == '__main__':
    unittest.main()
