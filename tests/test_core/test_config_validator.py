"""
Unit Tests for Configuration Validator
"""

import unittest
from utils.config_validator import (
    validate_config,
    get_default_config,
    validate_ccca_config,
    DEFAULT_CONFIG
)
from core.exceptions import ConfigurationError


class TestConfigValidator(unittest.TestCase):
    """Test cases for configuration validation"""
    
    def test_default_config_structure(self):
        """Test default configuration structure"""
        config = get_default_config()
        
        self.assertIn('ccca', config)
        self.assertIn('llm', config)
        self.assertIn('rl', config)
        self.assertIn('experiment', config)
    
    def test_core_innovations_enabled_by_default(self):
        """Test that core innovations are enabled by default"""
        config = get_default_config()
        
        # CRITICAL: Core innovations must be enabled!
        self.assertTrue(
            config.get('enable_knowledge_graph'),
            "Knowledge graph must be enabled by default (CORE INNOVATION)!"
        )
        self.assertTrue(
            config.get('enable_distillation'),
            "Contrastive distillation must be enabled by default (CORE INNOVATION)!"
        )
        self.assertTrue(
            config.get('enable_landscape_analysis'),
            "Landscape analysis should be enabled by default (RECOMMENDED)!"
        )
    
    def test_ccca_config_validation(self):
        """Test CCCA configuration validation"""
        valid_config = {
            'N_pop': 40,
            'max_iter': 1000,
            'k_help': 20,
            'S_threshold': 10,
            'R_helpers': 5,
            'sigma': 0.4,
            'eta': 0.8,
            'theta': 0.6,
            'z_elimination': 10,
            'omega_range': [0.1, 0.9]
        }
        
        # Should not raise any exceptions
        result = validate_ccca_config(valid_config)
        self.assertIsInstance(result, dict)
    
    def test_invalid_population_size(self):
        """Test validation with invalid population size"""
        invalid_config = {
            'ccca': {
                'N_pop': -10,  # Invalid
                'max_iter': 1000
            }
        }
        
        with self.assertRaises(ConfigurationError):
            validate_config(invalid_config, strict=True)
    
    def test_missing_required_parameter(self):
        """Test validation with missing required parameter"""
        incomplete_config = {
            'ccca': {
                'N_pop': 40
                # Missing other required parameters
            }
        }
        
        # Should fill in defaults
        result = validate_config(incomplete_config, strict=False)
        self.assertIn('max_iter', result['ccca'])
    
    def test_parameter_ranges(self):
        """Test parameter range validation"""
        config = {
            'ccca': {
                'N_pop': 40,
                'max_iter': 1000,
                'sigma': 1.5,  # Should be 0-1
                'k_help': 20,
                'S_threshold': 10,
                'R_helpers': 5,
                'eta': 0.8,
                'theta': 0.6,
                'z_elimination': 10,
                'omega_range': [0.1, 0.9]
            }
        }
        
        with self.assertRaises(ConfigurationError):
            validate_config(config, strict=True)


class TestDefaultConfigValues(unittest.TestCase):
    """Test default configuration values"""
    
    def test_ccca_defaults(self):
        """Test CCCA default values"""
        ccca = DEFAULT_CONFIG['ccca']
        
        self.assertEqual(ccca['N_pop'], 40)
        self.assertEqual(ccca['max_iter'], 1000)
        self.assertEqual(ccca['k_help'], 20)
        self.assertEqual(ccca['sigma'], 0.4)
    
    def test_llm_defaults(self):
        """Test LLM default values"""
        llm = DEFAULT_CONFIG['llm']
        
        self.assertTrue(llm['enabled'])
        self.assertEqual(llm['model'], 'openai/gpt-4o-mini')
        self.assertEqual(llm['temperature'], 0.7)
        self.assertIsNone(llm['api_key'])
    
    def test_advanced_features_defaults(self):
        """Test advanced features default values"""
        # CRITICAL TEST: Core innovations must be enabled
        self.assertTrue(
            DEFAULT_CONFIG['enable_knowledge_graph'],
            "FAILED: Knowledge graph disabled by default!"
        )
        self.assertTrue(
            DEFAULT_CONFIG['enable_distillation'],
            "FAILED: Contrastive distillation disabled by default!"
        )


if __name__ == '__main__':
    unittest.main()
