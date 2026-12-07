"""
Test Configuration Loader
"""

import pytest
import os
from pathlib import Path
import yaml

from core.config_loader import (
    load_config,
    load_config_safe,
    save_config,
    _apply_env_overrides
)


class TestConfigLoader:
    """Configuration loader test class"""
    
    def test_load_config_default(self):
        """Test loading default configuration"""
        config = load_config()
        
        assert config is not None, "Config should not be None"
        assert 'ccca' in config, "Should contain ccca config"
        assert 'llm' in config, "Should contain llm config"
        assert 'rl' in config, "Should contain rl config"
    
    def test_load_config_structure(self):
        """Test configuration structure"""
        config = load_config()
        
        # CCCA configuration
        assert 'N_pop' in config['ccca'], "CCCA should contain N_pop"
        assert 'max_iter' in config['ccca'], "CCCA should contain max_iter"
        
        # LLM configuration
        assert 'enabled' in config['llm'], "LLM should contain enabled"
        assert 'model' in config['llm'], "LLM should contain model"
        
        # RL configuration
        assert 'enabled' in config['rl'], "RL should contain enabled"
    
    def test_env_override_api_key(self):
        """Test environment variable override for API key"""
        # Set environment variable
        test_key = 'sk-test-key-12345'
        os.environ['OPENAI_API_KEY'] = test_key
        
        try:
            config = load_config()
            assert config['llm']['api_key'] == test_key, "API key should be overridden by environment variable"
        finally:
            # Clean up environment variable
            if 'OPENAI_API_KEY' in os.environ:
                del os.environ['OPENAI_API_KEY']
    
    def test_env_override_llm_enabled(self):
        """Test environment variable override for LLM toggle"""
        os.environ['LLM_ENABLED'] = 'false'
        
        try:
            config = load_config()
            assert config['llm']['enabled'] == False, "LLM should be disabled"
        finally:
            if 'LLM_ENABLED' in os.environ:
                del os.environ['LLM_ENABLED']
    
    def test_load_config_safe_missing_file(self):
        """Test safe loading of non-existent file"""
        config = load_config_safe('nonexistent.yaml', allow_missing=True)
        assert config is None, "Non-existent file should return None"
    
    def test_save_and_load_config(self, tmp_path):
        """Test saving and loading configuration"""
        # Create test configuration
        test_config = {
            'test': {
                'value': 123,
                'name': 'test_config'
            }
        }
        
        # Save configuration
        config_file = tmp_path / 'test_config.yaml'
        save_config(test_config, str(config_file))
        
        # Verify file exists
        assert config_file.exists(), "Config file should be saved"
        
        # Load and verify
        with open(config_file, 'r') as f:
            loaded_config = yaml.safe_load(f)
        
        assert loaded_config == test_config, "Loaded config should match saved config"
    
    def test_apply_env_overrides(self):
        """Test environment variable override logic"""
        base_config = {
            'llm': {
                'api_key': 'old-key',
                'model': 'gpt-3.5-turbo'
            }
        }
        
        # Set environment variables
        os.environ['OPENAI_API_KEY'] = 'new-key'
        os.environ['LLM_MODEL'] = 'gpt-4'
        
        try:
            updated_config = _apply_env_overrides(base_config.copy())
            
            assert updated_config['llm']['api_key'] == 'new-key'
            assert updated_config['llm']['model'] == 'gpt-4'
        finally:
            # Clean up
            for key in ['OPENAI_API_KEY', 'LLM_MODEL']:
                if key in os.environ:
                    del os.environ[key]


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
