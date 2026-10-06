"""
Test Path Helper Utility
"""

import pytest
from pathlib import Path
import sys

# Import module under test
from utils.path_helper import (
    get_project_root,
    init_project_path,
    get_config_path,
    get_results_dir,
    get_logs_dir,
    ensure_dir
)


class TestPathHelper:
    """Path helper utility test class"""
    
    def test_get_project_root(self):
        """Test getting project root directory"""
        root = get_project_root()
        
        assert root.exists(), "Project root should exist"
        assert root.is_dir(), "Project root should be a directory"
        assert (root / 'utils').exists(), "Should contain utils directory"
        assert (root / 'configs').exists(), "Should contain configs directory"
    
    def test_init_project_path(self):
        """Test initializing project path"""
        root = init_project_path()
        
        assert root.exists(), "Returned path should exist"
        assert str(root) in sys.path, "Project root should be in sys.path"
    
    def test_get_config_path(self):
        """Test getting config file path"""
        config_path = get_config_path()
        
        assert config_path.name == 'config.yaml', "Config filename should be config.yaml"
        assert config_path.parent.name == 'configs', "Should be in configs directory"
        assert config_path.exists(), "Config file should exist"
    
    def test_get_config_path_custom(self):
        """Test getting custom config file path"""
        config_path = get_config_path('custom.yaml')
        
        assert config_path.name == 'custom.yaml', "Should return custom filename"
        assert config_path.parent.name == 'configs', "Should be in configs directory"
    
    def test_get_results_dir(self):
        """Test getting results directory"""
        results_dir = get_results_dir()
        
        assert results_dir.exists(), "Results directory should exist (auto-created)"
        assert results_dir.is_dir(), "Results directory should be a directory"
        assert results_dir.name == 'results', "Directory name should be results"
    
    def test_get_logs_dir(self):
        """Test getting logs directory"""
        logs_dir = get_logs_dir()
        
        assert logs_dir.exists(), "Logs directory should exist (auto-created)"
        assert logs_dir.is_dir(), "Logs directory should be a directory"
        assert logs_dir.name == 'logs', "Directory name should be logs"
    
    def test_ensure_dir(self):
        """Test ensuring directory exists"""
        # Create temporary test directory
        test_dir = get_project_root() / 'temp_test_dir' / 'subdir'
        
        # Ensure directory exists
        result = ensure_dir(test_dir)
        
        assert result.exists(), "Directory should be created"
        assert result.is_dir(), "Should be a directory"
        
        # Clean up
        test_dir.rmdir()
        test_dir.parent.rmdir()


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
