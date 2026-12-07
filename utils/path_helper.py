"""
Unified Path Handling Utility

Solves path handling inconsistencies in the project
"""

import os
import sys
from pathlib import Path
from typing import Optional


def get_project_root() -> Path:
    """
    Get project root directory

    Returns:
        Path: Project root directory path
    """
    # Infer project root from current file location
    # utils/path_helper.py -> utils/ -> project_root/
    return Path(__file__).parent.parent.resolve()


def init_project_path() -> Path:
    """
    Initialize project path, ensuring all modules can be imported correctly

    This function adds the project root directory to sys.path,
    enabling absolute imports without manually manipulating sys.path

    Returns:
        Path: Project root directory path

    Usage:
        >>> from utils.path_helper import init_project_path
        >>> init_project_path()
        >>> # Now you can use absolute imports
        >>> from core.ccca_base import CCCABase
    """
    project_root = get_project_root()
    project_root_str = str(project_root)
    
    # Add only if not present, avoid duplicates
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    
    return project_root


def get_config_path(config_name: str = 'config.yaml') -> Path:
    """
    Get configuration file path

    Args:
        config_name: Configuration file name

    Returns:
        Path: Full path to configuration file
    """
    return get_project_root() / 'configs' / config_name


def get_results_dir() -> Path:
    """
    Get results save directory

    Returns:
        Path: Results directory path, automatically created if not exists
    """
    results_dir = get_project_root() / 'results'
    results_dir.mkdir(exist_ok=True)
    return results_dir


def get_logs_dir() -> Path:
    """
    Get logs save directory

    Returns:
        Path: Logs directory path, automatically created if not exists
    """
    logs_dir = get_project_root() / 'logs'
    logs_dir.mkdir(exist_ok=True)
    return logs_dir


def ensure_dir(directory: Path) -> Path:
    """
    Ensure directory exists, create if not

    Args:
        directory: Directory path

    Returns:
        Path: Directory path
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


if __name__ == "__main__":
    # Test path helper
    print("="*70)
    print("Path Helper Test")
    print("="*70)
    
    root = get_project_root()
    print(f"\nProject root: {root}")
    print(f"Exists: {root.exists()}")
    
    config_path = get_config_path()
    print(f"\nConfig path: {config_path}")
    print(f"Exists: {config_path.exists()}")
    
    results_dir = get_results_dir()
    print(f"\nResults dir: {results_dir}")
    print(f"Created: {results_dir.exists()}")
    
    logs_dir = get_logs_dir()
    print(f"\nLogs dir: {logs_dir}")
    print(f"Created: {logs_dir.exists()}")
    
    print("\n" + "="*70)
    print("Path helper test completed")
    print("="*70)
