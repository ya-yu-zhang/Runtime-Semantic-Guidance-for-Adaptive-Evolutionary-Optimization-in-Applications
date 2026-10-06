"""
Configuration Utilities
"""

from typing import Dict, Any, Optional
import yaml
import logging

logger = logging.getLogger(__name__)


def merge_config(default: Dict[str, Any], user: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep-merge two config dicts. User values override defaults,
    but default keys not specified by user are preserved.
    
    Args:
        default: Default configuration dict
        user: User-provided configuration dict
        
    Returns:
        Merged configuration dict
        
    Example:
        >>> default = {'a': 1, 'b': {'c': 2, 'd': 3}}
        >>> user = {'b': {'c': 99}}
        >>> merge_config(default, user)
        {'a': 1, 'b': {'c': 99, 'd': 3}}
    """
    if not isinstance(default, dict) or not isinstance(user, dict):
        raise TypeError("Both default and user must be dictionaries")
    
    merged = default.copy()
    
    for key, value in user.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            # Recursively merge nested dicts
            merged[key] = merge_config(merged[key], value)
        else:
            # Override directly
            merged[key] = value
    
    return merged


def load_yaml_config(filepath: str, default_config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Load YAML config file with optional default config merging.
    
    Args:
        filepath: Path to configuration file
        default_config: Default config to merge with (optional)
        
    Returns:
        Configuration dict
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        if default_config and config:
            return merge_config(default_config, config)
        elif config:
            return config
        elif default_config:
            return default_config
        else:
            return {}
            
    except FileNotFoundError:
        logger.warning(f"Config file not found: {filepath}")
        return default_config or {}
    except yaml.YAMLError as e:
        logger.error(f"YAML parsing error in {filepath}: {e}")
        return default_config or {}
    except Exception as e:
        logger.error(f"Error loading config from {filepath}: {e}")
        return default_config or {}


def validate_required_keys(config: Dict, required_keys: list, context: str = "") -> None:
    """
    Validate that config contains all required keys.
    
    Args:
        config: Configuration dict
        required_keys: List of required keys
        context: Context info for error messages
        
    Raises:
        KeyError: If required keys are missing
    """
    missing_keys = [key for key in required_keys if key not in config]
    
    if missing_keys:
        ctx_msg = f" in {context}" if context else ""
        raise KeyError(
            f"Missing required configuration keys{ctx_msg}: {', '.join(missing_keys)}"
        )


def get_nested_value(config: Dict, key_path: str, default: Any = None) -> Any:
    """
    Safely get a value from a nested dict.
    
    Args:
        config: Configuration dict
        key_path: Dot-separated key path (e.g. 'llm.model')
        default: Default value if key not found
        
    Returns:
        Config value or default
        
    Example:
        >>> config = {'llm': {'model': 'gpt-4'}}
        >>> get_nested_value(config, 'llm.model')
        'gpt-4'
        >>> get_nested_value(config, 'llm.api_key', 'not_set')
        'not_set'
    """
    keys = key_path.split('.')
    value = config
    
    try:
        for key in keys:
            value = value[key]
        return value
    except (KeyError, TypeError):
        return default


def set_nested_value(config: Dict, key_path: str, value: Any) -> None:
    """
    Set a value in a nested dict.
    
    Args:
        config: Configuration dict
        key_path: Dot-separated key path (e.g. 'llm.model')
        value: Value to set
        
    Example:
        >>> config = {'llm': {}}
        >>> set_nested_value(config, 'llm.model', 'gpt-4')
        >>> config
        {'llm': {'model': 'gpt-4'}}
    """
    keys = key_path.split('.')
    current = config
    
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    
    current[keys[-1]] = value


if __name__ == "__main__":
    # Test examples
    print("Testing config_utils.py...")
    
    # Test merge_config
    default = {
        'num_nodes': 50,
        'sensing_range': 50.0,
        'optimization': {
            'max_iterations': 500,
            'population_size': 30
        }
    }
    
    user = {
        'num_nodes': 30,
        'optimization': {
            'max_iterations': 100
        }
    }
    
    merged = merge_config(default, user)
    print("\nMerged config:", merged)
    
    assert merged['num_nodes'] == 30
    assert merged['sensing_range'] == 50.0  # Kept from default
    assert merged['optimization']['max_iterations'] == 100
    assert merged['optimization']['population_size'] == 30  # Kept from default
    
    print("All tests passed!")
