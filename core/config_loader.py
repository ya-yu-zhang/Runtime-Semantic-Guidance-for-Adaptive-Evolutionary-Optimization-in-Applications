"""
Secure Configuration Loader

Loads YAML config files with environment variable override for sensitive
configurations (API keys). This is the primary config entry point.

Related modules:
    - utils/config_utils.py: dict merge, nested get/set utilities
    - utils/config_validator.py: validates config against paper specs
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import warnings

# Try to load .env file automatically if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()  # Automatically load .env file from project root
except ImportError:
    # python-dotenv not installed, skip automatic .env loading
    pass


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration file with environment variable override support
    
    Args:
        config_path: Path to configuration file, defaults to configs/config.yaml
    
    Returns:
        Dict: Configuration dictionary
    
    Environment Variables:
        OPENAI_API_KEY: OpenAI API key (overrides config file setting)
        LLM_MODEL: LLM model name (optional)
        LLM_ENABLED: Whether to enable LLM (optional, true/false)
    
    Example:
        >>> # Method 1: Read API key from environment variable
        >>> os.environ['OPENAI_API_KEY'] = 'sk-...'
        >>> config = load_config()
        
        >>> # Method 2: Use .env file (requires python-dotenv)
        >>> from dotenv import load_dotenv
        >>> load_dotenv()
        >>> config = load_config()
    """
    # Determine configuration file path
    if config_path is None:
        # Default: project_root/configs/config.yaml
        config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    
    config_path = Path(config_path)
    
    # Check if configuration file exists
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            f"Please ensure {config_path} exists"
        )
    
    # Load YAML configuration
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Override sensitive settings from environment variables
    config = _apply_env_overrides(config)
    
    # Basic validation (legacy)
    _validate_config(config)
    
    # Enhanced validation with defaults
    try:
        from utils.config_validator import validate_config
        config = validate_config(config, strict=False)
    except ImportError:
        # Fall back to basic validation if validator not available
        pass
    
    return config


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Override configuration from environment variables
    
    Args:
        config: Original configuration dictionary
    
    Returns:
        Dict: Updated configuration dictionary
    """
    # OpenAI API key
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        if 'llm' not in config:
            config['llm'] = {}
        config['llm']['api_key'] = api_key
    
    # LLM model name
    llm_model = os.getenv('LLM_MODEL')
    if llm_model:
        config['llm']['model'] = llm_model
    
    # LLM enable flag
    llm_enabled = os.getenv('LLM_ENABLED')
    if llm_enabled is not None:
        config['llm']['enabled'] = llm_enabled.lower() in ['true', '1', 'yes']
    
    # RL enable flag
    rl_enabled = os.getenv('RL_ENABLED')
    if rl_enabled is not None:
        if 'rl' not in config:
            config['rl'] = {}
        config['rl']['enabled'] = rl_enabled.lower() in ['true', '1', 'yes']
    
    return config


def _validate_config(config: Dict[str, Any]) -> None:
    """
    Validate configuration reasonableness
    
    Args:
        config: Configuration dictionary
    
    Raises:
        ValueError: Raised when configuration is invalid
    """
    # Check LLM configuration
    if config.get('llm', {}).get('enabled', False):
        api_key = config['llm'].get('api_key', '')
        
        # Warning: API key not set or using default value
        if not api_key or api_key == 'your-api-key-here':
            warnings.warn(
                "\n" + "="*70 + "\n"
                "WARNING: OpenAI API key not properly configured!\n"
                "LLM feature is enabled, but API key is invalid.\n\n"
                "Please set API key using one of these methods:\n"
                "1. Environment variable: export OPENAI_API_KEY='your-key'\n"
                "2. .env file: OPENAI_API_KEY=your-key\n"
                "3. Or set directly in configs/config.yaml\n"
                "="*70,
                UserWarning,
                stacklevel=3
            )
    
    # Check CCCA basic parameters
    ccca_config = config.get('ccca', {})
    if ccca_config:
        N_pop = ccca_config.get('N_pop', 0)
        if N_pop < 10:
            warnings.warn(
                f"Population size too small (N_pop={N_pop}), recommend at least 10",
                UserWarning
            )
        
        max_iter = ccca_config.get('max_iter', 0)
        if max_iter < 100:
            warnings.warn(
                f"Max iterations too small (max_iter={max_iter}), recommend at least 100",
                UserWarning
            )


def load_config_safe(config_path: Optional[str] = None,
                     allow_missing: bool = False) -> Optional[Dict[str, Any]]:
    """
    Safely load configuration, returning None on error instead of raising exception
    
    Args:
        config_path: Configuration file path
        allow_missing: Whether to allow missing configuration file
    
    Returns:
        Dict or None: Configuration dictionary, None on failure
    """
    try:
        return load_config(config_path)
    except FileNotFoundError as e:
        if allow_missing:
            warnings.warn(f"Configuration file not found: {e}", UserWarning)
            return None
        else:
            raise
    except Exception as e:
        warnings.warn(f"Failed to load configuration file: {e}", UserWarning)
        return None


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to file
    
    Args:
        config: Configuration dictionary
        config_path: Save path
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)


if __name__ == "__main__":
    # Test configuration loader
    print("="*70)
    print("Config Loader Test")
    print("="*70)
    
    try:
        config = load_config()
        print("\n[SUCCESS] Configuration loaded successfully")
        
        print(f"\nLLM enabled: {config.get('llm', {}).get('enabled')}")
        print(f"LLM model: {config.get('llm', {}).get('model')}")
        print(f"RL enabled: {config.get('rl', {}).get('enabled')}")
        print(f"Population size: {config.get('ccca', {}).get('N_pop')}")
        print(f"Max iterations: {config.get('ccca', {}).get('max_iter')}")
        
        # Display API key with masking
        api_key = config.get('llm', {}).get('api_key', '')
        if api_key and api_key != 'your-api-key-here':
            masked_key = api_key[:7] + '*' * 10 + api_key[-4:]
            print(f"API key: {masked_key}")
        else:
            print(f"API key: [NOT SET]")
        
    except Exception as e:
        print(f"\n[FAILED] Configuration loading failed: {e}")
    
    print("\n" + "="*70)
    print("Config loader test completed")
    print("="*70)
