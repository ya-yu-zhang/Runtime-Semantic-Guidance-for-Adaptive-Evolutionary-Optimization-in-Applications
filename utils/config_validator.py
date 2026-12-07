"""
Configuration Validator

Ensures configuration files are valid and consistent with paper specifications.
"""

import os
import yaml
from typing import Dict, List, Tuple, Any
from pathlib import Path


class ConfigValidator:
    """Validate SLIM-SACCCA configuration files."""
    
    # Paper-specified parameter ranges
    PARAMETER_SPECS = {
        'ccca': {
            'N_pop': {'type': int, 'range': (20, 200), 'paper_default': 40},
            'max_iter': {'type': int, 'range': (100, 10000), 'paper_default': 1000},
            'k_help': {'type': int, 'range': (5, 50), 'paper_default': 20},
            'S_threshold': {'type': int, 'range': (5, 20), 'paper_default': 10},
            'R_helpers': {'type': int, 'range': (3, 10), 'paper_default': 5},
            'sigma': {'type': float, 'range': (0.1, 1.0), 'paper_default': 0.4},
            'eta': {'type': float, 'range': (0.5, 1.0), 'paper_default': 0.8},
            'theta': {'type': float, 'range': (0.3, 0.9), 'paper_default': 0.6},
            'z_elimination': {'type': int, 'range': (5, 20), 'paper_default': 10},
        },
        'llm': {
            'enabled': {'type': bool, 'paper_default': True},
            'temperature': {'type': float, 'range': (0.0, 2.0), 'paper_default': 0.7},
            'max_tokens': {'type': int, 'range': (100, 2000), 'paper_default': 1000},
            'diagnosis_interval': {'type': int, 'range': (10, 100), 'paper_default': 50},
        },
        'rl': {
            'enabled': {'type': bool, 'paper_default': True},
            'ppo': {
                'lr': {'type': float, 'range': (1e-5, 1e-2), 'paper_default': 0.0003},
                'gamma': {'type': float, 'range': (0.9, 0.999), 'paper_default': 0.99},
                'clip': {'type': float, 'range': (0.1, 0.3), 'paper_default': 0.2},
            },
            'actor_critic': {
                'actor_lr': {'type': float, 'range': (1e-5, 1e-2), 'paper_default': 0.0001},
                'critic_lr': {'type': float, 'range': (1e-5, 1e-2), 'paper_default': 0.001},
                'gamma': {'type': float, 'range': (0.9, 0.999), 'paper_default': 0.95},
            }
        }
    }
    
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.info = []
    
    def validate_config(self, config: Dict) -> Tuple[bool, List[str], List[str]]:
        """
        Validate configuration dictionary.
        
        Returns:
            (is_valid, errors, warnings)
        """
        self.errors = []
        self.warnings = []
        self.info = []
        
        # Check required sections
        self._check_required_sections(config)
        
        # Validate CCCA parameters
        if 'ccca' in config:
            self._validate_section(config['ccca'], self.PARAMETER_SPECS['ccca'], 'ccca')
        
        # Validate LLM parameters
        if 'llm' in config:
            self._validate_section(config['llm'], self.PARAMETER_SPECS['llm'], 'llm')
            self._validate_llm_specific(config['llm'])
        
        # Validate RL parameters
        if 'rl' in config:
            self._validate_rl_section(config['rl'])
        
        # Check consistency
        self._check_consistency(config)
        
        is_valid = len(self.errors) == 0
        return is_valid, self.errors, self.warnings
    
    def _check_required_sections(self, config: Dict):
        """Check if required sections exist."""
        required = ['ccca', 'llm', 'rl', 'experiment']
        
        for section in required:
            if section not in config:
                self.errors.append(f"Missing required section: {section}")
    
    def _validate_section(self, section_config: Dict, specs: Dict, section_name: str):
        """Validate a configuration section."""
        for param, spec in specs.items():
            if isinstance(spec, dict) and 'type' in spec:
                # Leaf parameter
                if param not in section_config:
                    self.warnings.append(
                        f"{section_name}.{param} not specified, "
                        f"will use default: {spec.get('paper_default')}"
                    )
                    continue
                
                value = section_config[param]
                
                # Type check
                if not isinstance(value, spec['type']):
                    self.errors.append(
                        f"{section_name}.{param} has wrong type: "
                        f"expected {spec['type'].__name__}, got {type(value).__name__}"
                    )
                    continue
                
                # Range check
                if 'range' in spec:
                    min_val, max_val = spec['range']
                    if not (min_val <= value <= max_val):
                        self.errors.append(
                            f"{section_name}.{param} = {value} out of valid range "
                            f"[{min_val}, {max_val}]"
                        )
                
                # Paper default comparison
                if 'paper_default' in spec and value != spec['paper_default']:
                    self.info.append(
                        f"{section_name}.{param} = {value} differs from paper default "
                        f"({spec['paper_default']})"
                    )
    
    def _validate_llm_specific(self, llm_config: Dict):
        """Validate LLM-specific settings."""
        if llm_config.get('enabled', False):
            # Check API key
            if not llm_config.get('api_key') and 'OPENROUTER_API_KEY' not in os.environ:
                self.warnings.append(
                    "LLM enabled but no API key found in config or environment"
                )
            
            # Check model name
            if not llm_config.get('model'):
                self.errors.append("LLM enabled but no model specified")
    
    def _validate_rl_section(self, rl_config: Dict):
        """Validate RL section."""
        if rl_config.get('enabled', False):
            # Check PPO
            if 'ppo' in rl_config:
                self._validate_section(
                    rl_config['ppo'], 
                    self.PARAMETER_SPECS['rl']['ppo'], 
                    'rl.ppo'
                )
            
            # Check Actor-Critic
            if 'actor_critic' in rl_config:
                self._validate_section(
                    rl_config['actor_critic'],
                    self.PARAMETER_SPECS['rl']['actor_critic'],
                    'rl.actor_critic'
                )
    
    def _check_consistency(self, config: Dict):
        """Check cross-section consistency."""
        # Check if max_iter is consistent with diagnosis_interval
        if 'ccca' in config and 'llm' in config:
            max_iter = config['ccca'].get('max_iter', 1000)
            diag_interval = config['llm'].get('diagnosis_interval', 50)
            
            if diag_interval > max_iter:
                self.warnings.append(
                    f"LLM diagnosis_interval ({diag_interval}) > max_iter ({max_iter}), "
                    "LLM will never be called"
                )
            
            if max_iter % diag_interval != 0:
                self.info.append(
                    f"max_iter ({max_iter}) not divisible by diagnosis_interval ({diag_interval})"
                )
    
    def validate_file(self, config_path: str) -> Tuple[bool, List[str], List[str]]:
        """Validate configuration file."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            return self.validate_config(config)
        
        except FileNotFoundError:
            return False, [f"Config file not found: {config_path}"], []
        except yaml.YAMLError as e:
            return False, [f"YAML parsing error: {e}"], []
    
    def generate_paper_compliant_config(self, output_path: str):
        """Generate a paper-compliant configuration file."""
        config = {
            'ccca': {},
            'llm': {},
            'rl': {
                'ppo': {},
                'actor_critic': {},
                'ma_dqn': {}
            },
            'experiment': {
                'problem_dim': 30,
                'num_runs': 30,
                'random_seed': 42
            }
        }
        
        # Fill with paper defaults
        for section, params in self.PARAMETER_SPECS.items():
            if section == 'rl':
                for subsection, subparams in params.items():
                    if subsection in ['ppo', 'actor_critic']:
                        for param, spec in subparams.items():
                            if 'paper_default' in spec:
                                config['rl'][subsection][param] = spec['paper_default']
            else:
                for param, spec in params.items():
                    if isinstance(spec, dict) and 'paper_default' in spec:
                        config[section][param] = spec['paper_default']
        
        # Add MA-DQN defaults
        config['rl']['ma_dqn'] = {
            'lr': 0.001,
            'epsilon_start': 0.9,
            'epsilon_end': 0.05,
            'epsilon_decay': 0.995
        }
        
        # Save
        with open(output_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"Paper-compliant config generated: {output_path}")


def validate_all_configs():
    """Validate all configuration files in the project."""
    validator = ConfigValidator()
    
    config_dir = Path(__file__).parent.parent / 'configs'
    config_files = list(config_dir.glob('*.yaml'))
    
    print("Validating configuration files...")
    print("="*70)
    
    all_valid = True
    
    for config_file in config_files:
        print(f"\n{config_file.name}:")
        is_valid, errors, warnings = validator.validate_file(str(config_file))
        
        if errors:
            print("  ERRORS:")
            for error in errors:
                print(f"    - {error}")
            all_valid = False
        
        if warnings:
            print("  WARNINGS:")
            for warning in warnings:
                print(f"    - {warning}")
        
        if not errors and not warnings:
            print("  Valid")
    
    print("\n" + "="*70)
    if all_valid:
        print(" All configurations are valid")
    else:
        print(" Some configurations have errors")
    
    return all_valid


# ============================================================
# Standalone convenience functions (used by tests and core/__init__.py)
# ============================================================

DEFAULT_CONFIG = {
    'ccca': {
        'N_pop': 40, 'max_iter': 1000, 'k_help': 20, 'S_threshold': 10,
        'R_helpers': 5, 'sigma': 0.4, 'eta': 0.8, 'theta': 0.6,
        'z_elimination': 10, 'omega_range': [0.1, 0.9],
        'use_enhanced': True,
    },
    'llm': {
        'enabled': True, 'model': 'openai/gpt-4o-mini',
        'temperature': 0.7, 'max_tokens': 1000,
        'diagnosis_interval': 50, 'api_key': None,
    },
    'rl': {
        'enabled': True,
        'ppo': {'lr': 0.0003, 'gamma': 0.99, 'clip': 0.2},
        'actor_critic': {'actor_lr': 0.0001, 'critic_lr': 0.001, 'gamma': 0.95},
        'ma_dqn': {'lr': 0.001, 'epsilon_start': 0.9, 'epsilon_end': 0.05, 'epsilon_decay': 0.995},
    },
    'experiment': {'problem_dim': 30, 'num_runs': 30, 'random_seed': 42, 'max_iter': 1000},
    'enable_knowledge_graph': True,
    'enable_distillation': True,
    'enable_landscape_analysis': True,
}


def get_default_config() -> Dict:
    """Return a deep copy of the default paper-compliant configuration."""
    import copy
    return copy.deepcopy(DEFAULT_CONFIG)


def validate_config(config: Dict, strict: bool = False) -> Dict:
    """Validate config and return it with defaults filled in.

    Raises:
        ConfigurationError if strict=True and errors are found.
    """
    from core.exceptions import ConfigurationError
    import copy

    result = copy.deepcopy(DEFAULT_CONFIG)

    # Merge user config
    for section in ('ccca', 'llm', 'rl', 'experiment'):
        if section in config:
            if isinstance(config[section], dict) and isinstance(result.get(section), dict):
                result[section].update(config[section])
            else:
                result[section] = config[section]

    # Copy top-level feature flags
    for key in ('enable_knowledge_graph', 'enable_distillation', 'enable_landscape_analysis'):
        if key in config:
            result[key] = config[key]

    # Preserve any additional keys from the original config (e.g. 'problems', 'smart_diagnosis')
    for key, value in config.items():
        if key not in result:
            result[key] = value

    if strict:
        validator = ConfigValidator()
        is_valid, errors, _ = validator.validate_config(result)
        if not is_valid:
            raise ConfigurationError(
                f"Configuration validation failed: {'; '.join(errors)}"
            )

    return result


def validate_ccca_config(ccca_config: Dict) -> Dict:
    """Validate CCCA-specific configuration."""
    from core.exceptions import ConfigurationError
    validator = ConfigValidator()
    full_config = get_default_config()
    full_config['ccca'].update(ccca_config)
    is_valid, errors, _ = validator.validate_config(full_config)
    if errors:
        raise ConfigurationError(f"CCCA config errors: {'; '.join(errors)}")
    return full_config['ccca']


if __name__ == "__main__":
    import os
    import argparse
    
    parser = argparse.ArgumentParser(description='Validate SLIM-SACCCA configurations')
    parser.add_argument('--file', type=str, help='Validate specific config file')
    parser.add_argument('--generate', action='store_true', 
                       help='Generate paper-compliant config')
    parser.add_argument('--output', type=str, default='configs/paper_compliant.yaml',
                       help='Output path for generated config')
    
    args = parser.parse_args()
    
    validator = ConfigValidator()
    
    if args.generate:
        validator.generate_paper_compliant_config(args.output)
    elif args.file:
        is_valid, errors, warnings = validator.validate_file(args.file)
        
        print(f"Validating: {args.file}")
        print("="*70)
        
        if errors:
            print("\n ERRORS:")
            for error in errors:
                print(f"  - {error}")
        
        if warnings:
            print("\n WARNINGS:")
            for warning in warnings:
                print(f"  - {warning}")
        
        if not errors and not warnings:
            print("\n✓ Configuration is valid")
        
        import sys
        sys.exit(0 if is_valid else 1)
    else:
        validate_all_configs()
