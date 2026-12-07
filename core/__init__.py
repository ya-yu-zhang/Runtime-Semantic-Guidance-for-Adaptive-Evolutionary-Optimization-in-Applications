"""
SLIM-SACCCA Core Module

Three-layer hierarchical optimization framework:
  Layer 1 - LLM Orchestrator: semantic analysis, diagnosis, strategy generation
  Layer 2 - RL Controller: PPO (macro-strategy), Actor-Critic (parameters), MA-DQN (coordination)
  Layer 3 - SACCCA Executor: CCCA + SHADE + LPSR + archive + smart restart

Core innovations: Knowledge Graph (cross-domain transfer), CLSD (contrastive distillation)
"""

from .ccca_base import CCCABase
from .enhanced_ccca import EnhancedCCCA
from .llm_orchestrator import LLMOrchestrator
from .integration import LLMRLCCCAOptimizer
from .slim_saccca_optimizer import SLIMSACCCAOptimizer
from .knowledge_graph_memory import EvolutionaryKnowledgeGraph
from .contrastive_distillation import ContrastiveStrategyDistillation
from .adaptive_llm_rl_fusion import AdaptiveLLMRLFusion
from .adaptive_diagnosis_scheduler import AdaptiveDiagnosisScheduler
from .llm_quality_monitor import LLMQualityMonitor
from .advanced_features import (
    AdaptiveLandscapeAnalyzer,
    MultiStrategyEnsemble,
    CrossProblemTransfer,
    OnlinePerformancePredictor
)
from .application_diagnosis import (
    MultiObjectiveDiagnosis,
    UAVDiagnosis,
    WSNDiagnosis,
    create_diagnosis_module
)
from .config_loader import load_config, load_config_safe, save_config

# Import config validator from utils (consolidated location)
try:
    from utils.config_validator import ConfigValidator
    validate_config = ConfigValidator().validate_config
except ImportError:
    # Fallback: provide basic validation
    def validate_config(config):
        return True, [], []

from .adaptive_params import (
    AdaptiveParameterCalculator,
    apply_adaptive_parameters
)
from .exceptions import (
    CCCAException,
    ConfigurationError,
    OptimizationError,
    ConvergenceError,
    DataDimensionError,
    ConstraintViolationError,
    PopulationError,
    LLMError,
    RLError
)

__all__ = [
    # Core classes
    'CCCABase',
    'EnhancedCCCA',
    'LLMOrchestrator',
    'LLMRLCCCAOptimizer',
    'SLIMSACCCAOptimizer',
    
    # Advanced features
    'EvolutionaryKnowledgeGraph',
    'ContrastiveStrategyDistillation',
    'AdaptiveLLMRLFusion',
    'AdaptiveDiagnosisScheduler',
    'LLMQualityMonitor',
    'AdaptiveLandscapeAnalyzer',
    'MultiStrategyEnsemble',
    'CrossProblemTransfer',
    'OnlinePerformancePredictor',
    
    # Application-specific diagnosis
    'MultiObjectiveDiagnosis',
    'UAVDiagnosis',
    'WSNDiagnosis',
    'create_diagnosis_module',
    
    # Configuration management
    'load_config',
    'load_config_safe',
    'save_config',
    'validate_config',
    
    # Adaptive parameters
    'AdaptiveParameterCalculator',
    'apply_adaptive_parameters',
    
    # Exceptions
    'CCCAException',
    'ConfigurationError',
    'OptimizationError',
    'ConvergenceError',
    'DataDimensionError',
    'ConstraintViolationError',
    'PopulationError',
    'LLMError',
    'RLError'
]

