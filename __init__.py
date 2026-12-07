"""
SLIM-SACCCA: Semantic LLM Integrated Meta-heuristic
with Self-Adaptive Candidates Cooperation and Competition Algorithm

A general-purpose optimization framework integrating LLM, RL, and
evolutionary computation for cross-domain optimization.

Usage:
    >>> from core.slim_saccca_optimizer import SLIMSACCCAOptimizer
    >>> optimizer = SLIMSACCCAOptimizer(func, dim, bounds, config)
    >>> best_pos, best_fit, history = optimizer.optimize()
"""

__version__ = "2.0.0"
__author__ = "SLIM-SACCCA Research Team"

# Import main classes
from core.ccca_base import CCCABase
from core.llm_orchestrator import LLMOrchestrator  
from core.integration import LLMRLCCCAOptimizer
from core.knowledge_graph_memory import EvolutionaryKnowledgeGraph
from core.contrastive_distillation import ContrastiveStrategyDistillation
from core.advanced_features import (
    AdaptiveLandscapeAnalyzer,
    MultiStrategyEnsemble,
    CrossProblemTransfer,
    OnlinePerformancePredictor
)
from utils.benchmark_functions import get_function

from core.slim_saccca_optimizer import SLIMSACCCAOptimizer
from core.enhanced_ccca import SACCCAExecutor

__all__ = [
    'SLIMSACCCAOptimizer',
    'SACCCAExecutor',
    'CCCABase',
    'LLMOrchestrator',
    'LLMRLCCCAOptimizer',
    'EvolutionaryKnowledgeGraph',
    'ContrastiveStrategyDistillation',
    'AdaptiveLandscapeAnalyzer',
    'MultiStrategyEnsemble',
    'CrossProblemTransfer',
    'OnlinePerformancePredictor',
    'get_function',
]

