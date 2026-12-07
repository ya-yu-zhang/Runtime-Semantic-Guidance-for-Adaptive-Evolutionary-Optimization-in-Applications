"""
SLIM-SACCCA: Semantic LLM Integrated Meta-heuristic
with Self-Adaptive Candidates Cooperation and Competition Algorithm

This module provides the unified naming convention following the paper.

Paper Reference:
    "LLM-Driven Semantic Diagnosis for Hierarchical Adaptive Optimization:
    A Multidisciplinary Framework Integrating Large Language Models,
    Reinforcement Learning, and Evolutionary Computation"
    (Expert Systems with Applications submission package)

Abbreviations:
    - SLIM: Semantic LLM Integrated Meta-heuristic
    - SACCCA: Self-Adaptive Candidates Cooperation and Competition Algorithm
"""

from .integration import LLMRLCCCAOptimizer

# Unified naming following paper convention
class SLIMSACCCAOptimizer(LLMRLCCCAOptimizer):
    """
    SLIM-SACCCA Optimizer - Unified Paper Naming
    
    This is the main entry point for the SLIM-SACCCA framework, providing
    a three-layer hierarchical intelligent architecture:
    
    Layer 1: LLM Orchestrator (Strategic Reasoning)
        - Semantic state analysis
        - Strategic diagnosis
        - Instruction generation
        - Knowledge graph management
    
    Layer 2: RL Controller (Tactical Adaptation)
        - PPO Controller: High-level strategy selection
        - Actor-Critic Controller: Dynamic parameter adjustment
        - Multi-Agent DQN: Population coordination
    
    Layer 3: SACCCA Executor (Population Search)
        - SHADE-style adaptation
        - Linear Population Size Reduction (LPSR)
        - Diversity archive
        - Smart restart mechanism
    
    Usage:
        >>> from core.slim_saccca_optimizer import SLIMSACCCAOptimizer
        >>> optimizer = SLIMSACCCAOptimizer(func, dim, bounds, config)
        >>> best_pos, best_fit, history = optimizer.optimize()
    
    Paper Citation:
        @article{slim_saccca_2024,
            title={SLIM-SACCCA: A General-Purpose Optimization Framework},
            author={...},
            journal={IEEE Transactions on Evolutionary Computation},
            year={2024}
        }
    """
    
    def __init__(self, *args, **kwargs):
        """
        Initialize SLIM-SACCCA optimizer.
        
        See parent class LLMRLCCCAOptimizer for detailed parameter documentation.
        """
        super().__init__(*args, **kwargs)
        
        # Add paper-specific metadata
        self.framework_name = "SLIM-SACCCA"
        self.framework_version = "1.0"
        self.paper_reference = "Expert Systems with Applications submission package (draft)"
    
    def get_framework_info(self):
        """Get framework information for paper reproducibility."""
        return {
            'name': self.framework_name,
            'version': self.framework_version,
            'paper': self.paper_reference,
            'components': {
                'llm_orchestrator': 'LLMOrchestrator',
                'rl_controllers': ['PPO', 'Actor-Critic', 'MA-DQN'],
                'executor': 'SACCCA',
                'knowledge_graph': 'EvolutionaryKnowledgeGraph'
            },
            'config': {
                'llm_enabled': self.llm_enabled,
                'rl_enabled': self.rl_enabled,
                'knowledge_graph_enabled': self.enable_kg
            }
        }


__all__ = ['SLIMSACCCAOptimizer']


if __name__ == "__main__":
    # Quick test
    import numpy as np
    
    def sphere(x):
        return np.sum(x**2)
    
    config = {
        'llm': {'enabled': False},
        'rl': {'enabled': False},
        'ccca': {'N_pop': 20, 'max_iter': 100}
    }
    
    optimizer = SLIMSACCCAOptimizer(sphere, 10, (-5, 5), config)
    print(f"Framework: {optimizer.framework_name}")
    print(f"Info: {optimizer.get_framework_info()}")
