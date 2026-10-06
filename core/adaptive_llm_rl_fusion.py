"""
Adaptive LLM-RL Strategy Fusion
Intelligently combines LLM and RL recommendations based on historical performance
"""

import numpy as np
from typing import Dict, List, Optional
from collections import deque


class AdaptiveLLMRLFusion:
    """
    Intelligent fusion of LLM and RL strategies with dynamic weighting
    
    Key Features:
    - Tracks success rates of LLM vs RL recommendations
    - Dynamically adjusts fusion weights based on performance
    - Handles conflicts between LLM and RL
    - Provides attribution for post-hoc analysis
    """
    
    def __init__(self, history_window: int = 20, initial_llm_weight: float = 0.5):
        """
        Initialize adaptive fusion system
        
        Args:
            history_window: Number of recent outcomes to track
            initial_llm_weight: Initial weight for LLM (0-1)
        """
        self.history_window = history_window
        self.llm_success_rate = initial_llm_weight
        self.rl_success_rate = 1 - initial_llm_weight
        
        # Track recent outcomes
        self.recent_outcomes = {
            'llm': deque(maxlen=history_window),
            'rl': deque(maxlen=history_window),
            'fusion': deque(maxlen=history_window)
        }
        
        # Strategy history for analysis
        self.fusion_history = []
    
    def fuse_strategies(self, 
                       llm_strategy: Dict, 
                       rl_strategy: Dict, 
                       llm_confidence: float = 0.5) -> Dict:
        """
        Intelligently fuse LLM and RL strategies
        
        Args:
            llm_strategy: Strategy from LLM
            rl_strategy: Strategy from RL
            llm_confidence: LLM's confidence in its recommendation (0-1)
            
        Returns:
            Fused strategy dictionary with metadata
        """
        # Calculate strategy difference to detect conflicts
        diff = self._compute_strategy_difference(llm_strategy, rl_strategy)
        
        # Decision logic
        if llm_confidence > 0.8 and self.llm_success_rate > 0.6:
            # Scenario 1: High-confidence LLM with good track record
            fusion_weight = 0.8  # Trust LLM
            strategy_type = "llm_dominant"
            
        elif self.rl_success_rate > self.llm_success_rate + 0.15:
            # Scenario 2: RL significantly outperforming LLM
            fusion_weight = 0.2  # Trust RL
            strategy_type = "rl_dominant"
            
        elif diff > 0.5:
            # Scenario 3: High conflict between LLM and RL
            strategy_type = "conflict_resolution"
            return self._resolve_conflict(llm_strategy, rl_strategy, diff)
            
        else:
            # Scenario 4: Normal case - dynamic weighting
            total_success = self.llm_success_rate + self.rl_success_rate
            if total_success > 0:
                fusion_weight = self.llm_success_rate / total_success
            else:
                fusion_weight = 0.5
            strategy_type = "adaptive_fusion"
        
        # Perform weighted fusion
        fused_strategy = self._weighted_fusion(
            llm_strategy, rl_strategy, fusion_weight
        )
        
        # Add metadata for tracking
        fused_strategy['_fusion_metadata'] = {
            'type': strategy_type,
            'llm_weight': fusion_weight,
            'rl_weight': 1 - fusion_weight,
            'llm_confidence': llm_confidence,
            'llm_success_rate': self.llm_success_rate,
            'rl_success_rate': self.rl_success_rate,
            'conflict_level': diff
        }
        
        return fused_strategy
    
    def _weighted_fusion(self, 
                        llm_strategy: Dict, 
                        rl_strategy: Dict, 
                        llm_weight: float) -> Dict:
        """Perform weighted average fusion"""
        fused = {}
        rl_weight = 1 - llm_weight
        
        # Fuse numerical parameters
        for key in llm_strategy:
            if key in rl_strategy:
                llm_val = llm_strategy[key]
                rl_val = rl_strategy[key]
                
                if isinstance(llm_val, (int, float)) and isinstance(rl_val, (int, float)):
                    fused[key] = llm_val * llm_weight + rl_val * rl_weight
                else:
                    # Non-numerical: prefer higher-weight source
                    fused[key] = llm_val if llm_weight >= 0.5 else rl_val
            else:
                fused[key] = llm_strategy[key]
        
        # Add RL-only keys
        for key in rl_strategy:
            if key not in fused:
                fused[key] = rl_strategy[key]
        
        return fused
    
    def _resolve_conflict(self, 
                         llm_strategy: Dict, 
                         rl_strategy: Dict,
                         conflict_level: float) -> Dict:
        """
        Resolve high conflicts between LLM and RL
        
        Strategy: Take middle ground or alternate approaches
        """
        fused = {}
        
        for key in llm_strategy:
            if key in rl_strategy:
                llm_val = llm_strategy[key]
                rl_val = rl_strategy[key]
                
                if isinstance(llm_val, (int, float)) and isinstance(rl_val, (int, float)):
                    # High conflict: use median or weighted average with reduced confidence
                    if conflict_level > 0.7:
                        # Take median (more conservative)
                        fused[key] = (llm_val + rl_val) / 2
                    else:
                        # Weighted average favoring recent better performer
                        if self.llm_success_rate > self.rl_success_rate:
                            fused[key] = llm_val * 0.6 + rl_val * 0.4
                        else:
                            fused[key] = llm_val * 0.4 + rl_val * 0.6
                else:
                    fused[key] = llm_val  # Default to LLM for non-numerical
            else:
                fused[key] = llm_strategy[key]
        
        fused['_fusion_metadata'] = {
            'type': 'conflict_resolution',
            'llm_weight': 0.5,
            'rl_weight': 0.5,
            'conflict_level': conflict_level,
            'resolution_strategy': 'conservative_median'
        }
        
        return fused
    
    def record_outcome(self, 
                      fused_strategy: Dict, 
                      fitness_improvement: float,
                      baseline_improvement: float = 0.01):
        """
        Record outcome of applied strategy and update success rates
        
        Args:
            fused_strategy: The fused strategy that was applied
            fitness_improvement: Actual fitness improvement achieved
            baseline_improvement: Threshold for considering success
        """
        metadata = fused_strategy.get('_fusion_metadata', {})
        fusion_type = metadata.get('type', 'unknown')
        
        # Determine success
        success = fitness_improvement > baseline_improvement
        
        # Attribute success/failure to sources based on fusion type
        if fusion_type == "llm_dominant":
            self.recent_outcomes['llm'].append(success)
        elif fusion_type == "rl_dominant":
            self.recent_outcomes['rl'].append(success)
        elif fusion_type in ["adaptive_fusion", "conflict_resolution"]:
            # Both contributed
            self.recent_outcomes['llm'].append(success)
            self.recent_outcomes['rl'].append(success)
        
        # Update success rates
        self._update_success_rates()
        
        # Record to history
        self.fusion_history.append({
            'type': fusion_type,
            'improvement': fitness_improvement,
            'success': success,
            'llm_weight': metadata.get('llm_weight', 0.5),
            'rl_weight': metadata.get('rl_weight', 0.5)
        })
    
    def _update_success_rates(self):
        """Update success rates based on recent outcomes"""
        for source in ['llm', 'rl']:
            recent = list(self.recent_outcomes[source])
            if recent:
                success_rate = sum(recent) / len(recent)
                if source == 'llm':
                    self.llm_success_rate = success_rate
                else:
                    self.rl_success_rate = success_rate
    
    def _compute_strategy_difference(self, s1: Dict, s2: Dict) -> float:
        """
        Compute normalized difference between two strategies
        
        Returns:
            Difference score in [0, 1], where 1 = maximum conflict
        """
        differences = []
        count = 0
        
        for key in s1:
            if key in s2 and key != '_fusion_metadata':
                v1, v2 = s1[key], s2[key]
                if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                    # Normalize difference to [0, 1] range
                    # Assuming most parameters are in [0, 2] range
                    max_range = 2.0
                    diff = abs(v1 - v2) / max_range
                    differences.append(min(diff, 1.0))
                    count += 1
        
        if count == 0:
            return 0.0
        
        return sum(differences) / count
    
    def get_statistics(self) -> Dict:
        """Get fusion statistics for monitoring"""
        return {
            'llm_success_rate': self.llm_success_rate,
            'rl_success_rate': self.rl_success_rate,
            'llm_win_count': sum(1 for h in self.fusion_history if h['type'] == 'llm_dominant'),
            'rl_win_count': sum(1 for h in self.fusion_history if h['type'] == 'rl_dominant'),
            'conflict_count': sum(1 for h in self.fusion_history if h['type'] == 'conflict_resolution'),
            'total_fusions': len(self.fusion_history),
            'overall_success_rate': sum(h['success'] for h in self.fusion_history) / max(len(self.fusion_history), 1)
        }
    
    def print_statistics(self):
        """Print fusion statistics"""
        stats = self.get_statistics()
        print("\n" + "="*60)
        print("  Adaptive LLM-RL Fusion Statistics")
        print("="*60)
        print(f"LLM Success Rate:       {stats['llm_success_rate']:.2%}")
        print(f"RL Success Rate:        {stats['rl_success_rate']:.2%}")
        print(f"LLM Dominant Count:     {stats['llm_win_count']}")
        print(f"RL Dominant Count:      {stats['rl_win_count']}")
        print(f"Conflict Resolutions:   {stats['conflict_count']}")
        print(f"Total Fusions:          {stats['total_fusions']}")
        print(f"Overall Success Rate:   {stats['overall_success_rate']:.2%}")
        print("="*60 + "\n")
