"""
LLM Output Quality Monitoring System
Real-time monitoring and validation of LLM-generated strategies

The monitor computes parsing, fallback, call-count, and timing metrics from
the current run. Historical draft targets are shown only for backwards
compatibility and are not paper evidence without a matching raw archive.
"""

import numpy as np
from typing import Dict, List, Optional
from collections import deque
import time

# Legacy diagnostic targets; empirical claims must come from per-run manifests.
EXPECTED_PARSE_SUCCESS_RATE = 0.982  # 98.2%
EXPECTED_AVG_CALLS_PER_RUN = 9.5
EXPECTED_AVG_COST_PER_RUN = 0.002  # USD
EXPECTED_API_SAVINGS_MIN = 0.70  # 70%
EXPECTED_API_SAVINGS_MAX = 0.90  # 90%


class LLMQualityMonitor:
    """
    Monitor and validate LLM output quality in real-time
    
    Key Features:
    - Output consistency checking
    - Quality scoring based on multiple criteria
    - Automatic fallback triggering
    - Performance tracking and reporting
    """
    
    def __init__(self, history_window: int = 30):
        """
        Initialize quality monitor
        
        Args:
            history_window: Number of recent outputs to track
        """
        self.history_window = history_window
        
        # Quality scores history
        self.quality_scores = deque(maxlen=history_window)
        self.response_times = deque(maxlen=history_window)
        
        # Output tracking
        self.total_calls = 0
        self.successful_calls = 0
        self.fallback_triggered = 0
        self.parse_failures = 0
        self.validation_failures = 0
        
        # Quality thresholds
        self.min_quality_score = 0.5  # Below this triggers warning
        self.critical_quality_score = 0.3  # Below this triggers fallback
        
        # Recent outputs for consistency checking
        self.recent_outputs = deque(maxlen=10)
    
    def evaluate_llm_output(self, 
                           output: Dict, 
                           expected_keys: List[str],
                           validation_rules: Optional[Dict] = None) -> Dict:
        """
        Evaluate LLM output quality across multiple dimensions
        
        Args:
            output: LLM output dictionary
            expected_keys: Keys that should be present
            validation_rules: Optional validation rules
            
        Returns:
            Quality assessment dictionary with score and details
        """
        self.total_calls += 1
        assessment = {
            'overall_score': 0.0,
            'details': {},
            'passed': False,
            'issues': [],
            'timestamp': time.time()
        }
        
        # Criterion 1: Completeness (40% weight)
        completeness_score = self._check_completeness(output, expected_keys)
        assessment['details']['completeness'] = completeness_score
        
        # Criterion 2: Validity (30% weight)
        validity_score = self._check_validity(output, validation_rules)
        assessment['details']['validity'] = validity_score
        
        # Criterion 3: Consistency (20% weight)
        consistency_score = self._check_consistency(output)
        assessment['details']['consistency'] = consistency_score
        
        # Criterion 4: Reasonableness (10% weight)
        reasonableness_score = self._check_reasonableness(output)
        assessment['details']['reasonableness'] = reasonableness_score
        
        # Calculate weighted overall score
        assessment['overall_score'] = (
            completeness_score * 0.4 +
            validity_score * 0.3 +
            consistency_score * 0.2 +
            reasonableness_score * 0.1
        )
        
        # Determine if passed
        assessment['passed'] = assessment['overall_score'] >= self.min_quality_score
        
        # Collect issues
        if completeness_score < 0.8:
            assessment['issues'].append("Incomplete output")
        if validity_score < 0.7:
            assessment['issues'].append("Invalid parameter values")
            self.validation_failures += 1
        if consistency_score < 0.6:
            assessment['issues'].append("Inconsistent with recent outputs")
        if reasonableness_score < 0.5:
            assessment['issues'].append("Unreasonable recommendations")
        
        # Track quality
        self.quality_scores.append(assessment['overall_score'])
        self.recent_outputs.append(output)
        
        if assessment['passed']:
            self.successful_calls += 1
        
        # Check if fallback should be triggered
        if assessment['overall_score'] < self.critical_quality_score:
            assessment['trigger_fallback'] = True
            self.fallback_triggered += 1
            print(f"  LLM quality critical ({assessment['overall_score']:.2f}) -> Triggering fallback")
        else:
            assessment['trigger_fallback'] = False
        
        return assessment
    
    def _check_completeness(self, output: Dict, expected_keys: List[str]) -> float:
        """
        Check if output contains all expected keys
        
        Returns:
            Completeness score [0, 1]
        """
        if not expected_keys:
            return 1.0
        
        present_keys = sum(1 for key in expected_keys if key in output)
        return present_keys / len(expected_keys)
    
    def _check_validity(self, output: Dict, validation_rules: Optional[Dict]) -> float:
        """
        Check if parameter values are valid
        
        Returns:
            Validity score [0, 1]
        """
        if not validation_rules:
            return 1.0
        
        valid_count = 0
        total_rules = 0
        
        for key, rules in validation_rules.items():
            if key not in output:
                continue
            
            value = output[key]
            total_rules += 1
            
            # Range validation
            if 'range' in rules:
                min_val, max_val = rules['range']
                if isinstance(value, (int, float)) and min_val <= value <= max_val:
                    valid_count += 1
                elif not isinstance(value, (int, float)):
                    valid_count += 0.5  # Partial credit for non-numeric
            
            # Type validation
            elif 'type' in rules:
                expected_type = rules['type']
                if isinstance(value, expected_type):
                    valid_count += 1
            
            else:
                valid_count += 1  # No specific rule, give benefit of doubt
        
        if total_rules == 0:
            return 1.0
        
        return valid_count / total_rules
    
    def _check_consistency(self, output: Dict) -> float:
        """
        Check consistency with recent outputs
        
        Returns:
            Consistency score [0, 1]
        """
        if len(self.recent_outputs) < 2:
            return 1.0  # Not enough history
        
        # Compare with recent outputs
        similarities = []
        
        for recent_output in list(self.recent_outputs)[-5:]:
            similarity = self._compute_output_similarity(output, recent_output)
            similarities.append(similarity)
        
        if not similarities:
            return 1.0
        
        # High similarity = high consistency
        avg_similarity = sum(similarities) / len(similarities)
        
        # Consistency score: penalize too low or too high similarity
        # Ideal range: 0.4 - 0.8 (some similarity but not identical)
        if 0.4 <= avg_similarity <= 0.8:
            consistency_score = 1.0
        elif avg_similarity < 0.4:
            # Too different from history
            consistency_score = avg_similarity / 0.4
        else:
            # Too similar (possible stuck in local pattern)
            consistency_score = 1.0 - (avg_similarity - 0.8) / 0.2
        
        return max(0.0, min(1.0, consistency_score))
    
    def _compute_output_similarity(self, output1: Dict, output2: Dict) -> float:
        """
        Compute similarity between two outputs
        
        Returns:
            Similarity score [0, 1]
        """
        common_keys = set(output1.keys()) & set(output2.keys())
        
        if not common_keys:
            return 0.0
        
        similarities = []
        
        for key in common_keys:
            val1, val2 = output1[key], output2[key]
            
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                # Numerical similarity
                if val1 == 0 and val2 == 0:
                    sim = 1.0
                elif val1 == 0 or val2 == 0:
                    sim = 0.0
                else:
                    sim = 1.0 - min(abs(val1 - val2) / max(abs(val1), abs(val2)), 1.0)
                similarities.append(sim)
            
            elif isinstance(val1, str) and isinstance(val2, str):
                # String similarity
                sim = 1.0 if val1 == val2 else 0.0
                similarities.append(sim)
        
        if not similarities:
            return 0.0
        
        return sum(similarities) / len(similarities)
    
    def _check_reasonableness(self, output: Dict) -> float:
        """
        Check if recommendations are reasonable
        
        Returns:
            Reasonableness score [0, 1]
        """
        score = 1.0
        
        # Check for common unreasonable patterns
        
        # Pattern 1: All parameters at extremes
        if 'parameter_adjustments' in output:
            params = output['parameter_adjustments']
            extreme_count = 0
            total_params = 0
            
            for key, val in params.items():
                if isinstance(val, (int, float)):
                    total_params += 1
                    # Check if value is at extreme (0, 1, or near boundaries)
                    if val <= 0.05 or val >= 0.95:
                        extreme_count += 1
            
            if total_params > 0 and extreme_count == total_params:
                score *= 0.5  # All extremes is suspicious
        
        # Pattern 2: Contradictory recommendations
        if 'cooperation_weight' in output and 'competition_weight' in output:
            coop = output['cooperation_weight']
            comp = output['competition_weight']
            
            # Both very high or both very low is contradictory
            if (coop > 0.8 and comp > 0.8) or (coop < 0.2 and comp < 0.2):
                score *= 0.7
        
        # Pattern 3: Missing rationale
        if 'reason' in output or 'rationale' in output:
            reason_text = output.get('reason', output.get('rationale', ''))
            if len(reason_text) < 10:  # Very short or empty rationale
                score *= 0.8
        
        return score
    
    def record_response_time(self, duration: float):
        """Record LLM response time"""
        self.response_times.append(duration)
    
    def should_fallback(self) -> bool:
        """
        Determine if should fall back to rule-based strategy
        
        Returns:
            True if fallback recommended
        """
        if len(self.quality_scores) < 3:
            return False
        
        # Check recent quality trend
        recent_scores = list(self.quality_scores)[-5:]
        avg_recent_quality = sum(recent_scores) / len(recent_scores)
        
        # Fallback if:
        # 1. Recent average quality is critically low
        if avg_recent_quality < self.critical_quality_score:
            return True
        
        # 2. Declining trend
        if len(recent_scores) >= 3:
            trend = recent_scores[-1] - recent_scores[0]
            if trend < -0.3:  # Significant decline
                return True
        
        # 3. Too many recent failures
        if len(recent_scores) >= 5:
            failure_count = sum(1 for score in recent_scores if score < self.min_quality_score)
            if failure_count >= 3:  # 3 out of 5 failed
                return True
        
        return False
    
    def get_statistics(self) -> Dict:
        """Get monitoring statistics"""
        avg_quality = sum(self.quality_scores) / len(self.quality_scores) if self.quality_scores else 0.0
        avg_response_time = sum(self.response_times) / len(self.response_times) if self.response_times else 0.0
        
        success_rate = self.successful_calls / max(self.total_calls, 1)
        fallback_rate = self.fallback_triggered / max(self.total_calls, 1)
        
        return {
            'total_calls': self.total_calls,
            'successful_calls': self.successful_calls,
            'success_rate': success_rate,
            'fallback_triggered': self.fallback_triggered,
            'fallback_rate': fallback_rate,
            'parse_failures': self.parse_failures,
            'validation_failures': self.validation_failures,
            'avg_quality_score': avg_quality,
            'avg_response_time': avg_response_time,
            'recent_quality_trend': self._compute_trend()
        }
    
    def _compute_trend(self) -> str:
        """Compute quality trend"""
        if len(self.quality_scores) < 5:
            return "insufficient_data"
        
        recent = list(self.quality_scores)[-5:]
        trend = recent[-1] - recent[0]
        
        if trend > 0.1:
            return "improving"
        elif trend < -0.1:
            return "declining"
        else:
            return "stable"
    
    def print_statistics(self):
        """Print monitoring statistics with comparison to paper metrics"""
        stats = self.get_statistics()
        print("\n" + "="*60)
        print("  LLM Quality Monitoring Statistics")
        print("="*60)
        print(f"Total LLM Calls:        {stats['total_calls']}")
        print(f"Successful Calls:       {stats['successful_calls']}")
        print(f"Success Rate:           {stats['success_rate']:.2%} (paper: {EXPECTED_PARSE_SUCCESS_RATE:.1%})")
        print(f"Fallback Triggered:     {stats['fallback_triggered']}")
        print(f"Fallback Rate:          {stats['fallback_rate']:.2%}")
        print(f"Parse Failures:         {stats['parse_failures']}")
        print(f"Validation Failures:    {stats['validation_failures']}")
        print(f"Avg Quality Score:      {stats['avg_quality_score']:.3f}")
        print(f"Avg Response Time:      {stats['avg_response_time']:.3f}s")
        print(f"Quality Trend:          {stats['recent_quality_trend']}")
        print("-"*60)
        print("  Paper Reference Metrics:")
        print(f"  - Expected parse success rate: {EXPECTED_PARSE_SUCCESS_RATE:.1%}")
        print(f"  - Expected avg calls/run: {EXPECTED_AVG_CALLS_PER_RUN}")
        print(f"  - Expected avg cost/run: ${EXPECTED_AVG_COST_PER_RUN}")
        print(f"  - Expected API savings: {EXPECTED_API_SAVINGS_MIN:.0%}-{EXPECTED_API_SAVINGS_MAX:.0%}")
        print("="*60 + "\n")
    
    def reset(self):
        """Reset monitor state"""
        self.quality_scores.clear()
        self.response_times.clear()
        self.recent_outputs.clear()
        self.total_calls = 0
        self.successful_calls = 0
        self.fallback_triggered = 0
        self.parse_failures = 0
        self.validation_failures = 0
