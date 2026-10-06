"""
Adaptive Diagnosis Scheduler
Dynamically adjusts LLM diagnosis frequency based on optimization state

The scheduler records its call count and trigger events per run. Historical
draft targets are retained only for backwards-compatible diagnostics and are
not empirical evidence without a matching raw archive.

The scheduler is designed around:
    - Smart triggering based on stagnation, diversity, and milestones
    - Adaptive interval adjustment based on optimization state
    - Emergency diagnosis only when anomalies detected
    - Maximum call limits to prevent over-triggering
"""

import numpy as np
from typing import Dict, Optional

# Legacy diagnostic targets; empirical claims must come from per-run manifests.
EXPECTED_AVG_CALLS_PER_RUN = 9.5
EXPECTED_AVG_COST_PER_RUN = 0.002  # USD
EXPECTED_API_SAVINGS_RANGE = (0.70, 0.90)  # 70-90%


class AdaptiveDiagnosisScheduler:
    """
    Adaptive scheduler for LLM diagnosis calls
    
    Key Features:
    - Reduces API calls during normal operation
    - Increases frequency when issues detected
    - Emergency diagnosis on anomaly detection
    - Tracks urgency levels
    """
    
    def __init__(self, 
                 base_interval: int = 10,
                 min_interval: int = 5,
                 max_interval: int = 30):
        """
        Initialize adaptive scheduler
        
        Args:
            base_interval: Default diagnosis interval
            min_interval: Minimum interval (emergency mode)
            max_interval: Maximum interval (stable mode)
        """
        self.base_interval = base_interval
        self.min_interval = min_interval
        self.max_interval = max_interval
        
        self.last_diagnosis_iter = 0
        self.urgency_level = "normal"  # normal, attention, critical
        self.consecutive_normal = 0
        
        # Anomaly detection thresholds
        self.prev_diversity = None
        self.prev_fitness = None
        
        # Statistics
        self.diagnosis_count = 0
        self.emergency_diagnosis_count = 0
        self.skipped_diagnosis_count = 0
    
    def should_diagnose(self, iteration: int, state: Dict) -> bool:
        """
        Decide whether to perform LLM diagnosis at current iteration
        
        Args:
            iteration: Current iteration number
            state: Current optimization state dictionary
            
        Returns:
            True if diagnosis should be performed
        """
        iters_since_last = iteration - self.last_diagnosis_iter
        
        # Rule 1: First iteration always diagnose (after initialization period)
        if iteration == 10:  # Skip very early iterations
            return True
        
        # Rule 2: Check for anomalies (emergency diagnosis)
        if self._detect_anomaly(state):
            print(f"  🚨 [Iter {iteration}] Anomaly detected → Emergency LLM diagnosis")
            self.emergency_diagnosis_count += 1
            return True
        
        # Rule 3: Adjust interval based on urgency
        current_interval = self._compute_adaptive_interval(state)
        
        # Rule 4: Check if enough iterations passed
        if iters_since_last >= current_interval:
            self.diagnosis_count += 1
            return True
        
        # Diagnosis not needed
        self.skipped_diagnosis_count += 1
        return False
    
    def _compute_adaptive_interval(self, state: Dict) -> int:
        """
        Compute adaptive diagnosis interval based on urgency and state
        
        Returns:
            Number of iterations to wait before next diagnosis
        """
        # Base interval adjustment based on urgency
        if self.urgency_level == "critical":
            interval = self.min_interval  # Diagnose frequently
        elif self.urgency_level == "attention":
            interval = max(self.min_interval, self.base_interval // 2)
        else:  # normal
            # Gradually increase interval if consistently normal
            if self.consecutive_normal > 3:
                interval = min(self.max_interval, self.base_interval * 2)
            else:
                interval = self.base_interval
        
        # Further adjust based on state
        stagnation = state.get('stagnation_count', 0)
        diversity = state.get('diversity', 0.5)
        
        # Reduce interval if long stagnation
        if stagnation > 30:
            interval = min(interval, self.min_interval)
        elif stagnation > 20:
            interval = min(interval, self.base_interval)
        
        # Reduce interval if very low diversity
        if diversity < 0.08:
            interval = min(interval, self.base_interval // 2)
        
        return int(interval)
    
    def _detect_anomaly(self, state: Dict) -> bool:
        """
        Detect anomalous conditions requiring immediate diagnosis
        
        Returns:
            True if anomaly detected
        """
        diversity = state.get('diversity', 0.5)
        fitness = state.get('best_fitness', 0)
        stagnation = state.get('stagnation_count', 0)
        
        # Anomaly 1: Sudden diversity collapse
        if self.prev_diversity is not None:
            diversity_drop = self.prev_diversity - diversity
            if diversity_drop > 0.3 and diversity < 0.15:
                self.prev_diversity = diversity
                return True
        
        # Anomaly 2: Fitness deterioration
        if self.prev_fitness is not None:
            fitness_change = fitness - self.prev_fitness
            # For minimization: positive change = deterioration
            if fitness_change > abs(self.prev_fitness) * 0.1:
                self.prev_fitness = fitness
                return True
        
        # Anomaly 3: Critical diversity level
        if diversity < 0.05:
            return True
        
        # Anomaly 4: Extreme stagnation
        if stagnation > 40:
            return True
        
        # Update history
        self.prev_diversity = diversity
        self.prev_fitness = fitness
        
        return False
    
    def update_urgency(self, diagnosis: Dict):
        """
        Update urgency level based on diagnosis result
        
        Args:
            diagnosis: Diagnosis dictionary from LLM
        """
        prev_urgency = self.urgency_level
        self.urgency_level = diagnosis.get('urgency', 'normal')
        
        # Track consecutive normal states
        if self.urgency_level == 'normal':
            self.consecutive_normal += 1
        else:
            self.consecutive_normal = 0
        
        # Log urgency changes
        if prev_urgency != self.urgency_level:
            print(f"  Urgency level changed: {prev_urgency} -> {self.urgency_level}")
    
    def mark_diagnosis_performed(self, iteration: int):
        """
        Mark that diagnosis was performed at current iteration
        
        Args:
            iteration: Current iteration number
        """
        self.last_diagnosis_iter = iteration
    
    def get_statistics(self) -> Dict:
        """Get scheduler statistics"""
        total_checks = self.diagnosis_count + self.skipped_diagnosis_count + self.emergency_diagnosis_count
        
        return {
            'total_diagnoses': self.diagnosis_count,
            'emergency_diagnoses': self.emergency_diagnosis_count,
            'skipped_diagnoses': self.skipped_diagnosis_count,
            'total_checks': total_checks,
            'diagnosis_rate': self.diagnosis_count / max(total_checks, 1),
            'emergency_rate': self.emergency_diagnosis_count / max(total_checks, 1),
            'current_urgency': self.urgency_level,
            'consecutive_normal': self.consecutive_normal,
            'api_savings_percent': (self.skipped_diagnosis_count / max(total_checks, 1)) * 100
        }
    
    def print_statistics(self):
        """Print scheduler statistics"""
        stats = self.get_statistics()
        print("\n" + "="*60)
        print("  Adaptive Diagnosis Scheduler Statistics")
        print("="*60)
        print(f"Total Diagnoses:        {stats['total_diagnoses']}")
        print(f"Emergency Diagnoses:    {stats['emergency_diagnoses']}")
        print(f"Skipped Diagnoses:      {stats['skipped_diagnoses']}")
        print(f"Diagnosis Rate:         {stats['diagnosis_rate']:.2%}")
        print(f"Emergency Rate:         {stats['emergency_rate']:.2%}")
        print(f"API Call Savings:       {stats['api_savings_percent']:.1f}%")
        print(f"Current Urgency:        {stats['current_urgency']}")
        print(f"Consecutive Normal:     {stats['consecutive_normal']}")
        print("="*60 + "\n")
    
    def reset(self):
        """Reset scheduler state for new optimization run"""
        self.last_diagnosis_iter = 0
        self.urgency_level = "normal"
        self.consecutive_normal = 0
        self.prev_diversity = None
        self.prev_fitness = None
