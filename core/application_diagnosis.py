"""
Application-Specific Diagnosis Module for SLIM-SACCCA Framework
================================================================

Provides specialized diagnosis for multi-objective optimization and
real-world application cases (UAV, WSN).

Note: This module lives in core/ because MultiObjectiveDiagnosis is a
framework-level base class. UAVDiagnosis and WSNDiagnosis are here for
import convenience (used by uav/uav_optimizer.py and wsn/wsn_optimizer.py).

Features:
- Multi-objective Pareto front analysis
- Constraint satisfaction monitoring
- Application-specific metrics tracking
- Adaptive strategy recommendations
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from abc import ABC, abstractmethod


class MultiObjectiveDiagnosis:
    """
    Multi-objective optimization diagnosis module.
    
    Analyzes Pareto front progress, hypervolume improvement,
    and solution distribution quality.
    """
    
    def __init__(self, num_objectives: int, reference_point: np.ndarray = None):
        """
        Initialize multi-objective diagnosis.
        
        Args:
            num_objectives: Number of objectives
            reference_point: Reference point for hypervolume calculation
        """
        self.num_objectives = num_objectives
        self.reference_point = reference_point
        
        # History tracking
        self.pareto_history = []
        self.hv_history = []
        self.spread_history = []
        
    def diagnose_pareto_progress(
        self,
        pareto_front: np.ndarray,
        iteration: int,
        max_iter: int
    ) -> Dict:
        """
        Diagnose Pareto front progress.
        
        Args:
            pareto_front: Current Pareto front (n_solutions x n_objectives)
            iteration: Current iteration
            max_iter: Maximum iterations
            
        Returns:
            Diagnosis dictionary with multi-objective specific metrics
        """
        if pareto_front is None or len(pareto_front) == 0:
            return {
                "diagnosis": "No Pareto solutions found",
                "urgency": "critical",
                "phase": "exploration",
                "recommendations": ["Increase population diversity", "Relax constraints"]
            }
        
        iter_ratio = iteration / max_iter
        
        # Calculate metrics
        pareto_size = len(pareto_front)
        
        # Hypervolume (if reference point available)
        hv = self._calculate_hypervolume(pareto_front) if self.reference_point is not None else None
        
        # Spread/distribution quality
        spread = self._calculate_spread(pareto_front)
        
        # Track history
        self.pareto_history.append(pareto_size)
        if hv is not None:
            self.hv_history.append(hv)
        self.spread_history.append(spread)
        
        # Analyze improvement trend
        hv_improvement = 0.0
        is_improving = False
        if len(self.hv_history) >= 10 and hv is not None:
            past_hv = self.hv_history[-10]
            if past_hv > 0:
                hv_improvement = (hv - past_hv) / past_hv
                is_improving = hv_improvement > 0.01  # >1% improvement
        
        # Determine issues and urgency
        issues = []
        recommendations = []
        urgency = "normal"
        
        # Check Pareto front size
        if pareto_size < 5:
            issues.append(f"Sparse Pareto front ({pareto_size} solutions)")
            recommendations.append("Increase exploration to find more non-dominated solutions")
            urgency = "attention"
        elif pareto_size > 100:
            issues.append(f"Large Pareto front ({pareto_size} solutions) - may slow convergence")
            recommendations.append("Consider archive management or clustering")
        
        # Check spread/distribution
        if spread < 0.3:
            issues.append("Poor solution distribution on Pareto front")
            recommendations.append("Enhance diversity maintenance mechanism")
            if urgency == "normal":
                urgency = "attention"
        
        # Check HV improvement
        if len(self.hv_history) >= 20:
            recent_improvement = (self.hv_history[-1] - self.hv_history[-20]) / (abs(self.hv_history[-20]) + 1e-10)
            if recent_improvement < 0.001:  # <0.1% improvement in 20 iterations
                issues.append("Hypervolume stagnation detected")
                recommendations.append("Apply perturbation to escape local Pareto front")
                urgency = "critical"
        
        # Phase determination
        if iter_ratio < 0.3:
            phase = "exploration"
        elif iter_ratio < 0.7:
            phase = "balanced"
        else:
            phase = "exploitation"
        
        # Build diagnosis
        hv_str = f", HV: {hv:.4f}" if hv is not None else ""
        trend_str = f" [HV improving: {hv_improvement*100:.2f}%]" if is_improving else ""
        
        diagnosis = f"Multi-objective {phase} phase. Pareto size: {pareto_size}{hv_str}{trend_str}"
        if issues:
            diagnosis += ". " + "; ".join(issues)
        
        if not recommendations:
            recommendations = ["Maintain current strategy"]
        
        return {
            "diagnosis": diagnosis,
            "issues": issues if issues else ["Pareto front progressing normally"],
            "phase": phase,
            "urgency": urgency,
            "recommendations": recommendations,
            "metrics": {
                "pareto_size": pareto_size,
                "hypervolume": hv,
                "spread": spread,
                "hv_improvement": hv_improvement
            },
            "trend": "improving" if is_improving else "stable"
        }
    
    def _calculate_hypervolume(self, pareto_front: np.ndarray) -> float:
        """Calculate hypervolume indicator (simplified 2D/3D version)"""
        if self.reference_point is None:
            return 0.0
        
        try:
            # Normalize objectives
            normalized = pareto_front.copy()
            for i in range(self.num_objectives):
                col = pareto_front[:, i]
                col_min, col_max = col.min(), col.max()
                if col_max > col_min:
                    normalized[:, i] = (col - col_min) / (col_max - col_min)
            
            # Simple hypervolume approximation
            if self.num_objectives == 2:
                # Sort by first objective
                sorted_front = normalized[normalized[:, 0].argsort()]
                hv = 0.0
                prev_x = 0.0
                for point in sorted_front:
                    hv += (point[0] - prev_x) * (1.0 - point[1])
                    prev_x = point[0]
                return hv
            else:
                # Monte Carlo approximation for higher dimensions
                n_samples = 10000
                samples = np.random.uniform(0, 1, (n_samples, self.num_objectives))
                dominated = np.zeros(n_samples, dtype=bool)
                for point in normalized:
                    dominated |= np.all(samples >= point, axis=1)
                return np.mean(dominated)
        except Exception:
            return 0.0
    
    def _calculate_spread(self, pareto_front: np.ndarray) -> float:
        """Calculate spread/distribution metric"""
        if len(pareto_front) < 2:
            return 0.0
        
        try:
            # Calculate pairwise distances
            n = len(pareto_front)
            distances = []
            for i in range(n):
                min_dist = float('inf')
                for j in range(n):
                    if i != j:
                        dist = np.linalg.norm(pareto_front[i] - pareto_front[j])
                        min_dist = min(min_dist, dist)
                if min_dist < float('inf'):
                    distances.append(min_dist)
            
            if not distances:
                return 0.0
            
            # Spread = 1 - CV of nearest neighbor distances (higher is better)
            mean_dist = np.mean(distances)
            std_dist = np.std(distances)
            cv = std_dist / (mean_dist + 1e-10)
            return max(0, 1 - cv)
        except Exception:
            return 0.5


class UAVDiagnosis(MultiObjectiveDiagnosis):
    """
    UAV Task Assignment specialized diagnosis.
    
    Monitors:
    - Task completion rate
    - Battery constraint satisfaction
    - Collision avoidance
    - Workload balance
    """
    
    def __init__(self, num_uavs: int, num_targets: int):
        super().__init__(num_objectives=5)  # UAV has 5 objectives
        self.num_uavs = num_uavs
        self.num_targets = num_targets
        
        # UAV-specific tracking
        self.completion_history = []
        self.balance_history = []
        self.constraint_violations = []
        
    def diagnose_uav_state(
        self,
        solutions: List[Dict],
        best_solution: Dict,
        iteration: int,
        max_iter: int
    ) -> Dict:
        """
        Diagnose UAV task assignment state.
        
        Args:
            solutions: List of solution dictionaries with metrics
            best_solution: Best solution found
            iteration: Current iteration
            max_iter: Maximum iterations
            
        Returns:
            UAV-specific diagnosis
        """
        issues = []
        recommendations = []
        urgency = "normal"
        iter_ratio = iteration / max_iter
        
        # Extract metrics from best solution
        completion_rate = best_solution.get('completion_rate', 0.0)
        workload_balance = best_solution.get('workload_balance', 0.0)
        battery_violations = best_solution.get('battery_violations', 0)
        collision_risks = best_solution.get('collision_risks', 0)
        
        # Track history
        self.completion_history.append(completion_rate)
        self.balance_history.append(workload_balance)
        
        # ===== Completion Rate Analysis =====
        target_completion = 0.95  # Target: 95%
        if completion_rate < target_completion:
            gap = target_completion - completion_rate
            if gap > 0.2:
                issues.append(f"Low task completion ({completion_rate*100:.1f}%) - critical gap")
                recommendations.append("Prioritize feasibility over optimization quality")
                urgency = "critical"
            elif gap > 0.1:
                issues.append(f"Task completion below target ({completion_rate*100:.1f}%)")
                recommendations.append("Balance exploration with constraint satisfaction")
                urgency = "attention"
        else:
            # Check improvement trend
            if len(self.completion_history) >= 20:
                past_completion = np.mean(self.completion_history[-20:-10])
                recent_completion = np.mean(self.completion_history[-10:])
                if recent_completion > past_completion + 0.02:
                    issues.append(f"Completion improving ({completion_rate*100:.1f}%)")
        
        # ===== Workload Balance Analysis =====
        target_balance = 0.85
        if workload_balance < target_balance:
            if workload_balance < 0.6:
                issues.append(f"Poor workload balance ({workload_balance:.2f})")
                recommendations.append("Increase balance weight in objective function")
                if urgency == "normal":
                    urgency = "attention"
            else:
                issues.append(f"Moderate workload imbalance ({workload_balance:.2f})")
        
        # ===== Constraint Violations =====
        if battery_violations > 0:
            violation_rate = battery_violations / len(solutions) if solutions else 0
            self.constraint_violations.append(violation_rate)
            if violation_rate > 0.3:
                issues.append(f"High battery constraint violations ({violation_rate*100:.1f}%)")
                recommendations.append("Apply stricter constraint handling")
                urgency = "critical"
            elif violation_rate > 0.1:
                issues.append(f"Some battery violations ({violation_rate*100:.1f}%)")
                recommendations.append("Increase penalty for constraint violation")
        
        if collision_risks > 0:
            issues.append(f"Collision risks detected ({collision_risks} cases)")
            recommendations.append("Enhance path planning or timing coordination")
            if urgency == "normal":
                urgency = "attention"
        
        # ===== Phase and Trend =====
        if iter_ratio < 0.3:
            phase = "exploration"
        elif iter_ratio < 0.7:
            phase = "balanced"
        else:
            phase = "exploitation"
        
        is_improving = False
        if len(self.completion_history) >= 10:
            recent_trend = np.mean(self.completion_history[-5:]) - np.mean(self.completion_history[-10:-5])
            is_improving = recent_trend > 0.01
        
        # Build diagnosis
        diagnosis = f"UAV Assignment {phase} phase. "
        diagnosis += f"Completion: {completion_rate*100:.1f}%, Balance: {workload_balance:.2f}"
        if is_improving:
            diagnosis += " [Improving]"
        
        if not issues:
            issues = ["UAV task assignment progressing well"]
        if not recommendations:
            recommendations = ["Maintain current strategy"]
        
        return {
            "diagnosis": diagnosis,
            "issues": issues,
            "phase": phase,
            "urgency": urgency,
            "recommendations": recommendations,
            "metrics": {
                "completion_rate": completion_rate,
                "workload_balance": workload_balance,
                "battery_violations": battery_violations,
                "collision_risks": collision_risks
            },
            "trend": "improving" if is_improving else "stable"
        }


class WSNDiagnosis(MultiObjectiveDiagnosis):
    """
    WSN Deployment specialized diagnosis.
    
    Monitors:
    - Area coverage rate
    - Network connectivity
    - Energy efficiency
    - Expected network lifetime
    """
    
    def __init__(self, num_nodes: int, area_size: Tuple[float, float]):
        super().__init__(num_objectives=4)  # WSN has 4 objectives
        self.num_nodes = num_nodes
        self.area_size = area_size
        
        # WSN-specific tracking
        self.coverage_history = []
        self.connectivity_history = []
        self.lifetime_history = []
        
    def diagnose_wsn_state(
        self,
        deployment: np.ndarray,
        coverage_rate: float,
        connectivity: float,
        energy_efficiency: float,
        expected_lifetime: float,
        iteration: int,
        max_iter: int
    ) -> Dict:
        """
        Diagnose WSN deployment state.
        
        Args:
            deployment: Node positions (n_nodes x 2)
            coverage_rate: Current area coverage rate
            connectivity: Network connectivity metric
            energy_efficiency: Energy efficiency score
            expected_lifetime: Expected network lifetime
            iteration: Current iteration
            max_iter: Maximum iterations
            
        Returns:
            WSN-specific diagnosis
        """
        issues = []
        recommendations = []
        urgency = "normal"
        iter_ratio = iteration / max_iter
        
        # Track history
        self.coverage_history.append(coverage_rate)
        self.connectivity_history.append(connectivity)
        self.lifetime_history.append(expected_lifetime)
        
        # ===== Coverage Analysis =====
        target_coverage = 0.90  # Target: 90%
        if coverage_rate < target_coverage:
            gap = target_coverage - coverage_rate
            if gap > 0.2:
                issues.append(f"Critical coverage gap ({coverage_rate*100:.1f}%)")
                recommendations.append("Increase node spreading and boundary coverage")
                urgency = "critical"
            elif gap > 0.1:
                issues.append(f"Coverage below target ({coverage_rate*100:.1f}%)")
                recommendations.append("Optimize node placement near fire zones")
                urgency = "attention"
        else:
            # Check if over-coverage (wasting resources)
            if coverage_rate > 0.98 and self.num_nodes > 20:
                issues.append(f"High coverage ({coverage_rate*100:.1f}%) - check for redundancy")
                recommendations.append("Consider reducing node count for efficiency")
        
        # ===== Connectivity Analysis =====
        if connectivity < 0.95:
            if connectivity < 0.8:
                issues.append(f"Poor network connectivity ({connectivity:.2f})")
                recommendations.append("Reduce inter-node distances or add relay nodes")
                urgency = "critical"
            else:
                issues.append(f"Connectivity could be improved ({connectivity:.2f})")
                recommendations.append("Optimize node positions for better links")
                if urgency == "normal":
                    urgency = "attention"
        
        # ===== Energy Efficiency =====
        if energy_efficiency < 0.7:
            issues.append(f"Low energy efficiency ({energy_efficiency:.2f})")
            recommendations.append("Balance coverage with energy consumption")
            if urgency == "normal":
                urgency = "attention"
        
        # ===== Network Lifetime =====
        # Assuming lifetime is normalized or in hours
        if len(self.lifetime_history) >= 10:
            lifetime_trend = self.lifetime_history[-1] - self.lifetime_history[-10]
            if lifetime_trend < 0:
                issues.append("Network lifetime decreasing")
                recommendations.append("Prioritize energy-efficient placements")
        
        # ===== Improvement Trend =====
        is_improving = False
        if len(self.coverage_history) >= 10:
            past_coverage = np.mean(self.coverage_history[-10:-5])
            recent_coverage = np.mean(self.coverage_history[-5:])
            is_improving = recent_coverage > past_coverage + 0.01
        
        # Phase determination
        if iter_ratio < 0.3:
            phase = "exploration"
        elif iter_ratio < 0.7:
            phase = "balanced"
        else:
            phase = "exploitation"
        
        # Build diagnosis
        diagnosis = f"WSN Deployment {phase} phase. "
        diagnosis += f"Coverage: {coverage_rate*100:.1f}%, Connectivity: {connectivity:.2f}"
        if is_improving:
            diagnosis += " [Improving]"
        
        if not issues:
            issues = ["WSN deployment progressing well"]
        if not recommendations:
            recommendations = ["Maintain current strategy"]
        
        return {
            "diagnosis": diagnosis,
            "issues": issues,
            "phase": phase,
            "urgency": urgency,
            "recommendations": recommendations,
            "metrics": {
                "coverage_rate": coverage_rate,
                "connectivity": connectivity,
                "energy_efficiency": energy_efficiency,
                "expected_lifetime": expected_lifetime
            },
            "trend": "improving" if is_improving else "stable"
        }


# Factory function for easy instantiation
def create_diagnosis_module(
    application_type: str,
    **kwargs
) -> MultiObjectiveDiagnosis:
    """
    Create appropriate diagnosis module for application type.
    
    Args:
        application_type: 'uav', 'wsn', or 'multi_objective'
        **kwargs: Application-specific parameters
        
    Returns:
        Appropriate diagnosis module instance
    """
    if application_type.lower() == 'uav':
        return UAVDiagnosis(
            num_uavs=kwargs.get('num_uavs', 5),
            num_targets=kwargs.get('num_targets', 20)
        )
    elif application_type.lower() == 'wsn':
        return WSNDiagnosis(
            num_nodes=kwargs.get('num_nodes', 30),
            area_size=kwargs.get('area_size', (500, 500))
        )
    else:
        return MultiObjectiveDiagnosis(
            num_objectives=kwargs.get('num_objectives', 2),
            reference_point=kwargs.get('reference_point', None)
        )
