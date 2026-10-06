"""
Advanced Features Module for SLIM-SACCCA

This module provides advanced features that enhance the core framework:
1. Multi-Strategy Ensemble Learning
2. Adaptive Landscape Analysis
3. Cross-Problem Knowledge Transfer
4. Online Performance Prediction

These features represent key innovations that distinguish SLIM-SACCCA
from existing evolutionary algorithms.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from collections import defaultdict
import json


class AdaptiveLandscapeAnalyzer:
    """
    Adaptive Fitness Landscape Analyzer
    
    Analyzes the fitness landscape characteristics in real-time to guide
    optimization strategy selection. This is a key component for intelligent
    strategy orchestration.
    
    Features:
    - Modality detection (unimodal vs multimodal)
    - Ruggedness estimation
    - Basin of attraction analysis
    - Gradient landscape profiling
    """
    
    def __init__(self, dim: int, bounds: Tuple[float, float]):
        """
        Args:
            dim: Problem dimensionality
            bounds: Search space bounds (lower, upper)
        """
        self.dim = dim
        self.bounds = bounds
        self.landscape_history = []
        self.characteristic_cache = {}
        
    def analyze_local_landscape(
        self, 
        center: np.ndarray, 
        fitness_func: Callable,
        sample_size: int = 20
    ) -> Dict:
        """
        Analyze local fitness landscape around a point
        
        Args:
            center: Center point for analysis
            fitness_func: Fitness evaluation function
            sample_size: Number of samples for estimation
            
        Returns:
            Dictionary with landscape characteristics
        """
        # Sample neighborhood
        samples = self._sample_neighborhood(center, sample_size)
        fitness_values = np.array([fitness_func(s) for s in samples])
        center_fitness = fitness_func(center)
        
        # Compute landscape features
        gradient_estimate = self._estimate_gradient(center, samples, fitness_values)
        ruggedness = self._compute_ruggedness(fitness_values)
        local_convexity = self._estimate_convexity(center_fitness, fitness_values)
        modality_score = self._detect_local_modality(samples, fitness_values)
        
        analysis = {
            'gradient_magnitude': float(np.linalg.norm(gradient_estimate)),
            'gradient_direction': gradient_estimate / (np.linalg.norm(gradient_estimate) + 1e-10),
            'ruggedness': ruggedness,
            'local_convexity': local_convexity,
            'modality_score': modality_score,
            'fitness_variance': float(np.var(fitness_values)),
            'best_neighbor_improvement': float(center_fitness - np.min(fitness_values)),
            'is_local_optimum': center_fitness <= np.min(fitness_values)
        }
        
        self.landscape_history.append(analysis)
        return analysis
    
    def _sample_neighborhood(self, center: np.ndarray, n: int) -> np.ndarray:
        """Sample points in neighborhood using adaptive radius"""
        radius = (self.bounds[1] - self.bounds[0]) * 0.05  # 5% of range
        samples = center + np.random.randn(n, self.dim) * radius
        
        # Clip to bounds
        samples = np.clip(samples, self.bounds[0], self.bounds[1])
        return samples
    
    def _estimate_gradient(
        self, 
        center: np.ndarray, 
        samples: np.ndarray, 
        fitness: np.ndarray
    ) -> np.ndarray:
        """Estimate gradient using least squares"""
        # Direction vectors
        directions = samples - center
        
        # Fitness differences
        center_fitness = fitness.mean()  # Approximate
        fitness_diff = fitness - center_fitness
        
        # Least squares gradient estimation
        try:
            gradient, _, _, _ = np.linalg.lstsq(directions, fitness_diff, rcond=None)
        except:
            gradient = np.zeros(self.dim)
            
        return gradient
    
    def _compute_ruggedness(self, fitness: np.ndarray) -> float:
        """Compute ruggedness as normalized fitness variation"""
        if len(fitness) < 2:
            return 0.0
        
        sorted_fitness = np.sort(fitness)
        differences = np.abs(np.diff(sorted_fitness))
        
        # Normalized ruggedness index
        ruggedness = np.mean(differences) / (np.std(fitness) + 1e-10)
        return float(np.clip(ruggedness, 0, 1))
    
    def _estimate_convexity(self, center_f: float, neighbor_f: np.ndarray) -> float:
        """Estimate local convexity (-1: concave, 0: flat, 1: convex)"""
        mean_neighbor = np.mean(neighbor_f)
        
        if center_f < mean_neighbor:
            # Center lower than neighbors -> convex (local minimum shape)
            return 1.0
        elif center_f > mean_neighbor:
            # Center higher than neighbors -> concave (local maximum shape)
            return -1.0
        else:
            return 0.0
    
    def _detect_local_modality(
        self, 
        samples: np.ndarray, 
        fitness: np.ndarray
    ) -> float:
        """Detect local modality (0: unimodal, 1: multimodal)"""
        # Count local minima among samples
        n = len(fitness)
        local_minima_count = 0
        
        for i in range(n):
            # Check if this sample is a local minimum
            distances = np.linalg.norm(samples - samples[i], axis=1)
            neighbors = np.where((distances > 0) & (distances < np.median(distances)))[0]
            
            if len(neighbors) > 0 and fitness[i] <= np.min(fitness[neighbors]):
                local_minima_count += 1
        
        # Modality score: multiple local minima suggest multimodality
        modality_score = min(1.0, (local_minima_count - 1) / max(1, n // 4))
        return float(modality_score)
    
    def get_strategy_recommendation(self) -> Dict:
        """Get strategy recommendation based on landscape analysis"""
        if not self.landscape_history:
            return {'strategy': 'exploration', 'confidence': 0.5}
        
        recent = self.landscape_history[-min(5, len(self.landscape_history)):]
        
        avg_ruggedness = np.mean([h['ruggedness'] for h in recent])
        avg_modality = np.mean([h['modality_score'] for h in recent])
        avg_gradient = np.mean([h['gradient_magnitude'] for h in recent])
        
        # Decision logic
        if avg_modality > 0.5 and avg_ruggedness > 0.5:
            strategy = 'strong_exploration'
            reason = 'High modality and ruggedness detected'
        elif avg_gradient > 0.1 and avg_modality < 0.3:
            strategy = 'gradient_guided'
            reason = 'Strong gradient in likely unimodal region'
        elif any(h['is_local_optimum'] for h in recent):
            strategy = 'escape_local'
            reason = 'Possible local optimum trap'
        else:
            strategy = 'balanced'
            reason = 'Normal search conditions'
        
        return {
            'strategy': strategy,
            'reason': reason,
            'confidence': 0.7 + 0.3 * (1 - avg_ruggedness),
            'landscape_summary': {
                'ruggedness': avg_ruggedness,
                'modality': avg_modality,
                'gradient_strength': avg_gradient
            }
        }


class MultiStrategyEnsemble:
    """
    Multi-Strategy Ensemble Learning
    
    Combines multiple optimization strategies using adaptive weighting
    based on their recent performance. This ensemble approach provides
    robustness and adaptability across diverse problem types.
    """
    
    def __init__(self, strategies: List[str] = None):
        """
        Args:
            strategies: List of strategy names to ensemble
        """
        self.strategies = strategies or [
            'exploration',
            'exploitation', 
            'balanced',
            'diversification',
            'intensification'
        ]
        
        # Strategy weights (initialize uniformly)
        self.weights = {s: 1.0 / len(self.strategies) for s in self.strategies}
        
        # Performance tracking
        self.performance_history = {s: [] for s in self.strategies}
        
        # Learning parameters
        self.learning_rate = 0.1
        self.decay_factor = 0.95
        
    def select_strategy(self, context: Dict = None) -> str:
        """
        Select strategy using weighted probability
        
        Args:
            context: Optional context for selection (landscape info, iteration, etc.)
            
        Returns:
            Selected strategy name
        """
        # Normalize weights
        total = sum(self.weights.values())
        probs = {s: w / total for s, w in self.weights.items()}
        
        # Context-based adjustment
        if context:
            probs = self._adjust_for_context(probs, context)
        
        # Sample according to probabilities
        strategies = list(probs.keys())
        probabilities = [probs[s] for s in strategies]
        
        selected = np.random.choice(strategies, p=probabilities)
        return selected
    
    def _adjust_for_context(self, probs: Dict, context: Dict) -> Dict:
        """Adjust probabilities based on context"""
        adjusted = probs.copy()
        
        # If high stagnation, boost exploration
        if context.get('stagnation', 0) > 10:
            adjusted['exploration'] *= 1.5
            adjusted['diversification'] *= 1.3
            
        # If near convergence, boost exploitation
        if context.get('convergence_ratio', 0) > 0.9:
            adjusted['exploitation'] *= 1.5
            adjusted['intensification'] *= 1.3
            
        # If landscape is rugged, boost diversification
        if context.get('ruggedness', 0) > 0.5:
            adjusted['diversification'] *= 1.3
            
        # Normalize
        total = sum(adjusted.values())
        return {s: w / total for s, w in adjusted.items()}
    
    def update_performance(self, strategy: str, reward: float):
        """
        Update strategy weight based on performance
        
        Args:
            strategy: Strategy that was used
            reward: Reward received (positive = good performance)
        """
        if strategy not in self.strategies:
            return
            
        # Record performance
        self.performance_history[strategy].append(reward)
        
        # Update weight using exponential moving average
        current_weight = self.weights[strategy]
        new_weight = current_weight + self.learning_rate * (reward - 0.5) * current_weight
        
        # Keep weight positive and bounded
        self.weights[strategy] = max(0.05, min(0.5, new_weight))
        
        # Apply decay to other strategies (relative weighting)
        for s in self.strategies:
            if s != strategy:
                self.weights[s] *= self.decay_factor
        
        # Normalize
        total = sum(self.weights.values())
        self.weights = {s: w / total for s, w in self.weights.items()}
    
    def get_ensemble_decision(self, decisions: Dict[str, any]) -> any:
        """
        Combine decisions from multiple strategies
        
        Args:
            decisions: Dictionary mapping strategy to its decision
            
        Returns:
            Ensemble decision
        """
        # If decisions are numerical, use weighted average
        if all(isinstance(d, (int, float, np.number)) for d in decisions.values()):
            return sum(
                self.weights[s] * decisions[s] 
                for s in decisions if s in self.weights
            )
        
        # If decisions are arrays, use weighted combination
        if all(isinstance(d, np.ndarray) for d in decisions.values()):
            result = np.zeros_like(list(decisions.values())[0])
            for s, d in decisions.items():
                if s in self.weights:
                    result += self.weights[s] * d
            return result
        
        # Otherwise, use weighted voting
        return self.select_strategy()
    
    def get_statistics(self) -> Dict:
        """Get ensemble statistics"""
        return {
            'weights': self.weights.copy(),
            'performance_summary': {
                s: {
                    'mean': np.mean(h) if h else 0,
                    'std': np.std(h) if h else 0,
                    'count': len(h)
                }
                for s, h in self.performance_history.items()
            }
        }


class CrossProblemTransfer:
    """
    Cross-Problem Knowledge Transfer Module
    
    Enables knowledge transfer between different optimization problems
    by learning problem-invariant strategy patterns and adapting
    them to new problem contexts.
    """
    
    def __init__(self):
        """Initialize transfer learning module"""
        # Problem embeddings
        self.problem_embeddings = {}
        
        # Strategy success patterns per problem type
        self.success_patterns = defaultdict(list)
        
        # Transfer knowledge base
        self.transfer_knowledge = []
        
    def encode_problem(self, problem_features: Dict) -> np.ndarray:
        """
        Encode problem characteristics into embedding vector
        
        Args:
            problem_features: Problem characteristics dictionary
            
        Returns:
            Problem embedding vector
        """
        # Extract features
        dim = problem_features.get('dimension', 10)
        modality = problem_features.get('modality', 'unknown')
        separability = problem_features.get('separability', 'unknown')
        conditioning = problem_features.get('conditioning', 1.0)
        
        # Create embedding
        embedding = np.zeros(10)
        
        # Dimension encoding (log scale)
        embedding[0] = np.log10(dim + 1) / 3  # Normalized
        
        # Modality encoding
        modality_map = {'unimodal': 0.0, 'multimodal': 0.5, 'highly_multimodal': 1.0}
        embedding[1] = modality_map.get(modality, 0.5)
        
        # Separability encoding
        sep_map = {'separable': 0.0, 'partially_separable': 0.5, 'non_separable': 1.0}
        embedding[2] = sep_map.get(separability, 0.5)
        
        # Conditioning encoding
        embedding[3] = min(1.0, np.log10(conditioning + 1) / 6)
        
        # Additional features from problem_features
        embedding[4] = problem_features.get('noise_level', 0.0)
        embedding[5] = problem_features.get('constraint_density', 0.0)
        embedding[6] = problem_features.get('basin_size', 0.5)
        embedding[7] = problem_features.get('gradient_availability', 0.0)
        embedding[8] = problem_features.get('evaluation_cost', 0.5)
        embedding[9] = problem_features.get('landscape_ruggedness', 0.5)
        
        return embedding
    
    def find_similar_problems(
        self, 
        target_embedding: np.ndarray, 
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Find most similar problems in knowledge base
        
        Args:
            target_embedding: Target problem embedding
            top_k: Number of similar problems to return
            
        Returns:
            List of (problem_id, similarity_score) tuples
        """
        if not self.problem_embeddings:
            return []
        
        similarities = []
        for problem_id, embedding in self.problem_embeddings.items():
            # Cosine similarity
            sim = np.dot(target_embedding, embedding) / (
                np.linalg.norm(target_embedding) * np.linalg.norm(embedding) + 1e-10
            )
            similarities.append((problem_id, float(sim)))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def store_success_pattern(
        self, 
        problem_id: str, 
        problem_features: Dict,
        strategy_sequence: List[str],
        performance: float
    ):
        """
        Store successful strategy pattern for a problem
        
        Args:
            problem_id: Problem identifier
            problem_features: Problem characteristics
            strategy_sequence: Sequence of strategies used
            performance: Final performance achieved
        """
        embedding = self.encode_problem(problem_features)
        self.problem_embeddings[problem_id] = embedding
        
        pattern = {
            'problem_id': problem_id,
            'embedding': embedding.tolist(),
            'strategy_sequence': strategy_sequence,
            'performance': performance,
            'features': problem_features
        }
        
        self.success_patterns[problem_id].append(pattern)
        self.transfer_knowledge.append(pattern)
    
    def get_transfer_recommendation(
        self, 
        target_features: Dict,
        current_iteration: int,
        max_iterations: int
    ) -> Dict:
        """
        Get strategy recommendation based on transfer learning
        
        Args:
            target_features: Target problem features
            current_iteration: Current optimization iteration
            max_iterations: Maximum iterations
            
        Returns:
            Recommendation dictionary
        """
        target_embedding = self.encode_problem(target_features)
        similar = self.find_similar_problems(target_embedding)
        
        if not similar:
            return {
                'strategy': 'exploration',
                'confidence': 0.3,
                'source': 'default'
            }
        
        # Aggregate strategies from similar problems
        progress = current_iteration / max_iterations
        strategy_votes = defaultdict(float)
        
        for problem_id, similarity in similar:
            for pattern in self.success_patterns.get(problem_id, []):
                seq = pattern['strategy_sequence']
                perf = pattern['performance']
                
                # Find strategy at similar progress point
                idx = int(progress * len(seq))
                if idx < len(seq):
                    strategy = seq[idx]
                    strategy_votes[strategy] += similarity * perf
        
        if not strategy_votes:
            return {
                'strategy': 'balanced',
                'confidence': 0.4,
                'source': 'fallback'
            }
        
        # Select best strategy
        best_strategy = max(strategy_votes, key=strategy_votes.get)
        confidence = min(1.0, strategy_votes[best_strategy] / sum(strategy_votes.values()))
        
        return {
            'strategy': best_strategy,
            'confidence': float(confidence),
            'source': 'transfer',
            'similar_problems': [p[0] for p in similar[:3]],
            'vote_distribution': dict(strategy_votes)
        }


class OnlinePerformancePredictor:
    """
    Online Performance Prediction Module
    
    Predicts optimization outcome based on early-stage performance
    indicators. Enables early stopping and resource reallocation.
    """
    
    def __init__(self, lookback_window: int = 20):
        """
        Args:
            lookback_window: Number of recent iterations to consider
        """
        self.lookback_window = lookback_window
        self.history = []
        self.prediction_model = None
        
    def record_state(
        self, 
        iteration: int,
        best_fitness: float,
        diversity: float,
        improvement_rate: float
    ):
        """Record optimization state"""
        self.history.append({
            'iteration': iteration,
            'best_fitness': best_fitness,
            'diversity': diversity,
            'improvement_rate': improvement_rate
        })
    
    def predict_final_performance(self, remaining_budget: int) -> Dict:
        """
        Predict final performance based on current trajectory
        
        Args:
            remaining_budget: Remaining function evaluations
            
        Returns:
            Prediction dictionary with expected performance and confidence
        """
        if len(self.history) < 10:
            return {'predicted_fitness': None, 'confidence': 0.0}
        
        recent = self.history[-self.lookback_window:]
        
        # Fit exponential decay model
        iterations = np.array([h['iteration'] for h in recent])
        fitness = np.array([h['best_fitness'] for h in recent])
        
        # Simple exponential extrapolation
        try:
            log_fitness = np.log(np.abs(fitness) + 1e-300)
            slope, intercept = np.polyfit(iterations, log_fitness, 1)
            
            final_iteration = iterations[-1] + remaining_budget
            predicted_log = slope * final_iteration + intercept
            predicted_fitness = np.exp(predicted_log)
            
            # Confidence based on fit quality
            residuals = log_fitness - (slope * iterations + intercept)
            r_squared = 1 - np.var(residuals) / np.var(log_fitness)
            confidence = max(0, min(1, r_squared))
            
        except:
            return {'predicted_fitness': None, 'confidence': 0.0}
        
        # Compute additional indicators
        avg_improvement = np.mean([h['improvement_rate'] for h in recent])
        trend = 'improving' if avg_improvement > 0 else 'stagnating'
        
        return {
            'predicted_fitness': float(predicted_fitness),
            'confidence': float(confidence),
            'trend': trend,
            'expected_improvement': float(avg_improvement * remaining_budget),
            'early_stop_recommended': confidence > 0.8 and avg_improvement < 1e-8
        }
    
    def should_restart(self) -> Tuple[bool, str]:
        """Determine if optimization should restart"""
        if len(self.history) < 20:
            return False, "Insufficient data"
        
        recent = self.history[-20:]
        improvements = [h['improvement_rate'] for h in recent]
        
        # Check for complete stagnation
        if all(imp < 1e-12 for imp in improvements):
            return True, "Complete stagnation detected"
        
        # Check for diversity collapse
        diversities = [h['diversity'] for h in recent]
        if all(d < 0.01 for d in diversities):
            return True, "Diversity collapsed"
        
        return False, "Normal progress"


# Export all advanced features
__all__ = [
    'AdaptiveLandscapeAnalyzer',
    'MultiStrategyEnsemble',
    'CrossProblemTransfer',
    'OnlinePerformancePredictor'
]
