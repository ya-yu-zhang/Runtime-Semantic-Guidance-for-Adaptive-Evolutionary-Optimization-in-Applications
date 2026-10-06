"""
Node Deployment Optimizer
Sensor Node Deployment Optimizer

Optimizes the deployment of sensor nodes in a forest fire monitoring WSN
using the SLIM-SACCCA framework.
"""

import numpy as np
import yaml
from typing import Dict, List, Tuple, Optional, Callable
from pathlib import Path
import logging

from .network_model import WSNNetworkModel
from core.integration import LLMRLCCCAOptimizer
from utils.config_utils import merge_config

logger = logging.getLogger(__name__)


class NodeDeploymentOptimizer:
    """
    Sensor Node Deployment Optimizer
    
    Optimizes sensor node deployment positions in forest monitoring areas
    using the SLIM-SACCCA framework.
    
    Optimization objectives:
        1. Maximize coverage
        2. Maximize network connectivity
        3. Maximize energy balance
        4. Minimize number of nodes
    """
    
    def __init__(
        self,
        area_width: float = 1000.0,
        area_height: float = 1000.0,
        num_nodes: int = 50,
        sensing_range: float = 50.0,
        communication_range: float = 100.0,
        config: Optional[Dict] = None
    ):
        """
        Initialize the node deployment optimizer.
        
        Args:
            area_width: Monitoring area width (meters).
            area_height: Monitoring area height (meters).
            num_nodes: Number of sensor nodes.
            sensing_range: Sensing radius (meters).
            communication_range: Communication radius (meters).
            config: SLIM-SACCCA configuration.
        """
        self.area_width = area_width
        self.area_height = area_height
        self.num_nodes = num_nodes
        self.sensing_range = sensing_range
        self.communication_range = communication_range
        
        # Create network model
        self.network = WSNNetworkModel(
            area_width=area_width,
            area_height=area_height,
            num_nodes=num_nodes,
            sensing_range=sensing_range,
            communication_range=communication_range
        )
        
        # Merge default and user configuration (using unified utility)
        default_config = self._default_config()
        if config:
            self.config = merge_config(default_config, config)
        else:
            self.config = default_config
        
        # Objective weights (adjusted: connectivity is more important)
        self.weights = {
            'coverage': 10.0,       # Coverage weight
            'connectivity': 15.0,   # Connectivity weight (increased! network must be connected)
            'energy_balance': 3.0,  # Energy balance weight
            'compactness': 5.0      # Distribution uniformity weight (renamed from compactness)
        }
        
        # Best results
        self.best_positions = None
        self.best_fitness = None
        self.optimization_history = []
    
    def _default_config(self) -> Dict:
        """Default configuration"""
        return {
            'llm': {
                'enabled': False,  # Optional: enable LLM enhancement
                'model': 'openai/gpt-4o-mini',
                'api_key': None
            },
            'rl': {
                'enabled': True,
                'learning_rate': 0.001
            },
            'ccca': {
                'population_size': 30,
                'max_iterations': 500
            }
        }
    
    def _get_default_llm_rl_ccca_config(self) -> Dict:
        """
        Get default configuration for the full SLIM-SACCCA framework.
        Used when the configuration file does not exist.
        """
        return {
            'llm': {
                'enabled': False,  # Set to False to avoid API calls (optionally enable)
                'model': 'openai/gpt-4o-mini',
                'api_key': None,
                'temperature': 0.7,
                'diagnosis_interval': 50
            },
            'rl': {
                'enabled': True,
                'algorithm': 'ppo',  # PPO for high-level strategy
                'state_dim': 20,
                'action_dim': 10,
                'hidden_dim': 128,
                'lr': 0.0003,
                'gamma': 0.99,
                'clip_epsilon': 0.2
            },
            'ccca': {
                'N_pop': 30,
                'max_iter': 500,
                'k_help': 20,
                'S_threshold': 10,
                'R_helpers': 5,
                'sigma': 0.4,
                'eta': 0.8,
                'theta': 0.6,
                'z_elimination': 10,
                'omega_range': [0.1, 0.9],
                'cache_fitness': True,
                'parallel_fitness': False
            },
            'knowledge_graph': {
                'enabled': True,
                'max_nodes': 1000,
                'similarity_threshold': 0.7
            },
            'contrastive_learning': {
                'enabled': True,
                'update_interval': 100,
                'batch_size': 32
            }
        }
    
    def objective_function(self, positions: np.ndarray) -> float:
        """
        Objective function: evaluate the cost of a node deployment scheme (CCCA is a minimizer).
        
        Args:
            positions: Node position array (num_nodes * 2,), flattened coordinates.
            
        Returns:
            Cost value (lower is better) — note: CCCA is a minimization optimizer.
        """
        # Reshape to (num_nodes, 2)
        positions_2d = positions.reshape(self.num_nodes, 2)
        
        # Clip to area bounds
        positions_2d[:, 0] = np.clip(positions_2d[:, 0], 0, self.area_width)
        positions_2d[:, 1] = np.clip(positions_2d[:, 1], 0, self.area_height)
        
        # Initialize network
        self.network.initialize_nodes(positions_2d)
        
        # Calculate metrics (all are better when higher)
        coverage = self.network.calculate_coverage(sample_points=500)
        connectivity = self.network.calculate_connectivity()
        energy_balance = min(self.network.calculate_energy_balance() / 100.0, 1.0)  # Normalize to [0,1]
        
        # Calculate node distribution uniformity (based on nearest-neighbor distances)
        # Ideal: nodes are uniformly distributed with similar nearest-neighbor distances
        min_neighbor_distances = []
        for i in range(len(positions_2d)):
            min_dist = float('inf')
            for j in range(len(positions_2d)):
                if i != j:
                    dist = np.sqrt(np.sum((positions_2d[i] - positions_2d[j])**2))
                    min_dist = min(min_dist, dist)
            min_neighbor_distances.append(min_dist)
        
        avg_min_dist = np.mean(min_neighbor_distances)
        # Ideal spacing: based on area and number of nodes
        ideal_spacing = np.sqrt(self.area_width * self.area_height / self.num_nodes)
        uniformity = 1.0 - abs(avg_min_dist - ideal_spacing) / ideal_spacing
        uniformity = max(0, min(1, uniformity))  # Clamp to [0,1]
        
        # Cost = negative weighted sum of metrics (since we are minimizing cost)
        # Metrics are better when higher, so negate to make lower cost better
        cost = -(
            self.weights['coverage'] * coverage +
            self.weights['connectivity'] * connectivity +
            self.weights['energy_balance'] * energy_balance +
            self.weights['compactness'] * uniformity  # Using uniformity instead of compactness
        )
        
        # Penalty: nodes too close cause interference (increase cost)
        min_distance = 10.0  # Minimum node spacing (meters)
        overlap_count = 0
        for i in range(len(positions_2d)):
            for j in range(i + 1, len(positions_2d)):
                dist = np.sqrt(np.sum((positions_2d[i] - positions_2d[j])**2))
                if dist < min_distance:
                    overlap_count += 1
        cost += overlap_count * 2.0  # Add penalty cost
        
        # Penalty: nodes out of bounds (should not happen, but add safeguard)
        out_of_bounds = 0
        for pos in positions_2d:
            if pos[0] < 0 or pos[0] > self.area_width or pos[1] < 0 or pos[1] > self.area_height:
                out_of_bounds += 1
        cost += out_of_bounds * 10.0
        
        return cost
    
    def optimize(
        self,
        max_iterations: int = 500,
        verbose: bool = True
    ) -> Tuple[np.ndarray, float, List]:
        """
        Execute node deployment optimization.
        
        Args:
            max_iterations: Maximum number of iterations.
            verbose: Whether to output detailed information.
            
        Returns:
            (best_positions, best_fitness, optimization_history).
        """
        if verbose:
            logger.info("Starting node deployment optimization...")
            logger.info(f"Area: {self.area_width}x{self.area_height} m²")
            logger.info(f"Nodes: {self.num_nodes}")
            logger.info(f"Sensing range: {self.sensing_range} m")
            logger.info(f"Communication range: {self.communication_range} m")
        
        # Define search space
        dim = self.num_nodes * 2  # 2 coordinates per node
        # CCCABase expects uniform bounds (lb, ub) for all dimensions
        # For WSN, x in [0, area_width], y in [0, area_height]
        # If area is not square, boundary constraints are handled in the objective function
        max_bound = max(self.area_width, self.area_height)
        bounds = (0, max_bound)
        
        # Use the full SLIM-SACCCA framework
        from core.integration import LLMRLCCCAOptimizer
        
        # Load configuration
        try:
            with open('configs/config.yaml', 'r', encoding='utf-8') as f:
                full_config = yaml.safe_load(f)
        except Exception:
            full_config = self._get_default_llm_rl_ccca_config()
        
        # Adjust config for WSN problem
        full_config['ccca']['N_pop'] = 30
        full_config['ccca']['max_iter'] = max_iterations
        
        # Apply user config overrides
        if 'llm' in self.config:
            full_config['llm']['enabled'] = self.config['llm'].get('enabled', False)
        if 'rl' in self.config:
            full_config['rl']['enabled'] = self.config['rl'].get('enabled', True)
        
        # Adjust RL parameters for WSN optimization (combinatorial vs continuous)
        full_config['rl']['state_dim'] = 20  # WSN state dimension
        full_config['rl']['action_dim'] = 10  # WSN action dimension
        
        # LLM prompt tailored for WSN problem
        if 'llm' in full_config:
            full_config['llm']['problem_context'] = (
                "Wireless Sensor Network deployment optimization for "
                "forest fire monitoring. Goal: maximize coverage, connectivity, "
                "energy balance while minimizing node spacing conflicts."
            )
        
        optimizer = LLMRLCCCAOptimizer(
            objective_func=self.objective_function,
            dim=dim,
            bounds=bounds,
            config=full_config
        )
        
        # Execute optimization
        best_solution, best_fitness, history = optimizer.optimize()
        
        # Save results
        self.best_positions = best_solution.reshape(self.num_nodes, 2)
        self.best_fitness = best_fitness
        self.optimization_history = history
        
        if verbose:
            logger.info(f"Optimization completed!")
            logger.info(f"Best fitness: {best_fitness:.4f}")
            
            # Evaluate final solution
            self.network.initialize_nodes(self.best_positions)
            state = self.network.get_network_state()
            logger.info(f"Final coverage: {state['coverage']:.2%}")
            logger.info(f"Final connectivity: {state['connectivity']:.2%}")
        
        return self.best_positions, self.best_fitness, history
    
    def evaluate_deployment(self, positions: np.ndarray) -> Dict:
        """
        Evaluate detailed metrics for a deployment scheme.
        
        Args:
            positions: Node position array (num_nodes, 2).
            
        Returns:
            Detailed evaluation results.
        """
        self.network.initialize_nodes(positions)
        state = self.network.get_network_state()
        
        # Simulate a period of operation
        simulation_result = self.network.simulate_energy_consumption(
            time_steps=100
        )
        
        return {
            'coverage': state['coverage'],
            'connectivity': state['connectivity'],
            'energy_balance': state['energy_balance'],
            'alive_nodes_after_sim': simulation_result['alive_nodes'],
            'coverage_after_sim': simulation_result['coverage'],
            'connectivity_after_sim': simulation_result['connectivity']
        }
    
    def visualize_deployment(
        self,
        positions: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        """
        Visualize node deployment scheme.
        
        Args:
            positions: Node positions; uses best solution if None.
            save_path: File save path.
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
        except ImportError:
            logger.warning("Matplotlib not installed, skipping visualization")
            return
        
        if positions is None:
            if self.best_positions is None:
                logger.warning("No optimization result available")
                return
            positions = self.best_positions
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Draw monitoring area
        ax.set_xlim(0, self.area_width)
        ax.set_ylim(0, self.area_height)
        ax.set_aspect('equal')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_title('Forest Fire Monitoring WSN - Node Deployment')
        ax.grid(True, alpha=0.3)
        
        # Draw sensing ranges
        for pos in positions:
            circle = patches.Circle(
                (pos[0], pos[1]),
                self.sensing_range,
                fill=True,
                alpha=0.1,
                color='green',
                label='Sensing Range' if pos is positions[0] else ''
            )
            ax.add_patch(circle)
        
        # Draw communication ranges
        for pos in positions:
            circle = patches.Circle(
                (pos[0], pos[1]),
                self.communication_range,
                fill=False,
                linestyle='--',
                alpha=0.3,
                color='blue',
                label='Communication Range' if pos is positions[0] else ''
            )
            ax.add_patch(circle)
        
        # Draw nodes
        ax.scatter(
            positions[:, 0],
            positions[:, 1],
            c='red',
            s=100,
            marker='o',
            edgecolors='black',
            linewidths=2,
            label='Sensor Nodes',
            zorder=10
        )
        
        # Draw base station
        base_x, base_y = self.network.base_station_pos
        ax.scatter(
            [base_x],
            [base_y],
            c='orange',
            s=300,
            marker='s',
            edgecolors='black',
            linewidths=2,
            label='Base Station',
            zorder=11
        )
        
        # Add legend
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')
        
        # Add statistics
        self.network.initialize_nodes(positions)
        state = self.network.get_network_state()
        info_text = (
            f"Nodes: {self.num_nodes}\n"
            f"Coverage: {state['coverage']:.1%}\n"
            f"Connectivity: {state['connectivity']:.1%}"
        )
        ax.text(
            0.02, 0.98, info_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


if __name__ == "__main__":
    # Test node deployment optimizer
    print("=== Node Deployment Optimizer Test ===\n")
    
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Create optimizer
    optimizer = NodeDeploymentOptimizer(
        area_width=1000,
        area_height=1000,
        num_nodes=30,
        sensing_range=60,
        communication_range=120
    )
    
    # Execute optimization
    print("Starting optimization (this may take a few minutes)...\n")
    best_pos, best_fit, history = optimizer.optimize(
        max_iterations=50,  # Fewer iterations for testing
        verbose=True
    )
    
    # Evaluate results
    print("\n=== Optimization Results ===")
    eval_result = optimizer.evaluate_deployment(best_pos)
    print(f"Coverage: {eval_result['coverage']:.2%}")
    print(f"Connectivity: {eval_result['connectivity']:.2%}")
    print(f"Energy Balance: {eval_result['energy_balance']:.2f}")
    print(f"\nAfter 100 time steps simulation:")
    print(f"  Alive Nodes: {eval_result['alive_nodes_after_sim']}/{optimizer.num_nodes}")
    print(f"  Coverage: {eval_result['coverage_after_sim']:.2%}")
    print(f"  Connectivity: {eval_result['connectivity_after_sim']:.2%}")
    
    # Visualize
    print("\nGenerating visualization...")
    optimizer.visualize_deployment(save_path='wsn_deployment.png')
    
    print("\n✅ Node deployment optimization test completed!")
