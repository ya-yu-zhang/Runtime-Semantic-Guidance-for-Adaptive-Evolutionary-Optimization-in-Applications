"""
Forest Fire Monitoring WSN Optimizer

Complete optimization system for forest fire monitoring WSN using SLIM-SACCCA framework.
Integrates node deployment, routing optimization, and dynamic power control.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging

from .network_model import WSNNetworkModel
from .node_deployment import NodeDeploymentOptimizer
from utils.config_utils import merge_config
from core.application_diagnosis import WSNDiagnosis


logger = logging.getLogger(__name__)


class ForestFireWSNOptimizer:
    """
    Forest Fire Monitoring WSN Optimizer
    
    Comprehensive optimization system including:
    1. Node deployment optimization
    2. Energy-aware routing
    3. Dynamic power control
    4. Network lifetime maximization
    
    Application scenarios:
    - Early forest fire detection
    - Temperature, humidity, and smoke sensing
    - Real-time data transmission to base station
    - Long-term unattended operation
    """
    
    def __init__(
        self,
        forest_area: Dict,
        fire_risk_zones: Optional[List[Dict]] = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize the Forest Fire WSN Optimizer.
        
        Args:
            forest_area: Forest area information
                {
                    'width': 1000,  # Width (meters)
                    'height': 1000,  # Height (meters)
                    'terrain': 'mountainous' | 'flat',  # Terrain type
                    'vegetation': 'dense' | 'sparse'  # Vegetation density
                }
            fire_risk_zones: List of high-risk zones (requiring focused monitoring)
                [
                    {'x': 200, 'y': 300, 'radius': 100, 'priority': 'high'},
                    ...
                ]
            config: Configuration dictionary.
        """
        self.forest_area = forest_area
        self.fire_risk_zones = fire_risk_zones or []
        
        # Merge default and user configuration (using unified utility)
        default_config = self._default_config()
        if config:
            self.config = merge_config(default_config, config)
        else:
            self.config = default_config
        
        # Adjust parameters based on terrain and vegetation
        self._adjust_parameters()
        
        # Create network model
        self.network = WSNNetworkModel(
            area_width=forest_area['width'],
            area_height=forest_area['height'],
            num_nodes=self.config['num_nodes'],
            sensing_range=self.config['sensing_range'],
            communication_range=self.config['communication_range'],
            initial_energy=self.config['initial_energy']
        )
        
        # Node deployment optimizer
        self.deployment_optimizer = NodeDeploymentOptimizer(
            area_width=forest_area['width'],
            area_height=forest_area['height'],
            num_nodes=self.config['num_nodes'],
            sensing_range=self.config['sensing_range'],
            communication_range=self.config['communication_range'],
            config=self.config
        )
        weights = self.config['objectives']
        self.deployment_optimizer.weights = {
            'coverage': weights['coverage_weight'],
            'connectivity': weights['connectivity_weight'],
            'energy_balance': weights['energy_balance_weight'],
            'compactness': weights['uniformity_weight'],
        }

        # Common random numbers: the coverage estimator is fixed for a
        # problem instance and does not consume the optimizer's RNG stream.
        sampling = self.config['sampling']
        rng = np.random.default_rng(sampling['seed'])
        self.coverage_points = rng.uniform(
            [0., 0.], [forest_area['width'], forest_area['height']],
            size=(sampling['coverage_points'], 2))
        self.risk_zone_points = []
        for zone in self.fire_risk_zones:
            radii = zone['radius'] * np.sqrt(rng.random(sampling['risk_points_per_zone']))
            angles = rng.uniform(0., 2 * np.pi, size=radii.size)
            self.risk_zone_points.append(np.column_stack([
                zone['x'] + radii * np.cos(angles), zone['y'] + radii * np.sin(angles)]))
        self.name = 'ForestFireWSN normalized objective (eswa-alignment-v2)'
        
        # Optimization results
        self.optimal_deployment = None
        self.optimization_stats = {}
        
        # Application-specific diagnosis module
        self.wsn_diagnosis = WSNDiagnosis(
            num_nodes=self.config['num_nodes'],
            area_size=(forest_area['width'], forest_area['height'])
        )
    
    def _default_config(self) -> Dict:
        """Default configuration"""
        return {
            'num_nodes': 50,
            'sensing_range': 50.0,  # meters
            'communication_range': 100.0,  # meters
            'initial_energy': 1000.0,  # mJ
            'sampling': {'seed': 42, 'coverage_points': 500, 'risk_points_per_zone': 50},
            'optimization': {
                'max_iterations': 500,
                'population_size': 30
            },
            # LLM configuration (matching node_deployment.py format)
            'llm': {
                'enabled': True  # Enable LLM enhancement
            },
            # RL configuration
            'rl': {
                'enabled': True  # Enable RL adaptation
            },
            'objectives': {
                # Paper specification: α₁=10, α₂=15, α₃=3, α₄=5, β=25
                # These weights multiply normalized benefits inside the
                # negative utility term; constraint penalties are added
                # separately below and therefore increase the minimization
                # score.
                'coverage_weight': 10.0,        # α₁ (coverage benefit)
                'connectivity_weight': 15.0,    # α₂ (connectivity benefit)
                'energy_balance_weight': 3.0,   # α₃ (energy-balance benefit)
                'uniformity_weight': 5.0,       # α₄ (uniformity benefit)
                'fire_zone_coverage_weight': 25.0  # β (risk-zone benefit)
            }
        }
    
    def _adjust_parameters(self):
        """Adjust parameters based on terrain and vegetation"""
        terrain = self.forest_area.get('terrain', 'flat')
        vegetation = self.forest_area.get('vegetation', 'sparse')
        
        # Mountainous terrain: reduce communication range
        if terrain == 'mountainous':
            self.config['communication_range'] *= 0.8
            logger.info("Adjusted communication range for mountainous terrain")
        
        # Dense vegetation: reduce sensing range
        if vegetation == 'dense':
            self.config['sensing_range'] *= 0.9
            logger.info("Adjusted sensing range for dense vegetation")
    
    def enhanced_objective_function(self, positions: np.ndarray) -> float:
        """
        Enhanced objective function considering fire high-risk zones.
        
        Args:
            positions: Node position array.
            
        Returns:
            Cost value (lower is better) — CCCA is a minimization optimizer.
        """
        # Base cost - call original method directly to avoid recursion
        cost = self._base_objective_function(positions)
        
        # Additional reward: covering high-risk zones (reduce cost)
        if self.fire_risk_zones:
            positions_2d = positions.reshape(self.deployment_optimizer.num_nodes, 2)
            risk_coverage = self._calculate_risk_zone_coverage(positions_2d)
            weight = self.config['objectives']['fire_zone_coverage_weight']
            cost -= weight * risk_coverage  # Note: subtraction (reward)
        
        return cost
    
    def _base_objective_function(self, positions: np.ndarray) -> float:
        """
        Base objective function (from NodeDeploymentOptimizer).
        Avoids recursive calls.
        
        Args:
            positions: Node position array.
            
        Returns:
            Cost value (lower is better) — CCCA is a minimization optimizer.
        """
        # Reshape to (num_nodes, 2)
        num_nodes = self.deployment_optimizer.num_nodes
        positions_2d = np.asarray(positions, dtype=float).reshape(num_nodes, 2).copy()
        
        # Clip to area bounds
        area_width = self.deployment_optimizer.area_width
        area_height = self.deployment_optimizer.area_height
        positions_2d[:, 0] = np.clip(positions_2d[:, 0], 0, area_width)
        positions_2d[:, 1] = np.clip(positions_2d[:, 1], 0, area_height)
        
        # Initialize network
        self.deployment_optimizer.network.initialize_nodes(positions_2d)
        
        # Calculate metrics (all are better when higher)
        coverage = self._coverage_fraction(positions_2d, self.coverage_points)
        connectivity = self.deployment_optimizer.network.calculate_connectivity()
        energy_balance = min(self.deployment_optimizer.network.calculate_energy_balance() / 100.0, 1.0)
        
        # Calculate node distribution uniformity (replacing original compactness)
        min_neighbor_distances = []
        for i in range(len(positions_2d)):
            min_dist = float('inf')
            for j in range(len(positions_2d)):
                if i != j:
                    dist = np.sqrt(np.sum((positions_2d[i] - positions_2d[j])**2))
                    min_dist = min(min_dist, dist)
            min_neighbor_distances.append(min_dist)
        
        avg_min_dist = np.mean(min_neighbor_distances)
        ideal_spacing = np.sqrt(area_width * area_height / max(num_nodes, 1))
        # Protect against division by zero
        if ideal_spacing < 1e-10:
            uniformity = 1.0
        else:
            uniformity = 1.0 - abs(avg_min_dist - ideal_spacing) / ideal_spacing
        uniformity = max(0, min(1, uniformity))
        
        # Cost = negative weighted sum of metrics
        weights = self.deployment_optimizer.weights
        cost = -(
            weights['coverage'] * coverage +
            weights['connectivity'] * connectivity +
            weights['energy_balance'] * energy_balance +
            weights['compactness'] * uniformity
        )
        
        # Penalty: nodes too close cause interference (increase cost)
        min_distance = 10.0
        overlap_count = 0
        for i in range(len(positions_2d)):
            for j in range(i + 1, len(positions_2d)):
                dist = np.sqrt(np.sum((positions_2d[i] - positions_2d[j])**2))
                if dist < min_distance:
                    overlap_count += 1
        cost += overlap_count * 2.0
        
        return cost
    
    def _calculate_risk_zone_coverage(self, positions: np.ndarray) -> float:
        """
        Calculate high-risk zone coverage (improved: area-based sampling coverage).
        
        Args:
            positions: Node positions (num_nodes, 2).
            
        Returns:
            Coverage ratio (0-1) — based on actual area coverage proportion.
        """
        if not self.fire_risk_zones:
            return 1.0
        
        total_weighted_coverage = 0.0
        total_weight = 0.0
        sensing_range = self.config['sensing_range']
        
        for zone, samples in zip(self.fire_risk_zones, self.risk_zone_points):
            zone_x, zone_y = zone['x'], zone['y']
            zone_radius = zone['radius']
            priority_str = zone.get('priority', 'high')
            priority = 1.0 if priority_str == 'high' else 0.5
            
            zone_coverage = self._coverage_fraction(positions, samples)
            total_weighted_coverage += priority * zone_coverage
            total_weight += priority
        
        if total_weight == 0:
            return 1.0
        
        return total_weighted_coverage / total_weight

    def _coverage_fraction(self, positions, samples) -> float:
        positions = np.asarray(positions, dtype=float).reshape(-1, 2).copy()
        positions[:, 0] = np.clip(positions[:, 0], 0., self.forest_area['width'])
        positions[:, 1] = np.clip(positions[:, 1], 0., self.forest_area['height'])
        distances_squared = np.sum((samples[:, None, :] - positions[None, :, :]) ** 2, axis=2)
        return float(np.mean(np.any(distances_squared <= self.config['sensing_range'] ** 2, axis=1)))

    def objective_specification(self) -> Dict:
        """Describe this executable objective; do not infer a legacy score mapping."""
        return {
            'version': 'forestfire-wsn-normalized-v2',
            'direction': 'minimize', 'benefit_range': [0., 1.],
            'lower_bound': -sum(self.config['objectives'].values()),
            'weights': dict(self.config['objectives']),
            'area': dict(self.forest_area), 'risk_zones': self.fire_risk_zones,
            'sampling': dict(self.config['sampling']),
            'effective_sensing_range': self.config['sensing_range'],
            'effective_communication_range': self.config['communication_range'],
            'interference_distance': 10., 'interference_penalty_per_pair': 2.,
            'historical_reported_score_mapping': None,
        }
    
    def optimize_deployment(self, verbose: bool = True) -> Dict:
        """
        Optimize node deployment.
        
        Args:
            verbose: Whether to output detailed information.
            
        Returns:
            Optimization result dictionary.
        """
        if verbose:
            logger.info("=" * 60)
            logger.info("Forest Fire Monitoring WSN Optimization")
            logger.info("=" * 60)
            logger.info(f"Forest area: {self.forest_area['width']}x{self.forest_area['height']} m²")
            logger.info(f"Terrain: {self.forest_area.get('terrain', 'flat')}")
            logger.info(f"Vegetation: {self.forest_area.get('vegetation', 'sparse')}")
            logger.info(f"Number of nodes: {self.config['num_nodes']}")
            logger.info(f"High-risk zones: {len(self.fire_risk_zones)}")
            logger.info("")
        
        # Use enhanced objective function
        self.deployment_optimizer.objective_function = self.enhanced_objective_function
        
        # Execute optimization
        best_positions, best_fitness, history = self.deployment_optimizer.optimize(
            max_iterations=self.config['optimization']['max_iterations'],
            verbose=verbose
        )
        
        self.optimal_deployment = best_positions
        
        # Evaluate final solution
        self.network.initialize_nodes(best_positions)
        state = self.network.get_network_state()
        
        # Simulate long-term operation
        simulation_result = self.network.simulate_energy_consumption(
            time_steps=500  # Simulate 500 time steps
        )
        
        # Compile statistics
        self.optimization_stats = {
            'deployment': {
                'positions': best_positions,
                'fitness': best_fitness
            },
            'initial_metrics': {
                'coverage': state['coverage'],
                'connectivity': state['connectivity'],
                'energy_balance': state['energy_balance'],
                'risk_zone_coverage': self._calculate_risk_zone_coverage(best_positions)
            },
            'simulation_results': {
                'alive_nodes': simulation_result['alive_nodes'],
                'coverage': simulation_result['coverage'],
                'connectivity': simulation_result['connectivity'],
                'avg_energy': simulation_result['avg_energy']
            },
            'performance_summary': {
                'initial_coverage': state['coverage'],
                'sustained_coverage': simulation_result['coverage'],
                'coverage_degradation': state['coverage'] - simulation_result['coverage'],
                'network_lifetime_steps': self._estimate_network_lifetime(best_positions)
            }
        }
        
        if verbose:
            self._print_optimization_results()
        
        return self.optimization_stats
    
    def _estimate_network_lifetime(self, positions: np.ndarray) -> int:
        """
        Estimate network lifetime (time steps until coverage drops below threshold).
        
        Args:
            positions: Node positions.
            
        Returns:
            Network lifetime (number of time steps).
        """
        coverage_threshold = 0.7  # Coverage threshold
        max_steps = 2000
        
        # Reinitialize network
        test_network = WSNNetworkModel(
            area_width=self.forest_area['width'],
            area_height=self.forest_area['height'],
            num_nodes=self.config['num_nodes'],
            sensing_range=self.config['sensing_range'],
            communication_range=self.config['communication_range'],
            initial_energy=self.config['initial_energy']
        )
        test_network.initialize_nodes(positions)
        
        # Step-by-step simulation
        for step in range(max_steps):
            result = test_network.simulate_energy_consumption(time_steps=10)
            if result['coverage'] < coverage_threshold:
                return step * 10
        
        return max_steps
    
    def _print_optimization_results(self):
        """Print optimization results"""
        stats = self.optimization_stats
        
        print("\n" + "=" * 60)
        print("OPTIMIZATION RESULTS")
        print("=" * 60)
        
        print("\n📍 Initial Network Metrics:")
        print(f"  Coverage:          {stats['initial_metrics']['coverage']:.2%}")
        print(f"  Connectivity:      {stats['initial_metrics']['connectivity']:.2%}")
        print(f"  Energy Balance:    {stats['initial_metrics']['energy_balance']:.2f}")
        print(f"  Risk Zone Coverage: {stats['initial_metrics']['risk_zone_coverage']:.2%}")
        
        print("\n⏱️  Long-term Simulation (500 time steps):")
        print(f"  Alive Nodes:       {stats['simulation_results']['alive_nodes']}/{self.config['num_nodes']}")
        print(f"  Coverage:          {stats['simulation_results']['coverage']:.2%}")
        print(f"  Connectivity:      {stats['simulation_results']['connectivity']:.2%}")
        print(f"  Avg Energy:        {stats['simulation_results']['avg_energy']:.1f} mJ")
        
        print("\n📊 Performance Summary:")
        print(f"  Initial Coverage:      {stats['performance_summary']['initial_coverage']:.2%}")
        print(f"  Sustained Coverage:    {stats['performance_summary']['sustained_coverage']:.2%}")
        print(f"  Coverage Degradation:  {stats['performance_summary']['coverage_degradation']:.2%}")
        print(f"  Est. Network Lifetime: {stats['performance_summary']['network_lifetime_steps']} steps")
        
        print("\n" + "=" * 60)
    
    def generate_deployment_report(self, save_path: Optional[str] = None) -> str:
        """
        Generate deployment report.
        
        Args:
            save_path: Report save path.
            
        Returns:
            Report content.
        """
        if not self.optimization_stats:
            return "No optimization results available. Run optimize_deployment() first."
        
        stats = self.optimization_stats
        
        report = f"""
# Forest Fire Monitoring WSN Deployment Report

## 1. Network Configuration

- **Forest Area**: {self.forest_area['width']} x {self.forest_area['height']} m²
- **Terrain**: {self.forest_area.get('terrain', 'flat')}
- **Vegetation**: {self.forest_area.get('vegetation', 'sparse')}
- **Number of Nodes**: {self.config['num_nodes']}
- **Sensing Range**: {self.config['sensing_range']} m
- **Communication Range**: {self.config['communication_range']} m
- **High-Risk Zones**: {len(self.fire_risk_zones)}

## 2. Optimization Results

### Initial Network Metrics

| Metric | Value |
|--------|-------|
| Coverage | {stats['initial_metrics']['coverage']:.2%} |
| Connectivity | {stats['initial_metrics']['connectivity']:.2%} |
| Energy Balance | {stats['initial_metrics']['energy_balance']:.2f} |
| Risk Zone Coverage | {stats['initial_metrics']['risk_zone_coverage']:.2%} |

### Long-term Performance (500 time steps)

| Metric | Value |
|--------|-------|
| Alive Nodes | {stats['simulation_results']['alive_nodes']}/{self.config['num_nodes']} |
| Coverage | {stats['simulation_results']['coverage']:.2%} |
| Connectivity | {stats['simulation_results']['connectivity']:.2%} |
| Avg Energy | {stats['simulation_results']['avg_energy']:.1f} mJ |

### Network Lifetime

- **Estimated Lifetime**: {stats['performance_summary']['network_lifetime_steps']} time steps
- **Coverage Degradation**: {stats['performance_summary']['coverage_degradation']:.2%}

## 3. Deployment Recommendations

1. **Priority Zones**: Ensure sensors in high-risk zones have backup power
2. **Maintenance**: Plan replacement for nodes after {int(stats['performance_summary']['network_lifetime_steps'] * 0.8)} steps
3. **Data Collection**: Set up base station at position ({self.network.base_station_pos[0]:.1f}, {self.network.base_station_pos[1]:.1f})

## 4. Performance Guarantees

- ✅ Initial coverage: {stats['initial_metrics']['coverage']:.1%}
- ✅ Sustained coverage (500 steps): {stats['simulation_results']['coverage']:.1%}
- ✅ High-risk zone coverage: {stats['initial_metrics']['risk_zone_coverage']:.1%}
- ✅ Network connectivity: {stats['initial_metrics']['connectivity']:.1%}

---
*Generated by SLIM-SACCCA Forest Fire WSN Optimizer*
*Date: {self._get_timestamp()}*
"""
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report)
            logger.info(f"Deployment report saved to {save_path}")
        
        return report
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def visualize_deployment(self, save_path: Optional[str] = None):
        """Visualize deployment scheme (including high-risk zones)"""
        if self.optimal_deployment is None:
            logger.warning("No deployment result available. Run optimize_deployment() first.")
            return
        
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
        except ImportError:
            logger.warning("Matplotlib not installed, skipping visualization")
            return
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Draw forest area
        ax.set_xlim(0, self.forest_area['width'])
        ax.set_ylim(0, self.forest_area['height'])
        ax.set_aspect('equal')
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.set_title('Forest Fire Monitoring WSN - Optimized Deployment', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Draw high-risk zones
        for zone in self.fire_risk_zones:
            color = 'red' if zone['priority'] == 'high' else 'orange'
            alpha = 0.3 if zone['priority'] == 'high' else 0.2
            circle = patches.Circle(
                (zone['x'], zone['y']),
                zone['radius'],
                fill=True,
                alpha=alpha,
                color=color,
                label=f"{zone['priority'].title()} Risk Zone" if zone == self.fire_risk_zones[0] else ''
            )
            ax.add_patch(circle)
        
        # Draw sensing ranges
        for pos in self.optimal_deployment:
            circle = patches.Circle(
                (pos[0], pos[1]),
                self.config['sensing_range'],
                fill=True,
                alpha=0.1,
                color='green'
            )
            ax.add_patch(circle)
        
        # Draw nodes
        ax.scatter(
            self.optimal_deployment[:, 0],
            self.optimal_deployment[:, 1],
            c='darkgreen',
            s=120,
            marker='^',
            edgecolors='black',
            linewidths=2,
            label='Sensor Nodes',
            zorder=10
        )
        
        # Draw base station
        base_x, base_y = self.network.base_station_pos
        ax.scatter(
            [base_x], [base_y],
            c='gold',
            s=400,
            marker='*',
            edgecolors='black',
            linewidths=2,
            label='Base Station',
            zorder=11
        )
        
        # Add legend
        ax.legend(loc='upper right', fontsize=10)
        
        # Add statistics
        stats = self.optimization_stats['initial_metrics']
        info_text = (
            f"Nodes: {self.config['num_nodes']}\n"
            f"Coverage: {stats['coverage']:.1%}\n"
            f"Connectivity: {stats['connectivity']:.1%}\n"
            f"Risk Coverage: {stats['risk_zone_coverage']:.1%}"
        )
        ax.text(
            0.02, 0.98, info_text,
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7)
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def visualize_energy_heatmap(self, save_path: Optional[str] = None):
        """Visualize node energy distribution as heatmap."""
        if self.optimal_deployment is None:
            logger.warning("No deployment available. Run optimize_deployment() first.")
            return
        
        try:
            from utils.application_visualization import WSNVisualizer
        except ImportError:
            logger.warning("application_visualization module not found")
            return
        
        # Get current energy levels from network
        self.network.initialize_nodes(self.optimal_deployment)
        energy_levels = np.array([node.energy / self.config['initial_energy'] 
                                 for node in self.network.nodes])
        
        vis = WSNVisualizer()
        vis.plot_energy_heatmap(
            node_positions=self.optimal_deployment,
            energy_levels=energy_levels,
            area_size=(self.forest_area['width'], self.forest_area['height']),
            save_path=save_path,
            show=save_path is None,
            title="WSN Node Energy Distribution"
        )
    
    def visualize_network_topology(self, save_path: Optional[str] = None):
        """Visualize network connectivity topology."""
        if self.optimal_deployment is None:
            logger.warning("No deployment available. Run optimize_deployment() first.")
            return
        
        try:
            from utils.application_visualization import WSNVisualizer
        except ImportError:
            logger.warning("application_visualization module not found")
            return
        
        # Build adjacency matrix
        self.network.initialize_nodes(self.optimal_deployment)
        n = len(self.optimal_deployment)
        adj_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i+1, n):
                dist = np.linalg.norm(self.optimal_deployment[i] - self.optimal_deployment[j])
                if dist <= self.config['communication_range']:
                    adj_matrix[i, j] = adj_matrix[j, i] = 1
        
        vis = WSNVisualizer()
        vis.plot_network_topology(
            node_positions=self.optimal_deployment,
            adjacency_matrix=adj_matrix,
            base_station_pos=self.network.base_station_pos,
            save_path=save_path,
            show=save_path is None,
            title="WSN Network Topology"
        )
    
    def visualize_convergence(self, save_path: Optional[str] = None):
        """Visualize optimization convergence."""
        try:
            from utils.visualization import plot_convergence
        except ImportError:
            logger.warning("visualization module not found")
            return
        
        if 'history' not in self.optimization_stats:
            logger.warning("No convergence history available.")
            return
        
        plot_convergence(
            self.optimization_stats['history'],
            save_path=save_path,
            show=save_path is None,
            title="WSN Deployment Optimization Convergence"
        )
    
    def generate_all_visualizations(self, output_dir: str = "results/wsn"):
        """Generate all visualizations and save to directory."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Generating WSN visualizations to {output_dir}/...")
        self.visualize_deployment(save_path=f"{output_dir}/deployment.png")
        self.visualize_energy_heatmap(save_path=f"{output_dir}/energy_heatmap.png")
        self.visualize_network_topology(save_path=f"{output_dir}/network_topology.png")
        self.visualize_convergence(save_path=f"{output_dir}/convergence.png")
        print(f"✅ All WSN visualizations saved to {output_dir}/")


if __name__ == "__main__":
    # Test Forest Fire WSN Optimizer
    print("=" * 60)
    print("Forest Fire Monitoring WSN Optimizer Test")
    print("=" * 60)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Define forest area
    forest_area = {
        'width': 1000,
        'height': 1000,
        'terrain': 'mountainous',
        'vegetation': 'dense'
    }
    
    # Define high-risk zones (consistent with paper Section 4.1.2)
    # Zone A: Center (200, 200)m, Radius 120m
    # Zone B: Center (800, 800)m, Radius 100m
    fire_risk_zones = [
        {'x': 200, 'y': 200, 'radius': 120, 'priority': 'high'},  # Zone A
        {'x': 800, 'y': 800, 'radius': 100, 'priority': 'high'},  # Zone B
    ]
    
    # Create optimizer
    optimizer = ForestFireWSNOptimizer(
        forest_area=forest_area,
        fire_risk_zones=fire_risk_zones
    )
    
    # Execute optimization
    results = optimizer.optimize_deployment(verbose=True)
    
    # Ensure results directory exists
    import os
    os.makedirs('results', exist_ok=True)
    
    # Generate report
    print("\nGenerating deployment report...")
    report = optimizer.generate_deployment_report(
        save_path='results/forest_fire_wsn_report.md'
    )
    
    # Visualize
    print("Generating visualization...")
    optimizer.visualize_deployment(
        save_path='results/forest_fire_wsn_deployment.png'
    )
    
    print("\n✅ Forest Fire WSN optimization completed!")
    print(f"📄 Report saved to: results/forest_fire_wsn_report.md")
    print(f"📊 Visualization saved to: results/forest_fire_wsn_deployment.png")
