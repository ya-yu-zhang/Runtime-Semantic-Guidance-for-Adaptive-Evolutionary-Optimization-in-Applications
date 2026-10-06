"""
WSN Deployment Baseline Algorithms
===================================

Implements domain-specific baseline algorithms for WSN node deployment:
1. VFA (Virtual Force Algorithm) - Classic WSN deployment
2. PSO-C (PSO for Coverage) - Swarm-based coverage optimization
3. Random Deployment - Simple baseline
4. Grid Deployment - Deterministic baseline
5. K-means Clustering - Coverage-based clustering

These baselines are essential for SCI publication comparison in WSN venues.

References:
- VFA: Zou, Y., & Chakrabarty, K. (2003). Sensor deployment and target localization 
  based on virtual forces. IEEE INFOCOM.
- PSO-WSN: Wang, X., Wang, S., & Ma, J. J. (2007). An improved co-evolutionary 
  particle swarm optimization for wireless sensor networks with dynamic deployment.
  Sensors, 7(3), 354-370.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DeploymentResult:
    """WSN deployment result"""
    positions: np.ndarray        # (N, 2) node positions
    coverage: float              # Coverage rate [0, 1]
    connectivity: float          # Connectivity rate [0, 1]
    energy_balance: float        # Energy balance metric
    fitness: float               # Combined fitness (lower is better)
    iterations: int              # Number of iterations used


class RandomDeployment:
    """
    Random Deployment Baseline
    
    Simple uniform random deployment within the area.
    Used as a lower bound baseline.
    """
    
    def __init__(
        self,
        area_width: float,
        area_height: float,
        num_nodes: int,
        sensing_range: float = 50.0
    ):
        self.area_width = area_width
        self.area_height = area_height
        self.num_nodes = num_nodes
        self.sensing_range = sensing_range
    
    def deploy(self, seed: int = None) -> DeploymentResult:
        """Generate random deployment"""
        if seed is not None:
            np.random.seed(seed)
        
        positions = np.random.uniform(
            [0, 0],
            [self.area_width, self.area_height],
            (self.num_nodes, 2)
        )
        
        coverage = self._calculate_coverage(positions)
        connectivity = self._calculate_connectivity(positions)
        
        return DeploymentResult(
            positions=positions,
            coverage=coverage,
            connectivity=connectivity,
            energy_balance=1.0,  # Random is balanced
            fitness=self._calculate_fitness(coverage, connectivity),
            iterations=0
        )
    
    def _calculate_coverage(self, positions: np.ndarray, grid_size: int = 50) -> float:
        """Calculate area coverage using grid sampling"""
        x_samples = np.linspace(0, self.area_width, grid_size)
        y_samples = np.linspace(0, self.area_height, grid_size)
        
        covered = 0
        total = grid_size * grid_size
        
        for x in x_samples:
            for y in y_samples:
                point = np.array([x, y])
                for pos in positions:
                    if np.linalg.norm(point - pos) <= self.sensing_range:
                        covered += 1
                        break
        
        return covered / total
    
    def _calculate_connectivity(self, positions: np.ndarray) -> float:
        """Calculate network connectivity (simplified)"""
        comm_range = self.sensing_range * 2  # Communication range
        
        # Build adjacency
        n = len(positions)
        connected = np.zeros(n, dtype=bool)
        connected[0] = True  # Assume node 0 is connected
        
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if connected[i]:
                    for j in range(n):
                        if not connected[j]:
                            dist = np.linalg.norm(positions[i] - positions[j])
                            if dist <= comm_range:
                                connected[j] = True
                                changed = True
        
        return np.sum(connected) / n
    
    def _calculate_fitness(self, coverage: float, connectivity: float) -> float:
        """Calculate fitness (lower is better)"""
        return 2.0 - coverage - connectivity


class GridDeployment:
    """
    Grid Deployment Baseline
    
    Regular grid deployment for uniform coverage.
    Theoretical optimum for homogeneous coverage.
    """
    
    def __init__(
        self,
        area_width: float,
        area_height: float,
        num_nodes: int,
        sensing_range: float = 50.0
    ):
        self.area_width = area_width
        self.area_height = area_height
        self.num_nodes = num_nodes
        self.sensing_range = sensing_range
    
    def deploy(self) -> DeploymentResult:
        """Generate grid deployment"""
        # Calculate grid dimensions
        aspect_ratio = self.area_width / self.area_height
        n_cols = int(np.sqrt(self.num_nodes * aspect_ratio))
        n_rows = int(np.ceil(self.num_nodes / n_cols))
        
        positions = []
        x_spacing = self.area_width / (n_cols + 1)
        y_spacing = self.area_height / (n_rows + 1)
        
        for i in range(n_rows):
            for j in range(n_cols):
                if len(positions) >= self.num_nodes:
                    break
                x = (j + 1) * x_spacing
                y = (i + 1) * y_spacing
                positions.append([x, y])
        
        positions = np.array(positions[:self.num_nodes])
        
        coverage = self._calculate_coverage(positions)
        connectivity = self._calculate_connectivity(positions)
        
        return DeploymentResult(
            positions=positions,
            coverage=coverage,
            connectivity=connectivity,
            energy_balance=1.0,
            fitness=self._calculate_fitness(coverage, connectivity),
            iterations=0
        )
    
    def _calculate_coverage(self, positions: np.ndarray, grid_size: int = 50) -> float:
        """Calculate area coverage"""
        x_samples = np.linspace(0, self.area_width, grid_size)
        y_samples = np.linspace(0, self.area_height, grid_size)
        
        covered = 0
        total = grid_size * grid_size
        
        for x in x_samples:
            for y in y_samples:
                point = np.array([x, y])
                for pos in positions:
                    if np.linalg.norm(point - pos) <= self.sensing_range:
                        covered += 1
                        break
        
        return covered / total
    
    def _calculate_connectivity(self, positions: np.ndarray) -> float:
        """Calculate network connectivity"""
        comm_range = self.sensing_range * 2
        n = len(positions)
        connected = np.zeros(n, dtype=bool)
        connected[0] = True
        
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if connected[i]:
                    for j in range(n):
                        if not connected[j]:
                            dist = np.linalg.norm(positions[i] - positions[j])
                            if dist <= comm_range:
                                connected[j] = True
                                changed = True
        
        return np.sum(connected) / n
    
    def _calculate_fitness(self, coverage: float, connectivity: float) -> float:
        return 2.0 - coverage - connectivity


class VirtualForceAlgorithm:
    """
    Virtual Force Algorithm (VFA) for WSN Deployment
    
    Uses virtual attractive and repulsive forces to optimize node positions.
    Classic algorithm for WSN coverage optimization.
    
    Reference:
        Zou, Y., & Chakrabarty, K. (2003). Sensor deployment and target localization 
        based on virtual forces. IEEE INFOCOM 2003.
    """
    
    def __init__(
        self,
        area_width: float,
        area_height: float,
        num_nodes: int,
        sensing_range: float = 50.0,
        max_iter: int = 500,
        w_att: float = 1.0,      # Attractive force weight
        w_rep: float = 2.0,      # Repulsive force weight
        d_th: float = None,      # Distance threshold
        step_size: float = 5.0   # Movement step size
    ):
        self.area_width = area_width
        self.area_height = area_height
        self.num_nodes = num_nodes
        self.sensing_range = sensing_range
        self.max_iter = max_iter
        self.w_att = w_att
        self.w_rep = w_rep
        self.d_th = d_th or (sensing_range * 1.5)  # Threshold distance
        self.step_size = step_size
    
    def deploy(self, initial_positions: np.ndarray = None, verbose: bool = False) -> DeploymentResult:
        """
        Run VFA deployment optimization
        
        Args:
            initial_positions: Initial node positions (random if None)
            verbose: Print progress
            
        Returns:
            Deployment result
        """
        # Initialize positions
        if initial_positions is None:
            positions = np.random.uniform(
                [0, 0],
                [self.area_width, self.area_height],
                (self.num_nodes, 2)
            )
        else:
            positions = initial_positions.copy()
        
        best_positions = positions.copy()
        best_fitness = float('inf')
        
        for iteration in range(self.max_iter):
            # Calculate forces on each node
            forces = np.zeros_like(positions)
            
            for i in range(self.num_nodes):
                # Forces from other nodes
                for j in range(self.num_nodes):
                    if i == j:
                        continue
                    
                    diff = positions[j] - positions[i]
                    dist = np.linalg.norm(diff)
                    
                    if dist < 1e-6:
                        continue
                    
                    direction = diff / dist
                    
                    if dist < self.d_th:
                        # Repulsive force (too close)
                        force_mag = self.w_rep * (self.d_th - dist) / self.d_th
                        forces[i] -= force_mag * direction
                    else:
                        # Attractive force (too far)
                        force_mag = self.w_att * (dist - self.d_th) / dist
                        forces[i] += force_mag * direction
                
                # Boundary forces (repel from edges)
                # Left boundary
                if positions[i, 0] < self.sensing_range:
                    forces[i, 0] += self.w_rep * (self.sensing_range - positions[i, 0]) / self.sensing_range
                # Right boundary
                if positions[i, 0] > self.area_width - self.sensing_range:
                    forces[i, 0] -= self.w_rep * (positions[i, 0] - (self.area_width - self.sensing_range)) / self.sensing_range
                # Bottom boundary
                if positions[i, 1] < self.sensing_range:
                    forces[i, 1] += self.w_rep * (self.sensing_range - positions[i, 1]) / self.sensing_range
                # Top boundary
                if positions[i, 1] > self.area_height - self.sensing_range:
                    forces[i, 1] -= self.w_rep * (positions[i, 1] - (self.area_height - self.sensing_range)) / self.sensing_range
            
            # Apply forces with step size limit
            for i in range(self.num_nodes):
                force_mag = np.linalg.norm(forces[i])
                if force_mag > self.step_size:
                    forces[i] = forces[i] / force_mag * self.step_size
            
            # Update positions
            positions += forces
            
            # Clip to boundaries
            positions[:, 0] = np.clip(positions[:, 0], 0, self.area_width)
            positions[:, 1] = np.clip(positions[:, 1], 0, self.area_height)
            
            # Evaluate
            coverage = self._calculate_coverage(positions)
            connectivity = self._calculate_connectivity(positions)
            fitness = self._calculate_fitness(coverage, connectivity)
            
            if fitness < best_fitness:
                best_fitness = fitness
                best_positions = positions.copy()
            
            if verbose and (iteration + 1) % 50 == 0:
                print(f"VFA Iter {iteration + 1}: Coverage={coverage:.4f}, Connectivity={connectivity:.4f}")
        
        # Final evaluation
        coverage = self._calculate_coverage(best_positions)
        connectivity = self._calculate_connectivity(best_positions)
        
        return DeploymentResult(
            positions=best_positions,
            coverage=coverage,
            connectivity=connectivity,
            energy_balance=self._calculate_energy_balance(best_positions),
            fitness=best_fitness,
            iterations=self.max_iter
        )
    
    def _calculate_coverage(self, positions: np.ndarray, grid_size: int = 50) -> float:
        """Calculate area coverage"""
        x_samples = np.linspace(0, self.area_width, grid_size)
        y_samples = np.linspace(0, self.area_height, grid_size)
        
        covered = 0
        total = grid_size * grid_size
        
        for x in x_samples:
            for y in y_samples:
                point = np.array([x, y])
                for pos in positions:
                    if np.linalg.norm(point - pos) <= self.sensing_range:
                        covered += 1
                        break
        
        return covered / total
    
    def _calculate_connectivity(self, positions: np.ndarray) -> float:
        """Calculate network connectivity"""
        comm_range = self.sensing_range * 2
        n = len(positions)
        connected = np.zeros(n, dtype=bool)
        connected[0] = True
        
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if connected[i]:
                    for j in range(n):
                        if not connected[j]:
                            dist = np.linalg.norm(positions[i] - positions[j])
                            if dist <= comm_range:
                                connected[j] = True
                                changed = True
        
        return np.sum(connected) / n
    
    def _calculate_energy_balance(self, positions: np.ndarray) -> float:
        """Calculate energy balance based on neighbor distribution"""
        comm_range = self.sensing_range * 2
        neighbor_counts = []
        
        for i in range(len(positions)):
            count = 0
            for j in range(len(positions)):
                if i != j and np.linalg.norm(positions[i] - positions[j]) <= comm_range:
                    count += 1
            neighbor_counts.append(count)
        
        if len(neighbor_counts) == 0 or np.mean(neighbor_counts) == 0:
            return 0.0
        
        return 1.0 - np.std(neighbor_counts) / np.mean(neighbor_counts)
    
    def _calculate_fitness(self, coverage: float, connectivity: float) -> float:
        return 2.0 - coverage - connectivity


class PSOCoverageOptimizer:
    """
    PSO-based Coverage Optimization for WSN
    
    Uses Particle Swarm Optimization to maximize coverage and connectivity.
    
    Reference:
        Wang, X., Wang, S., & Ma, J. J. (2007). An improved co-evolutionary 
        particle swarm optimization for wireless sensor networks with dynamic deployment.
    """
    
    def __init__(
        self,
        area_width: float,
        area_height: float,
        num_nodes: int,
        sensing_range: float = 50.0,
        pop_size: int = 30,
        max_iter: int = 500,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5
    ):
        self.area_width = area_width
        self.area_height = area_height
        self.num_nodes = num_nodes
        self.sensing_range = sensing_range
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        self.dim = num_nodes * 2  # x, y for each node
    
    def deploy(self, verbose: bool = False) -> DeploymentResult:
        """Run PSO optimization"""
        # Initialize particles
        positions = np.random.uniform(
            0, 1, (self.pop_size, self.dim)
        )
        positions[:, ::2] *= self.area_width   # x coordinates
        positions[:, 1::2] *= self.area_height  # y coordinates
        
        velocities = np.random.uniform(-10, 10, (self.pop_size, self.dim))
        
        # Evaluate initial fitness
        fitness = np.array([self._evaluate(p) for p in positions])
        
        # Initialize personal and global best
        pbest_pos = positions.copy()
        pbest_fit = fitness.copy()
        gbest_idx = np.argmin(fitness)
        gbest_pos = positions[gbest_idx].copy()
        gbest_fit = fitness[gbest_idx]
        
        for iteration in range(self.max_iter):
            for i in range(self.pop_size):
                # Update velocity
                r1 = np.random.random(self.dim)
                r2 = np.random.random(self.dim)
                
                velocities[i] = (
                    self.w * velocities[i] +
                    self.c1 * r1 * (pbest_pos[i] - positions[i]) +
                    self.c2 * r2 * (gbest_pos - positions[i])
                )
                
                # Clamp velocity
                velocities[i] = np.clip(velocities[i], -20, 20)
                
                # Update position
                positions[i] += velocities[i]
                
                # Clip to boundaries
                positions[i, ::2] = np.clip(positions[i, ::2], 0, self.area_width)
                positions[i, 1::2] = np.clip(positions[i, 1::2], 0, self.area_height)
                
                # Evaluate
                fit = self._evaluate(positions[i])
                
                # Update personal best
                if fit < pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = positions[i].copy()
                    
                    if fit < gbest_fit:
                        gbest_fit = fit
                        gbest_pos = positions[i].copy()
            
            if verbose and (iteration + 1) % 50 == 0:
                node_pos = gbest_pos.reshape(-1, 2)
                cov = self._calculate_coverage(node_pos)
                conn = self._calculate_connectivity(node_pos)
                print(f"PSO-C Iter {iteration + 1}: Coverage={cov:.4f}, Connectivity={conn:.4f}")
        
        # Return best solution
        best_positions = gbest_pos.reshape(-1, 2)
        coverage = self._calculate_coverage(best_positions)
        connectivity = self._calculate_connectivity(best_positions)
        
        return DeploymentResult(
            positions=best_positions,
            coverage=coverage,
            connectivity=connectivity,
            energy_balance=self._calculate_energy_balance(best_positions),
            fitness=gbest_fit,
            iterations=self.max_iter
        )
    
    def _evaluate(self, x: np.ndarray) -> float:
        """Evaluate fitness of a particle"""
        positions = x.reshape(-1, 2)
        coverage = self._calculate_coverage(positions)
        connectivity = self._calculate_connectivity(positions)
        energy_balance = self._calculate_energy_balance(positions)
        
        # Weighted fitness (lower is better)
        fitness = (
            10.0 * (1.0 - coverage) +
            8.0 * (1.0 - connectivity) +
            3.0 * (1.0 - energy_balance)
        )
        
        return fitness
    
    def _calculate_coverage(self, positions: np.ndarray, grid_size: int = 30) -> float:
        """Calculate area coverage"""
        x_samples = np.linspace(0, self.area_width, grid_size)
        y_samples = np.linspace(0, self.area_height, grid_size)
        
        covered = 0
        total = grid_size * grid_size
        
        for x in x_samples:
            for y in y_samples:
                point = np.array([x, y])
                for pos in positions:
                    if np.linalg.norm(point - pos) <= self.sensing_range:
                        covered += 1
                        break
        
        return covered / total
    
    def _calculate_connectivity(self, positions: np.ndarray) -> float:
        """Calculate network connectivity"""
        comm_range = self.sensing_range * 2
        n = len(positions)
        connected = np.zeros(n, dtype=bool)
        connected[0] = True
        
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if connected[i]:
                    for j in range(n):
                        if not connected[j]:
                            dist = np.linalg.norm(positions[i] - positions[j])
                            if dist <= comm_range:
                                connected[j] = True
                                changed = True
        
        return np.sum(connected) / n
    
    def _calculate_energy_balance(self, positions: np.ndarray) -> float:
        """Calculate energy balance"""
        comm_range = self.sensing_range * 2
        neighbor_counts = []
        
        for i in range(len(positions)):
            count = sum(1 for j in range(len(positions)) 
                       if i != j and np.linalg.norm(positions[i] - positions[j]) <= comm_range)
            neighbor_counts.append(count)
        
        if len(neighbor_counts) == 0 or np.mean(neighbor_counts) == 0:
            return 0.0
        
        return 1.0 - np.std(neighbor_counts) / np.mean(neighbor_counts)


def run_wsn_baseline_comparison(
    area_width: float,
    area_height: float,
    num_nodes: int,
    sensing_range: float = 50.0,
    n_runs: int = 30
) -> Dict:
    """
    Run comprehensive baseline comparison for WSN deployment
    
    Args:
        area_width: Area width
        area_height: Area height
        num_nodes: Number of sensor nodes
        sensing_range: Sensing range
        n_runs: Number of independent runs
        
    Returns:
        Comparison results with statistics
    """
    results = {
        'Random': [],
        'Grid': [],
        'VFA': [],
        'PSO-C': []
    }
    
    for run in range(n_runs):
        np.random.seed(run)
        
        # Random deployment
        random_alg = RandomDeployment(area_width, area_height, num_nodes, sensing_range)
        res = random_alg.deploy(seed=run)
        results['Random'].append({
            'coverage': res.coverage,
            'connectivity': res.connectivity,
            'fitness': res.fitness
        })
        
        # Grid deployment
        grid_alg = GridDeployment(area_width, area_height, num_nodes, sensing_range)
        res = grid_alg.deploy()
        results['Grid'].append({
            'coverage': res.coverage,
            'connectivity': res.connectivity,
            'fitness': res.fitness
        })
        
        # VFA
        vfa_alg = VirtualForceAlgorithm(area_width, area_height, num_nodes, sensing_range)
        res = vfa_alg.deploy()
        results['VFA'].append({
            'coverage': res.coverage,
            'connectivity': res.connectivity,
            'fitness': res.fitness
        })
        
        # PSO-C
        pso_alg = PSOCoverageOptimizer(area_width, area_height, num_nodes, sensing_range)
        res = pso_alg.deploy()
        results['PSO-C'].append({
            'coverage': res.coverage,
            'connectivity': res.connectivity,
            'fitness': res.fitness
        })
    
    # Calculate statistics
    stats = {}
    for alg_name, run_results in results.items():
        coverages = [r['coverage'] for r in run_results]
        connectivities = [r['connectivity'] for r in run_results]
        fitnesses = [r['fitness'] for r in run_results]
        
        stats[alg_name] = {
            'coverage_mean': np.mean(coverages),
            'coverage_std': np.std(coverages),
            'connectivity_mean': np.mean(connectivities),
            'connectivity_std': np.std(connectivities),
            'fitness_mean': np.mean(fitnesses),
            'fitness_std': np.std(fitnesses)
        }
    
    return stats
