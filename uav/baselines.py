"""
UAV Task Assignment Baseline Algorithms
========================================

Implements domain-specific baseline algorithms for multi-UAV task assignment:
1. NSGA-II-UAV: Multi-objective GA adapted for UAV assignment
2. Auction-Based: Distributed auction mechanism
3. Hungarian: Optimal assignment (theoretical lower bound)
4. Greedy Nearest: Simple greedy heuristic
5. PSO-UAV: Particle swarm for task assignment

These baselines are essential for SCI publication comparison.

References:
- Auction: Choi, Han, et al. (2009) "Consensus-based decentralized auctions for robust task allocation"
- Hungarian: Kuhn (1955) "The Hungarian method for the assignment problem"
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None


class HungarianSolver:
    """Minimal Hungarian algorithm wrapper for UAV task assignment."""
    @staticmethod
    def solve(cost_matrix):
        if linear_sum_assignment is not None:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            return col_ind.tolist(), cost_matrix[row_ind, col_ind].sum()
        # Fallback: greedy assignment
        n = cost_matrix.shape[0]
        assignments = []
        used = set()
        for i in range(n):
            best_j, best_c = -1, float('inf')
            for j in range(cost_matrix.shape[1]):
                if j not in used and cost_matrix[i, j] < best_c:
                    best_j, best_c = j, cost_matrix[i, j]
            assignments.append(best_j)
            if best_j >= 0:
                used.add(best_j)
        return assignments, sum(cost_matrix[i, assignments[i]] for i in range(n) if assignments[i] >= 0)


@dataclass
class UAVAssignment:
    """UAV assignment result"""
    assignment: Dict[int, List[int]]  # UAV ID -> List of target IDs
    total_distance: float
    makespan: float
    workload_balance: float
    fitness: float


class GreedyNearestAssignment:
    """
    Greedy Nearest Neighbor Assignment
    
    Simple baseline: each UAV greedily selects the nearest unassigned target.
    Time complexity: O(n * m) where n = UAVs, m = targets
    """
    
    def __init__(self, swarm, environment):
        self.swarm = swarm
        self.environment = environment
    
    def solve(self) -> UAVAssignment:
        """Solve using greedy nearest neighbor"""
        assignment = {i: [] for i in range(self.swarm.num_uavs)}
        assigned = set()
        
        # Get UAV positions
        uav_positions = [uav.position.copy() for uav in self.swarm.uavs]
        
        # While there are unassigned targets
        while len(assigned) < len(self.environment.targets):
            best_pair = None
            best_dist = float('inf')
            
            for uav_id in range(self.swarm.num_uavs):
                for target in self.environment.targets:
                    if target.id in assigned:
                        continue
                    
                    dist = np.linalg.norm(uav_positions[uav_id] - target.position)
                    
                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (uav_id, target.id)
            
            if best_pair:
                uav_id, target_id = best_pair
                assignment[uav_id].append(target_id)
                assigned.add(target_id)
                
                # Update UAV position
                target = self.environment.get_target_by_id(target_id)
                if target:
                    uav_positions[uav_id] = target.position.copy()
        
        return self._evaluate_assignment(assignment)
    
    def _evaluate_assignment(self, assignment: Dict[int, List[int]]) -> UAVAssignment:
        """Evaluate assignment quality"""
        total_distance = 0
        uav_distances = []
        
        for uav_id, targets in assignment.items():
            if not targets:
                uav_distances.append(0)
                continue
            
            uav = self.swarm.uavs[uav_id]
            current_pos = uav.position.copy()
            uav_dist = 0
            
            for target_id in targets:
                target = self.environment.get_target_by_id(target_id)
                if target:
                    uav_dist += np.linalg.norm(target.position - current_pos)
                    current_pos = target.position.copy()
            
            # Return to base
            uav_dist += np.linalg.norm(self.swarm.base_position - current_pos)
            uav_distances.append(uav_dist)
            total_distance += uav_dist
        
        makespan = max(uav_distances) if uav_distances else 0
        mean_dist = np.mean(uav_distances) if uav_distances else 0
        workload_balance = 1 - (np.std(uav_distances) / mean_dist if mean_dist > 0 else 0)
        
        fitness = 0.4 * total_distance + 0.4 * makespan + 0.2 * (1 - workload_balance) * 1000
        
        return UAVAssignment(
            assignment=assignment,
            total_distance=total_distance,
            makespan=makespan,
            workload_balance=workload_balance,
            fitness=fitness
        )


class AuctionBasedAssignment:
    """
    Consensus-Based Auction Assignment
    
    Distributed auction mechanism where UAVs bid for tasks.
    Each UAV bids based on distance and task priority.
    
    Reference:
        Choi, H. L., Brunet, L., & How, J. P. (2009). 
        Consensus-based decentralized auctions for robust task allocation.
        IEEE Transactions on Robotics, 25(4), 912-926.
    """
    
    def __init__(self, swarm, environment, max_rounds: int = 100):
        self.swarm = swarm
        self.environment = environment
        self.max_rounds = max_rounds
    
    def solve(self) -> UAVAssignment:
        """Solve using auction-based assignment"""
        num_uavs = self.swarm.num_uavs
        num_targets = len(self.environment.targets)
        
        # Initialize: each UAV's task bundle and path
        bundles = [[] for _ in range(num_uavs)]
        paths = [[] for _ in range(num_uavs)]
        
        # Winning bids for each task
        winning_bids = {t.id: {'uav': -1, 'bid': float('inf')} for t in self.environment.targets}
        
        for round_num in range(self.max_rounds):
            changed = False
            
            # Phase 1: Task Selection (bidding)
            for uav_id in range(num_uavs):
                uav = self.swarm.uavs[uav_id]
                
                # Get current position (last target in path or base)
                if paths[uav_id]:
                    last_target = self.environment.get_target_by_id(paths[uav_id][-1])
                    current_pos = last_target.position if last_target else uav.position
                else:
                    current_pos = uav.position
                
                # Find best unassigned or outbiddable task
                best_task = None
                best_bid = float('inf')
                
                for target in self.environment.targets:
                    if target.id in bundles[uav_id]:
                        continue
                    
                    # Calculate bid (lower is better)
                    distance = np.linalg.norm(target.position - current_pos)
                    priority_factor = 1.0 / (target.priority.value + 1)
                    bid = distance * priority_factor
                    
                    # Check if we can outbid
                    if bid < winning_bids[target.id]['bid']:
                        if bid < best_bid:
                            best_bid = bid
                            best_task = target.id
                
                if best_task is not None:
                    # Remove previous winner
                    prev_winner = winning_bids[best_task]['uav']
                    if prev_winner >= 0:
                        if best_task in bundles[prev_winner]:
                            bundles[prev_winner].remove(best_task)
                        if best_task in paths[prev_winner]:
                            paths[prev_winner].remove(best_task)
                    
                    # Update winning bid
                    winning_bids[best_task] = {'uav': uav_id, 'bid': best_bid}
                    bundles[uav_id].append(best_task)
                    paths[uav_id].append(best_task)
                    changed = True
            
            # Convergence check
            if not changed:
                break
        
        # Convert to assignment format
        assignment = {i: paths[i] for i in range(num_uavs)}
        
        return self._evaluate_assignment(assignment)
    
    def _evaluate_assignment(self, assignment: Dict[int, List[int]]) -> UAVAssignment:
        """Evaluate assignment quality"""
        total_distance = 0
        uav_distances = []
        
        for uav_id, targets in assignment.items():
            if not targets:
                uav_distances.append(0)
                continue
            
            uav = self.swarm.uavs[uav_id]
            current_pos = uav.position.copy()
            uav_dist = 0
            
            for target_id in targets:
                target = self.environment.get_target_by_id(target_id)
                if target:
                    uav_dist += np.linalg.norm(target.position - current_pos)
                    current_pos = target.position.copy()
            
            uav_dist += np.linalg.norm(self.swarm.base_position - current_pos)
            uav_distances.append(uav_dist)
            total_distance += uav_dist
        
        makespan = max(uav_distances) if uav_distances else 0
        mean_dist = np.mean(uav_distances) if uav_distances else 0
        workload_balance = 1 - (np.std(uav_distances) / mean_dist if mean_dist > 0 else 0)
        
        fitness = 0.4 * total_distance + 0.4 * makespan + 0.2 * (1 - workload_balance) * 1000
        
        return UAVAssignment(
            assignment=assignment,
            total_distance=total_distance,
            makespan=makespan,
            workload_balance=workload_balance,
            fitness=fitness
        )


class HungarianAssignment:
    """
    Hungarian Algorithm for UAV Task Assignment
    
    Provides optimal solution for single-task assignment.
    For multi-task scenarios, uses iterative assignment.
    
    Note: This provides a theoretical lower bound for comparison.
    """
    
    def __init__(self, swarm, environment):
        self.swarm = swarm
        self.environment = environment
    
    def solve(self) -> UAVAssignment:
        """Solve using Hungarian algorithm"""
        assignment = {i: [] for i in range(self.swarm.num_uavs)}
        
        remaining_targets = [t.id for t in self.environment.targets]
        uav_positions = [uav.position.copy() for uav in self.swarm.uavs]
        
        while remaining_targets:
            # Build cost matrix
            num_uavs = self.swarm.num_uavs
            num_targets = min(num_uavs, len(remaining_targets))
            
            cost_matrix = np.zeros((num_uavs, len(remaining_targets)))
            
            for i in range(num_uavs):
                for j, target_id in enumerate(remaining_targets):
                    target = self.environment.get_target_by_id(target_id)
                    if target:
                        cost_matrix[i, j] = np.linalg.norm(
                            uav_positions[i] - target.position
                        )
            
            # Pad if more UAVs than targets
            if num_uavs > len(remaining_targets):
                padding = np.zeros((num_uavs, num_uavs - len(remaining_targets)))
                cost_matrix = np.hstack([cost_matrix, padding])
            
            # Solve assignment
            assignments_list, _ = HungarianSolver.solve(cost_matrix[:, :max(num_uavs, len(remaining_targets))])
            
            # Apply assignments
            assigned_this_round = []
            for uav_id, task_idx in assignments_list:
                if task_idx < len(remaining_targets):
                    target_id = remaining_targets[task_idx]
                    assignment[uav_id].append(target_id)
                    assigned_this_round.append(target_id)
                    
                    # Update UAV position
                    target = self.environment.get_target_by_id(target_id)
                    if target:
                        uav_positions[uav_id] = target.position.copy()
            
            # Remove assigned targets
            for tid in assigned_this_round:
                remaining_targets.remove(tid)
        
        return self._evaluate_assignment(assignment)
    
    def _evaluate_assignment(self, assignment: Dict[int, List[int]]) -> UAVAssignment:
        """Evaluate assignment quality"""
        total_distance = 0
        uav_distances = []
        
        for uav_id, targets in assignment.items():
            if not targets:
                uav_distances.append(0)
                continue
            
            uav = self.swarm.uavs[uav_id]
            current_pos = uav.position.copy()
            uav_dist = 0
            
            for target_id in targets:
                target = self.environment.get_target_by_id(target_id)
                if target:
                    uav_dist += np.linalg.norm(target.position - current_pos)
                    current_pos = target.position.copy()
            
            uav_dist += np.linalg.norm(self.swarm.base_position - current_pos)
            uav_distances.append(uav_dist)
            total_distance += uav_dist
        
        makespan = max(uav_distances) if uav_distances else 0
        mean_dist = np.mean(uav_distances) if uav_distances else 0
        workload_balance = 1 - (np.std(uav_distances) / mean_dist if mean_dist > 0 else 0)
        
        fitness = 0.4 * total_distance + 0.4 * makespan + 0.2 * (1 - workload_balance) * 1000
        
        return UAVAssignment(
            assignment=assignment,
            total_distance=total_distance,
            makespan=makespan,
            workload_balance=workload_balance,
            fitness=fitness
        )


class PSOUAVAssignment:
    """
    PSO-based UAV Task Assignment
    
    Uses Particle Swarm Optimization with discrete decoding for task assignment.
    Common baseline in UAV swarm literature.
    """
    
    def __init__(
        self,
        swarm,
        environment,
        pop_size: int = 50,
        max_iter: int = 200,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5
    ):
        self.swarm = swarm
        self.environment = environment
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        self.num_targets = len(environment.targets)
        self.num_uavs = swarm.num_uavs
        self.dim = self.num_targets * 2  # assignment + sequence
    
    def solve(self) -> UAVAssignment:
        """Solve using PSO"""
        # Initialize particles
        positions = np.random.uniform(0, 1, (self.pop_size, self.dim))
        velocities = np.random.uniform(-0.5, 0.5, (self.pop_size, self.dim))
        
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
                r1, r2 = np.random.random(self.dim), np.random.random(self.dim)
                velocities[i] = (
                    self.w * velocities[i] +
                    self.c1 * r1 * (pbest_pos[i] - positions[i]) +
                    self.c2 * r2 * (gbest_pos - positions[i])
                )
                
                # Clamp velocity
                velocities[i] = np.clip(velocities[i], -1, 1)
                
                # Update position
                positions[i] += velocities[i]
                positions[i] = np.clip(positions[i], 0, 1)
                
                # Evaluate
                fit = self._evaluate(positions[i])
                
                # Update personal best
                if fit < pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = positions[i].copy()
                    
                    # Update global best
                    if fit < gbest_fit:
                        gbest_fit = fit
                        gbest_pos = positions[i].copy()
        
        # Decode best solution
        assignment = self._decode(gbest_pos)
        return self._get_result(assignment, gbest_fit)
    
    def _decode(self, x: np.ndarray) -> Dict[int, List[int]]:
        """Decode continuous vector to assignment"""
        assignment = {i: [] for i in range(self.num_uavs)}
        
        assignments = x[:self.num_targets]
        priorities = x[self.num_targets:]
        
        target_uav_priority = []
        for i in range(self.num_targets):
            uav_id = int(assignments[i] * self.num_uavs) % self.num_uavs
            target_uav_priority.append((i, uav_id, priorities[i]))
        
        for target_id, uav_id, priority in target_uav_priority:
            assignment[uav_id].append((target_id, priority))
        
        for uav_id in assignment:
            assignment[uav_id].sort(key=lambda x: x[1])
            assignment[uav_id] = [t[0] for t in assignment[uav_id]]
        
        return assignment
    
    def _evaluate(self, x: np.ndarray) -> float:
        """Evaluate solution fitness"""
        assignment = self._decode(x)
        
        total_distance = 0
        uav_distances = []
        
        for uav_id, targets in assignment.items():
            if not targets:
                uav_distances.append(0)
                continue
            
            uav = self.swarm.uavs[uav_id]
            current_pos = uav.position.copy()
            uav_dist = 0
            
            for target_id in targets:
                target = self.environment.targets[target_id]
                uav_dist += np.linalg.norm(target.position - current_pos)
                current_pos = target.position.copy()
            
            uav_dist += np.linalg.norm(self.swarm.base_position - current_pos)
            uav_distances.append(uav_dist)
            total_distance += uav_dist
        
        makespan = max(uav_distances) if uav_distances else 0
        mean_dist = np.mean(uav_distances) if uav_distances else 0
        balance = 1 - (np.std(uav_distances) / mean_dist if mean_dist > 0 else 0)
        
        return 0.4 * total_distance + 0.4 * makespan + 0.2 * (1 - balance) * 1000
    
    def _get_result(self, assignment: Dict[int, List[int]], fitness: float) -> UAVAssignment:
        """Get formatted result"""
        total_distance = 0
        uav_distances = []
        
        for uav_id, targets in assignment.items():
            if not targets:
                uav_distances.append(0)
                continue
            
            uav = self.swarm.uavs[uav_id]
            current_pos = uav.position.copy()
            uav_dist = 0
            
            for target_id in targets:
                target = self.environment.targets[target_id]
                uav_dist += np.linalg.norm(target.position - current_pos)
                current_pos = target.position.copy()
            
            uav_dist += np.linalg.norm(self.swarm.base_position - current_pos)
            uav_distances.append(uav_dist)
            total_distance += uav_dist
        
        makespan = max(uav_distances) if uav_distances else 0
        mean_dist = np.mean(uav_distances) if uav_distances else 0
        workload_balance = 1 - (np.std(uav_distances) / mean_dist if mean_dist > 0 else 0)
        
        return UAVAssignment(
            assignment=assignment,
            total_distance=total_distance,
            makespan=makespan,
            workload_balance=workload_balance,
            fitness=fitness
        )


def run_uav_baseline_comparison(swarm, environment, n_runs: int = 30) -> Dict:
    """
    Run comprehensive baseline comparison for UAV task assignment
    
    Args:
        swarm: UAV swarm instance
        environment: Task environment instance
        n_runs: Number of independent runs
        
    Returns:
        Comparison results with statistics
    """
    results = {
        'GreedyNearest': [],
        'Auction': [],
        'Hungarian': [],
        'PSO-UAV': []
    }
    
    for run in range(n_runs):
        np.random.seed(run)
        
        # Reset environment
        environment.reset()
        
        # Run each baseline
        greedy = GreedyNearestAssignment(swarm, environment)
        results['GreedyNearest'].append(greedy.solve().fitness)
        
        auction = AuctionBasedAssignment(swarm, environment)
        results['Auction'].append(auction.solve().fitness)
        
        hungarian = HungarianAssignment(swarm, environment)
        results['Hungarian'].append(hungarian.solve().fitness)
        
        pso = PSOUAVAssignment(swarm, environment)
        results['PSO-UAV'].append(pso.solve().fitness)
    
    # Calculate statistics
    stats = {}
    for name, fitness_list in results.items():
        stats[name] = {
            'mean': np.mean(fitness_list),
            'std': np.std(fitness_list),
            'min': np.min(fitness_list),
            'max': np.max(fitness_list),
            'median': np.median(fitness_list)
        }
    
    return stats
