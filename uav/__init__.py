"""
Multi-UAV Cooperative Task Assignment Module
=============================================

This module implements multi-UAV cooperative task assignment optimization
using the SLIM-SACCCA framework.

Key Features:
- Multi-UAV cooperative task assignment
- Dynamic target tracking and coverage
- Energy-aware path planning
- Collision avoidance
- Real-time replanning capability

Components:
-----------
1. UAVSwarm: Multi-UAV swarm model
2. TaskEnvironment: Task assignment environment
3. MultiUAVOptimizer: SLIM-SACCCA based optimizer

Example:
--------
    >>> from uav import MultiUAVOptimizer, UAVSwarm, TaskEnvironment
    >>> 
    >>> # Create environment
    >>> env = TaskEnvironment(area_size=(1000, 1000), num_targets=20)
    >>> swarm = UAVSwarm(num_uavs=5, max_speed=20, battery_capacity=1000)
    >>> 
    >>> # Create optimizer
    >>> optimizer = MultiUAVOptimizer(swarm, env, config)
    >>> 
    >>> # Optimize task assignment
    >>> best_assignment, best_fitness, history = optimizer.optimize()

Version: 1.0.0
Date: 2025-12-05
"""

from .uav_model import UAV, UAVSwarm
from .task_environment import TaskEnvironment, Target
from .uav_optimizer import MultiUAVOptimizer, create_uav_scenario
from .path_planner import PathPlanner
from .collision_avoidance import CollisionAvoidance

# Baseline algorithms for comparison (SCI publication requirements)
from .baselines import (
    GreedyNearestAssignment,
    AuctionBasedAssignment,
    HungarianAssignment,
    PSOUAVAssignment,
    run_uav_baseline_comparison
)

__all__ = [
    # Core components
    'UAV',
    'UAVSwarm', 
    'TaskEnvironment',
    'Target',
    'MultiUAVOptimizer',
    'create_uav_scenario',
    'PathPlanner',
    'CollisionAvoidance',
    # Baseline algorithms
    'GreedyNearestAssignment',
    'AuctionBasedAssignment',
    'HungarianAssignment',
    'PSOUAVAssignment',
    'run_uav_baseline_comparison'
]

__version__ = '2.0.0'
__author__ = 'SLIM-SACCCA Research Team'
