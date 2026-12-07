"""
Wireless Sensor Network (WSN) Optimization Module
SLIM-SACCCA Framework-based Wireless Sensor Network Optimization Module

This module extends the SLIM-SACCCA framework to optimize wireless sensor networks,
particularly for forest fire monitoring applications.

Core Features:
    - Sensor node deployment optimization
    - Multi-objective optimization: coverage, energy, response time, reliability
    - Dynamic network adaptation
    - Energy-aware routing
    - Intelligent power control

Author: SLIM-SACCCA Research Team
Date: 2024-12-01
Version: 2.0.0
License: MIT License
"""

__version__ = "2.0.0"
__author__ = "SLIM-SACCCA Research Team"
__date__ = "2024-12-01"

from .wsn_optimizer import ForestFireWSNOptimizer
from .network_model import WSNNetworkModel
from .node_deployment import NodeDeploymentOptimizer
from .energy_model import EnergyModel, FirstOrderRadioModel, FirstOrderRadioParameters
from .coverage_calculator import CoverageCalculator

# Baseline algorithms for comparison (SCI publication requirements)
from .baselines import (
    RandomDeployment,
    GridDeployment,
    VirtualForceAlgorithm,
    PSOCoverageOptimizer,
    run_wsn_baseline_comparison
)

__all__ = [
    # Core components
    'ForestFireWSNOptimizer',
    'WSNNetworkModel',
    'NodeDeploymentOptimizer',
    'EnergyModel',
    'FirstOrderRadioModel',
    'FirstOrderRadioParameters',
    'CoverageCalculator',
    # Baseline algorithms
    'RandomDeployment',
    'GridDeployment',
    'VirtualForceAlgorithm',
    'PSOCoverageOptimizer',
    'run_wsn_baseline_comparison'
]
