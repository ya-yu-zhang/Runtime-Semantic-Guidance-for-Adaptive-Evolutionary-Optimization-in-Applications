"""
Baseline Algorithms for SLIM-SACCCA Comparison (Paper Table II)
===============================================================

All 8 baseline algorithms required by the paper:
  Classic: GA, DE, PSO, WOA, GWO
  Advanced DE: MadDE, LSHADE-RSP
  LLM-based: LLaMEA (proxy)
"""

from .pso import PSO
from .de import DE
from .ga import GA
from .woa import WOA
from .gwo import GWO
from .madde import MadDE
from .lshade_rsp import LSHADE_RSP
from .llamea import LLaMEA

DifferentialEvolution = DE
GeneticAlgorithm = GA

__all__ = [
    'PSO',
    'DE', 'DifferentialEvolution',
    'GA', 'GeneticAlgorithm',
    'WOA',
    'GWO',
    'MadDE',
    'LSHADE_RSP',
    'LLaMEA',
]
