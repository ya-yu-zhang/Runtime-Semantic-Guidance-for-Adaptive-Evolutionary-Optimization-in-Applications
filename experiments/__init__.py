"""
Experiment execution and analysis for SLIM-SACCCA.

Includes: benchmark runners, ablation studies, statistical analysis
(Wilcoxon, Friedman, Cohen's d), sensitivity analysis, and visualization.
"""

# Import key components for easy access
from .algorithm_registry import (
    STANDARD_ALGORITHMS,
    ALGORITHM_DESCRIPTIONS,
    get_algorithm_description,
    NIAPY_AVAILABLE,
    ALL_BASELINES_AVAILABLE
)
from .cross_domain_knowledge_transfer import CrossDomainTransferExperiment

# Note: We don't import everything to avoid unnecessary dependencies
# Users should import specific modules as needed

__all__ = [
    # Algorithm registry
    'STANDARD_ALGORITHMS',
    'ALGORITHM_DESCRIPTIONS',
    'get_algorithm_description',
    'NIAPY_AVAILABLE',
    'ALL_BASELINES_AVAILABLE',
    # Experiment suites
    'CrossDomainTransferExperiment',
]

DEFAULT_NUM_RUNS = 30
SIGNIFICANCE_LEVEL = 0.05
