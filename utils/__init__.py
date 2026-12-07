"""
Utility Functions Module - SLIM-SACCCA Framework
"""

# Core imports (always available)
from .benchmark_functions import get_function, BenchmarkFunction, list_available_functions
from .metrics import (
    compute_diversity, calculate_diversity, compute_similarity,
    statistical_comparison, compute_convergence_rate,
    compute_effect_size, compute_success_rate, compute_relative_error
)
from .path_helper import (
    get_project_root, init_project_path, get_config_path,
    get_results_dir, get_logs_dir, ensure_dir
)
from .safe_print import setup_utf8_output, safe_print, sanitize_unicode

# Optional imports (may fail due to missing deps)
try:
    from .visualization import (
        plot_convergence, plot_diversity, plot_combined,
        plot_comparison, save_all_plots, plot_parameters,
        plot_boxplot, plot_heatmap, plot_radar
    )
except ImportError:
    pass

try:
    from .application_visualization import (
        UAVVisualizer, WSNVisualizer, AlgorithmComparisonVisualizer,
        plot_uav_results, plot_wsn_results
    )
except ImportError:
    pass

try:
    from .logger import setup_logger, get_logger, LoggerContext, PerformanceLogger
except ImportError:
    pass

try:
    from .config_validator import ConfigValidator, validate_all_configs
except ImportError:
    pass

try:
    from .statistical_tests import *
except (ImportError, Exception):
    pass

try:
    from .statistical_analysis import *
except (ImportError, Exception):
    pass

