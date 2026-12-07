"""
Visualization Utilities for SLIM-SACCCA

Primary visualization module. Provides plotting functions for convergence
curves, diversity evolution, parameter evolution, and algorithm comparisons.

Related modules:
    - utils/sci_visualization.py: SciPlotConfig (colors, fonts, styles)
    - utils/application_visualization.py: UAV/WSN-specific visualizers
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union

# Import scientific visualization config
try:
    from utils.sci_visualization import SciPlotConfig
    SciPlotConfig.setup()
    COLORS = SciPlotConfig.COLORS
    MAIN_ALG = SciPlotConfig.MAIN_ALGORITHM
except ImportError:
    # Fallback colors for all 11 algorithms
    COLORS = {
        'SLIM-SACCCA': '#D62728', 'RL-CCCA': '#FF7F0E', 'CCCA': '#2CA02C',
        'MadDE': '#1F77B4', 'LSHADE-RSP': '#9467BD', 'LLaMEA': '#8C564B',
        'LSHADE': '#E377C2', 'GWO': '#17BECF', 'WOA': '#E377C2',
        'DE': '#7F7F7F', 'PSO': '#BCBD22', 'GA': '#636363',
        'SHADE': '#8E44AD', 'L-SHADE': '#27AE60', 'CMA-ES': '#17BECF'
    }
    MAIN_ALG = 'SLIM-SACCCA'
    
    # Apply basic publication settings
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.titlesize': 13,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })


def plot_convergence(history: Dict, 
                    save_path: Optional[str] = None, 
                    show: bool = True,
                    title: str = "Convergence Curve") -> None:
    """
    Plot convergence curve showing fitness improvement over iterations.
    
    Args:
        history: Dictionary containing optimization history
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    
    # Extract fitness history
    fitness_key = 'fitness_history' if 'fitness_history' in history else 'fitness'
    if fitness_key in history:
        fitness = history[fitness_key]
        iterations = range(len(fitness))
        plt.plot(iterations, fitness, 'b-', linewidth=2, label='Best Fitness')
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Fitness Value', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()


def plot_diversity(history: Dict,
                  save_path: Optional[str] = None,
                  show: bool = True,
                  title: str = "Population Diversity") -> None:
    """
    Plot population diversity evolution over iterations.
    
    Args:
        history: Dictionary containing optimization history
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    
    # Support both 'diversity' and 'diversity_history' keys
    diversity_key = 'diversity_history' if 'diversity_history' in history else 'diversity'
    if diversity_key in history:
        diversity = history[diversity_key]
        iterations = range(len(diversity))
        plt.plot(iterations, diversity, 'g-', linewidth=2, label='Diversity')
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Diversity', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()


def plot_combined(history: Dict,
                 save_path: Optional[str] = None,
                 show: bool = True) -> None:
    """
    Plot combined visualization with convergence and diversity in subplots.
    
    Args:
        history: Dictionary containing optimization history
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    
    # Extract fitness history
    fitness_key = 'fitness_history' if 'fitness_history' in history else 'fitness'
    
    # Plot convergence
    if fitness_key in history:
        fitness = history[fitness_key]
        iterations = range(len(fitness))
        axes[0].plot(iterations, fitness, 'b-', linewidth=2, label='Best Fitness')
        axes[0].set_xlabel('Iteration', fontsize=12)
        axes[0].set_ylabel('Fitness Value', fontsize=12)
        axes[0].set_title('Convergence Curve', fontsize=14, fontweight='bold')
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=10)
    
    # Plot diversity (support both 'diversity' and 'diversity_history' keys)
    diversity_key = 'diversity_history' if 'diversity_history' in history else 'diversity'
    if diversity_key in history:
        diversity = history[diversity_key]
        iterations = range(len(diversity))
        axes[1].plot(iterations, diversity, 'g-', linewidth=2, label='Diversity')
        axes[1].set_xlabel('Iteration', fontsize=12)
        axes[1].set_ylabel('Diversity', fontsize=12)
        axes[1].set_title('Population Diversity', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()


def plot_comparison(histories: Dict[str, Dict],
                   save_path: Optional[str] = None,
                   show: bool = True,
                   title: str = "Algorithm Comparison") -> None:
    """
    Plot comparison of multiple algorithms.
    
    Args:
        histories: Dictionary mapping algorithm names to their histories
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
        title: Plot title
    """
    plt.figure(figsize=(12, 7))
    
    colors = ['b', 'r', 'g', 'orange', 'purple', 'brown', 'pink', 'gray']
    
    for idx, (algo_name, history) in enumerate(histories.items()):
        # Extract fitness history
        fitness_key = 'fitness_history' if 'fitness_history' in history else 'fitness'
        if fitness_key in history:
            fitness = history[fitness_key]
            iterations = range(len(fitness))
            color = colors[idx % len(colors)]
            plt.plot(iterations, fitness, color=color, linewidth=2, 
                    label=algo_name, alpha=0.8)
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Fitness Value (log scale)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10, loc='best')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()


def save_all_plots(history: Dict,
                  output_dir: Union[str, Path],
                  prefix: str = "") -> None:
    """
    Save all visualization plots to the output directory.
    
    Args:
        history: Dictionary containing optimization history
        output_dir: Directory to save plots
        prefix: Prefix for filenames
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save convergence plot
    plot_convergence(history, 
                    save_path=output_dir / f"{prefix}convergence.png",
                    show=False)
    
    # Save diversity plot
    plot_diversity(history,
                  save_path=output_dir / f"{prefix}diversity.png",
                  show=False)
    
    # Save combined plot
    plot_combined(history,
                 save_path=output_dir / f"{prefix}combined.png",
                 show=False)
    
    print(f"All plots saved to {output_dir}")


def plot_parameters(history: Dict,
                   param_name: str = "learning_rate",
                   save_path: Optional[str] = None,
                   show: bool = True) -> None:
    """
    Plot parameter evolution over iterations.
    
    Args:
        history: Dictionary containing optimization history
        param_name: Name of the parameter to plot
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
    """
    plt.figure(figsize=(10, 6))
    
    if param_name in history:
        param_values = history[param_name]
        iterations = range(len(param_values))
        plt.plot(iterations, param_values, 'r-', linewidth=2, label=param_name)
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel(f'{param_name} Value', fontsize=12)
        plt.title(f'{param_name} Evolution', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()


def plot_strategy_distribution(strategies: List[str],
                              save_path: Optional[str] = None,
                              show: bool = True,
                              title: str = "Strategy Distribution") -> None:
    """
    Plot distribution of strategies used during optimization.
    
    Args:
        strategies: List of strategy names used
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
        title: Plot title
    """
    from collections import Counter
    
    plt.figure(figsize=(10, 6))
    
    strategy_counts = Counter(strategies)
    labels = list(strategy_counts.keys())
    values = list(strategy_counts.values())
    
    plt.bar(range(len(labels)), values, color='steelblue', alpha=0.7)
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.xlabel('Strategy', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()


def plot_boxplot(all_results: Dict[str, np.ndarray],
                 save_path: Optional[str] = None,
                 show: bool = True,
                 title: str = "Algorithm Comparison - Box Plot",
                 log_scale: bool = True) -> None:
    """
    Box plot for comparing multiple algorithms (SCI paper standard).
    
    Args:
        all_results: Dictionary mapping algorithm names to result arrays
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
        title: Plot title
        log_scale: Whether to use log scale for y-axis
        
    Example:
        >>> results = {
        ...     'SLIM-SACCCA': np.array([1e-5, 2e-5, 1.5e-5]),
        ...     'PSO': np.array([1e-3, 2e-3, 1.5e-3]),
        ...     'DE': np.array([5e-4, 7e-4, 6e-4])
        ... }
        >>> plot_boxplot(results, save_path="boxplot.png")
    """
    plt.figure(figsize=(12, 7))
    
    # Prepare data
    data = [results for results in all_results.values()]
    labels = list(all_results.keys())
    
    # Create box plot
    bp = plt.boxplot(data, labels=labels, patch_artist=True,
                     showmeans=True, meanline=True)
    
    # Color boxes
    colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral', 
              'lightpink', 'lightsalmon', 'lightsteelblue', 'lightgray']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Styling
    plt.ylabel('Fitness Value', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    
    if log_scale:
        plt.yscale('log')
        plt.ylabel('Fitness Value (log scale)', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()


def plot_heatmap(correlation_matrix: np.ndarray,
                 labels: List[str],
                 save_path: Optional[str] = None,
                 show: bool = True,
                 title: str = "Algorithm Performance Correlation",
                 cmap: str = 'coolwarm') -> None:
    """
    Heatmap for visualizing algorithm correlations or performance matrices.
    
    Args:
        correlation_matrix: N x N matrix (correlation, performance, etc.)
        labels: Algorithm or function names
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
        title: Plot title
        cmap: Colormap name
        
    Example:
        >>> # Correlation matrix
        >>> corr = np.array([[1.0, 0.8, 0.3],
        ...                  [0.8, 1.0, 0.4],
        ...                  [0.3, 0.4, 1.0]])
        >>> labels = ['Alg1', 'Alg2', 'Alg3']
        >>> plot_heatmap(corr, labels, save_path="heatmap.png")
    """
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    im = plt.imshow(correlation_matrix, cmap=cmap, aspect='auto', 
                    interpolation='nearest')
    
    # Add colorbar
    cbar = plt.colorbar(im)
    cbar.set_label('Correlation', rotation=270, labelpad=20, fontsize=12)
    
    # Set ticks and labels
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.yticks(range(len(labels)), labels)
    
    # Add values to cells
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = plt.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=10)
    
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()


def plot_radar(performance_data: Dict[str, List[float]],
               categories: List[str],
               save_path: Optional[str] = None,
               show: bool = True,
               title: str = "Multi-Dimensional Performance Comparison") -> None:
    """
    Radar chart for multi-dimensional algorithm performance comparison.
    
    Args:
        performance_data: Dictionary mapping algorithm names to performance scores
                         Each score list should have same length as categories
        categories: List of performance categories (dimensions)
        save_path: Path to save the plot (if provided)
        show: Whether to display the plot
        title: Plot title
        
    Example:
        >>> perf_data = {
        ...     'SLIM-SACCCA': [0.9, 0.8, 0.95, 0.85, 0.9],
        ...     'PSO': [0.7, 0.6, 0.65, 0.7, 0.6],
        ...     'DE': [0.75, 0.7, 0.7, 0.75, 0.7]
        ... }
        >>> categories = ['Accuracy', 'Speed', 'Robustness', 'Scalability', 'Efficiency']
        >>> plot_radar(perf_data, categories, save_path="radar.png")
    """
    from math import pi
    
    # Number of variables
    num_vars = len(categories)
    
    # Compute angle for each axis
    angles = [n / float(num_vars) * 2 * pi for n in range(num_vars)]
    angles += angles[:1]  # Complete the circle
    
    # Initialize plot
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # Colors
    colors = ['b', 'r', 'g', 'orange', 'purple', 'brown', 'pink']
    
    # Plot each algorithm
    for idx, (algo_name, values) in enumerate(performance_data.items()):
        values_plot = values + values[:1]  # Complete the circle
        color = colors[idx % len(colors)]
        ax.plot(angles, values_plot, 'o-', linewidth=2, label=algo_name, color=color)
        ax.fill(angles, values_plot, alpha=0.15, color=color)
    
    # Fix axis to go in the right order and start at 12 o'clock
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    
    # Draw axis lines for each angle and label
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    
    # Set y-axis limits
    ax.set_ylim(0, 1)
    
    # Add legend
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    
    plt.title(title, size=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    if show:
        plt.show()
    else:
        plt.close()
