"""
Scientific Visualization Module for SLIM-SACCCA
Publication-quality visualizations following IEEE/Springer standards.
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple


class SciPlotConfig:
    """Scientific visualization configuration"""
    FIG_DPI = 300
    FONT_SIZE = 12
    TITLE_SIZE = 14
    
    # Colorblind-friendly palette for ALL 11 algorithms
    COLORS = {
        # Our methods (warm colors)
        'SLIM-SACCCA': '#D62728',     # Red (main algorithm)
        'SLIM-SACCCA': '#D62728',     # Alias for backward compatibility
        'RL-CCCA': '#FF7F0E',         # Orange
        'CCCA': '#2CA02C',            # Green
        
        # SOTA algorithms (cool colors)
        'MadDE': '#1F77B4',             # Blue
        'LSHADE-RSP': '#9467BD',        # Purple
        'LLaMEA': '#8C564B',              # Brown
        'LSHADE': '#E377C2',            # Pink (NiaPy L-SHADE)
        
        # Modern algorithms
        'CMA-ES': '#17BECF',          # Cyan
        
        # Traditional algorithms (neutral colors)
        'DE': '#7F7F7F',              # Gray
        'PSO': '#BCBD22',             # Olive
        'GA': '#636363',              # Dark Gray
        'GWO': '#17BECF',             # Cyan
        'WOA': '#E377C2',             # Pink
        'SHADE': '#8E44AD',           # Deep Purple
        'L-SHADE': '#27AE60',         # Deep Green
    }
    
    MAIN_ALGORITHM = 'SLIM-SACCCA'
    
    @classmethod
    def setup(cls):
        plt.rcParams.update({
            'font.family': 'serif',
            'font.size': cls.FONT_SIZE,
            'axes.titlesize': cls.TITLE_SIZE,
            'figure.dpi': cls.FIG_DPI,
            'savefig.dpi': cls.FIG_DPI,
            'axes.spines.top': False,
            'axes.spines.right': False,
        })
    
    @classmethod
    def get_color(cls, alg: str) -> str:
        return cls.COLORS.get(alg, '#888888')


SciPlotConfig.setup()


def safe_log_values(values: np.ndarray) -> np.ndarray:
    """Safely convert values for log scale"""
    values = np.asarray(values)
    return np.clip(np.where(
        (values <= 0) | np.isinf(values) | np.isnan(values),
        1e-15, values
    ), 1e-15, 1e15)


def save_figure(fig, path: Union[str, Path], formats=['pdf', 'png']):
    """Save figure in multiple formats"""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(path.with_suffix(f'.{fmt}'), format=fmt, 
                   dpi=SciPlotConfig.FIG_DPI, bbox_inches='tight')


def plot_convergence(data: Dict[str, Dict], save_path=None, title="Convergence") -> plt.Figure:
    """Plot convergence curves with std bands"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Main algorithm first
    algs = sorted(data.keys(), key=lambda x: 0 if x == SciPlotConfig.MAIN_ALGORITHM else 1)
    
    for alg in algs:
        alg_data = data[alg]
        mean = np.array(alg_data.get('mean', alg_data))
        std = np.array(alg_data.get('std', np.zeros_like(mean)))
        
        mean_safe = safe_log_values(mean)
        x = np.arange(len(mean_safe))
        
        is_main = alg == SciPlotConfig.MAIN_ALGORITHM
        lw = 3.0 if is_main else 1.8
        
        ax.semilogy(x, mean_safe, label=alg, color=SciPlotConfig.get_color(alg),
                   linewidth=lw, zorder=10 if is_main else 5)
        
        if np.any(std > 0):
            ax.fill_between(x, safe_log_values(mean - std), mean + std,
                           color=SciPlotConfig.get_color(alg), alpha=0.15)
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Fitness (log scale)')
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_boxplot(data: Dict[str, np.ndarray], save_path=None, 
                title="Comparison", log_scale=True) -> plt.Figure:
    """Box plot comparison"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    algs = sorted(data.keys(), key=lambda x: 0 if x == SciPlotConfig.MAIN_ALGORITHM else 1)
    plot_data = [safe_log_values(data[a]) if log_scale else data[a] for a in algs]
    
    bp = ax.boxplot(plot_data, labels=algs, patch_artist=True, showmeans=True)
    
    for patch, alg in zip(bp['boxes'], algs):
        patch.set_facecolor(SciPlotConfig.get_color(alg))
        patch.set_alpha(0.7)
        if alg == SciPlotConfig.MAIN_ALGORITHM:
            patch.set_edgecolor('#8B0000')
            patch.set_linewidth(2.5)
    
    for m in bp['medians']:
        m.set_color('black')
        m.set_linewidth(1.5)
    
    if log_scale:
        ax.set_yscale('log')
    ax.set_ylabel('Fitness' + (' (log)' if log_scale else ''))
    ax.set_title(title, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_heatmap(matrix: np.ndarray, algorithms: List[str], functions: List[str],
                save_path=None, title="Heatmap", normalize=True) -> plt.Figure:
    """Performance heatmap"""
    n_algs, n_funcs = matrix.shape
    fig, ax = plt.subplots(figsize=(max(10, n_funcs*0.6), max(6, n_algs*0.5)))
    
    mat = np.copy(matrix)
    mat[~np.isfinite(mat)] = np.nanmax(mat[np.isfinite(mat)])
    
    if normalize:
        for j in range(n_funcs):
            col = mat[:, j]
            if col.max() > col.min():
                mat[:, j] = (col - col.min()) / (col.max() - col.min())
            else:
                mat[:, j] = 0
        vmin, vmax = 0, 1
    else:
        mat = np.log10(mat + 1e-10)
        vmin, vmax = None, None
    
    im = ax.imshow(mat, aspect='auto', cmap='RdYlGn_r', vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(n_funcs))
    ax.set_yticks(np.arange(n_algs))
    ax.set_xticklabels(functions, fontsize=9)
    ax.set_yticklabels(algorithms, fontsize=10)
    
    # Highlight main algorithm
    if SciPlotConfig.MAIN_ALGORITHM in algorithms:
        idx = algorithms.index(SciPlotConfig.MAIN_ALGORITHM)
        ax.axhline(y=idx-0.5, color='red', linewidth=2.5)
        ax.axhline(y=idx+0.5, color='red', linewidth=2.5)
    
    ax.set_xlabel('Function')
    ax.set_ylabel('Algorithm')
    ax.set_title(title, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_ranking(rankings: Dict[str, float], save_path=None, 
                title="Algorithm Ranking") -> plt.Figure:
    """Ranking bar chart"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    sorted_algs = sorted(rankings.keys(), key=lambda x: rankings[x])
    values = [rankings[a] for a in sorted_algs]
    colors = [SciPlotConfig.get_color(a) for a in sorted_algs]
    
    bars = ax.bar(range(len(sorted_algs)), values, color=colors, edgecolor='black')
    
    for bar, alg in zip(bars, sorted_algs):
        if alg == SciPlotConfig.MAIN_ALGORITHM:
            bar.set_edgecolor('#8B0000')
            bar.set_linewidth(2.5)
        
        # Add value label
        ax.annotate(f'{bar.get_height():.2f}',
                   xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                   xytext=(0, 3), textcoords='offset points',
                   ha='center', fontsize=10,
                   fontweight='bold' if alg == SciPlotConfig.MAIN_ALGORITHM else 'normal')
    
    ax.set_xticks(range(len(sorted_algs)))
    ax.set_xticklabels(sorted_algs, rotation=45, ha='right', fontweight='bold')
    ax.set_ylabel('Average Ranking')
    ax.set_title(title, fontweight='bold')
    ax.axhline(y=1, color='green', linestyle='--', alpha=0.7, label='Best')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_figure(fig, save_path)
    return fig
