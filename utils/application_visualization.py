"""
Application-Specific Visualization for UAV and WSN
===================================================
Professional visualization for SCI top-tier journal publication.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from typing import Dict, List, Tuple, Optional
from pathlib import Path

# Publication quality settings
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11, 'axes.titlesize': 13,
    'figure.dpi': 150, 'savefig.dpi': 300,
    'axes.spines.top': False, 'axes.spines.right': False,
})

# Color schemes
ALGORITHM_COLORS = {
    'SLIM-SACCCA': '#D62728', 'RL-CCCA': '#FF7F0E', 'CCCA': '#2CA02C',
    'MadDE': '#1F77B4', 'LSHADE-RSP': '#9467BD', 'LLaMEA': '#7F7F7F',
    'PSO': '#BCBD22', 'GA': '#636363', 'GWO': '#17BECF',
}

UAV_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']


class UAVVisualizer:
    """Professional visualizer for Multi-UAV Task Assignment."""
    
    def __init__(self, figsize=(12, 10)):
        self.figsize = figsize
    
    def plot_task_assignment(self, assignment, uav_positions, target_positions,
                            area_size=(1000, 1000), save_path=None, show=True,
                            title="Multi-UAV Task Assignment"):
        """Plot task assignment with UAV-target connections."""
        fig, ax = plt.subplots(figsize=self.figsize)
        ax.set_xlim(-50, area_size[0] + 50)
        ax.set_ylim(-50, area_size[1] + 50)
        ax.set_aspect('equal')
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_title(title, fontweight='bold')
        
        # Plot targets
        for i, pos in enumerate(target_positions):
            ax.scatter(pos[0], pos[1], c='#FF7F0E', s=100, marker='s',
                      edgecolors='black', linewidths=1.5, zorder=5)
            ax.annotate(f'T{i}', (pos[0]+15, pos[1]+15), fontsize=8)
        
        # Plot UAVs and paths
        for uav_id, targets in assignment.items():
            if uav_id >= len(uav_positions): continue
            color = UAV_COLORS[uav_id % len(UAV_COLORS)]
            uav_pos = uav_positions[uav_id]
            
            ax.scatter(uav_pos[0], uav_pos[1], c=color, s=200, marker='^',
                      edgecolors='black', linewidths=2, zorder=10, label=f'UAV {uav_id}')
            
            if targets:
                path_x, path_y = [uav_pos[0]], [uav_pos[1]]
                for tid in targets:
                    if tid < len(target_positions):
                        path_x.append(target_positions[tid][0])
                        path_y.append(target_positions[tid][1])
                ax.plot(path_x, path_y, color=color, linewidth=2, linestyle='--', alpha=0.7)
        
        ax.legend(loc='upper right', fontsize=9)
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig

    def plot_gantt_chart(self, assignment, task_times, save_path=None, show=True,
                        title="Task Scheduling Gantt Chart"):
        """Plot Gantt chart for task scheduling."""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for uav_id, targets in assignment.items():
            color = UAV_COLORS[uav_id % len(UAV_COLORS)]
            for tid in targets:
                if tid in task_times:
                    start, duration = task_times[tid]
                    ax.barh(uav_id, duration, left=start, height=0.6,
                           color=color, edgecolor='black', linewidth=1)
                    ax.text(start + duration/2, uav_id, f'T{tid}',
                           ha='center', va='center', fontsize=9, fontweight='bold', color='white')
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('UAV')
        ax.set_title(title, fontweight='bold')
        ax.set_yticks(list(assignment.keys()))
        ax.set_yticklabels([f'UAV {i}' for i in assignment.keys()])
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig

    def plot_workload_balance(self, assignment, save_path=None, show=True,
                             title="UAV Workload Distribution"):
        """Plot workload balance across UAVs."""
        fig, ax = plt.subplots(figsize=(10, 6))
        uav_ids = list(assignment.keys())
        task_counts = [len(assignment[uid]) for uid in uav_ids]
        colors = [UAV_COLORS[uid % len(UAV_COLORS)] for uid in uav_ids]
        
        ax.bar(range(len(uav_ids)), task_counts, color=colors, edgecolor='black')
        ax.axhline(np.mean(task_counts), color='red', linestyle='--', label=f'Mean: {np.mean(task_counts):.1f}')
        ax.set_xlabel('UAV ID')
        ax.set_ylabel('Number of Tasks')
        ax.set_title(title, fontweight='bold')
        ax.set_xticks(range(len(uav_ids)))
        ax.legend()
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig


class WSNVisualizer:
    """Professional visualizer for WSN Deployment."""
    
    def __init__(self, figsize=(12, 10)):
        self.figsize = figsize
    
    def plot_energy_heatmap(self, node_positions, energy_levels, area_size=(1000, 1000),
                           save_path=None, show=True, title="Node Energy Distribution"):
        """Plot energy consumption heatmap."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        scatter = ax.scatter(node_positions[:, 0], node_positions[:, 1],
                            c=energy_levels, cmap='RdYlGn', s=150,
                            edgecolors='black', linewidths=1, vmin=0, vmax=1)
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Energy Level (%)', rotation=270, labelpad=20)
        ax.set_xlim(0, area_size[0])
        ax.set_ylim(0, area_size[1])
        ax.set_aspect('equal')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(title, fontweight='bold')
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig

    def plot_coverage_evolution(self, coverage_history, connectivity_history=None,
                               save_path=None, show=True, title="Network Performance Evolution"):
        """Plot coverage and connectivity evolution over time."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        steps = range(len(coverage_history))
        ax.plot(steps, coverage_history, 'b-', linewidth=2, label='Coverage', marker='o', markevery=max(1, len(steps)//10))
        
        if connectivity_history:
            ax.plot(steps, connectivity_history, 'g--', linewidth=2, label='Connectivity', marker='s', markevery=max(1, len(steps)//10))
        
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Rate (%)')
        ax.set_title(title, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig

    def plot_network_topology(self, node_positions, adjacency_matrix, base_station_pos,
                             save_path=None, show=True, title="Network Topology"):
        """Plot network topology with connections."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot connections
        n = len(node_positions)
        for i in range(n):
            for j in range(i+1, n):
                if adjacency_matrix[i, j] > 0:
                    ax.plot([node_positions[i, 0], node_positions[j, 0]],
                           [node_positions[i, 1], node_positions[j, 1]],
                           'b-', alpha=0.3, linewidth=0.8)
        
        # Plot nodes
        ax.scatter(node_positions[:, 0], node_positions[:, 1], c='green', s=100,
                  marker='^', edgecolors='black', linewidths=1, zorder=5, label='Sensor Nodes')
        
        # Plot base station
        ax.scatter([base_station_pos[0]], [base_station_pos[1]], c='gold', s=300,
                  marker='*', edgecolors='black', linewidths=2, zorder=10, label='Base Station')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(title, fontweight='bold')
        ax.set_aspect('equal')
        ax.legend()
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig


class AlgorithmComparisonVisualizer:
    """Visualizer for algorithm comparison (SCI standard)."""
    
    @staticmethod
    def plot_convergence_comparison(histories: Dict[str, List], save_path=None, show=True,
                                   title="Convergence Comparison", log_scale=True):
        """Plot convergence curves for multiple algorithms."""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        for algo_name, history in histories.items():
            color = ALGORITHM_COLORS.get(algo_name, '#7F7F7F')
            lw = 3 if algo_name == 'SLIM-SACCCA' else 1.5
            ax.plot(history, color=color, linewidth=lw, label=algo_name, alpha=0.9)
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Fitness Value' + (' (log)' if log_scale else ''))
        ax.set_title(title, fontweight='bold')
        if log_scale: ax.set_yscale('log')
        ax.legend(loc='upper right', ncol=2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig

    @staticmethod
    def plot_boxplot_comparison(results: Dict[str, np.ndarray], save_path=None, show=True,
                               title="Statistical Comparison", log_scale=True):
        """Box plot with statistical annotations."""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        data = list(results.values())
        labels = list(results.keys())
        colors = [ALGORITHM_COLORS.get(l, '#7F7F7F') for l in labels]
        
        bp = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        
        ax.set_ylabel('Fitness Value' + (' (log)' if log_scale else ''))
        ax.set_title(title, fontweight='bold')
        if log_scale: ax.set_yscale('log')
        plt.xticks(rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig

    @staticmethod
    def plot_radar_chart(metrics: Dict[str, Dict[str, float]], categories: List[str],
                        save_path=None, show=True, title="Multi-Dimensional Comparison"):
        """Radar chart for multi-objective comparison."""
        from math import pi
        
        n = len(categories)
        angles = [i / n * 2 * pi for i in range(n)]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        for algo, values in metrics.items():
            vals = [values.get(c, 0) for c in categories] + [values.get(categories[0], 0)]
            color = ALGORITHM_COLORS.get(algo, '#7F7F7F')
            lw = 3 if algo == 'SLIM-SACCCA' else 1.5
            ax.plot(angles, vals, 'o-', linewidth=lw, label=algo, color=color)
            ax.fill(angles, vals, alpha=0.1, color=color)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        plt.title(title, fontweight='bold', pad=20)
        plt.tight_layout()
        if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show: plt.show()
        else: plt.close()
        return fig


# Convenience functions
def plot_uav_results(optimizer_results: Dict, save_dir: str = 'results/uav'):
    """Generate all UAV visualizations from optimizer results."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    vis = UAVVisualizer()
    
    if 'assignment' in optimizer_results:
        vis.plot_task_assignment(
            optimizer_results['assignment'],
            optimizer_results.get('uav_positions', np.zeros((5, 3))),
            optimizer_results.get('target_positions', np.zeros((20, 3))),
            save_path=f'{save_dir}/task_assignment.png', show=False)
    
    if 'task_times' in optimizer_results:
        vis.plot_gantt_chart(
            optimizer_results['assignment'],
            optimizer_results['task_times'],
            save_path=f'{save_dir}/gantt_chart.png', show=False)
    
    print(f"UAV visualizations saved to {save_dir}/")


def plot_wsn_results(optimizer_results: Dict, save_dir: str = 'results/wsn'):
    """Generate all WSN visualizations from optimizer results."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    vis = WSNVisualizer()
    
    if 'node_positions' in optimizer_results and 'energy_levels' in optimizer_results:
        vis.plot_energy_heatmap(
            optimizer_results['node_positions'],
            optimizer_results['energy_levels'],
            save_path=f'{save_dir}/energy_heatmap.png', show=False)
    
    if 'coverage_history' in optimizer_results:
        vis.plot_coverage_evolution(
            optimizer_results['coverage_history'],
            optimizer_results.get('connectivity_history'),
            save_path=f'{save_dir}/coverage_evolution.png', show=False)
    
    print(f"WSN visualizations saved to {save_dir}/")
