"""
BioRender-Style Visualization for UAV Task Assignment
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import matplotlib.patches as mpatches
import json
from pathlib import Path

# BioRender color palette
COLORS = {
    'primary': '#4A90D9', 'secondary': '#50C878', 'accent': '#FF6B6B',
    'warning': '#FFB347', 'purple': '#9B59B6', 'navy': '#2C3E50',
    'bg': '#F8F9FA', 'grid': '#E0E0E0'
}
UAV_COLORS = ['#4A90D9', '#50C878', '#FF6B6B', '#FFB347', '#9B59B6', '#1ABC9C']


def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 12,
        'axes.facecolor': COLORS['bg'], 'axes.grid': True,
        'grid.alpha': 0.5, 'figure.dpi': 150, 'savefig.dpi': 300
    })


def plot_assignment(results_path, save_path):
    """BioRender-style task assignment"""
    setup_style()
    with open(results_path) as f:
        results = json.load(f)
    
    assignment = results['assignment']
    num_uavs, num_targets = results['num_uavs'], results['num_targets']
    
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_xlim(-50, 1050); ax.set_ylim(-50, 1050)
    ax.set_facecolor('#F0F7FF')
    
    np.random.seed(42)
    targets = np.random.rand(num_targets, 2) * 900 + 50
    uav_bases = np.array([[100 + i*180, 50] for i in range(num_uavs)])
    
    # Draw paths
    for uav_str, tasks in assignment.items():
        uav_id = int(uav_str)
        color = UAV_COLORS[uav_id % len(UAV_COLORS)]
        pos = uav_bases[uav_id].copy()
        for i, tid in enumerate(tasks):
            tpos = targets[tid]
            arrow = FancyArrowPatch(pos, tpos, connectionstyle="arc3,rad=0.1",
                arrowstyle="Simple,tail_width=2,head_width=8", color=color, alpha=0.6, lw=2)
            ax.add_patch(arrow)
            mid = (pos + tpos) / 2
            ax.annotate(f'{i+1}', mid, fontsize=8, color='white', ha='center', va='center',
                bbox=dict(boxstyle='circle,pad=0.2', fc=color, ec='white', lw=1.5), zorder=5)
            pos = tpos
    
    # Draw targets
    for i, p in enumerate(targets):
        ax.add_patch(Circle(p, 20, color='#FFD700', alpha=0.3))
        ax.add_patch(Circle(p, 15, color='#FF6B6B', ec='white', lw=2))
        ax.text(p[0], p[1], f'T{i}', fontsize=8, color='white', ha='center', va='center', fontweight='bold')
    
    # Draw UAVs
    for i, p in enumerate(uav_bases):
        color = UAV_COLORS[i % len(UAV_COLORS)]
        ax.add_patch(FancyBboxPatch((p[0]-30, p[1]-15), 60, 30,
            boxstyle="round,rounding_size=8", fc=color, ec='white', lw=2))
        ax.text(p[0], p[1], f'UAV{i}', fontsize=9, color='white', ha='center', va='center', fontweight='bold')
    
    ax.set_title('Multi-UAV Task Assignment\nSLIM-SACCCA Result', fontsize=16, fontweight='bold', color=COLORS['navy'])
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    
    # Metrics box
    text = f"Completion: {results['simulation']['completion_rate']*100:.0f}%\nFitness: {results['best_fitness']:.1f}"
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=10, va='top',
        bbox=dict(boxstyle='round', fc='white', ec=COLORS['primary'], lw=2))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_convergence(save_path, fitness_history):
    """BioRender-style convergence curve from real optimization data.

    Args:
        save_path: Output image path.
        fitness_history: List/array of best fitness values per iteration
                         (from an actual optimizer run).
    """
    setup_style()
    fitness = np.asarray(fitness_history, dtype=float)
    iters = np.arange(len(fitness))
    
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.fill_between(iters, fitness, fitness[-1], alpha=0.3, color=COLORS['primary'])
    ax.plot(iters, fitness, color=COLORS['primary'], lw=3, label='Best Fitness')
    
    # Glow effect
    ax.plot(iters, fitness, color=COLORS['primary'], lw=8, alpha=0.15)
    
    initial, final = fitness[0], fitness[-1]
    if initial != 0:
        improvement = (initial - final) / initial * 100
        ax.text(0.75, 0.85, f"Improvement\n{improvement:.1f}%", transform=ax.transAxes,
            fontsize=14, va='top', color='white', fontweight='bold',
            bbox=dict(boxstyle='round', fc=COLORS['secondary'], ec='white', lw=2))
    
    ax.set_title('Optimization Convergence', fontsize=16, fontweight='bold', color=COLORS['navy'])
    ax.set_xlabel('Iteration'); ax.set_ylabel('Fitness')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_workload(results_path, save_path):
    """BioRender-style workload chart"""
    setup_style()
    with open(results_path) as f:
        results = json.load(f)
    
    assignment = results['assignment']
    workloads = [len(assignment.get(str(i), [])) for i in range(results['num_uavs'])]
    labels = [f'UAV {i}' for i in range(len(workloads))]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, workloads, color=UAV_COLORS[:len(workloads)], ec='white', lw=2)
    
    for bar, w in zip(bars, workloads):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, str(w),
            ha='center', fontsize=14, fontweight='bold', color=COLORS['navy'])
    
    avg = np.mean(workloads)
    ax.axhline(avg, color=COLORS['accent'], ls='--', lw=2, label=f'Avg: {avg:.1f}')
    
    ax.set_title('UAV Workload Distribution', fontsize=16, fontweight='bold', color=COLORS['navy'])
    ax.set_ylabel('Tasks'); ax.legend()
    ax.set_ylim(0, max(workloads) + 1.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor='white')
    plt.close()
    print(f"[OK] Saved: {save_path}")


if __name__ == "__main__":
    import os
    os.makedirs('results/uav/biorender', exist_ok=True)
    
    results_file = 'results/uav/results.json'
    
    print("Generating BioRender-style visualizations...")
    plot_assignment(results_file, 'results/uav/biorender/task_assignment.png')
    with open(results_file) as f:
        res = json.load(f)
    if 'convergence_history' in res:
        plot_convergence('results/uav/biorender/convergence.png', res['convergence_history'])
    else:
        print("[SKIP] No convergence_history in results; skipping convergence plot.")
    plot_workload(results_file, 'results/uav/biorender/workload.png')
    print("Done!")
