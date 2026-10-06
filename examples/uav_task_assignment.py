"""
Multi-UAV Cooperative Task Assignment Example
==============================================

This example demonstrates how to use the SLIM-SACCCA framework
for multi-UAV cooperative task assignment optimization.

Scenario: Surveillance mission with 5 UAVs and 20 targets
Objectives: Minimize total mission time, balance workload, respect priorities

Author: SLIM-SACCCA Research Team
Date: 2025-12-05
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.path_helper import init_project_path, get_results_dir
init_project_path()

from uav import (
    UAV, UAVSwarm, TaskEnvironment, MultiUAVOptimizer,
    create_uav_scenario
)
from uav.task_environment import TaskType, TaskPriority


def run_basic_example():
    """Basic UAV task assignment example"""
    print("=" * 70)
    print("Multi-UAV Cooperative Task Assignment - Basic Example")
    print("=" * 70)
    
    # Create scenario
    print("\n1. Creating surveillance scenario...")
    swarm, env = create_uav_scenario(
        scenario_name="surveillance",
        num_uavs=5,
        num_targets=15,
        seed=42
    )
    
    print(f"   UAVs: {swarm.num_uavs}")
    print(f"   Targets: {len(env.targets)}")
    print(f"   Area: {env.area_size}")
    print(f"   Base position: {swarm.base_position}")
    
    # Create optimizer (CCCA baseline for quick demo)
    print("\n2. Creating optimizer (CCCA baseline)...")
    optimizer = MultiUAVOptimizer(
        swarm=swarm,
        environment=env,
        use_llm=False,
        use_rl=False
    )
    
    # Reduce iterations for quick demo
    optimizer.config['ccca']['max_iter'] = 100
    optimizer.config['ccca']['N_pop'] = 30
    
    # Run optimization
    print("\n3. Running optimization...")
    assignment, fitness, history = optimizer.optimize(verbose=True)
    
    # Simulate execution
    print("\n4. Simulating mission execution...")
    results = optimizer.simulate_execution(max_steps=500)
    
    print("\n" + "=" * 70)
    print("Mission Results:")
    print("=" * 70)
    print(f"   Completion rate: {results['completion_rate']:.2%}")
    print(f"   Total distance: {results['total_distance']:.2f} m")
    print(f"   Total energy: {results['total_energy']:.2f} units")
    print(f"   Simulation steps: {results['steps']}")
    print(f"   Collisions: {results['collisions']}")
    
    return optimizer, results


def run_comparison_example():
    """Compare different optimization modes"""
    print("\n" + "=" * 70)
    print("Multi-UAV Optimization - Algorithm Comparison")
    print("=" * 70)
    
    # Create scenario
    swarm, env = create_uav_scenario(
        scenario_name="search_and_rescue",
        num_uavs=5,
        num_targets=20,
        seed=123
    )
    
    results_comparison = {}
    
    # Test different configurations
    configs = [
        ("CCCA (Baseline)", False, False),
        ("RL-CCCA", False, True),
    ]
    
    for name, use_llm, use_rl in configs:
        print(f"\nTesting {name}...")
        
        # Reset environment
        env.reset()
        swarm.reset()
        
        optimizer = MultiUAVOptimizer(
            swarm=swarm,
            environment=env,
            use_llm=use_llm,
            use_rl=use_rl
        )
        
        # Quick test settings
        optimizer.config['ccca']['max_iter'] = 80
        optimizer.config['ccca']['N_pop'] = 25
        
        # Run optimization
        assignment, fitness, history = optimizer.optimize(verbose=False)
        
        # Simulate
        sim_results = optimizer.simulate_execution(max_steps=400)
        
        results_comparison[name] = {
            'fitness': fitness,
            'completion_rate': sim_results['completion_rate'],
            'total_distance': sim_results['total_distance'],
            'convergence': history.get('fitness_history', history.get('best_fitness', []))
        }
        
        print(f"   Fitness: {fitness:.6f}")
        print(f"   Completion: {sim_results['completion_rate']:.2%}")
    
    # Print comparison
    print("\n" + "=" * 70)
    print("Comparison Results:")
    print("=" * 70)
    print(f"{'Algorithm':<20} {'Fitness':>12} {'Completion':>12} {'Distance':>12}")
    print("-" * 60)
    for name, res in results_comparison.items():
        print(f"{name:<20} {res['fitness']:>12.6f} {res['completion_rate']:>11.2%} {res['total_distance']:>12.2f}")
    
    return results_comparison


def visualize_assignment(optimizer):
    """Visualize UAV assignment and trajectories"""
    print("\n" + "=" * 70)
    print("Generating Visualization...")
    print("=" * 70)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Task assignment
    ax1 = axes[0]
    env = optimizer.environment
    swarm = optimizer.swarm
    
    # Plot targets
    colors = plt.cm.Set1(np.linspace(0, 1, swarm.num_uavs))
    
    for target in env.targets:
        color = 'gray'
        if target.assigned_uav is not None:
            color = colors[target.assigned_uav]
        
        marker = 'o' if not target.is_completed else 'x'
        size = 50 + target.priority.value * 30
        
        ax1.scatter(target.position[0], target.position[1], 
                   c=[color], s=size, marker=marker, alpha=0.7)
    
    # Plot UAV base
    ax1.scatter(swarm.base_position[0], swarm.base_position[1], 
               c='black', s=200, marker='^', label='Base')
    
    # Plot obstacles
    for obs in env.obstacles:
        circle = plt.Circle((obs.position[0], obs.position[1]), 
                           obs.radius, color='red', alpha=0.3)
        ax1.add_patch(circle)
    
    ax1.set_xlim(0, env.area_size[0])
    ax1.set_ylim(0, env.area_size[1])
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('Task Assignment')
    ax1.legend()
    ax1.set_aspect('equal')
    
    # Plot 2: UAV trajectories
    ax2 = axes[1]
    
    for i, uav in enumerate(swarm.uavs):
        if len(uav.trajectory) > 1:
            traj = np.array(uav.trajectory)
            ax2.plot(traj[:, 0], traj[:, 1], 
                    c=colors[i], label=f'UAV {i}', linewidth=1.5, alpha=0.7)
            ax2.scatter(traj[-1, 0], traj[-1, 1], 
                       c=[colors[i]], s=100, marker='s')
    
    ax2.scatter(swarm.base_position[0], swarm.base_position[1], 
               c='black', s=200, marker='^', label='Base')
    
    ax2.set_xlim(0, env.area_size[0])
    ax2.set_ylim(0, env.area_size[1])
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('UAV Trajectories')
    ax2.legend(loc='upper right')
    ax2.set_aspect('equal')
    
    plt.tight_layout()
    
    # Save figure
    output_dir = get_results_dir() / 'uav_examples'
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / 'uav_task_assignment.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"   Visualization saved to: {save_path}")
    
    plt.close()
    
    return save_path


def main():
    """Main function"""
    print("\n" + "=" * 70)
    print("SLIM-SACCCA Framework - Multi-UAV Application Demo")
    print("=" * 70)
    
    # Run basic example
    optimizer, results = run_basic_example()
    
    # Visualize
    try:
        vis_path = visualize_assignment(optimizer)
    except Exception as e:
        print(f"   Visualization skipped: {e}")
    
    # Run comparison (optional)
    print("\n" + "-" * 70)
    response = input("Run algorithm comparison? (y/n): ")
    if response.lower() == 'y':
        run_comparison_example()
    
    print("\n" + "=" * 70)
    print("Demo completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
