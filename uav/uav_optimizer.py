"""
Multi-UAV Cooperative Task Assignment Optimizer
================================================

SLIM-SACCCA based optimizer for multi-UAV task assignment problems.
"""

import numpy as np
from typing import Dict, List, Tuple, Callable, Optional
from pathlib import Path
import time

from core.integration import LLMRLCCCAOptimizer
from core.ccca_base import CCCABase
from core.application_diagnosis import UAVDiagnosis

try:
    from .uav_model import UAVSwarm
    from .task_environment import TaskEnvironment, Target, TaskPriority
except ImportError:
    from uav_model import UAVSwarm
    from task_environment import TaskEnvironment, Target, TaskPriority


class UAVTaskAssignmentProblem:
    """
    Formulates the multi-UAV task assignment as an optimization problem.
    
    Decision Variables:
        - Assignment matrix: which UAV handles which tasks
        - Task sequence: order of tasks for each UAV
    
    Objectives:
        - Minimize total mission time (makespan)
        - Maximize task coverage
        - Balance workload across UAVs
        - Respect deadlines and priorities
    
    Constraints:
        - UAV battery/range limits
        - Collision avoidance
        - Task precedence (if any)
    """
    
    def __init__(
        self,
        swarm: UAVSwarm,
        environment: TaskEnvironment,
        weights: Dict[str, float] = None
    ):
        self.swarm = swarm
        self.environment = environment
        
        # Objective weights with theoretical justification
        # Based on Analytic Hierarchy Process (AHP) analysis for UAV task assignment
        # Reference: Saaty, T.L. (1980). The Analytic Hierarchy Process
        # 
        # Priority analysis:
        # 1. Mission completion (coverage + priority): Most critical for success
        # 2. Efficiency (distance + makespan): Resource utilization
        # 3. Fairness (balance): System sustainability
        #
        # AHP pairwise comparison yields these normalized weights:
        self.weights = weights or {
            'distance': 0.25,      # Total travel cost (efficiency)
            'makespan': 0.25,      # Mission completion time (efficiency)  
            'balance': 0.15,       # Workload fairness (sustainability)
            'priority': 0.20,      # Task priority satisfaction (mission success)
            'coverage': 0.15       # Task completion rate (mission success)
        }
        
        # Validate weights sum to 1
        weight_sum = sum(self.weights.values())
        if abs(weight_sum - 1.0) > 0.01:
            # Normalize weights
            self.weights = {k: v/weight_sum for k, v in self.weights.items()}
        
        # Problem dimensions
        self.num_uavs = swarm.num_uavs
        self.num_targets = len(environment.targets)
        
        # Encoding: each target assigned to a UAV (0 to num_uavs-1)
        # Plus sequence info encoded in continuous values
        self.dim = self.num_targets * 2  # assignment + sequence priority
        
        # Bounds
        self.bounds = (0.0, 1.0)
        
        # Function name for LLM analysis
        self.name = "Multi-UAV Task Assignment"
        
    def decode_solution(self, x: np.ndarray) -> Dict[int, List[int]]:
        """
        Decode continuous solution vector to task assignment
        
        Args:
            x: Solution vector of length num_targets * 2
            
        Returns:
            Dict mapping uav_id to ordered list of target_ids
        """
        assignment = {i: [] for i in range(self.num_uavs)}
        
        # First half: UAV assignments
        # Second half: sequence priorities
        assignments = x[:self.num_targets]
        priorities = x[self.num_targets:]
        
        # Assign each target to a UAV
        target_uav_priority = []
        for i in range(self.num_targets):
            uav_id = int(assignments[i] * self.num_uavs) % self.num_uavs
            seq_priority = priorities[i]
            target_uav_priority.append((i, uav_id, seq_priority))
        
        # Group by UAV and sort by sequence priority
        for target_id, uav_id, seq_priority in target_uav_priority:
            assignment[uav_id].append((target_id, seq_priority))
        
        # Sort each UAV's tasks by sequence priority
        for uav_id in assignment:
            assignment[uav_id].sort(key=lambda x: x[1])
            assignment[uav_id] = [t[0] for t in assignment[uav_id]]
        
        return assignment
    
    def evaluate(self, x: np.ndarray) -> float:
        """
        Evaluate fitness of a solution
        
        Args:
            x: Solution vector
            
        Returns:
            Fitness value (lower is better)
        """
        assignment = self.decode_solution(x)
        
        # Get current UAV positions
        uav_positions = np.array([uav.position for uav in self.swarm.uavs])
        
        # Evaluate using environment
        metrics = self.environment.evaluate_assignment(assignment, uav_positions)
        
        # Calculate penalty for infeasible solutions
        penalty = 0.0
        
        # Check battery constraints
        for uav_id, target_ids in assignment.items():
            if not target_ids:
                continue
            
            uav = self.swarm.uavs[uav_id]
            total_distance = 0.0
            current_pos = uav.position.copy()
            
            for target_id in target_ids:
                target = self.environment.get_target_by_id(target_id)
                if target:
                    total_distance += np.linalg.norm(target.position - current_pos)
                    current_pos = target.position.copy()
            
            # Return to base
            total_distance += np.linalg.norm(current_pos - self.swarm.base_position)
            
            # Check if UAV can complete assigned tasks
            energy_needed = uav.energy_consumption_rate * total_distance
            if energy_needed > uav.battery:
                penalty += (energy_needed - uav.battery) * 10
        
        # Normalize metrics
        max_possible_distance = np.sqrt(
            self.environment.area_size[0]**2 + 
            self.environment.area_size[1]**2
        ) * self.num_targets
        
        fitness = (
            self.weights['distance'] * (metrics['total_distance'] / max_possible_distance) +
            self.weights['makespan'] * (metrics['max_distance'] / max_possible_distance) +
            self.weights['balance'] * (1.0 - metrics['workload_balance']) +
            self.weights['priority'] * (1.0 - metrics['priority_score'] / (8 * self.num_targets)) +
            self.weights['coverage'] * (1.0 - metrics['coverage_rate']) +
            penalty
        )
        
        return fitness
    
    def get_problem_description(self) -> str:
        """Get problem description for LLM"""
        return f"""
Multi-UAV Cooperative Task Assignment Problem:
- Number of UAVs: {self.num_uavs}
- Number of targets: {self.num_targets}
- Area size: {self.environment.area_size}
- Objectives: Minimize total distance, balance workload, respect priorities
- Constraints: Battery limits, collision avoidance

Current state:
- Pending tasks: {len(self.environment.get_pending_targets())}
- Active UAVs: {len(self.swarm.get_active_uavs())}
- Critical tasks: {sum(1 for t in self.environment.targets if t.priority == TaskPriority.CRITICAL and not t.is_completed)}
"""


class MultiUAVOptimizer:
    """
    SLIM-SACCCA Optimizer for Multi-UAV Task Assignment
    
    Integrates the SLIM-SACCCA framework with the UAV task assignment problem.
    """
    
    def __init__(
        self,
        swarm: UAVSwarm,
        environment: TaskEnvironment,
        config: Dict = None,
        use_llm: bool = True,
        use_rl: bool = True
    ):
        self.swarm = swarm
        self.environment = environment
        self.use_llm = use_llm
        self.use_rl = use_rl
        
        # Create problem formulation
        self.problem = UAVTaskAssignmentProblem(swarm, environment)
        
        # Default config
        self.config = config or self._get_default_config()
        
        # Configure LLM and RL settings
        self.config['llm']['enabled'] = use_llm
        self.config['rl']['enabled'] = use_rl
        
        # Results
        self.best_assignment = None
        self.best_fitness = float('inf')
        self.history = {}
        
        # Application-specific diagnosis module
        self.uav_diagnosis = UAVDiagnosis(
            num_uavs=swarm.num_uavs,
            num_targets=len(environment.targets)
        )
        
    def _get_default_config(self) -> Dict:
        """Get default configuration with optimal settings"""
        return {
            'ccca': {
                'N_pop': 50,
                'max_iter': 500,
                'k_help': 15,
                'S_threshold': 8,
                'R_helpers': 4,
                'sigma': 0.4,
                'eta': 0.8,
                'theta': 0.6,
                'z_elimination': 8,
                'omega_range': [0.1, 0.9]  # Paper specification
            },
            'llm': {
                'enabled': False,
                'model': 'openai/gpt-4o-mini',  # OpenRouter format
                'temperature': 0.7,
                'max_tokens': 1000,
                # OpenRouter config (read from env)
                'base_url': None,  # Will use OPENAI_BASE_URL from .env
                # Hybrid smart diagnosis mode
                'smart_diagnosis': True,
                'diagnosis_interval': 50,
                'strategy_interval': 100,
                'stagnation_threshold': 15,
                'diversity_threshold': 0.1,
                'max_diagnosis_calls': 50,  # Maximum diagnosis triggers per run
                'min_diagnosis_interval': 30,
                'max_retries': 3,
                'timeout': 30,
                'fallback_enabled': True
            },
            'rl': {
                'enabled': True,
                'ppo': {
                    'learning_rate': 0.0003,
                    'epochs': 10,
                    'clip_epsilon': 0.2,
                    'gamma': 0.99,
                    'entropy_coef': 0.01
                },
                'actor_critic': {
                    'actor_lr': 0.0001,
                    'critic_lr': 0.001,
                    'tau': 0.005,
                    'hidden_dim': 128,
                    'gamma': 0.99
                },
                'ma_dqn': {
                    'lr': 0.001,
                    'gamma': 0.99,
                    'epsilon': 0.1,
                    'hidden_dim': 128,
                    'buffer_size': 10000
                }
            },
            # Enable all 8 innovations
            'enable_knowledge_graph': True,
            'enable_distillation': True,
            'enable_landscape_analysis': True,
            'enable_multi_strategy': True,
            'enable_performance_prediction': True,
            'enable_contrastive_learning': True,
            'enable_adaptive_prompt': True,
            'enable_meta_learning': True,
            'performance': {
                'cache_fitness': True
            }
        }
    
    def optimize(self, verbose: bool = True) -> Tuple[Dict[int, List[int]], float, Dict]:
        """
        Run optimization to find best task assignment
        
        Args:
            verbose: Print progress
            
        Returns:
            best_assignment: Dict mapping UAV IDs to task lists
            best_fitness: Best fitness value
            history: Optimization history
        """
        if verbose:
            print("\n" + "=" * 60)
            print("Multi-UAV Task Assignment Optimization")
            print("=" * 60)
            print(f"UAVs: {self.swarm.num_uavs}")
            print(f"Targets: {len(self.environment.targets)}")
            print(f"LLM enabled: {self.use_llm}")
            print(f"RL enabled: {self.use_rl}")
            print("=" * 60)
        
        start_time = time.time()
        
        # Create optimizer based on settings
        if self.use_llm or self.use_rl:
            optimizer = LLMRLCCCAOptimizer(
                objective_func=self.problem.evaluate,
                dim=self.problem.dim,
                bounds=self.problem.bounds,
                config=self.config
            )
        else:
            # Pure CCCA baseline
            optimizer = CCCABase(
                objective_func=self.problem.evaluate,
                dim=self.problem.dim,
                bounds=self.problem.bounds,
                config=self.config['ccca']
            )
        
        # Run optimization
        best_pos, best_fit, history = optimizer.optimize(verbose=verbose)
        
        # Decode best solution
        self.best_assignment = self.problem.decode_solution(best_pos)
        self.best_fitness = best_fit
        self.history = history
        
        elapsed_time = time.time() - start_time
        
        if verbose:
            print("\n" + "=" * 60)
            print("Optimization Complete!")
            print("=" * 60)
            print(f"Best fitness: {best_fit:.6f}")
            print(f"Time elapsed: {elapsed_time:.2f}s")
            print("\nTask Assignment:")
            for uav_id, tasks in self.best_assignment.items():
                print(f"  UAV {uav_id}: {len(tasks)} tasks -> {tasks[:5]}{'...' if len(tasks) > 5 else ''}")
        
        return self.best_assignment, self.best_fitness, self.history
    
    def simulate_execution(
        self,
        assignment: Dict[int, List[int]] = None,
        max_steps: int = 1000,
        dt: float = 1.0
    ) -> Dict:
        """
        Simulate execution of task assignment
        
        Args:
            assignment: Task assignment (default: best found)
            max_steps: Maximum simulation steps
            dt: Time step
            
        Returns:
            Simulation results
        """
        if assignment is None:
            assignment = self.best_assignment
        
        if assignment is None:
            raise ValueError("No assignment to simulate. Run optimize() first.")
        
        # Reset swarm and environment
        self.swarm.reset()
        self.environment.reset()
        
        # Create task queues for each UAV
        task_queues = {uav_id: list(tasks) for uav_id, tasks in assignment.items()}
        
        results = {
            'steps': 0,
            'completed_tasks': 0,
            'failed_tasks': 0,
            'total_distance': 0.0,
            'total_energy': 0.0,
            'collisions': 0,
            'trajectories': {i: [] for i in range(self.swarm.num_uavs)}
        }
        
        for step in range(max_steps):
            # Determine targets for each UAV
            targets = {}
            for uav_id, uav in enumerate(self.swarm.uavs):
                if not uav.is_active:
                    continue
                
                # Record trajectory
                results['trajectories'][uav_id].append(uav.position.copy())
                
                if task_queues[uav_id]:
                    target_id = task_queues[uav_id][0]
                    target = self.environment.get_target_by_id(target_id)
                    if target:
                        targets[uav_id] = target.position
                        
                        # Check if reached target
                        if np.linalg.norm(uav.position - target.position) < 5.0:
                            self.environment.complete_target(target_id, uav_id)
                            self.swarm.complete_task(uav_id, target_id)
                            task_queues[uav_id].pop(0)
                            results['completed_tasks'] += 1
                else:
                    # Return to base
                    targets[uav_id] = self.swarm.base_position
            
            # Execute step
            step_results = self.swarm.step(targets, dt)
            self.environment.step(dt)
            
            results['collisions'] += len(step_results['collisions'])
            results['total_energy'] += step_results['energy_consumed']
            
            # Check if all tasks completed or all UAVs inactive
            if not self.environment.get_pending_targets():
                break
            if not self.swarm.get_active_uavs():
                break
        
        results['steps'] = step + 1
        results['failed_tasks'] = len(self.environment.failed_tasks)
        results['total_distance'] = self.swarm.total_distance_traveled
        results['completion_rate'] = results['completed_tasks'] / len(self.environment.targets)
        
        return results
    
    def get_visualization_data(self) -> Dict:
        """Get data for visualization"""
        return {
            'swarm': self.swarm.get_swarm_state(),
            'environment': self.environment.get_visualization_data(),
            'assignment': self.best_assignment,
            'fitness': self.best_fitness
        }
    
    def visualize_assignment(self, save_path: Optional[str] = None, show: bool = True):
        """
        Visualize task assignment with UAV paths.
        
        Args:
            save_path: Path to save the figure
            show: Whether to display the figure
        """
        try:
            from utils.application_visualization import UAVVisualizer
        except ImportError:
            print("Warning: application_visualization module not found")
            return
        
        if self.best_assignment is None:
            print("No assignment available. Run optimize() first.")
            return
        
        vis = UAVVisualizer()
        uav_positions = np.array([uav.position for uav in self.swarm.uavs])
        target_positions = np.array([t.position for t in self.environment.targets])
        
        vis.plot_task_assignment(
            assignment=self.best_assignment,
            uav_positions=uav_positions,
            target_positions=target_positions,
            area_size=self.environment.area_size,
            save_path=save_path,
            show=show,
            title=f"Multi-UAV Task Assignment (Fitness: {self.best_fitness:.4f})"
        )
    
    def visualize_workload(self, save_path: Optional[str] = None, show: bool = True):
        """Visualize workload distribution across UAVs."""
        try:
            from utils.application_visualization import UAVVisualizer
        except ImportError:
            print("Warning: application_visualization module not found")
            return
        
        if self.best_assignment is None:
            print("No assignment available. Run optimize() first.")
            return
        
        vis = UAVVisualizer()
        vis.plot_workload_balance(
            assignment=self.best_assignment,
            save_path=save_path,
            show=show,
            title="UAV Workload Distribution"
        )
    
    def visualize_convergence(self, save_path: Optional[str] = None, show: bool = True):
        """Visualize optimization convergence curve."""
        try:
            from utils.visualization import plot_convergence
        except ImportError:
            print("Warning: visualization module not found")
            return
        
        if not self.history:
            print("No history available. Run optimize() first.")
            return
        
        plot_convergence(
            self.history,
            save_path=save_path,
            show=show,
            title="Multi-UAV Optimization Convergence"
        )
    
    def generate_all_visualizations(self, output_dir: str = "results/uav"):
        """Generate all visualizations and save to directory."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Generating UAV visualizations to {output_dir}/...")
        self.visualize_assignment(save_path=f"{output_dir}/task_assignment.png", show=False)
        self.visualize_workload(save_path=f"{output_dir}/workload_balance.png", show=False)
        self.visualize_convergence(save_path=f"{output_dir}/convergence.png", show=False)
        print(f"✅ All UAV visualizations saved to {output_dir}/")


def create_uav_scenario(
    scenario_name: str = "search_and_rescue",
    num_uavs: int = 5,
    num_targets: int = 20,
    seed: int = 42
) -> Tuple[UAVSwarm, TaskEnvironment]:
    """
    Create predefined UAV scenarios
    
    Args:
        scenario_name: Name of scenario
        num_uavs: Number of UAVs
        num_targets: Number of targets
        seed: Random seed
        
    Returns:
        (swarm, environment) tuple
    """
    np.random.seed(seed)
    
    scenarios = {
        "search_and_rescue": {
            "area_size": (2000, 2000),
            "max_speed": 25.0,
            "battery_capacity": 1500.0,
            "num_obstacles": 10
        },
        "surveillance": {
            "area_size": (1000, 1000),
            "max_speed": 15.0,
            "battery_capacity": 2000.0,
            "num_obstacles": 5
        },
        "delivery": {
            "area_size": (3000, 3000),
            "max_speed": 20.0,
            "battery_capacity": 1200.0,
            "num_obstacles": 8
        },
        "military_recon": {
            "area_size": (5000, 5000),
            "max_speed": 30.0,
            "battery_capacity": 2500.0,
            "num_obstacles": 15
        }
    }
    
    params = scenarios.get(scenario_name, scenarios["surveillance"])
    
    swarm = UAVSwarm(
        num_uavs=num_uavs,
        base_position=np.array([params["area_size"][0]/2, 0, 50]),
        max_speed=params["max_speed"],
        battery_capacity=params["battery_capacity"]
    )
    
    environment = TaskEnvironment(
        area_size=params["area_size"],
        num_targets=num_targets,
        num_obstacles=params["num_obstacles"],
        random_seed=seed
    )
    
    return swarm, environment


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Multi-UAV Task Assignment Optimizer')
    parser.add_argument('--scenario', type=str, default='surveillance',
                       choices=['search_and_rescue', 'surveillance', 'delivery', 'military_recon'],
                       help='Scenario type')
    parser.add_argument('--uavs', type=int, default=5, help='Number of UAVs')
    parser.add_argument('--targets', type=int, default=15, help='Number of targets')
    parser.add_argument('--llm', action='store_true', default=True, help='Enable LLM diagnosis (default: True)')
    parser.add_argument('--no-llm', action='store_true', help='Disable LLM diagnosis')
    parser.add_argument('--rl', action='store_true', default=True, help='Enable RL controller')
    parser.add_argument('--quick', action='store_true', help='Quick test mode (fewer iterations)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', type=str, default='results/uav', help='Output directory')
    
    args = parser.parse_args()
    
    # Handle --no-llm flag
    use_llm = args.llm and not args.no_llm
    
    print("=" * 60)
    print("Multi-UAV Task Assignment Optimizer")
    print("=" * 60)
    print(f"Scenario: {args.scenario}")
    print(f"UAVs: {args.uavs}, Targets: {args.targets}")
    print(f"LLM: {use_llm}, RL: {args.rl}")
    print("=" * 60)
    
    # Create scenario
    swarm, env = create_uav_scenario(
        scenario_name=args.scenario,
        num_uavs=args.uavs,
        num_targets=args.targets,
        seed=args.seed
    )
    
    # Create optimizer
    optimizer = MultiUAVOptimizer(
        swarm=swarm,
        environment=env,
        use_llm=use_llm,
        use_rl=args.rl
    )
    
    # Configure based on mode
    if args.quick:
        optimizer.config['ccca']['max_iter'] = 100
        optimizer.config['ccca']['N_pop'] = 30
        print("[Quick mode: 100 iterations, 30 population]")
    else:
        optimizer.config['ccca']['max_iter'] = 500
        optimizer.config['ccca']['N_pop'] = 50
        print("[Full mode: 500 iterations, 50 population]")
    
    # Run optimization
    assignment, fitness, history = optimizer.optimize(verbose=True)
    
    # Simulate execution
    print("\n" + "-" * 40)
    print("Simulating Mission Execution...")
    print("-" * 40)
    sim_results = optimizer.simulate_execution(max_steps=500)
    
    print("\n[Simulation Results]")
    print(f"  Steps: {sim_results['steps']}")
    print(f"  Completed tasks: {sim_results['completed_tasks']}/{args.targets}")
    print(f"  Completion rate: {sim_results['completion_rate']:.2%}")
    print(f"  Total distance: {sim_results['total_distance']:.2f} m")
    print(f"  Collisions: {sim_results['collisions']}")
    
    # Generate visualizations
    print("\n" + "-" * 40)
    print("Generating Visualizations...")
    print("-" * 40)
    
    import os
    os.makedirs(args.output, exist_ok=True)
    
    try:
        optimizer.visualize_assignment(save_path=f"{args.output}/task_assignment.png", show=False)
        print(f"  [OK] Saved: {args.output}/task_assignment.png")
    except Exception as e:
        print(f"  [FAIL] Failed to generate assignment plot: {e}")
    
    try:
        optimizer.visualize_workload(save_path=f"{args.output}/workload_balance.png", show=False)
        print(f"  [OK] Saved: {args.output}/workload_balance.png")
    except Exception as e:
        print(f"  [FAIL] Failed to generate workload plot: {e}")
    
    # Save results to JSON
    import json
    results = {
        'scenario': args.scenario,
        'num_uavs': args.uavs,
        'num_targets': args.targets,
        'use_llm': use_llm,
        'use_rl': args.rl,
        'best_fitness': float(fitness),
        'simulation': {
            'steps': sim_results['steps'],
            'completed_tasks': sim_results['completed_tasks'],
            'completion_rate': sim_results['completion_rate'],
            'total_distance': sim_results['total_distance'],
            'collisions': sim_results['collisions']
        },
        'assignment': {str(k): v for k, v in assignment.items()}
    }
    
    with open(f"{args.output}/results.json", 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  [OK] Saved: {args.output}/results.json")
    
    print("\n" + "=" * 60)
    print("Experiment Completed Successfully!")
    print("=" * 60)
