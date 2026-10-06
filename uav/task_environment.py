"""
Task Environment for Multi-UAV Cooperative Assignment
======================================================

Defines the task environment including targets, obstacles, and mission objectives.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
from enum import Enum


class TaskType(Enum):
    """Types of tasks for UAV assignment"""
    SURVEILLANCE = "surveillance"  # Monitor a location
    DELIVERY = "delivery"  # Deliver payload to location
    SEARCH = "search"  # Search an area
    TRACKING = "tracking"  # Track moving target
    COMMUNICATION = "communication"  # Act as relay node


class TaskPriority(Enum):
    """Task priority levels"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class Target:
    """
    Target/Task to be assigned to UAVs
    
    Attributes:
        id: Unique identifier
        position: [x, y, z] coordinates
        task_type: Type of task
        priority: Task priority
        deadline: Time deadline (None = no deadline)
        required_time: Time required to complete task
        is_completed: Whether task is completed
    """
    id: int
    position: np.ndarray
    task_type: TaskType = TaskType.SURVEILLANCE
    priority: TaskPriority = TaskPriority.MEDIUM
    deadline: Optional[float] = None
    required_time: float = 10.0
    is_completed: bool = False
    assigned_uav: Optional[int] = None
    completion_progress: float = 0.0
    
    def __post_init__(self):
        self.position = np.array(self.position, dtype=float)


@dataclass
class Obstacle:
    """
    Obstacle in the environment
    
    Attributes:
        position: Center position
        radius: Obstacle radius (for spherical obstacles)
        is_dynamic: Whether obstacle moves
    """
    position: np.ndarray
    radius: float = 20.0
    is_dynamic: bool = False
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    def __post_init__(self):
        self.position = np.array(self.position, dtype=float)
        self.velocity = np.array(self.velocity, dtype=float)


class TaskEnvironment:
    """
    Multi-UAV Task Assignment Environment
    
    Defines the operational area, targets, obstacles, and provides
    methods for evaluating task assignment quality.
    
    Attributes:
        area_size: (width, height) of operational area
        altitude_range: (min, max) altitude
        targets: List of targets/tasks
        obstacles: List of obstacles
    """
    
    def __init__(
        self,
        area_size: Tuple[float, float] = (1000.0, 1000.0),
        altitude_range: Tuple[float, float] = (20.0, 150.0),
        num_targets: int = 20,
        num_obstacles: int = 5,
        random_seed: int = None
    ):
        self.area_size = area_size
        self.altitude_range = altitude_range
        self.num_targets = num_targets
        self.num_obstacles = num_obstacles
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        # Generate targets
        self.targets: List[Target] = []
        self._generate_random_targets(num_targets)
        
        # Generate obstacles
        self.obstacles: List[Obstacle] = []
        self._generate_random_obstacles(num_obstacles)
        
        # Environment state
        self.current_time = 0.0
        self.completed_tasks = []
        self.failed_tasks = []  # Tasks that missed deadline
        
    def _generate_random_targets(self, num_targets: int):
        """Generate random targets within the area"""
        task_types = list(TaskType)
        priorities = list(TaskPriority)
        
        for i in range(num_targets):
            position = np.array([
                np.random.uniform(0, self.area_size[0]),
                np.random.uniform(0, self.area_size[1]),
                np.random.uniform(self.altitude_range[0], self.altitude_range[1])
            ])
            
            target = Target(
                id=i,
                position=position,
                task_type=np.random.choice(task_types),
                priority=np.random.choice(priorities),
                deadline=np.random.uniform(100, 500) if np.random.random() > 0.3 else None,
                required_time=np.random.uniform(5, 20)
            )
            self.targets.append(target)
    
    def _generate_random_obstacles(self, num_obstacles: int):
        """Generate random obstacles"""
        for i in range(num_obstacles):
            position = np.array([
                np.random.uniform(100, self.area_size[0] - 100),
                np.random.uniform(100, self.area_size[1] - 100),
                np.random.uniform(self.altitude_range[0], self.altitude_range[1])
            ])
            
            obstacle = Obstacle(
                position=position,
                radius=np.random.uniform(10, 30),
                is_dynamic=np.random.random() > 0.7
            )
            self.obstacles.append(obstacle)
    
    def get_pending_targets(self) -> List[Target]:
        """Get list of uncompleted targets"""
        return [t for t in self.targets if not t.is_completed]
    
    def get_target_by_id(self, target_id: int) -> Optional[Target]:
        """Get target by ID"""
        for target in self.targets:
            if target.id == target_id:
                return target
        return None
    
    def complete_target(self, target_id: int, uav_id: int):
        """Mark target as completed"""
        target = self.get_target_by_id(target_id)
        if target:
            target.is_completed = True
            target.assigned_uav = uav_id
            self.completed_tasks.append(target_id)
    
    def check_collision(self, position: np.ndarray, radius: float = 5.0) -> bool:
        """Check if position collides with any obstacle"""
        for obstacle in self.obstacles:
            dist = np.linalg.norm(position - obstacle.position)
            if dist < obstacle.radius + radius:
                return True
        return False
    
    def get_distance_matrix(self) -> np.ndarray:
        """
        Get distance matrix between all targets
        
        Returns:
            N x N matrix of distances between targets
        """
        n = len(self.targets)
        dist_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(
                    self.targets[i].position - self.targets[j].position
                )
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist
        
        return dist_matrix
    
    def evaluate_assignment(
        self,
        assignment: Dict[int, List[int]],
        uav_positions: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate quality of a task assignment
        
        Args:
            assignment: Dict mapping uav_id to list of target_ids
            uav_positions: Current UAV positions (num_uavs x 3)
            
        Returns:
            Dict with evaluation metrics
        """
        metrics = {
            'total_distance': 0.0,
            'max_distance': 0.0,
            'workload_balance': 0.0,
            'priority_score': 0.0,
            'deadline_violations': 0,
            'coverage_rate': 0.0
        }
        
        # Calculate distances and workload
        uav_distances = []
        priority_weights = {
            TaskPriority.LOW: 1,
            TaskPriority.MEDIUM: 2,
            TaskPriority.HIGH: 4,
            TaskPriority.CRITICAL: 8
        }
        
        all_assigned_targets = set()
        
        for uav_id, target_ids in assignment.items():
            if not target_ids:
                uav_distances.append(0)
                continue
            
            # Calculate total distance for this UAV
            distance = 0.0
            current_pos = uav_positions[uav_id]
            
            for target_id in target_ids:
                target = self.get_target_by_id(target_id)
                if target:
                    distance += np.linalg.norm(target.position - current_pos)
                    current_pos = target.position
                    all_assigned_targets.add(target_id)
                    
                    # Priority score
                    metrics['priority_score'] += priority_weights[target.priority]
            
            uav_distances.append(distance)
            metrics['total_distance'] += distance
        
        # Max distance (makespan proxy)
        metrics['max_distance'] = max(uav_distances) if uav_distances else 0
        
        # Workload balance (std of distances)
        if len(uav_distances) > 1:
            metrics['workload_balance'] = 1.0 / (1.0 + np.std(uav_distances))
        else:
            metrics['workload_balance'] = 1.0
        
        # Coverage rate
        pending = len(self.get_pending_targets())
        if pending > 0:
            metrics['coverage_rate'] = len(all_assigned_targets) / pending
        else:
            metrics['coverage_rate'] = 1.0
        
        return metrics
    
    def get_state_vector(self) -> np.ndarray:
        """
        Get environment state as feature vector
        
        Returns:
            Feature vector describing environment state
        """
        pending_targets = self.get_pending_targets()
        
        if not pending_targets:
            return np.zeros(10)
        
        positions = np.array([t.position for t in pending_targets])
        
        features = [
            len(pending_targets) / self.num_targets,  # Completion ratio
            np.mean(positions[:, 0]) / self.area_size[0],  # Mean x
            np.mean(positions[:, 1]) / self.area_size[1],  # Mean y
            np.std(positions[:, 0]) / self.area_size[0],  # Spread x
            np.std(positions[:, 1]) / self.area_size[1],  # Spread y
            sum(1 for t in pending_targets if t.priority == TaskPriority.CRITICAL) / len(pending_targets),
            sum(1 for t in pending_targets if t.deadline is not None) / len(pending_targets),
            len(self.completed_tasks) / max(1, self.num_targets),
            self.current_time / 1000.0,  # Normalized time
            len(self.obstacles) / 10.0  # Obstacle density
        ]
        
        return np.array(features)
    
    def step(self, dt: float = 1.0):
        """Advance environment time"""
        self.current_time += dt
        
        # Update dynamic obstacles
        for obstacle in self.obstacles:
            if obstacle.is_dynamic:
                obstacle.position += obstacle.velocity * dt
                # Bounce off boundaries
                for i in range(2):
                    if obstacle.position[i] < 0 or obstacle.position[i] > self.area_size[i]:
                        obstacle.velocity[i] *= -1
        
        # Check deadline violations
        for target in self.targets:
            if not target.is_completed and target.deadline is not None:
                if self.current_time > target.deadline:
                    self.failed_tasks.append(target.id)
                    target.is_completed = True  # Mark as failed/expired
    
    def reset(self, regenerate: bool = False):
        """Reset environment"""
        self.current_time = 0.0
        self.completed_tasks = []
        self.failed_tasks = []
        
        for target in self.targets:
            target.is_completed = False
            target.assigned_uav = None
            target.completion_progress = 0.0
        
        if regenerate:
            self.targets = []
            self.obstacles = []
            self._generate_random_targets(self.num_targets)
            self._generate_random_obstacles(self.num_obstacles)
    
    def get_visualization_data(self) -> Dict:
        """Get data for visualization"""
        return {
            'area_size': self.area_size,
            'altitude_range': self.altitude_range,
            'targets': [
                {
                    'id': t.id,
                    'position': t.position.tolist(),
                    'type': t.task_type.value,
                    'priority': t.priority.value,
                    'completed': t.is_completed
                }
                for t in self.targets
            ],
            'obstacles': [
                {
                    'position': o.position.tolist(),
                    'radius': o.radius,
                    'dynamic': o.is_dynamic
                }
                for o in self.obstacles
            ],
            'completed_count': len(self.completed_tasks),
            'failed_count': len(self.failed_tasks)
        }


if __name__ == "__main__":
    # Test Task Environment
    print("=" * 60)
    print("Task Environment Test")
    print("=" * 60)
    
    env = TaskEnvironment(
        area_size=(1000, 1000),
        num_targets=20,
        num_obstacles=5,
        random_seed=42
    )
    
    print(f"Area size: {env.area_size}")
    print(f"Number of targets: {len(env.targets)}")
    print(f"Number of obstacles: {len(env.obstacles)}")
    
    print("\nTarget types distribution:")
    for task_type in TaskType:
        count = sum(1 for t in env.targets if t.task_type == task_type)
        print(f"  {task_type.value}: {count}")
    
    print("\nPriority distribution:")
    for priority in TaskPriority:
        count = sum(1 for t in env.targets if t.priority == priority)
        print(f"  {priority.name}: {count}")
    
    # Test evaluation
    test_assignment = {
        0: [0, 1, 2, 3],
        1: [4, 5, 6, 7],
        2: [8, 9, 10, 11],
        3: [12, 13, 14, 15],
        4: [16, 17, 18, 19]
    }
    uav_positions = np.array([[0, 0, 50]] * 5)
    
    metrics = env.evaluate_assignment(test_assignment, uav_positions)
    print("\nAssignment evaluation:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.2f}")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)
