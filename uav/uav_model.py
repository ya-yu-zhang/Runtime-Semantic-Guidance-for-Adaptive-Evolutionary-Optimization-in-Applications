"""
UAV and UAV Swarm Models
========================

Defines the UAV agent and multi-UAV swarm models for cooperative task assignment.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class UAVState:
    """UAV state at a given time"""
    position: np.ndarray  # [x, y, z]
    velocity: np.ndarray  # [vx, vy, vz]
    battery: float  # Remaining battery (0-1)
    is_active: bool = True
    current_task: Optional[int] = None


class UAV:
    """
    Single UAV Agent Model
    
    Attributes:
        id: Unique identifier
        max_speed: Maximum flight speed (m/s)
        battery_capacity: Total battery capacity (energy units)
        sensor_range: Sensing/communication range (m)
        payload_capacity: Maximum payload (kg)
    """
    
    def __init__(
        self,
        uav_id: int,
        initial_position: np.ndarray = None,
        max_speed: float = 20.0,
        battery_capacity: float = 1000.0,
        sensor_range: float = 100.0,
        payload_capacity: float = 5.0,
        energy_consumption_rate: float = 1.0
    ):
        self.id = uav_id
        self.max_speed = max_speed
        self.battery_capacity = battery_capacity
        self.sensor_range = sensor_range
        self.payload_capacity = payload_capacity
        self.energy_consumption_rate = energy_consumption_rate
        
        # State
        if initial_position is None:
            initial_position = np.zeros(3)
        self.position = np.array(initial_position, dtype=float)
        self.velocity = np.zeros(3)
        self.battery = battery_capacity
        self.is_active = True
        self.current_task = None
        
        # History tracking
        self.trajectory = [self.position.copy()]
        self.energy_history = [self.battery]
        self.tasks_completed = []
        
    def move_to(self, target: np.ndarray, dt: float = 1.0) -> bool:
        """
        Move towards target position
        
        Args:
            target: Target position [x, y, z]
            dt: Time step
            
        Returns:
            True if reached target, False otherwise
        """
        if not self.is_active or self.battery <= 0:
            return False
        
        target = np.array(target)
        direction = target - self.position
        distance = np.linalg.norm(direction)
        
        if distance < 1e-6:
            return True
        
        # Calculate movement
        direction_normalized = direction / distance
        move_distance = min(self.max_speed * dt, distance)
        
        # Update position
        self.position += direction_normalized * move_distance
        self.velocity = direction_normalized * (move_distance / dt)
        
        # Update energy
        energy_cost = self.energy_consumption_rate * move_distance
        self.battery -= energy_cost
        
        # Check battery
        if self.battery <= 0:
            self.battery = 0
            self.is_active = False
        
        # Record trajectory
        self.trajectory.append(self.position.copy())
        self.energy_history.append(self.battery)
        
        return distance <= move_distance
    
    def can_reach(self, target: np.ndarray) -> bool:
        """Check if UAV has enough battery to reach target and return to base"""
        distance = np.linalg.norm(np.array(target) - self.position)
        energy_needed = self.energy_consumption_rate * distance * 2  # Round trip
        return self.battery >= energy_needed
    
    def get_state(self) -> UAVState:
        """Get current UAV state"""
        return UAVState(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            battery=self.battery / self.battery_capacity,
            is_active=self.is_active,
            current_task=self.current_task
        )
    
    def reset(self, position: np.ndarray = None):
        """Reset UAV to initial state"""
        if position is not None:
            self.position = np.array(position, dtype=float)
        self.velocity = np.zeros(3)
        self.battery = self.battery_capacity
        self.is_active = True
        self.current_task = None
        self.trajectory = [self.position.copy()]
        self.energy_history = [self.battery]
        self.tasks_completed = []


class UAVSwarm:
    """
    Multi-UAV Swarm Model
    
    Manages a fleet of UAVs for cooperative task execution.
    
    Attributes:
        num_uavs: Number of UAVs in swarm
        base_position: Home base position
        communication_range: Inter-UAV communication range
    """
    
    def __init__(
        self,
        num_uavs: int = 5,
        base_position: np.ndarray = None,
        max_speed: float = 20.0,
        battery_capacity: float = 1000.0,
        sensor_range: float = 100.0,
        communication_range: float = 200.0,
        energy_consumption_rate: float = 1.0
    ):
        self.num_uavs = num_uavs
        self.base_position = np.array(base_position) if base_position is not None else np.zeros(3)
        self.communication_range = communication_range
        
        # Create UAVs
        self.uavs: List[UAV] = []
        for i in range(num_uavs):
            uav = UAV(
                uav_id=i,
                initial_position=self.base_position.copy(),
                max_speed=max_speed,
                battery_capacity=battery_capacity,
                sensor_range=sensor_range,
                energy_consumption_rate=energy_consumption_rate
            )
            self.uavs.append(uav)
        
        # Swarm statistics
        self.total_distance_traveled = 0.0
        self.total_energy_consumed = 0.0
        self.tasks_assigned = {}  # task_id -> uav_id
        
    def get_active_uavs(self) -> List[UAV]:
        """Get list of active UAVs"""
        return [uav for uav in self.uavs if uav.is_active]
    
    def get_swarm_state(self) -> Dict:
        """Get complete swarm state"""
        return {
            'num_active': len(self.get_active_uavs()),
            'positions': np.array([uav.position for uav in self.uavs]),
            'batteries': np.array([uav.battery / uav.battery_capacity for uav in self.uavs]),
            'tasks_completed': sum(len(uav.tasks_completed) for uav in self.uavs),
            'total_distance': self.total_distance_traveled,
            'total_energy': self.total_energy_consumed
        }
    
    def assign_task(self, uav_id: int, task_id: int):
        """Assign task to specific UAV"""
        if 0 <= uav_id < self.num_uavs:
            self.uavs[uav_id].current_task = task_id
            self.tasks_assigned[task_id] = uav_id
    
    def complete_task(self, uav_id: int, task_id: int):
        """Mark task as completed by UAV"""
        if 0 <= uav_id < self.num_uavs:
            self.uavs[uav_id].tasks_completed.append(task_id)
            self.uavs[uav_id].current_task = None
            if task_id in self.tasks_assigned:
                del self.tasks_assigned[task_id]
    
    def get_communication_graph(self) -> np.ndarray:
        """
        Get adjacency matrix for UAV communication network
        
        Returns:
            N x N adjacency matrix where 1 indicates communication possible
        """
        n = self.num_uavs
        adj = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(self.uavs[i].position - self.uavs[j].position)
                if dist <= self.communication_range:
                    adj[i, j] = 1
                    adj[j, i] = 1
        
        return adj
    
    def is_connected(self) -> bool:
        """Check if all active UAVs can communicate (network is connected)"""
        active_ids = [uav.id for uav in self.get_active_uavs()]
        if len(active_ids) <= 1:
            return True
        
        adj = self.get_communication_graph()
        
        # BFS to check connectivity
        visited = set()
        queue = [active_ids[0]]
        visited.add(active_ids[0])
        
        while queue:
            current = queue.pop(0)
            for neighbor in active_ids:
                if neighbor not in visited and adj[current, neighbor] == 1:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        return len(visited) == len(active_ids)
    
    def reset(self):
        """Reset all UAVs to base position"""
        for uav in self.uavs:
            uav.reset(self.base_position.copy())
        self.total_distance_traveled = 0.0
        self.total_energy_consumed = 0.0
        self.tasks_assigned = {}
    
    def step(self, assignments: Dict[int, np.ndarray], dt: float = 1.0) -> Dict:
        """
        Execute one time step with given target assignments
        
        Args:
            assignments: Dict mapping uav_id to target position
            dt: Time step
            
        Returns:
            Step results including completed tasks, collisions, etc.
        """
        results = {
            'completed': [],
            'active_count': 0,
            'collisions': [],
            'energy_consumed': 0.0
        }
        
        prev_positions = [uav.position.copy() for uav in self.uavs]
        prev_energies = [uav.battery for uav in self.uavs]
        
        # Move each UAV
        for uav_id, target in assignments.items():
            if 0 <= uav_id < self.num_uavs and self.uavs[uav_id].is_active:
                reached = self.uavs[uav_id].move_to(target, dt)
                if reached and self.uavs[uav_id].current_task is not None:
                    results['completed'].append((uav_id, self.uavs[uav_id].current_task))
        
        # Update statistics
        for i, uav in enumerate(self.uavs):
            dist = np.linalg.norm(uav.position - prev_positions[i])
            self.total_distance_traveled += dist
            self.total_energy_consumed += prev_energies[i] - uav.battery
            results['energy_consumed'] += prev_energies[i] - uav.battery
        
        results['active_count'] = len(self.get_active_uavs())
        
        # Check for collisions (simplified)
        for i in range(self.num_uavs):
            for j in range(i + 1, self.num_uavs):
                if self.uavs[i].is_active and self.uavs[j].is_active:
                    dist = np.linalg.norm(self.uavs[i].position - self.uavs[j].position)
                    if dist < 5.0:  # Collision threshold
                        results['collisions'].append((i, j))
        
        return results


if __name__ == "__main__":
    # Test UAV and Swarm
    print("=" * 60)
    print("UAV Model Test")
    print("=" * 60)
    
    # Create swarm
    swarm = UAVSwarm(
        num_uavs=5,
        base_position=np.array([0, 0, 50]),
        max_speed=20.0,
        battery_capacity=1000.0
    )
    
    print(f"Created swarm with {swarm.num_uavs} UAVs")
    print(f"Base position: {swarm.base_position}")
    
    # Test movement
    targets = {
        0: np.array([100, 100, 50]),
        1: np.array([-100, 100, 50]),
        2: np.array([100, -100, 50]),
        3: np.array([-100, -100, 50]),
        4: np.array([0, 150, 50])
    }
    
    for _ in range(10):
        results = swarm.step(targets)
    
    state = swarm.get_swarm_state()
    print(f"\nAfter 10 steps:")
    print(f"  Active UAVs: {state['num_active']}")
    print(f"  Total distance: {state['total_distance']:.2f}")
    print(f"  Total energy: {state['total_energy']:.2f}")
    print(f"  Connected: {swarm.is_connected()}")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)
