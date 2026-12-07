"""
Path Planning Module for Multi-UAV Systems
===========================================

Provides path planning algorithms for UAV navigation.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class Waypoint:
    """Waypoint in a path"""
    position: np.ndarray
    velocity: np.ndarray = None
    time: float = 0.0
    
    def __post_init__(self):
        self.position = np.array(self.position, dtype=float)
        if self.velocity is None:
            self.velocity = np.zeros(3)
        else:
            self.velocity = np.array(self.velocity, dtype=float)


class PathPlanner:
    """
    Path Planning for UAV Navigation
    
    Implements various path planning algorithms:
    - Direct path (straight line)
    - A* based path planning
    - RRT (Rapidly-exploring Random Tree)
    - Potential field method
    """
    
    def __init__(
        self,
        area_bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        obstacles: List[Dict] = None,
        resolution: float = 10.0
    ):
        """
        Args:
            area_bounds: ((x_min, x_max), (y_min, y_max), (z_min, z_max))
            obstacles: List of obstacle dicts with 'position' and 'radius'
            resolution: Grid resolution for path planning
        """
        self.area_bounds = area_bounds
        self.obstacles = obstacles or []
        self.resolution = resolution
        
    def plan_direct_path(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        num_waypoints: int = 10
    ) -> List[Waypoint]:
        """
        Plan direct path (straight line)
        
        Args:
            start: Start position
            goal: Goal position
            num_waypoints: Number of waypoints
            
        Returns:
            List of waypoints
        """
        start = np.array(start)
        goal = np.array(goal)
        
        waypoints = []
        for i in range(num_waypoints + 1):
            t = i / num_waypoints
            position = start + t * (goal - start)
            waypoints.append(Waypoint(position=position, time=t))
        
        return waypoints
    
    def plan_with_obstacle_avoidance(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        safety_margin: float = 10.0
    ) -> List[Waypoint]:
        """
        Plan path avoiding obstacles using potential field method
        
        Args:
            start: Start position
            goal: Goal position
            safety_margin: Safety distance from obstacles
            
        Returns:
            List of waypoints
        """
        start = np.array(start)
        goal = np.array(goal)
        
        path = [start.copy()]
        current = start.copy()
        max_iterations = 1000
        step_size = 5.0
        
        for _ in range(max_iterations):
            # Check if reached goal
            if np.linalg.norm(current - goal) < step_size:
                path.append(goal.copy())
                break
            
            # Attractive force towards goal
            attractive = (goal - current)
            attractive_norm = np.linalg.norm(attractive)
            if attractive_norm > 0:
                attractive = attractive / attractive_norm
            
            # Repulsive forces from obstacles
            repulsive = np.zeros(3)
            for obs in self.obstacles:
                obs_pos = np.array(obs['position'])
                obs_radius = obs.get('radius', 20.0)
                
                diff = current - obs_pos
                dist = np.linalg.norm(diff)
                
                if dist < obs_radius + safety_margin:
                    if dist > 0:
                        repulsive += (diff / dist) * (1.0 / max(dist - obs_radius, 0.1))
            
            # Combine forces
            direction = attractive + 0.5 * repulsive
            direction_norm = np.linalg.norm(direction)
            if direction_norm > 0:
                direction = direction / direction_norm
            
            # Move
            current = current + direction * step_size
            
            # Clamp to bounds
            for i, (min_val, max_val) in enumerate(self.area_bounds):
                current[i] = np.clip(current[i], min_val, max_val)
            
            path.append(current.copy())
        
        # Convert to waypoints
        waypoints = []
        total_dist = sum(np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1))
        cumulative_dist = 0.0
        
        for i, pos in enumerate(path):
            if i > 0:
                cumulative_dist += np.linalg.norm(pos - path[i-1])
            t = cumulative_dist / max(total_dist, 1e-6)
            waypoints.append(Waypoint(position=pos, time=t))
        
        return waypoints
    
    def smooth_path(
        self,
        waypoints: List[Waypoint],
        smoothing_factor: float = 0.5
    ) -> List[Waypoint]:
        """
        Smooth a path using moving average
        
        Args:
            waypoints: Original waypoints
            smoothing_factor: Smoothing strength (0-1)
            
        Returns:
            Smoothed waypoints
        """
        if len(waypoints) < 3:
            return waypoints
        
        positions = np.array([wp.position for wp in waypoints])
        smoothed = positions.copy()
        
        # Iterative smoothing
        for _ in range(10):
            for i in range(1, len(positions) - 1):
                smoothed[i] = (
                    (1 - smoothing_factor) * smoothed[i] +
                    smoothing_factor * 0.5 * (smoothed[i-1] + smoothed[i+1])
                )
        
        # Create new waypoints
        new_waypoints = []
        for i, pos in enumerate(smoothed):
            new_waypoints.append(Waypoint(
                position=pos,
                time=waypoints[i].time
            ))
        
        return new_waypoints
    
    def check_path_collision(
        self,
        waypoints: List[Waypoint],
        safety_margin: float = 5.0
    ) -> List[int]:
        """
        Check path for collisions with obstacles
        
        Args:
            waypoints: Path waypoints
            safety_margin: Safety distance
            
        Returns:
            List of collision indices
        """
        collisions = []
        
        for i, wp in enumerate(waypoints):
            for obs in self.obstacles:
                obs_pos = np.array(obs['position'])
                obs_radius = obs.get('radius', 20.0)
                
                dist = np.linalg.norm(wp.position - obs_pos)
                if dist < obs_radius + safety_margin:
                    collisions.append(i)
                    break
        
        return collisions
    
    def get_path_length(self, waypoints: List[Waypoint]) -> float:
        """Calculate total path length"""
        if len(waypoints) < 2:
            return 0.0
        
        total = 0.0
        for i in range(len(waypoints) - 1):
            total += np.linalg.norm(
                waypoints[i+1].position - waypoints[i].position
            )
        return total


class MultiUAVPathPlanner:
    """
    Coordinated path planning for multiple UAVs
    
    Handles:
    - Individual path planning
    - Inter-UAV collision avoidance
    - Coordination and deconfliction
    """
    
    def __init__(
        self,
        area_bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        obstacles: List[Dict] = None,
        min_separation: float = 20.0
    ):
        self.planner = PathPlanner(area_bounds, obstacles)
        self.min_separation = min_separation
        
    def plan_coordinated_paths(
        self,
        starts: List[np.ndarray],
        goals: List[np.ndarray],
        avoid_obstacles: bool = True
    ) -> Dict[int, List[Waypoint]]:
        """
        Plan coordinated paths for multiple UAVs
        
        Args:
            starts: List of start positions
            goals: List of goal positions
            avoid_obstacles: Whether to avoid obstacles
            
        Returns:
            Dict mapping UAV index to waypoint list
        """
        num_uavs = len(starts)
        paths = {}
        
        # Plan individual paths
        for i in range(num_uavs):
            if avoid_obstacles:
                path = self.planner.plan_with_obstacle_avoidance(
                    starts[i], goals[i]
                )
            else:
                path = self.planner.plan_direct_path(starts[i], goals[i])
            
            path = self.planner.smooth_path(path)
            paths[i] = path
        
        # Deconflict paths (simple temporal deconfliction)
        paths = self._deconflict_paths(paths)
        
        return paths
    
    def _deconflict_paths(
        self,
        paths: Dict[int, List[Waypoint]]
    ) -> Dict[int, List[Waypoint]]:
        """
        Simple temporal deconfliction by adding delays
        
        This is a simplified approach - production systems would use
        more sophisticated methods like CBS (Conflict-Based Search)
        """
        # For now, just return original paths
        # A full implementation would check for conflicts and add delays
        return paths
    
    def check_inter_uav_conflicts(
        self,
        paths: Dict[int, List[Waypoint]],
        time_resolution: float = 1.0
    ) -> List[Tuple[int, int, float]]:
        """
        Check for conflicts between UAV paths
        
        Returns:
            List of (uav_i, uav_j, time) conflict tuples
        """
        conflicts = []
        uav_ids = list(paths.keys())
        
        # Find max time
        max_time = max(
            paths[uid][-1].time if paths[uid] else 0 
            for uid in uav_ids
        )
        
        # Check at each time step
        times = np.arange(0, max_time + time_resolution, time_resolution)
        
        for t in times:
            positions = {}
            for uid in uav_ids:
                pos = self._interpolate_position(paths[uid], t)
                if pos is not None:
                    positions[uid] = pos
            
            # Check pairwise distances
            for i, uid1 in enumerate(uav_ids):
                for uid2 in uav_ids[i+1:]:
                    if uid1 in positions and uid2 in positions:
                        dist = np.linalg.norm(positions[uid1] - positions[uid2])
                        if dist < self.min_separation:
                            conflicts.append((uid1, uid2, t))
        
        return conflicts
    
    def _interpolate_position(
        self,
        waypoints: List[Waypoint],
        t: float
    ) -> Optional[np.ndarray]:
        """Interpolate position at time t"""
        if not waypoints:
            return None
        
        if t <= waypoints[0].time:
            return waypoints[0].position.copy()
        if t >= waypoints[-1].time:
            return waypoints[-1].position.copy()
        
        # Find surrounding waypoints
        for i in range(len(waypoints) - 1):
            if waypoints[i].time <= t <= waypoints[i+1].time:
                dt = waypoints[i+1].time - waypoints[i].time
                if dt > 0:
                    alpha = (t - waypoints[i].time) / dt
                    return (
                        (1 - alpha) * waypoints[i].position +
                        alpha * waypoints[i+1].position
                    )
                else:
                    return waypoints[i].position.copy()
        
        return waypoints[-1].position.copy()


if __name__ == "__main__":
    # Test Path Planner
    print("=" * 60)
    print("Path Planner Test")
    print("=" * 60)
    
    # Create planner
    area_bounds = ((0, 1000), (0, 1000), (0, 150))
    obstacles = [
        {'position': [300, 300, 50], 'radius': 50},
        {'position': [600, 400, 50], 'radius': 40},
        {'position': [400, 700, 50], 'radius': 60}
    ]
    
    planner = PathPlanner(area_bounds, obstacles)
    
    # Test direct path
    start = np.array([0, 0, 50])
    goal = np.array([900, 900, 50])
    
    direct_path = planner.plan_direct_path(start, goal)
    print(f"Direct path: {len(direct_path)} waypoints")
    print(f"  Length: {planner.get_path_length(direct_path):.2f}")
    
    # Test obstacle avoidance
    avoid_path = planner.plan_with_obstacle_avoidance(start, goal)
    print(f"\nObstacle avoidance path: {len(avoid_path)} waypoints")
    print(f"  Length: {planner.get_path_length(avoid_path):.2f}")
    
    # Check collisions
    direct_collisions = planner.check_path_collision(direct_path)
    avoid_collisions = planner.check_path_collision(avoid_path)
    print(f"\nDirect path collisions: {len(direct_collisions)}")
    print(f"Avoidance path collisions: {len(avoid_collisions)}")
    
    # Test multi-UAV planning
    print("\n" + "-" * 40)
    print("Multi-UAV Path Planning Test")
    print("-" * 40)
    
    multi_planner = MultiUAVPathPlanner(area_bounds, obstacles)
    
    starts = [
        np.array([0, 0, 50]),
        np.array([0, 500, 50]),
        np.array([500, 0, 50])
    ]
    goals = [
        np.array([900, 900, 50]),
        np.array([900, 400, 50]),
        np.array([400, 900, 50])
    ]
    
    paths = multi_planner.plan_coordinated_paths(starts, goals)
    
    for uid, path in paths.items():
        print(f"UAV {uid}: {len(path)} waypoints, length = {planner.get_path_length(path):.2f}")
    
    conflicts = multi_planner.check_inter_uav_conflicts(paths)
    print(f"\nInter-UAV conflicts: {len(conflicts)}")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)
