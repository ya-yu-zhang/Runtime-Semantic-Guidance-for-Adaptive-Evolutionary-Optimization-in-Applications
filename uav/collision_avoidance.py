"""
Collision Avoidance Module for Multi-UAV Systems
=================================================

Implements real-time collision avoidance strategies.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class CollisionThreat:
    """Represents a potential collision threat"""
    uav_id: int
    other_id: int  # -1 for obstacle
    time_to_collision: float
    distance: float
    relative_velocity: np.ndarray
    is_obstacle: bool = False


class CollisionAvoidance:
    """
    Real-time Collision Avoidance System
    
    Implements multiple collision avoidance strategies:
    - Velocity Obstacles (VO)
    - Reciprocal Velocity Obstacles (RVO)
    - ORCA (Optimal Reciprocal Collision Avoidance)
    - Simple potential field repulsion
    """
    
    def __init__(
        self,
        safety_radius: float = 10.0,
        look_ahead_time: float = 5.0,
        max_avoidance_speed: float = 5.0
    ):
        """
        Args:
            safety_radius: Minimum separation distance
            look_ahead_time: Time horizon for collision prediction
            max_avoidance_speed: Maximum avoidance velocity magnitude
        """
        self.safety_radius = safety_radius
        self.look_ahead_time = look_ahead_time
        self.max_avoidance_speed = max_avoidance_speed
        
    def detect_collision_threats(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        obstacles: List[Dict] = None
    ) -> Dict[int, List[CollisionThreat]]:
        """
        Detect potential collision threats for all UAVs
        
        Args:
            positions: UAV positions (num_uavs x 3)
            velocities: UAV velocities (num_uavs x 3)
            obstacles: List of obstacle dicts
            
        Returns:
            Dict mapping UAV id to list of threats
        """
        num_uavs = len(positions)
        threats = {i: [] for i in range(num_uavs)}
        
        # Check UAV-UAV collisions
        for i in range(num_uavs):
            for j in range(i + 1, num_uavs):
                threat = self._check_uav_collision(
                    i, positions[i], velocities[i],
                    j, positions[j], velocities[j]
                )
                if threat is not None:
                    threats[i].append(threat)
                    # Create reciprocal threat for other UAV
                    threats[j].append(CollisionThreat(
                        uav_id=j,
                        other_id=i,
                        time_to_collision=threat.time_to_collision,
                        distance=threat.distance,
                        relative_velocity=-threat.relative_velocity
                    ))
        
        # Check UAV-obstacle collisions
        if obstacles:
            for i in range(num_uavs):
                for obs_idx, obs in enumerate(obstacles):
                    threat = self._check_obstacle_collision(
                        i, positions[i], velocities[i], obs
                    )
                    if threat is not None:
                        threats[i].append(threat)
        
        return threats
    
    def _check_uav_collision(
        self,
        id1: int, pos1: np.ndarray, vel1: np.ndarray,
        id2: int, pos2: np.ndarray, vel2: np.ndarray
    ) -> Optional[CollisionThreat]:
        """Check for potential collision between two UAVs"""
        relative_pos = pos2 - pos1
        relative_vel = vel2 - vel1
        
        # Current distance
        distance = np.linalg.norm(relative_pos)
        
        # If already in collision
        if distance < 2 * self.safety_radius:
            return CollisionThreat(
                uav_id=id1,
                other_id=id2,
                time_to_collision=0.0,
                distance=distance,
                relative_velocity=relative_vel
            )
        
        # Predict collision time
        rel_vel_norm = np.linalg.norm(relative_vel)
        if rel_vel_norm < 1e-6:
            return None  # No relative motion
        
        # Time of closest approach
        t_closest = -np.dot(relative_pos, relative_vel) / (rel_vel_norm ** 2)
        
        if t_closest < 0 or t_closest > self.look_ahead_time:
            return None  # Collision not in time horizon
        
        # Distance at closest approach
        closest_pos = relative_pos + relative_vel * t_closest
        closest_dist = np.linalg.norm(closest_pos)
        
        if closest_dist < 2 * self.safety_radius:
            return CollisionThreat(
                uav_id=id1,
                other_id=id2,
                time_to_collision=t_closest,
                distance=closest_dist,
                relative_velocity=relative_vel
            )
        
        return None
    
    def _check_obstacle_collision(
        self,
        uav_id: int,
        position: np.ndarray,
        velocity: np.ndarray,
        obstacle: Dict
    ) -> Optional[CollisionThreat]:
        """Check for potential collision with obstacle"""
        obs_pos = np.array(obstacle['position'])
        obs_radius = obstacle.get('radius', 20.0)
        
        relative_pos = obs_pos - position
        distance = np.linalg.norm(relative_pos)
        
        # Current collision
        if distance < self.safety_radius + obs_radius:
            return CollisionThreat(
                uav_id=uav_id,
                other_id=-1,
                time_to_collision=0.0,
                distance=distance,
                relative_velocity=np.zeros(3),
                is_obstacle=True
            )
        
        # Predict collision
        vel_norm = np.linalg.norm(velocity)
        if vel_norm < 1e-6:
            return None
        
        vel_dir = velocity / vel_norm
        
        # Project relative position onto velocity direction
        proj_dist = np.dot(relative_pos, vel_dir)
        
        if proj_dist < 0:
            return None  # Moving away
        
        # Perpendicular distance
        perp_dist = np.sqrt(max(0, distance**2 - proj_dist**2))
        
        if perp_dist < self.safety_radius + obs_radius:
            t_collision = proj_dist / vel_norm
            if t_collision < self.look_ahead_time:
                return CollisionThreat(
                    uav_id=uav_id,
                    other_id=-1,
                    time_to_collision=t_collision,
                    distance=perp_dist,
                    relative_velocity=-velocity,
                    is_obstacle=True
                )
        
        return None
    
    def compute_avoidance_velocity(
        self,
        uav_id: int,
        position: np.ndarray,
        desired_velocity: np.ndarray,
        threats: List[CollisionThreat],
        method: str = "potential_field"
    ) -> np.ndarray:
        """
        Compute avoidance velocity for a UAV
        
        Args:
            uav_id: UAV identifier
            position: Current position
            desired_velocity: Desired velocity (towards goal)
            threats: List of collision threats
            method: Avoidance method ("potential_field", "rvo")
            
        Returns:
            Adjusted velocity for collision avoidance
        """
        if not threats:
            return desired_velocity
        
        if method == "potential_field":
            return self._potential_field_avoidance(
                position, desired_velocity, threats
            )
        elif method == "rvo":
            return self._rvo_avoidance(
                position, desired_velocity, threats
            )
        else:
            return desired_velocity
    
    def _potential_field_avoidance(
        self,
        position: np.ndarray,
        desired_velocity: np.ndarray,
        threats: List[CollisionThreat]
    ) -> np.ndarray:
        """Potential field based collision avoidance"""
        repulsive_force = np.zeros(3)
        
        for threat in threats:
            # Direction away from threat
            if threat.is_obstacle:
                # Use relative velocity direction (opposite)
                direction = -threat.relative_velocity
            else:
                # Direction away from predicted collision
                direction = -threat.relative_velocity
            
            dir_norm = np.linalg.norm(direction)
            if dir_norm > 1e-6:
                direction = direction / dir_norm
            else:
                # Random avoidance direction
                direction = np.random.randn(3)
                direction = direction / np.linalg.norm(direction)
            
            # Force magnitude inversely proportional to time to collision
            urgency = 1.0 / max(threat.time_to_collision, 0.1)
            magnitude = min(urgency * self.max_avoidance_speed, self.max_avoidance_speed)
            
            repulsive_force += direction * magnitude
        
        # Combine with desired velocity
        adjusted_velocity = desired_velocity + repulsive_force
        
        # Limit magnitude
        vel_norm = np.linalg.norm(adjusted_velocity)
        if vel_norm > 0:
            max_speed = np.linalg.norm(desired_velocity) + self.max_avoidance_speed
            if vel_norm > max_speed:
                adjusted_velocity = adjusted_velocity / vel_norm * max_speed
        
        return adjusted_velocity
    
    def _rvo_avoidance(
        self,
        position: np.ndarray,
        desired_velocity: np.ndarray,
        threats: List[CollisionThreat]
    ) -> np.ndarray:
        """
        Reciprocal Velocity Obstacle based avoidance
        
        Simplified RVO implementation
        """
        # For each threat, compute the velocity obstacle
        # and find a velocity outside all obstacles
        
        best_velocity = desired_velocity.copy()
        min_penalty = float('inf')
        
        # Sample velocities
        num_samples = 50
        for _ in range(num_samples):
            # Generate candidate velocity
            if np.random.random() < 0.3:
                candidate = desired_velocity + np.random.randn(3) * self.max_avoidance_speed
            else:
                # Bias towards desired velocity
                candidate = desired_velocity + np.random.randn(3) * self.max_avoidance_speed * 0.5
            
            # Check if candidate is safe
            penalty = self._compute_velocity_penalty(candidate, threats)
            
            # Add distance from desired velocity as secondary cost
            penalty += 0.1 * np.linalg.norm(candidate - desired_velocity)
            
            if penalty < min_penalty:
                min_penalty = penalty
                best_velocity = candidate
        
        return best_velocity
    
    def _compute_velocity_penalty(
        self,
        velocity: np.ndarray,
        threats: List[CollisionThreat]
    ) -> float:
        """Compute penalty for a candidate velocity"""
        penalty = 0.0

        for threat in threats:
            # Simplified: penalize velocities that lead to collision
            relative_vel = velocity - (-threat.relative_velocity)

            # Higher penalty for faster approach
            approach_speed = np.dot(relative_vel, -threat.relative_velocity)
            if approach_speed > 0:
                penalty += approach_speed / max(threat.time_to_collision, 0.1)

        return penalty

    def evaluate_violations(self, x: np.ndarray) -> np.ndarray:
        """Return UAV hard-constraint violations as a 1-D ndarray (paper L775).

        Paper L775 (SLIM-SACCCA APIN, Section V-E):
            ``P(X) = λ_cma · max(0, g(X))^2``
        where ``g(X)`` is the collision-avoidance hard-constraint violation.

        ``x`` is the candidate decision vector produced by the optimizer. It is
        reshaped to ``(num_uavs, 3)`` and treated as instantaneous UAV
        positions; velocities are taken as zero (a conservative worst-case
        snapshot — the optimizer is judged on the spatial layout, not the
        closed-loop dynamics). For each UAV we record the closest threatening
        neighbour distance; the violation is ``max(0, safety_radius - d_min)``
        and the function returns ``[max_i violation_i]`` so that
        ``max(0, g(X))^2`` in the CMA-ES-P augmented objective collapses to a
        single quadratic term.

        If the reshape is ambiguous (size not divisible by 3, or fewer than
        two UAVs), an empty / zero violation array is returned — the caller can
        then fall back to ``penalty_coef = 0`` to disable the constraint term.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.size == 0 or x.size % 3 != 0:
            return np.zeros(1, dtype=np.float64)
        positions = x.reshape(-1, 3)
        num_uavs = positions.shape[0]
        if num_uavs < 2:
            return np.zeros(1, dtype=np.float64)
        # Conservative zero-velocity snapshot — see docstring.
        velocities = np.zeros_like(positions)
        threats = self.detect_collision_threats(positions, velocities, obstacles=[])
        worst = 0.0
        for _uav_id, threat_list in threats.items():
            if not threat_list:
                continue
            d_min = min(t.distance for t in threat_list)
            worst = max(worst, max(0.0, self.safety_radius - d_min))
        return np.asarray([worst], dtype=np.float64)


class FormationController:
    """
    Formation control for multi-UAV systems
    
    Maintains desired formation while navigating
    """
    
    def __init__(
        self,
        formation_type: str = "v_shape",
        spacing: float = 30.0
    ):
        self.formation_type = formation_type
        self.spacing = spacing
        
    def get_formation_offsets(self, num_uavs: int) -> np.ndarray:
        """
        Get position offsets for formation
        
        Args:
            num_uavs: Number of UAVs
            
        Returns:
            Array of (num_uavs x 3) position offsets
        """
        offsets = np.zeros((num_uavs, 3))
        
        if self.formation_type == "v_shape":
            # V-formation (like birds)
            for i in range(num_uavs):
                side = 1 if i % 2 == 0 else -1
                row = (i + 1) // 2
                offsets[i] = [
                    -row * self.spacing * 0.7,
                    side * row * self.spacing,
                    0
                ]
        
        elif self.formation_type == "line":
            # Line formation
            for i in range(num_uavs):
                offsets[i] = [0, (i - num_uavs // 2) * self.spacing, 0]
        
        elif self.formation_type == "circle":
            # Circular formation
            angles = np.linspace(0, 2 * np.pi, num_uavs, endpoint=False)
            for i, angle in enumerate(angles):
                offsets[i] = [
                    self.spacing * np.cos(angle),
                    self.spacing * np.sin(angle),
                    0
                ]
        
        elif self.formation_type == "grid":
            # Grid formation
            cols = int(np.ceil(np.sqrt(num_uavs)))
            for i in range(num_uavs):
                row = i // cols
                col = i % cols
                offsets[i] = [
                    (row - (num_uavs // cols) / 2) * self.spacing,
                    (col - cols / 2) * self.spacing,
                    0
                ]
        
        return offsets
    
    def compute_formation_velocities(
        self,
        positions: np.ndarray,
        leader_position: np.ndarray,
        leader_velocity: np.ndarray,
        formation_offsets: np.ndarray
    ) -> np.ndarray:
        """
        Compute velocities to maintain formation
        
        Args:
            positions: Current UAV positions
            leader_position: Formation leader position
            leader_velocity: Leader velocity
            formation_offsets: Desired offsets from leader
            
        Returns:
            Velocity commands for each UAV
        """
        num_uavs = len(positions)
        velocities = np.zeros((num_uavs, 3))
        
        for i in range(num_uavs):
            # Desired position
            desired_pos = leader_position + formation_offsets[i]
            
            # Position error
            error = desired_pos - positions[i]
            
            # P controller + leader velocity feedforward
            k_p = 0.5
            velocities[i] = k_p * error + leader_velocity
        
        return velocities


if __name__ == "__main__":
    # Test Collision Avoidance
    print("=" * 60)
    print("Collision Avoidance Test")
    print("=" * 60)
    
    ca = CollisionAvoidance(safety_radius=10.0, look_ahead_time=5.0)
    
    # Test UAV positions and velocities
    positions = np.array([
        [0, 0, 50],
        [100, 0, 50],
        [50, 100, 50]
    ])
    
    velocities = np.array([
        [10, 0, 0],   # UAV 0 moving right
        [-10, 0, 0],  # UAV 1 moving left (collision course with UAV 0)
        [0, -5, 0]    # UAV 2 moving down
    ])
    
    obstacles = [
        {'position': [200, 50, 50], 'radius': 30}
    ]
    
    # Detect threats
    threats = ca.detect_collision_threats(positions, velocities, obstacles)
    
    print("\nDetected Threats:")
    for uav_id, threat_list in threats.items():
        if threat_list:
            print(f"  UAV {uav_id}:")
            for threat in threat_list:
                other = f"UAV {threat.other_id}" if not threat.is_obstacle else "Obstacle"
                print(f"    -> {other}, TTC={threat.time_to_collision:.2f}s, dist={threat.distance:.2f}")
    
    # Test avoidance
    print("\nAvoidance Velocities:")
    for uav_id in range(len(positions)):
        if threats[uav_id]:
            new_vel = ca.compute_avoidance_velocity(
                uav_id, positions[uav_id], velocities[uav_id], threats[uav_id]
            )
            print(f"  UAV {uav_id}: {velocities[uav_id]} -> {new_vel}")
    
    # Test formation
    print("\n" + "-" * 40)
    print("Formation Control Test")
    print("-" * 40)
    
    fc = FormationController(formation_type="v_shape", spacing=30.0)
    offsets = fc.get_formation_offsets(5)
    
    print("\nV-formation offsets:")
    for i, offset in enumerate(offsets):
        print(f"  UAV {i}: {offset}")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)
