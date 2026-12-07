"""
WSN Network Model

Simulates the behavior of a wireless sensor network including:
- Node communication
- Energy consumption
- Coverage calculation
- Network connectivity
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class SensorNode:
    """Sensor Node"""
    node_id: int
    x: float
    y: float
    initial_energy: float = 1000.0  # mJ
    current_energy: float = 1000.0
    sensing_range: float = 50.0  # meters
    communication_range: float = 100.0  # meters
    is_active: bool = True
    
    def is_alive(self) -> bool:
        """Check if node is alive"""
        return self.current_energy > 0 and self.is_active
    
    def distance_to(self, other: 'SensorNode') -> float:
        """Calculate distance to another node"""
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)


class WSNNetworkModel:
    """
    Wireless Sensor Network Model
    
    WSN simulation model for forest fire monitoring, including:
    - Node deployment and management
    - Energy consumption simulation
    - Coverage calculation
    - Connectivity analysis
    """
    
    def __init__(
        self,
        area_width: float = 1000.0,  # meters
        area_height: float = 1000.0,
        num_nodes: int = 50,
        sensing_range: float = 50.0,
        communication_range: float = 100.0,
        initial_energy: float = 1000.0,  # mJ
        base_station_pos: Tuple[float, float] = (500.0, 500.0)
    ):
        """
        Initialize WSN network model.
        
        Args:
            area_width: Monitoring area width (meters).
            area_height: Monitoring area height (meters).
            num_nodes: Number of sensor nodes.
            sensing_range: Sensing radius (meters).
            communication_range: Communication radius (meters).
            initial_energy: Initial energy (mJ).
            base_station_pos: Base station position.
        """
        self.area_width = area_width
        self.area_height = area_height
        self.num_nodes = num_nodes
        self.sensing_range = sensing_range
        self.communication_range = communication_range
        self.initial_energy = initial_energy
        self.base_station_pos = base_station_pos
        
        self.nodes: List[SensorNode] = []
        self.adjacency_matrix = None
        
    def initialize_nodes(self, positions: Optional[np.ndarray] = None):
        """
        Initialize sensor nodes.
        
        Args:
            positions: Node positions (num_nodes, 2); randomly generated if None.
        """
        self.nodes = []
        
        if positions is None:
            # Random deployment
            positions = np.random.rand(self.num_nodes, 2)
            positions[:, 0] *= self.area_width
            positions[:, 1] *= self.area_height
        
        for i in range(self.num_nodes):
            node = SensorNode(
                node_id=i,
                x=positions[i, 0],
                y=positions[i, 1],
                initial_energy=self.initial_energy,
                current_energy=self.initial_energy,
                sensing_range=self.sensing_range,
                communication_range=self.communication_range
            )
            self.nodes.append(node)
        
        self._update_adjacency_matrix()
        # This constructor is called for every objective evaluation.  INFO
        # logging here can emit tens of thousands of lines in a single run;
        # keep the diagnostic available without making experiments I/O-bound.
        logger.debug(f"Initialized {self.num_nodes} sensor nodes")
    
    def _update_adjacency_matrix(self):
        """Update adjacency matrix (representing communication links between nodes)"""
        n = len(self.nodes)
        self.adjacency_matrix = np.zeros((n, n), dtype=bool)
        
        for i in range(n):
            for j in range(i + 1, n):
                if self.nodes[i].is_alive() and self.nodes[j].is_alive():
                    dist = self.nodes[i].distance_to(self.nodes[j])
                    if dist <= self.communication_range:
                        self.adjacency_matrix[i, j] = True
                        self.adjacency_matrix[j, i] = True
    
    def calculate_coverage(self, sample_points: int = 1000) -> float:
        """
        Calculate area coverage ratio.
        
        Uses Monte Carlo sampling to estimate the proportion of covered area.
        
        Args:
            sample_points: Number of sampling points.
            
        Returns:
            Coverage ratio (0-1).
        """
        # Generate random sampling points
        points = np.random.rand(sample_points, 2)
        points[:, 0] *= self.area_width
        points[:, 1] *= self.area_height
        
        covered = 0
        for point in points:
            for node in self.nodes:
                if not node.is_alive():
                    continue
                dist = np.sqrt((node.x - point[0])**2 + (node.y - point[1])**2)
                if dist <= node.sensing_range:
                    covered += 1
                    break
        
        coverage_ratio = covered / sample_points
        return coverage_ratio
    
    def calculate_connectivity(self) -> float:
        """
        Calculate network connectivity.
        
        Uses BFS to check the proportion of nodes reachable from the base station.
        
        Returns:
            Connectivity ratio (0-1).
        """
        if len(self.nodes) == 0:
            return 0.0
        
        # Find the node closest to the base station as the starting point
        base_x, base_y = self.base_station_pos
        min_dist = float('inf')
        start_node = 0
        
        for i, node in enumerate(self.nodes):
            if node.is_alive():
                dist = np.sqrt((node.x - base_x)**2 + (node.y - base_y)**2)
                if dist < min_dist:
                    min_dist = dist
                    start_node = i
        
        # BFS to find reachable nodes
        visited = set()
        queue = [start_node]
        visited.add(start_node)
        
        while queue:
            current = queue.pop(0)
            for neighbor in range(len(self.nodes)):
                if (neighbor not in visited and 
                    self.adjacency_matrix[current, neighbor] and
                    self.nodes[neighbor].is_alive()):
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        # Calculate connected node ratio
        alive_nodes = sum(1 for node in self.nodes if node.is_alive())
        if alive_nodes == 0:
            return 0.0
        
        connectivity = len(visited) / alive_nodes
        return connectivity
    
    def calculate_total_energy(self) -> float:
        """Calculate total remaining network energy"""
        return sum(node.current_energy for node in self.nodes if node.is_alive())
    
    def calculate_energy_balance(self) -> float:
        """
        Calculate energy balance.
        
        Uses the reciprocal of standard deviation to measure energy distribution uniformity.
        
        Returns:
            Balance metric (higher values indicate better balance).
        """
        energies = [node.current_energy for node in self.nodes if node.is_alive()]
        if len(energies) < 2:
            return 0.0
        
        std = np.std(energies)
        if std == 0:
            return 100.0  # Perfectly balanced
        
        # Normalized balance metric
        mean_energy = np.mean(energies)
        balance = mean_energy / (std + 1e-6)
        return balance
    
    def simulate_energy_consumption(
        self,
        sensing_cost: float = 0.1,  # mJ per sensing
        tx_cost: float = 0.5,  # mJ per transmission
        rx_cost: float = 0.3,  # mJ per reception
        idle_cost: float = 0.01,  # mJ per idle period
        time_steps: int = 100
    ) -> Dict[str, float]:
        """
        Calculate energy consumption over time steps
        
        Args:
            sensing_cost: Sensing energy cost (mJ/sample).
            tx_cost: Transmission energy cost (mJ/packet).
            rx_cost: Reception energy cost (mJ/packet).
            idle_cost: Idle energy cost (mJ/cycle).
            time_steps: Number of time steps to simulate.
            
        Returns:
            Energy consumption statistics.
        """
        for _ in range(time_steps):
            for node in self.nodes:
                if not node.is_alive():
                    continue
                
                # Sensing energy
                node.current_energy -= sensing_cost
                
                # Communication energy (based on realistic network model: each node periodically transmits data)
                # In actual deployment, parameters are adjusted according to the specific routing protocol
                node.current_energy -= tx_cost
                
                # Reception energy (based on neighbor node communication model)
                num_neighbors = np.sum(self.adjacency_matrix[node.node_id])
                node.current_energy -= rx_cost * num_neighbors
                
                # Idle energy
                node.current_energy -= idle_cost
                
                # Check if node energy is depleted
                if node.current_energy <= 0:
                    node.current_energy = 0
                    node.is_active = False
        
        # Update adjacency matrix
        self._update_adjacency_matrix()
        
        # Statistics
        alive_nodes = sum(1 for node in self.nodes if node.is_alive())
        total_energy = self.calculate_total_energy()
        avg_energy = total_energy / alive_nodes if alive_nodes > 0 else 0
        
        return {
            'alive_nodes': alive_nodes,
            'total_energy': total_energy,
            'avg_energy': avg_energy,
            'coverage': self.calculate_coverage(),
            'connectivity': self.calculate_connectivity(),
            'energy_balance': self.calculate_energy_balance()
        }
    
    def get_network_state(self) -> Dict:
        """
        Get current network state.
        
        Returns:
            Network state dictionary.
        """
        return {
            'num_nodes': len(self.nodes),
            'alive_nodes': sum(1 for node in self.nodes if node.is_alive()),
            'total_energy': self.calculate_total_energy(),
            'coverage': self.calculate_coverage(),
            'connectivity': self.calculate_connectivity(),
            'energy_balance': self.calculate_energy_balance(),
            'node_positions': [(n.x, n.y) for n in self.nodes],
            'node_energies': [n.current_energy for n in self.nodes]
        }
    
    def get_positions_array(self) -> np.ndarray:
        """Get array of all node positions"""
        return np.array([[node.x, node.y] for node in self.nodes])

    def evaluate_violations(self, x: np.ndarray) -> np.ndarray:
        """Return WSN per-node hard-constraint violations (paper L775).

        Paper L775 (SLIM-SACCCA APIN, Section V-E):
            ``P(X) = λ_cma · Σ_{i=1}^{m} max(0, h_i(X))^2``
        where ``h_i(X)`` is the sensor-range connectivity violation of node
        ``i``: the ``i``-th node must have at least one neighbour within the
        communication radius.

        ``x`` is the candidate decision vector (node positions flattened to
        1-D, length ``2 · num_nodes``). It is reshaped to ``(num_nodes, 2)``
        and pushed through ``initialize_nodes`` so the internal adjacency
        matrix is consistent. The returned array has one entry per node:
        ``h_i(X) = max(0, communication_range - d_i_min)`` where ``d_i_min``
        is the Euclidean distance from node ``i`` to its nearest neighbour.
        Zero is returned when the reshape length is inconsistent with
        ``num_nodes`` — the caller can then fall back to ``penalty_coef = 0``.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        n_expected = self.num_nodes * 2
        if x.size != n_expected:
            return np.zeros(self.num_nodes, dtype=np.float64)
        positions = x.reshape(self.num_nodes, 2)
        # Re-seed the network so adjacency reflects this candidate X.
        self.initialize_nodes(positions)
        violations = np.zeros(self.num_nodes, dtype=np.float64)
        nodes = self.nodes
        n = len(nodes)
        for i in range(n):
            d_min = float("inf")
            xi, yi = nodes[i].x, nodes[i].y
            for j in range(n):
                if j == i:
                    continue
                dx = xi - nodes[j].x
                dy = yi - nodes[j].y
                d = (dx * dx + dy * dy) ** 0.5
                if d < d_min:
                    d_min = d
            if d_min == float("inf"):
                # Isolated node — no neighbour at all → full-radius violation.
                violations[i] = self.communication_range
            else:
                violations[i] = max(0.0, self.communication_range - d_min)
        return violations


if __name__ == "__main__":
    # Test network model
    print("=== WSN Network Model Test ===\n")
    
    # Create network
    network = WSNNetworkModel(
        area_width=1000,
        area_height=1000,
        num_nodes=50,
        sensing_range=50,
        communication_range=100
    )
    
    # Initialize nodes
    network.initialize_nodes()
    
    # Get initial state
    state = network.get_network_state()
    print("Initial Network State:")
    print(f"  Nodes: {state['num_nodes']}")
    print(f"  Coverage: {state['coverage']:.2%}")
    print(f"  Connectivity: {state['connectivity']:.2%}")
    print(f"  Total Energy: {state['total_energy']:.1f} mJ")
    print(f"  Energy Balance: {state['energy_balance']:.2f}")
    
    # Simulate energy consumption
    print("\nSimulating energy consumption for 100 time steps...")
    result = network.simulate_energy_consumption(time_steps=100)
    
    print("\nAfter Simulation:")
    print(f"  Alive Nodes: {result['alive_nodes']}/{state['num_nodes']}")
    print(f"  Coverage: {result['coverage']:.2%}")
    print(f"  Connectivity: {result['connectivity']:.2%}")
    print(f"  Avg Energy: {result['avg_energy']:.1f} mJ")
    print(f"  Energy Balance: {result['energy_balance']:.2f}")
    
    print("\n✅ Network model test completed!")
