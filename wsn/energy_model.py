"""
Energy Model for WSN - First-Order Radio Model
WSN Energy Model - First-Order Radio Model

Implements the First-Order Radio Model for accurate energy consumption estimation.
This is the standard energy model used in WSN research (IEEE 802.15.4 compatible).

References:
    - Heinzelman, W. R., Chandrakasan, A., & Balakrishnan, H. (2000).
      Energy-efficient communication protocol for wireless microsensor networks.
      In Proceedings of the 33rd Hawaii International Conference on System Sciences.
    - IEEE 802.15.4 Standard for Low-Rate Wireless Personal Area Networks

Energy Model Equations:
    E_TX(k, d) = E_elec * k + E_amp * k * d^n
    E_RX(k) = E_elec * k
    
where:
    - k: number of bits
    - d: transmission distance
    - n: path loss exponent (2 for free space, 4 for multipath)
    - E_elec: electronics energy (50 nJ/bit)
    - E_amp: amplifier energy (depends on distance threshold)
"""

from dataclasses import dataclass
from typing import Dict
import numpy as np


@dataclass
class FirstOrderRadioParameters:
    """
    First-Order Radio Model Parameters
    First-Order Radio Model Parameters (based on IEEE 802.15.4 and classic WSN literature)
    
    Reference values from Heinzelman et al. (2000)
    """
    # Electronics energy (nJ/bit -> mJ/bit conversion: /1e6)
    E_elec: float = 50e-6        # 50 nJ/bit = 50e-6 mJ/bit
    
    # Amplifier energy for free-space model (d < d0)
    E_fs: float = 10e-12         # 10 pJ/bit/m² = 10e-12 mJ/bit/m²
    
    # Amplifier energy for multipath model (d >= d0)
    E_mp: float = 0.0013e-12     # 0.0013 pJ/bit/m⁴ = 0.0013e-12 mJ/bit/m⁴
    
    # Distance threshold for switching models
    d0: float = 87.0             # meters (sqrt(E_fs/E_mp))
    
    # Data aggregation energy
    E_DA: float = 5e-6           # 5 nJ/bit/signal
    
    # Sensing energy per sample
    E_sense: float = 0.1         # mJ per sample
    
    # Idle power consumption
    P_idle: float = 0.01         # mJ per time unit
    
    # Sleep mode power (ultra-low)
    P_sleep: float = 0.0001      # mJ per time unit
    
    # Standard packet size (bits)
    packet_size: int = 4000      # 4000 bits = 500 bytes
    
    # Control packet size (bits)
    control_packet_size: int = 200  # 200 bits = 25 bytes


@dataclass 
class EnergyParameters:
    """Energy consumption parameters (Legacy interface for backward compatibility)"""
    # Base energy costs (mJ)
    sensing_cost: float = 0.1        # Sensing energy cost
    tx_cost_base: float = 0.5        # Base transmission energy cost
    rx_cost: float = 0.3             # Reception energy cost
    idle_cost: float = 0.01          # Idle energy cost
    
    # Distance-related parameters
    tx_amplifier: float = 0.01       # Transmission power amplifier coefficient (mJ/m²)
    path_loss_exponent: float = 2.0  # Path loss exponent
    
    # Processing energy cost
    processing_cost: float = 0.05    # Data processing energy cost
    
    # Energy harvesting (future extension)
    solar_harvest_rate: float = 0.0  # Solar energy harvesting rate (mJ/s)


class EnergyModel:
    """
    WSN Energy Model
    
    Calculates energy consumption of sensor nodes under different activities.
    """
    
    def __init__(self, params: EnergyParameters = None):
        """
        Initialize the energy model.
        
        Args:
            params: Energy parameters; uses defaults if None.
        """
        self.params = params or EnergyParameters()
    
    def sensing_energy(self, num_samples: int = 1) -> float:
        """
        Calculate sensing energy consumption.
        
        Args:
            num_samples: Number of samples.
            
        Returns:
            Energy consumption (mJ).
        """
        return self.params.sensing_cost * num_samples
    
    def transmission_energy(self, distance: float, packet_size: int = 1) -> float:
        """
        Calculate transmission energy consumption.
        
        Args:
            distance: Transmission distance (meters).
            packet_size: Packet size (normalized, 1 as baseline).
            
        Returns:
            Energy consumption (mJ).
        """
        # Energy = base cost + distance-dependent cost
        # E_tx = E_base + k * d^n
        distance_cost = self.params.tx_amplifier * (distance ** self.params.path_loss_exponent)
        return (self.params.tx_cost_base + distance_cost) * packet_size
    
    def reception_energy(self, packet_size: int = 1) -> float:
        """
        Calculate reception energy consumption.
        
        Args:
            packet_size: Packet size (normalized).
            
        Returns:
            Energy consumption (mJ).
        """
        return self.params.rx_cost * packet_size
    
    def processing_energy(self, operations: int = 1) -> float:
        """
        Calculate data processing energy consumption.
        
        Args:
            operations: Number of processing operations.
            
        Returns:
            Energy consumption (mJ).
        """
        return self.params.processing_cost * operations
    
    def idle_energy(self, duration: int = 1) -> float:
        """
        Calculate idle energy consumption.
        
        Args:
            duration: Idle duration (time units).
            
        Returns:
            Energy consumption (mJ).
        """
        return self.params.idle_cost * duration
    
    def total_energy_per_cycle(
        self,
        distance_to_next_hop: float,
        num_neighbors: int = 3,
        sensing: bool = True
    ) -> float:
        """
        Calculate total energy consumption for one communication cycle.
        
        Args:
            distance_to_next_hop: Distance to next hop (meters).
            num_neighbors: Number of neighbor nodes.
            sensing: Whether to perform sensing task.
            
        Returns:
            Total energy consumption (mJ).
        """
        energy = 0.0
        
        # Sensing energy
        if sensing:
            energy += self.sensing_energy()
        
        # Transmission energy
        energy += self.transmission_energy(distance_to_next_hop)
        
        # Reception energy (from neighbor node communications)
        energy += self.reception_energy() * num_neighbors
        
        # Data processing energy
        energy += self.processing_energy()
        
        # Idle energy
        energy += self.idle_energy()
        
        return energy
    
    def estimate_node_lifetime(
        self,
        initial_energy: float,
        avg_distance: float,
        num_neighbors: int = 3,
        cycle_duration: float = 1.0
    ) -> int:
        """
        Estimate node lifetime.
        
        Args:
            initial_energy: Initial energy (mJ).
            avg_distance: Average transmission distance (meters).
            num_neighbors: Average number of neighbors.
            cycle_duration: Cycle duration (seconds).
            
        Returns:
            Estimated lifetime (number of cycles).
        """
        energy_per_cycle = self.total_energy_per_cycle(
            distance_to_next_hop=avg_distance,
            num_neighbors=num_neighbors
        )
        
        if energy_per_cycle <= 0:
            return float('inf')
        
        return int(initial_energy / energy_per_cycle)
    
    def get_energy_breakdown(
        self,
        distance: float = 50.0,
        num_neighbors: int = 3
    ) -> Dict[str, float]:
        """
        Get energy consumption breakdown.
        
        Args:
            distance: Transmission distance.
            num_neighbors: Number of neighbors.
            
        Returns:
            Dictionary of energy consumption per component.
        """
        breakdown = {
            'sensing': self.sensing_energy(),
            'transmission': self.transmission_energy(distance),
            'reception': self.reception_energy() * num_neighbors,
            'processing': self.processing_energy(),
            'idle': self.idle_energy(),
        }
        
        breakdown['total'] = sum(breakdown.values())
        
        # Calculate percentages
        total = breakdown['total']
        if total > 0:
            for key in list(breakdown.keys())[:-1]:  # Excluding total
                breakdown[f'{key}_percent'] = (breakdown[key] / total) * 100
        
        return breakdown


class FirstOrderRadioModel:
    """
    First-Order Radio Energy Model (Heinzelman et al., 2000)
    First-Order Radio Energy Model
    
    This is the standard energy model for WSN simulations, widely used in
    top-tier publications (IEEE TPDS, TMC, TOSN, etc.)
    
    Key Features:
    - Distance-dependent transmission energy with threshold
    - Free-space (d²) and multipath (d⁴) propagation models
    - Data aggregation energy
    - IEEE 802.15.4 compatible parameters
    
    Reference:
        Heinzelman, W. R., Chandrakasan, A., & Balakrishnan, H. (2000).
        Energy-efficient communication protocol for wireless microsensor networks.
    """
    
    def __init__(self, params: FirstOrderRadioParameters = None):
        """
        Initialize First-Order Radio Model
        
        Args:
            params: Model parameters (uses defaults if None)
        """
        self.params = params or FirstOrderRadioParameters()
        
        # Compute d0 if not set (crossover distance)
        if self.params.d0 <= 0:
            self.params.d0 = np.sqrt(self.params.E_fs / self.params.E_mp)
    
    def transmission_energy(self, distance: float, num_bits: int = None) -> float:
        """
        Calculate transmission energy using First-Order Radio Model
        
        E_TX(k, d) = E_elec * k + E_amp * k * d^n
        
        where n = 2 for d < d0 (free space)
              n = 4 for d >= d0 (multipath)
        
        Args:
            distance: Transmission distance in meters
            num_bits: Number of bits to transmit (default: standard packet size)
            
        Returns:
            Energy consumption in mJ
        """
        if num_bits is None:
            num_bits = self.params.packet_size
        
        # Electronics energy
        E_tx_elec = self.params.E_elec * num_bits
        
        # Amplifier energy (distance-dependent)
        if distance < self.params.d0:
            # Free-space model (d²)
            E_tx_amp = self.params.E_fs * num_bits * (distance ** 2)
        else:
            # Multipath model (d⁴)
            E_tx_amp = self.params.E_mp * num_bits * (distance ** 4)
        
        return E_tx_elec + E_tx_amp
    
    def reception_energy(self, num_bits: int = None) -> float:
        """
        Calculate reception energy
        
        E_RX(k) = E_elec * k
        
        Args:
            num_bits: Number of bits received (default: standard packet size)
            
        Returns:
            Energy consumption in mJ
        """
        if num_bits is None:
            num_bits = self.params.packet_size
        
        return self.params.E_elec * num_bits
    
    def aggregation_energy(self, num_bits: int = None, num_signals: int = 1) -> float:
        """
        Calculate data aggregation energy
        
        E_DA = E_DA * k * num_signals
        
        Args:
            num_bits: Number of bits per signal
            num_signals: Number of signals to aggregate
            
        Returns:
            Energy consumption in mJ
        """
        if num_bits is None:
            num_bits = self.params.packet_size
        
        return self.params.E_DA * num_bits * num_signals
    
    def sensing_energy(self, num_samples: int = 1) -> float:
        """
        Calculate sensing energy
        
        Args:
            num_samples: Number of sensor samples
            
        Returns:
            Energy consumption in mJ
        """
        return self.params.E_sense * num_samples
    
    def idle_energy(self, duration: float = 1.0) -> float:
        """
        Calculate idle mode energy consumption
        
        Args:
            duration: Idle duration in time units
            
        Returns:
            Energy consumption in mJ
        """
        return self.params.P_idle * duration
    
    def sleep_energy(self, duration: float = 1.0) -> float:
        """
        Calculate sleep mode energy consumption
        
        Args:
            duration: Sleep duration in time units
            
        Returns:
            Energy consumption in mJ
        """
        return self.params.P_sleep * duration
    
    def cluster_head_energy(
        self, 
        num_members: int,
        distance_to_bs: float,
        num_bits: int = None
    ) -> float:
        """
        Calculate cluster head energy consumption (LEACH-style)
        
        Cluster head receives from members, aggregates, and transmits to BS.
        
        Args:
            num_members: Number of cluster members
            distance_to_bs: Distance to base station (meters)
            num_bits: Bits per member packet
            
        Returns:
            Total energy consumption in mJ
        """
        if num_bits is None:
            num_bits = self.params.packet_size
        
        # Receive from all members
        E_rx = self.reception_energy(num_bits) * num_members
        
        # Aggregate data
        E_agg = self.aggregation_energy(num_bits, num_members)
        
        # Transmit aggregated data to BS
        E_tx = self.transmission_energy(distance_to_bs, num_bits)
        
        return E_rx + E_agg + E_tx
    
    def member_energy(self, distance_to_ch: float, num_bits: int = None) -> float:
        """
        Calculate cluster member energy consumption
        
        Member senses and transmits to cluster head.
        
        Args:
            distance_to_ch: Distance to cluster head (meters)
            num_bits: Bits to transmit
            
        Returns:
            Total energy consumption in mJ
        """
        if num_bits is None:
            num_bits = self.params.packet_size
        
        E_sense = self.sensing_energy()
        E_tx = self.transmission_energy(distance_to_ch, num_bits)
        
        return E_sense + E_tx
    
    def round_energy(
        self,
        node_positions: np.ndarray,
        cluster_heads: np.ndarray,
        base_station: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate total network energy for one communication round
        
        Args:
            node_positions: (N, 2) array of node positions
            cluster_heads: Array of cluster head indices
            base_station: (2,) base station position
            
        Returns:
            Energy breakdown dictionary
        """
        N = len(node_positions)
        
        total_ch_energy = 0.0
        total_member_energy = 0.0
        
        # Assign nodes to nearest cluster head
        assignments = {}
        for i in range(N):
            if i in cluster_heads:
                continue
            
            # Find nearest CH
            min_dist = float('inf')
            nearest_ch = cluster_heads[0]
            
            for ch in cluster_heads:
                dist = np.linalg.norm(node_positions[i] - node_positions[ch])
                if dist < min_dist:
                    min_dist = dist
                    nearest_ch = ch
            
            if nearest_ch not in assignments:
                assignments[nearest_ch] = []
            assignments[nearest_ch].append((i, min_dist))
        
        # Calculate CH energy
        for ch in cluster_heads:
            members = assignments.get(ch, [])
            dist_to_bs = np.linalg.norm(node_positions[ch] - base_station)
            total_ch_energy += self.cluster_head_energy(len(members), dist_to_bs)
        
        # Calculate member energy
        for ch, members in assignments.items():
            for node_id, dist_to_ch in members:
                total_member_energy += self.member_energy(dist_to_ch)
        
        return {
            'cluster_head_energy': total_ch_energy,
            'member_energy': total_member_energy,
            'total_energy': total_ch_energy + total_member_energy,
            'num_cluster_heads': len(cluster_heads),
            'avg_ch_energy': total_ch_energy / len(cluster_heads) if cluster_heads.size else 0
        }
    
    def estimate_network_lifetime(
        self,
        node_positions: np.ndarray,
        initial_energy: float,
        cluster_ratio: float = 0.05,
        base_station: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Estimate network lifetime using First-Order Radio Model
        
        Args:
            node_positions: (N, 2) array of node positions
            initial_energy: Initial energy per node (mJ)
            cluster_ratio: Ratio of cluster heads (default 5%)
            base_station: Base station position
            
        Returns:
            Lifetime estimation dictionary
        """
        N = len(node_positions)
        
        if base_station is None:
            # Default: center of the network
            base_station = np.mean(node_positions, axis=0)
        
        # Select cluster heads randomly for estimation
        num_ch = max(1, int(N * cluster_ratio))
        cluster_heads = np.random.choice(N, num_ch, replace=False)
        
        # Calculate one round energy
        round_energy = self.round_energy(node_positions, cluster_heads, base_station)
        
        # Average energy per node per round
        avg_energy_per_round = round_energy['total_energy'] / N
        
        # Estimated lifetime (rounds until first node dies)
        # Conservative estimate: use max energy consumption
        max_node_energy = round_energy['avg_ch_energy']  # CHs consume most
        estimated_lifetime = int(initial_energy / max_node_energy) if max_node_energy > 0 else float('inf')
        
        return {
            'estimated_lifetime_rounds': estimated_lifetime,
            'energy_per_round': round_energy['total_energy'],
            'avg_energy_per_node': avg_energy_per_round,
            'optimal_cluster_heads': num_ch
        }


if __name__ == "__main__":
    # Test energy model
    print("=== Energy Model Test ===\n")
    
    # Create energy model
    model = EnergyModel()
    
    # Test individual energy costs
    print("Individual Energy Costs:")
    print(f"  Sensing: {model.sensing_energy():.4f} mJ")
    print(f"  Transmission (50m): {model.transmission_energy(50):.4f} mJ")
    print(f"  Transmission (100m): {model.transmission_energy(100):.4f} mJ")
    print(f"  Reception: {model.reception_energy():.4f} mJ")
    print(f"  Processing: {model.processing_energy():.4f} mJ")
    print(f"  Idle: {model.idle_energy():.4f} mJ")
    
    # Calculate total energy per cycle
    print(f"\nTotal Energy per Cycle (50m, 3 neighbors):")
    total = model.total_energy_per_cycle(50, 3)
    print(f"  {total:.4f} mJ")
    
    # Estimate node lifetime
    initial_energy = 1000.0  # mJ
    lifetime = model.estimate_node_lifetime(initial_energy, 50, 3)
    print(f"\nEstimated Node Lifetime:")
    print(f"  Initial Energy: {initial_energy} mJ")
    print(f"  Lifetime: {lifetime} cycles")
    print(f"  (With 1 cycle = 1 minute, lifetime ≈ {lifetime/60:.1f} hours)")
    
    # Energy breakdown
    print(f"\nEnergy Breakdown:")
    breakdown = model.get_energy_breakdown(50, 3)
    for key, value in breakdown.items():
        if not key.endswith('_percent'):
            print(f"  {key}: {value:.4f} mJ", end='')
            percent_key = f"{key}_percent"
            if percent_key in breakdown:
                print(f" ({breakdown[percent_key]:.1f}%)")
            else:
                print()
    
    print("\n✅ Energy model test completed!")
