"""
Coverage Calculator for WSN
WSN Coverage Calculator

Provides various methods to calculate coverage metrics for WSN deployments.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class CoverageCalculator:
    """
    WSN Coverage Calculator
    
    Provides multiple coverage calculation methods:
    - Monte Carlo sampling
    - Grid-based method
    - Analytical method (for specific geometries)
    """
    
    def __init__(
        self,
        area_width: float,
        area_height: float,
        sensing_range: float
    ):
        """
        Initialize the coverage calculator.
        
        Args:
            area_width: Area width (meters).
            area_height: Area height (meters).
            sensing_range: Sensing radius (meters).
        """
        self.area_width = area_width
        self.area_height = area_height
        self.sensing_range = sensing_range
        self.area = area_width * area_height
    
    def monte_carlo_coverage(
        self,
        node_positions: np.ndarray,
        num_samples: int = 1000,
        random_seed: Optional[int] = None
    ) -> float:
        """
        Calculate coverage using Monte Carlo sampling.
        
        Args:
            node_positions: Node position array (N, 2).
            num_samples: Number of sampling points.
            random_seed: Random seed.
            
        Returns:
            Coverage ratio (0-1).
        """
        if random_seed is not None:
            np.random.seed(random_seed)
        
        # Generate random sampling points
        points = np.random.rand(num_samples, 2)
        points[:, 0] *= self.area_width
        points[:, 1] *= self.area_height
        
        # Check if each point is covered
        covered = 0
        for point in points:
            for node_pos in node_positions:
                distance = np.sqrt(np.sum((point - node_pos) ** 2))
                if distance <= self.sensing_range:
                    covered += 1
                    break
        
        coverage = covered / num_samples
        return coverage
    
    def grid_coverage(
        self,
        node_positions: np.ndarray,
        grid_resolution: float = 10.0
    ) -> Tuple[float, np.ndarray]:
        """
        Calculate coverage using grid-based method.
        
        Args:
            node_positions: Node position array (N, 2).
            grid_resolution: Grid resolution (meters).
            
        Returns:
            (coverage_ratio, coverage_grid).
        """
        # Create grid
        x_points = int(np.ceil(self.area_width / grid_resolution))
        y_points = int(np.ceil(self.area_height / grid_resolution))
        
        coverage_grid = np.zeros((y_points, x_points), dtype=bool)
        
        # Check if each grid point is covered
        for i in range(y_points):
            for j in range(x_points):
                grid_x = j * grid_resolution
                grid_y = i * grid_resolution
                
                for node_pos in node_positions:
                    distance = np.sqrt((grid_x - node_pos[0])**2 + 
                                     (grid_y - node_pos[1])**2)
                    if distance <= self.sensing_range:
                        coverage_grid[i, j] = True
                        break
        
        coverage = np.sum(coverage_grid) / (x_points * y_points)
        return coverage, coverage_grid
    
    def calculate_overlap(
        self,
        node_positions: np.ndarray,
        num_samples: int = 1000
    ) -> Dict[str, float]:
        """
        Calculate coverage overlap.
        
        Args:
            node_positions: Node position array (N, 2).
            num_samples: Number of sampling points.
            
        Returns:
            Overlap statistics dictionary.
        """
        # Generate sampling points
        points = np.random.rand(num_samples, 2)
        points[:, 0] *= self.area_width
        points[:, 1] *= self.area_height
        
        # Count how many nodes cover each point
        coverage_count = np.zeros(num_samples, dtype=int)
        
        for i, point in enumerate(points):
            for node_pos in node_positions:
                distance = np.sqrt(np.sum((point - node_pos) ** 2))
                if distance <= self.sensing_range:
                    coverage_count[i] += 1
        
        # Statistics
        total_points = num_samples
        covered_points = np.sum(coverage_count > 0)
        coverage_ratio = covered_points / total_points
        
        # Overlap distribution
        overlap_dist = {}
        for k in range(len(node_positions) + 1):
            overlap_dist[k] = np.sum(coverage_count == k) / total_points
        
        # Average overlap
        avg_overlap = np.mean(coverage_count[coverage_count > 0]) if covered_points > 0 else 0
        
        return {
            'coverage_ratio': coverage_ratio,
            'avg_overlap': avg_overlap,
            'max_overlap': int(np.max(coverage_count)),
            'overlap_distribution': overlap_dist
        }
    
    def k_coverage(
        self,
        node_positions: np.ndarray,
        k: int = 2,
        num_samples: int = 1000
    ) -> float:
        """
        Calculate k-coverage (each point covered by at least k nodes).
        
        Args:
            node_positions: Node position array (N, 2).
            k: Required coverage degree.
            num_samples: Number of sampling points.
            
        Returns:
            k-coverage ratio (0-1).
        """
        # Generate sampling points
        points = np.random.rand(num_samples, 2)
        points[:, 0] *= self.area_width
        points[:, 1] *= self.area_height
        
        # Count how many nodes cover each point
        k_covered = 0
        
        for point in points:
            cover_count = 0
            for node_pos in node_positions:
                distance = np.sqrt(np.sum((point - node_pos) ** 2))
                if distance <= self.sensing_range:
                    cover_count += 1
            
            if cover_count >= k:
                k_covered += 1
        
        k_coverage_ratio = k_covered / num_samples
        return k_coverage_ratio
    
    def boundary_coverage(
        self,
        node_positions: np.ndarray,
        boundary_width: float = 50.0,
        num_samples: int = 500
    ) -> float:
        """
        Calculate boundary coverage (coverage in boundary regions).
        
        Args:
            node_positions: Node position array (N, 2).
            boundary_width: Boundary width (meters).
            num_samples: Number of sampling points.
            
        Returns:
            Boundary coverage ratio (0-1).
        """
        # Generate sampling points in boundary regions
        boundary_points = []
        
        # Left boundary
        points = np.random.rand(num_samples // 4, 2)
        points[:, 0] = points[:, 0] * boundary_width
        points[:, 1] = points[:, 1] * self.area_height
        boundary_points.append(points)
        
        # Right boundary
        points = np.random.rand(num_samples // 4, 2)
        points[:, 0] = self.area_width - points[:, 0] * boundary_width
        points[:, 1] = points[:, 1] * self.area_height
        boundary_points.append(points)
        
        # Top boundary
        points = np.random.rand(num_samples // 4, 2)
        points[:, 0] = points[:, 0] * self.area_width
        points[:, 1] = points[:, 1] * boundary_width
        boundary_points.append(points)
        
        # Bottom boundary
        points = np.random.rand(num_samples // 4, 2)
        points[:, 0] = points[:, 0] * self.area_width
        points[:, 1] = self.area_height - points[:, 1] * boundary_width
        boundary_points.append(points)
        
        all_boundary_points = np.vstack(boundary_points)
        
        # Protect against empty boundary points
        if len(all_boundary_points) == 0:
            return 0.0
        
        # Calculate coverage
        covered = 0
        for point in all_boundary_points:
            for node_pos in node_positions:
                distance = np.sqrt(np.sum((point - node_pos) ** 2))
                if distance <= self.sensing_range:
                    covered += 1
                    break
        
        boundary_coverage = covered / len(all_boundary_points)
        return boundary_coverage
    
    def region_coverage(
        self,
        node_positions: np.ndarray,
        region_center: Tuple[float, float],
        region_radius: float,
        num_samples: int = 500
    ) -> float:
        """
        Calculate coverage of a specific region.
        
        Args:
            node_positions: Node position array (N, 2).
            region_center: Region center (x, y).
            region_radius: Region radius (meters).
            num_samples: Number of sampling points.
            
        Returns:
            Region coverage ratio (0-1).
        """
        # Uniform sampling within circular region
        angles = np.random.rand(num_samples) * 2 * np.pi
        radii = np.sqrt(np.random.rand(num_samples)) * region_radius
        
        points = np.zeros((num_samples, 2))
        points[:, 0] = region_center[0] + radii * np.cos(angles)
        points[:, 1] = region_center[1] + radii * np.sin(angles)
        
        # Filter out points outside monitoring area
        valid_mask = (
            (points[:, 0] >= 0) & (points[:, 0] <= self.area_width) &
            (points[:, 1] >= 0) & (points[:, 1] <= self.area_height)
        )
        points = points[valid_mask]
        
        if len(points) == 0:
            return 0.0
        
        # Calculate coverage
        covered = 0
        for point in points:
            for node_pos in node_positions:
                distance = np.sqrt(np.sum((point - node_pos) ** 2))
                if distance <= self.sensing_range:
                    covered += 1
                    break
        
        region_coverage = covered / len(points)
        return region_coverage


if __name__ == "__main__":
    # Test coverage calculator
    print("=== Coverage Calculator Test ===\n")
    
    # Create calculator
    calculator = CoverageCalculator(
        area_width=1000,
        area_height=1000,
        sensing_range=50
    )
    
    # Generate random node positions
    num_nodes = 30
    node_positions = np.random.rand(num_nodes, 2)
    node_positions[:, 0] *= 1000
    node_positions[:, 1] *= 1000
    
    print(f"Testing with {num_nodes} random nodes\n")
    
    # 1. Monte Carlo coverage
    mc_coverage = calculator.monte_carlo_coverage(
        node_positions,
        num_samples=1000,
        random_seed=42
    )
    print(f"1. Monte Carlo Coverage: {mc_coverage:.2%}")
    
    # 2. Grid coverage
    grid_coverage, _ = calculator.grid_coverage(
        node_positions,
        grid_resolution=20
    )
    print(f"2. Grid Coverage: {grid_coverage:.2%}")
    
    # 3. Overlap analysis
    overlap_stats = calculator.calculate_overlap(node_positions)
    print(f"\n3. Overlap Analysis:")
    print(f"   Coverage: {overlap_stats['coverage_ratio']:.2%}")
    print(f"   Avg Overlap: {overlap_stats['avg_overlap']:.2f}")
    print(f"   Max Overlap: {overlap_stats['max_overlap']}")
    
    # 4. k-coverage
    k2_coverage = calculator.k_coverage(node_positions, k=2)
    print(f"\n4. 2-Coverage: {k2_coverage:.2%}")
    
    # 5. Boundary coverage
    boundary_cov = calculator.boundary_coverage(node_positions)
    print(f"\n5. Boundary Coverage: {boundary_cov:.2%}")
    
    # 6. Region coverage
    region_cov = calculator.region_coverage(
        node_positions,
        region_center=(500, 500),
        region_radius=200
    )
    print(f"\n6. Central Region Coverage: {region_cov:.2%}")
    
    print("\n✅ Coverage calculator test completed!")
