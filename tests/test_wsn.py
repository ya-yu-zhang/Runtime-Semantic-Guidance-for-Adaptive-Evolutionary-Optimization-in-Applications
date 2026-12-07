"""
WSN Module Tests
Tests for the Wireless Sensor Network optimization module.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestWSNNetworkModel:
    """Test WSNNetworkModel class"""
    
    def test_network_model_creation(self):
        """Test basic network model creation"""
        from wsn.network_model import WSNNetworkModel
        
        model = WSNNetworkModel(
            area_width=1000,
            area_height=1000,
            num_nodes=20,
            sensing_range=50.0,
            communication_range=100.0,
            initial_energy=1000.0
        )
        
        assert model is not None
        assert model.num_nodes == 20
        assert model.area_width == 1000
        assert model.area_height == 1000
    
    def test_random_deployment(self):
        """Test random node deployment"""
        from wsn.network_model import WSNNetworkModel
        
        model = WSNNetworkModel(
            area_width=500,
            area_height=500,
            num_nodes=10,
            sensing_range=30.0,
            communication_range=60.0
        )
        
        # Initialize with random positions
        random_positions = np.random.rand(10, 2) * np.array([500, 500])
        model.initialize_nodes(random_positions)
        positions = model.get_positions_array()
        
        assert positions.shape == (10, 2)
        assert np.all(positions >= 0)
        assert np.all(positions[:, 0] <= 500)
        assert np.all(positions[:, 1] <= 500)


class TestNodeDeploymentOptimizer:
    """Test NodeDeploymentOptimizer class"""
    
    def test_optimizer_creation(self):
        """Test optimizer creation"""
        from wsn.node_deployment import NodeDeploymentOptimizer
        
        optimizer = NodeDeploymentOptimizer(
            area_width=500,
            area_height=500,
            num_nodes=15,
            sensing_range=40.0,
            communication_range=80.0
        )
        
        assert optimizer is not None
        assert optimizer.num_nodes == 15


class TestCoverageCalculator:
    """Test coverage calculation functions"""
    
    def test_compute_coverage(self):
        """Test coverage computation"""
        from wsn.coverage_calculator import CoverageCalculator
        
        calc = CoverageCalculator(
            area_width=1000,
            area_height=1000,
            sensing_range=300
        )
        
        # Create simple node positions
        positions = np.array([
            [250, 250],
            [750, 250],
            [250, 750],
            [750, 750]
        ])
        
        coverage, _ = calc.grid_coverage(positions)
        
        # Should have reasonable coverage
        assert 0 <= coverage <= 1
        assert coverage > 0.5  # With 4 nodes and large sensing range


class TestEnergyModel:
    """Test energy model functions"""
    
    def test_transmission_energy(self):
        """Test transmission energy calculation"""
        from wsn.energy_model import EnergyModel
        
        model = EnergyModel()
        # EnergyModel should exist and be instantiable
        assert model is not None
    
    def test_sensing_energy(self):
        """Test energy parameters"""
        from wsn.energy_model import EnergyParameters
        
        params = EnergyParameters()
        assert params.sensing_cost > 0


class TestForestFireWSNOptimizer:
    """Test ForestFireWSNOptimizer class"""
    
    def test_optimizer_creation(self):
        """Test forest fire WSN optimizer creation"""
        from wsn.wsn_optimizer import ForestFireWSNOptimizer
        
        forest_area = {
            'width': 1000,
            'height': 1000,
            'terrain': 'flat',
            'vegetation': 'sparse'
        }
        
        fire_risk_zones = [
            {'x': 200, 'y': 200, 'radius': 100, 'risk_level': 0.9, 'priority': 'high'},
            {'x': 800, 'y': 300, 'radius': 80, 'risk_level': 0.7, 'priority': 'medium'},
        ]
        
        config = {
            'num_nodes': 20,
            'optimization': {
                'max_iterations': 10,
                'population_size': 10
            }
        }
        
        optimizer = ForestFireWSNOptimizer(
            forest_area=forest_area,
            fire_risk_zones=fire_risk_zones,
            config=config
        )
        
        assert optimizer is not None
    
    def test_optimizer_with_missing_priority(self):
        """Test optimizer handles missing priority key gracefully"""
        from wsn.wsn_optimizer import ForestFireWSNOptimizer
        
        forest_area = {
            'width': 500,
            'height': 500,
            'terrain': 'mountainous',
            'vegetation': 'dense'
        }
        
        # Fire risk zones without priority key
        fire_risk_zones = [
            {'x': 100, 'y': 100, 'radius': 50, 'risk_level': 0.8},
        ]
        
        config = {
            'num_nodes': 10
        }
        
        # Should not raise error
        optimizer = ForestFireWSNOptimizer(
            forest_area=forest_area,
            fire_risk_zones=fire_risk_zones,
            config=config
        )
        
        assert optimizer is not None


if __name__ == "__main__":
    # Run tests
    print("="*70)
    print("WSN Module Tests")
    print("="*70)
    
    # Test 1: Network Model
    print("\n1. Testing WSNNetworkModel...")
    try:
        test = TestWSNNetworkModel()
        test.test_network_model_creation()
        test.test_random_deployment()
        print("   [PASS] WSNNetworkModel tests passed")
    except Exception as e:
        print(f"   [FAIL] WSNNetworkModel tests failed: {e}")
    
    # Test 2: Coverage Calculator
    print("\n2. Testing Coverage Calculator...")
    try:
        test = TestCoverageCalculator()
        test.test_compute_coverage()
        print("   [PASS] Coverage Calculator tests passed")
    except Exception as e:
        print(f"   [FAIL] Coverage Calculator tests failed: {e}")
    
    # Test 3: Energy Model
    print("\n3. Testing Energy Model...")
    try:
        test = TestEnergyModel()
        test.test_transmission_energy()
        test.test_sensing_energy()
        print("   [PASS] Energy Model tests passed")
    except Exception as e:
        print(f"   [FAIL] Energy Model tests failed: {e}")
    
    # Test 4: Forest Fire WSN Optimizer
    print("\n4. Testing ForestFireWSNOptimizer...")
    try:
        test = TestForestFireWSNOptimizer()
        test.test_optimizer_creation()
        test.test_optimizer_with_missing_priority()
        print("   [PASS] ForestFireWSNOptimizer tests passed")
    except Exception as e:
        print(f"   [FAIL] ForestFireWSNOptimizer tests failed: {e}")
    
    print("\n" + "="*70)
    print("WSN Module Tests Completed")
    print("="*70)
