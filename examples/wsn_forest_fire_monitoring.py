"""
Forest Fire Monitoring WSN - Complete Example

This example demonstrates how to use the SLIM-SACCCA framework to optimize
a wireless sensor network for forest fire monitoring.

Scenario:
- Large-scale forest area fire monitoring
- Multiple high-risk zones with priority coverage
- Long-term unattended operation
- Energy-efficient network deployment
"""

import sys
from pathlib import Path
import logging
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from wsn.wsn_optimizer import ForestFireWSNOptimizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Main function: Forest fire monitoring WSN optimization example."""
    
    print("\n" + "=" * 70)
    print(" Forest Fire Monitoring WSN Optimization Example")
    print(" Using SLIM-SACCCA Framework")
    print("=" * 70 + "\n")
    
    # =========================================================================
    # 1. Define forest area
    # =========================================================================
    print("Step 1: Defining forest area...")
    
    forest_area = {
        'width': 2000,
        'height': 2000,
        'terrain': 'mountainous',
        'vegetation': 'dense'
    }
    
    print(f"  Area: {forest_area['width']}m x {forest_area['height']}m")
    print(f"  Terrain: {forest_area['terrain']}")
    print(f"  Vegetation: {forest_area['vegetation']}")
    
    # =========================================================================
    # 2. Define high-risk zones
    # =========================================================================
    print("\nStep 2: Defining high-risk fire zones...")
    
    fire_risk_zones = [
        {
            'x': 400,
            'y': 400,
            'radius': 150,
            'priority': 'high',
            'description': 'Historical fire location'
        },
        {
            'x': 1500,
            'y': 500,
            'radius': 200,
            'priority': 'high',
            'description': 'Dry vegetation area'
        },
        {
            'x': 1000,
            'y': 1200,
            'radius': 180,
            'priority': 'high',
            'description': 'Near tourist area'
        },
        {
            'x': 1800,
            'y': 1600,
            'radius': 120,
            'priority': 'medium',
            'description': 'Near residential area'
        },
        {
            'x': 600,
            'y': 1700,
            'radius': 100,
            'priority': 'medium',
            'description': 'Sparse dry vegetation'
        }
    ]
    
    print(f"  Total risk zones: {len(fire_risk_zones)}")
    for i, zone in enumerate(fire_risk_zones, 1):
        print(f"    Zone {i}: {zone['description']} ({zone['priority']} priority)")
    
    # =========================================================================
    # 3. Configure WSN optimizer
    # =========================================================================
    print("\nStep 3: Configuring WSN optimizer...")
    
    config = {
        'num_nodes': 80,
        'sensing_range': 60.0,
        'communication_range': 120.0,
        'initial_energy': 2000.0,
        'optimization': {
            'max_iterations': 100,
            'population_size': 30,
            'use_llm': False,
            'use_rl': True
        },
        'objectives': {
            'coverage_weight': 10.0,
            'connectivity_weight': 8.0,
            'energy_balance_weight': 5.0,
            'fire_zone_coverage_weight': 20.0
        }
    }
    
    print(f"  Number of nodes: {config['num_nodes']}")
    print(f"  Sensing range: {config['sensing_range']}m")
    print(f"  Communication range: {config['communication_range']}m")
    
    # =========================================================================
    # 4. Create optimizer and run optimization
    # =========================================================================
    print("\nStep 4: Creating optimizer and starting optimization...")
    print("  (This may take a few minutes...)\n")
    
    optimizer = ForestFireWSNOptimizer(
        forest_area=forest_area,
        fire_risk_zones=fire_risk_zones,
        config=config
    )
    
    start_time = time.time()
    results = optimizer.optimize_deployment(verbose=True)
    elapsed_time = time.time() - start_time
    
    print(f"\nOptimization completed in {elapsed_time:.2f} seconds")
    
    # =========================================================================
    # 5. Analyze optimization results
    # =========================================================================
    print("\nStep 5: Analyzing optimization results...")
    
    initial = results['initial_metrics']
    simulation = results['simulation_results']
    performance = results['performance_summary']
    
    print("\n--- Initial Network Performance ---")
    print(f"  Coverage:           {initial['coverage']:>6.2%}")
    print(f"  Connectivity:       {initial['connectivity']:>6.2%}")
    print(f"  Energy Balance:     {initial['energy_balance']:>6.2f}")
    print(f"  Risk Zone Coverage: {initial['risk_zone_coverage']:>6.2%}")
    
    print("\n--- Long-term Simulation Results (500 steps) ---")
    print(f"  Alive Nodes:        {simulation['alive_nodes']:>3}/{config['num_nodes']}")
    print(f"  Coverage:           {simulation['coverage']:>6.2%}")
    print(f"  Connectivity:       {simulation['connectivity']:>6.2%}")
    print(f"  Avg Energy:         {simulation['avg_energy']:>6.1f} mJ")
    
    print("\n--- Network Lifetime Analysis ---")
    print(f"  Est. Lifetime:      {performance['network_lifetime_steps']:>6} steps")
    print(f"  Coverage Decay:     {performance['coverage_degradation']:>6.2%}")
    print(f"  Sustained Coverage: {performance['sustained_coverage']:>6.2%}")
    
    # =========================================================================
    # 6. Performance evaluation
    # =========================================================================
    print("\nStep 6: Performance evaluation...")
    
    requirements = {
        'min_coverage': 0.90,
        'min_connectivity': 0.85,
        'min_risk_coverage': 0.95,
        'min_lifetime': 1000
    }
    
    passed = []
    failed = []
    
    if initial['coverage'] >= requirements['min_coverage']:
        passed.append(f"[PASS] Coverage: {initial['coverage']:.2%} >= {requirements['min_coverage']:.2%}")
    else:
        failed.append(f"[FAIL] Coverage: {initial['coverage']:.2%} < {requirements['min_coverage']:.2%}")
    
    if initial['connectivity'] >= requirements['min_connectivity']:
        passed.append(f"[PASS] Connectivity: {initial['connectivity']:.2%} >= {requirements['min_connectivity']:.2%}")
    else:
        failed.append(f"[FAIL] Connectivity: {initial['connectivity']:.2%} < {requirements['min_connectivity']:.2%}")
    
    if initial['risk_zone_coverage'] >= requirements['min_risk_coverage']:
        passed.append(f"[PASS] Risk Zone Coverage: {initial['risk_zone_coverage']:.2%} >= {requirements['min_risk_coverage']:.2%}")
    else:
        failed.append(f"[FAIL] Risk Zone Coverage: {initial['risk_zone_coverage']:.2%} < {requirements['min_risk_coverage']:.2%}")
    
    if performance['network_lifetime_steps'] >= requirements['min_lifetime']:
        passed.append(f"[PASS] Network Lifetime: {performance['network_lifetime_steps']} >= {requirements['min_lifetime']} steps")
    else:
        failed.append(f"[FAIL] Network Lifetime: {performance['network_lifetime_steps']} < {requirements['min_lifetime']} steps")
    
    print("\nRequirements Check:")
    for msg in passed:
        print(f"  {msg}")
    for msg in failed:
        print(f"  {msg}")
    
    if not failed:
        print("\nAll requirements met! Deployment is ready.")
    else:
        print("\nSome requirements not met. Consider adjusting parameters.")
    
    # =========================================================================
    # 7. Generate deployment report and visualization
    # =========================================================================
    print("\nStep 7: Generating deployment report and visualization...")
    
    report_path = 'forest_fire_wsn_deployment_report.md'
    optimizer.generate_deployment_report(save_path=report_path)
    print(f"  Report saved to: {report_path}")
    
    viz_path = 'forest_fire_wsn_deployment.png'
    optimizer.visualize_deployment(save_path=viz_path)
    print(f"  Visualization saved to: {viz_path}")
    
    # =========================================================================
    # 8. Deployment recommendations
    # =========================================================================
    print("\nStep 8: Deployment recommendations...")
    
    print("\n  Recommendations:")
    print("  1. Battery Management:")
    print("     - Use solar panels for nodes in high-risk zones")
    print("     - Plan battery replacement schedule")
    print(f"     - First replacement after ~{int(performance['network_lifetime_steps'] * 0.6)} steps")
    
    print("\n  2. Communication Setup:")
    print(f"     - Base station at: ({optimizer.network.base_station_pos[0]:.0f}m, {optimizer.network.base_station_pos[1]:.0f}m)")
    print("     - Use LoRa for long-range communication")
    print("     - Implement data aggregation to reduce transmission")
    
    print("\n  3. Fire Detection:")
    print("     - Configure temperature threshold: >50C")
    print("     - Configure smoke detection sensitivity")
    print("     - Set alert priority for high-risk zones")
    
    print("\n  4. Maintenance:")
    print(f"     - Regular inspection every {int(performance['network_lifetime_steps'] * 0.25)} steps")
    print("     - Monitor node status via base station")
    print("     - Keep spare nodes for quick replacement")
    
    # =========================================================================
    # 9. Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print(" Forest Fire Monitoring WSN Optimization Completed!")
    print("=" * 70)
    print(f"\nGenerated Files:")
    print(f"  - {report_path}")
    print(f"  - {viz_path}")
    print(f"\nOptimization Results:")
    print(f"  - {config['num_nodes']} nodes optimally deployed")
    print(f"  - {initial['coverage']:.1%} coverage achieved")
    print(f"  - {initial['risk_zone_coverage']:.1%} high-risk zone coverage")
    print(f"  - {performance['network_lifetime_steps']} steps estimated lifetime")
    print("\nReady for deployment!\n")


if __name__ == "__main__":
    main()
