"""
Comprehensive Test Script
Verify all functions are working properly
"""

import numpy as np
import yaml
import sys


def test_imports():
    """Test all module imports"""
    print("\n" + "="*70)
    print("Test 1: Module Imports")
    print("="*70)
    
    try:
        from utils.benchmark_functions import get_function
        from core.ccca_base import CCCABase
        from core.integration import LLMRLCCCAOptimizer
        from models.ppo_network import PPOController
        from models.actor_critic import ActorCriticController
        from models.ma_dqn import MultiAgentDQN
        from uav import UAVSwarm, TaskEnvironment, MultiUAVOptimizer
        from wsn import ForestFireWSNOptimizer
        
        print("[PASS] All core modules imported successfully")
        return True
    except Exception as e:
        print(f"[FAIL] Module import failed: {e}")
        return False


def test_basic_ccca():
    """Test basic CCCA"""
    print("\n" + "="*70)
    print("Test 2: Basic CCCA Algorithm")
    print("="*70)
    
    try:
        from utils.benchmark_functions import get_function
        from core.ccca_base import CCCABase
        
        func = get_function('sphere', 5)
        config = {'N_pop': 10, 'max_iter': 20, 'k_help': 10, 'S_threshold': 5,
                 'R_helpers': 3, 'sigma': 0.4, 'eta': 0.8, 'theta': 0.6,
                 'z_elimination': 3, 'omega_range': [0.1, 0.9]}
        
        ccca = CCCABase(func, 5, func.bounds, config)
        best_pos, best_fit, history = ccca.optimize(verbose=False)
        
        if best_fit < 1000:  # Simple check
            print(f"[PASS] CCCA ran successfully, best fitness: {best_fit:.6e}")
            return True
        else:
            print(f"[FAIL] CCCA result abnormal")
            return False
            
    except Exception as e:
        print(f"[FAIL] CCCA test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_rl_fix():
    """Test RL fix (core fix verification)"""
    print("\n" + "="*70)
    print("Test 3: Actor-Critic Fix Verification")
    print("="*70)
    
    try:
        from core.integration import LLMRLCCCAOptimizer
        from utils.benchmark_functions import get_function
        
        with open('configs/config.yaml', 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        config['ccca']['N_pop'] = 10
        config['ccca']['max_iter'] = 20
        config['llm']['enabled'] = False
        config['rl']['enabled'] = True
        
        func = get_function('sphere', 5)
        optimizer = LLMRLCCCAOptimizer(func, 5, func.bounds, config)
        best_pos, best_fit, history = optimizer.optimize(verbose=False)
        
        print(f"[PASS] RL integration ran successfully, no tensor dimension errors")
        print(f"       Best fitness: {best_fit:.6e}")
        return True
        
    except RuntimeError as e:
        if "size of tensor" in str(e):
            print(f"[FAIL] Tensor dimension issue still exists: {e}")
            return False
        else:
            raise
    except Exception as e:
        print(f"[FAIL] RL test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_uav_model():
    """Test UAV model"""
    print("\n" + "="*70)
    print("Test 4: UAV Model")
    print("="*70)
    
    try:
        from uav import UAVSwarm, TaskEnvironment
        
        # Create swarm
        swarm = UAVSwarm(
            num_uavs=3,
            base_position=np.array([0, 0, 50]),
            max_speed=20.0,
            battery_capacity=500.0
        )
        
        # Create environment
        env = TaskEnvironment(
            area_size=(500, 500),
            num_targets=10,
            num_obstacles=2,
            random_seed=42
        )
        
        assert swarm.num_uavs == 3, "UAV count incorrect"
        assert len(env.targets) == 10, "Target count incorrect"
        
        print("[PASS] UAV model working properly")
        print(f"       UAVs: {swarm.num_uavs}")
        print(f"       Targets: {len(env.targets)}")
        return True
        
    except Exception as e:
        print(f"[FAIL] UAV model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_uav_optimizer():
    """Test UAV optimizer"""
    print("\n" + "="*70)
    print("Test 5: UAV Optimizer")
    print("="*70)
    
    try:
        from uav import MultiUAVOptimizer, create_uav_scenario
        
        # Create scenario
        swarm, env = create_uav_scenario(
            scenario_name="surveillance",
            num_uavs=3,
            num_targets=8,
            seed=42
        )
        
        # Create optimizer (CCCA baseline for quick test)
        optimizer = MultiUAVOptimizer(
            swarm=swarm,
            environment=env,
            use_llm=False,
            use_rl=False
        )
        
        # Quick test settings
        optimizer.config['ccca']['max_iter'] = 30
        optimizer.config['ccca']['N_pop'] = 15
        
        # Run optimization
        assignment, fitness, history = optimizer.optimize(verbose=False)
        
        print(f"[PASS] UAV optimizer ran successfully")
        print(f"       Best fitness: {fitness:.6f}")
        print(f"       Tasks assigned: {sum(len(v) for v in assignment.values())}")
        return True
        
    except Exception as e:
        print(f"[FAIL] UAV optimizer test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_visualization():
    """Test visualization functionality"""
    print("\n" + "="*70)
    print("Test 6: Visualization Functionality")
    print("="*70)
    
    try:
        from utils.visualization import plot_combined
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        
        # Create test data
        history = {
            'fitness': list(np.exp(-np.linspace(0, 5, 50))),
            'diversity': list(0.5 * np.exp(-np.linspace(0, 2, 50)))
        }
        
        plot_combined(history, save_path='test_plot.png', show=False)
        
        import os
        if os.path.exists('test_plot.png'):
            print("[PASS] Visualization functionality normal")
            os.remove('test_plot.png')
            return True
        else:
            print("[FAIL] Chart not generated")
            return False
            
    except Exception as e:
        print(f"[FAIL] Visualization test failed: {e}")
        return False


def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("SLIM-SACCCA Comprehensive Test")
    print("="*70)
    print("This test will verify all core functions are working properly")
    print("Including: core framework, UAV application, visualization modules")
    
    results = []
    
    # Run all tests
    results.append(("Module Imports", test_imports()))
    results.append(("Basic CCCA", test_basic_ccca()))
    results.append(("RL Fix Verification", test_rl_fix()))
    results.append(("UAV Model", test_uav_model()))
    results.append(("UAV Optimization", test_uav_optimizer()))
    results.append(("Visualization", test_visualization()))
    
    # Summary
    print("\n" + "="*70)
    print("Test Results Summary")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"{status} {name}")
    
    print("\n" + "-"*70)
    print(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\nAll tests passed! System running normally.")
        print("\nNext steps:")
        print("  1. Run 'python quick_start.py' to experience basic functions")
        print("  2. Run 'python examples/uav_task_assignment.py' for UAV demo")
        print("  3. Check README.md for detailed usage")
        return 0
    else:
        print(f"\nWarning: {total - passed} tests failed")
        print("Please check failed tests and fix issues")
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nSevere error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

