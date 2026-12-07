"""
Quick Test for Enhanced CCCA Performance
Compares EnhancedCCCA vs BaseCCCA on benchmark functions.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import time
from core.ccca_base import CCCABase
from core.enhanced_ccca import EnhancedCCCA


def sphere(x):
    return np.sum(x ** 2)


def rastrigin(x):
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


def rosenbrock(x):
    return sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)


def run_comparison(func, func_name, dim=30, runs=5):
    """Run comparison between Base and Enhanced CCCA."""
    
    config_base = {
        'N_pop': 50,
        'max_iter': 200,
        'k_help': 20,
        'S_threshold': 10,
        'R_helpers': 5,
        'sigma': 0.4,
        'eta': 0.8,
        'theta': 0.6,
        'z_elimination': 10,
        'omega_range': [0.1, 0.9],
    }
    
    config_enhanced = {
        **config_base,
        'use_enhanced': True,
        'enable_shade_adaptation': True,
        'enable_lpsr': False,            # Disable LPSR - can hurt diversity
        'enable_archive': True,
        'enable_smart_restart': True,
        'H': 6,
        'arc_rate': 2.0,
        'restart_threshold': 25,          # More conservative restart
    }
    
    bounds = (-5.12, 5.12) if func_name == 'rastrigin' else (-5, 10)
    
    base_results = []
    enhanced_results = []
    
    print(f"\n{'='*60}")
    print(f"Testing {func_name} (dim={dim}, runs={runs})")
    print(f"{'='*60}")
    
    for run in range(runs):
        # Base CCCA
        np.random.seed(run * 100)
        base = CCCABase(func, dim, bounds, config_base, random_state=run*100)
        _, base_fit, _ = base.optimize(verbose=False)
        base_results.append(base_fit)
        
        # Enhanced CCCA
        np.random.seed(run * 100)
        enhanced = EnhancedCCCA(func, dim, bounds, config_enhanced, random_state=run*100)
        _, enhanced_fit, _ = enhanced.optimize(verbose=False)
        enhanced_results.append(enhanced_fit)
    
    base_mean = np.mean(base_results)
    base_std = np.std(base_results)
    enhanced_mean = np.mean(enhanced_results)
    enhanced_std = np.std(enhanced_results)
    
    improvement = (base_mean - enhanced_mean) / base_mean * 100
    
    print(f"\nBase CCCA:     {base_mean:.6e} ± {base_std:.6e}")
    print(f"Enhanced CCCA: {enhanced_mean:.6e} ± {enhanced_std:.6e}")
    print(f"Improvement:   {improvement:.1f}%")
    
    return {
        'function': func_name,
        'base_mean': base_mean,
        'base_std': base_std,
        'enhanced_mean': enhanced_mean,
        'enhanced_std': enhanced_std,
        'improvement': improvement
    }


def main():
    print("\n" + "="*70)
    print("Enhanced CCCA Performance Validation")
    print("="*70)
    
    results = []
    
    # Test on multiple functions
    results.append(run_comparison(sphere, 'Sphere', dim=30, runs=5))
    results.append(run_comparison(rastrigin, 'Rastrigin', dim=30, runs=5))
    results.append(run_comparison(rosenbrock, 'Rosenbrock', dim=30, runs=5))
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\n{'Function':<15} {'Base Mean':<15} {'Enhanced Mean':<15} {'Improvement':<12}")
    print("-" * 57)
    
    for r in results:
        print(f"{r['function']:<15} {r['base_mean']:<15.4e} {r['enhanced_mean']:<15.4e} {r['improvement']:>10.1f}%")
    
    avg_improvement = np.mean([r['improvement'] for r in results])
    print("-" * 57)
    print(f"{'Average':<15} {'':<15} {'':<15} {avg_improvement:>10.1f}%")
    
    print("\n[OK] Enhanced CCCA validation complete!")
    
    return results


if __name__ == "__main__":
    main()
