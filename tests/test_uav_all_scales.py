"""
Complete UAV Test across all scales
Tests SLIM-SACCCA on Small/Medium/Large using unified_runner.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import time
from core.config_loader import load_config
from experiments.unified_runner import run_single_trial

DEFAULT_YAML = str(Path(__file__).parent.parent / 'configs' / 'default.yaml')


def _run_uav_scale(scale_name, scale_config, config, runs=3):
    """Test SLIM-SACCCA on a specific UAV scale."""
    uavs = scale_config.get('uavs', 5)
    targets = scale_config.get('targets', 20)
    dim = scale_config.get('dim', 40)
    
    print(f"\n{'='*60}")
    print(f"UAV {scale_name.upper()} Scale ({uavs} UAVs, {targets} Targets, dim={dim})")
    print(f"{'='*60}")
    
    fits = []
    start_time = time.time()
    
    for run in range(runs):
        try:
            result = run_single_trial('SLIM-SACCCA', 'uav', scale_config, run, config)
            fits.append(result['fitness'])
            print(f"  Run {run+1}: {result['fitness']:.4f}")
        except Exception as e:
            print(f"  Run {run+1} error: {e}")
            fits.append(float('inf'))
    
    elapsed = time.time() - start_time
    return {
        'mean': np.mean(fits),
        'std': np.std(fits),
        'best': np.min(fits),
        'time_per_run': elapsed / runs
    }


def main():
    print("\n" + "="*70)
    print("SLIM-SACCCA UAV Task Assignment - All Scales Validation")
    print("="*70)
    
    config = load_config(DEFAULT_YAML)
    config['experiment']['n_runs'] = 1
    config['experiment']['max_fes'] = 5000
    config['ccca']['N_pop'] = 20
    config['ccca']['max_iter'] = 50
    config['llm']['enabled'] = False
    config['rl']['enabled'] = False
    
    scales = config['problems']['uav']['scales']
    all_results = {}
    
    for scale_name, scale_config in scales.items():
        result = _run_uav_scale(scale_name, scale_config, config, runs=3)
        all_results[scale_name] = result
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"{'Scale':<10} {'Mean':<14} {'Best':<14} {'Time/run':<10}")
    print("-" * 48)
    for name, r in all_results.items():
        print(f"{name:<10} {r['mean']:<14.4f} {r['best']:<14.4f} {r['time_per_run']:<10.1f}s")
    
    return all_results


if __name__ == "__main__":
    main()
