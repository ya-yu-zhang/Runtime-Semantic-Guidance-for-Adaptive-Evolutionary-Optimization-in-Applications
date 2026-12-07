"""Quick UAV test to verify improvements."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from core.config_loader import load_config
from experiments.unified_runner import run_single_trial


def test_quick_uav():
    """Quick smoke test on UAV Small scale."""
    print("\n" + "="*60)
    print("Quick UAV Small Test (5 UAVs, 20 Targets, dim=40)")
    print("="*60)
    
    default_yaml = str(Path(__file__).parent.parent / 'configs' / 'default.yaml')
    config = load_config(default_yaml)
    config['experiment']['n_runs'] = 1
    config['experiment']['max_fes'] = 5000
    config['ccca']['N_pop'] = 20
    config['ccca']['max_iter'] = 50
    config['llm']['enabled'] = False
    config['rl']['enabled'] = False
    
    scale_config = config['problems']['uav']['scales']['small']
    
    result = run_single_trial('SLIM-SACCCA', 'uav', scale_config, 0, config)
    best_fit = result['fitness']
    print(f"  SLIM-SACCCA best fitness: {best_fit:.4f}")
    
    assert np.isfinite(best_fit), "Fitness must be finite"
    print("\nQuick UAV test PASSED")


if __name__ == "__main__":
    test_quick_uav()
