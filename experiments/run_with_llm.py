"""
LLM-Enabled Experiment Runner
=============================

This script runs experiments with REAL LLM API calls enabled.
Use this to validate the full SLIM-SACCCA framework.

Requirements:
- Set OPENAI_API_KEY environment variable or in .env file
- Recommended model: gpt-4o-mini (cost-effective)

Usage:
    python experiments/run_with_llm.py --api-key YOUR_KEY
    # Or set environment variable:
    # export OPENAI_API_KEY=your-key
    # python experiments/run_with_llm.py
"""

import os
import sys
import argparse
import numpy as np
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

# Load .env file if exists (from project root)
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(env_path)
except ImportError:
    pass

import yaml

def test_llm_connection(api_key: str, model: str = "openai/gpt-4o-mini", 
                        base_url: str = "https://openrouter.ai/api/v1") -> bool:
    """Test LLM API connection (OpenRouter by default)"""
    try:
        import openai
        client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say 'OK' if you can read this."}],
            max_tokens=10,
            extra_headers={
        "HTTP-Referer": "https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications",
                "X-Title": "SLIM-SACCCA"
            }
        )
        print(f"[OK] LLM API connection successful: {response.choices[0].message.content}")
        print(f"     Model: {model}")
        print(f"     API: {base_url}")
        return True
    except Exception as e:
        print(f"[ERROR] LLM API connection failed: {e}")
        return False


def run_llm_experiment(api_key: str, func_id: int = 1, dim: int = 10, 
                       max_iter: int = 100, year: int = 2020, verbose: bool = True):
    """
    Run single experiment with LLM enabled
    """
    from utils.benchmark_functions import get_function
    from core.integration import LLMRLCCCAOptimizer
    
    # Load config
    config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Enable LLM with API key (OpenRouter)
    config['llm']['enabled'] = True
    config['llm']['api_key'] = api_key
    config['llm']['model'] = 'openai/gpt-4o-mini'  # OpenRouter format
    config['llm']['base_url'] = 'https://openrouter.ai/api/v1'
    config['llm']['diagnosis_interval'] = 20  # More frequent for testing
    config['llm']['strategy_update_interval'] = 50
    
    # Enable RL
    config['rl']['enabled'] = True
    
    # Set iterations
    config['ccca']['max_iter'] = max_iter
    config['ccca']['N_pop'] = 30
    
    # Create CEC function
    cec_func = get_function(f"cec{year}_f{func_id}", dim=dim)
    
    print("\n" + "=" * 60)
    print(f" SLIM-SACCCA Experiment (Full Framework)")
    print("=" * 60)
    print(f"  Function: CEC{year} F{func_id}")
    print(f"  Dimension: {dim}")
    print(f"  Max Iterations: {max_iter}")
    print(f"  LLM Model: {config['llm']['model']}")
    print(f"  LLM Enabled: {config['llm']['enabled']}")
    print(f"  RL Enabled: {config['rl']['enabled']}")
    print("=" * 60)
    
    # Create optimizer
    optimizer = LLMRLCCCAOptimizer(
        objective_func=cec_func,
        dim=dim,
        bounds=cec_func.bounds,
        config=config
    )
    
    # Run optimization
    t0 = time.time()
    best_pos, best_fit, history = optimizer.optimize(verbose=verbose)
    elapsed = time.time() - t0
    
    print("\n" + "=" * 60)
    print(" Results")
    print("=" * 60)
    print(f"  Best Fitness: {best_fit:.6e}")
    print(f"  Time: {elapsed:.2f}s")
    print(f"  LLM Request Attempts: {optimizer.llm.request_attempts}")
    print(f"  LLM Successful Responses: {optimizer.llm.api_call_count}")
    print(f"  Total Tokens: {optimizer.llm.total_tokens_used}")
    print("=" * 60)
    
    return best_fit, history


def run_comparison_experiment(api_key: str, year: int = 2020):
    """
    Run comparison: SLIM-SACCCA vs RL-CCCA vs CCCA
    """
    from utils.benchmark_functions import get_function
    from core.integration import LLMRLCCCAOptimizer
    from core.ccca_base import CCCABase
    
    DIM = 10
    MAX_ITER = 100
    FUNC_ID = 1
    
    config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        base_config = yaml.safe_load(f)
    
    cec_func = get_function(f"cec{year}_f{FUNC_ID}", dim=DIM)
    
    results = {}
    
    print("\n" + "=" * 70)
    print(" Comparison Experiment: SLIM-SACCCA vs RL-CCCA vs CCCA")
    print("=" * 70)
    
    # 1. Full SLIM-SACCCA
    print("\n[1/3] SLIM-SACCCA (Full Framework)...")
    config = base_config.copy()
    config['llm']['enabled'] = True
    config['llm']['api_key'] = api_key
    config['rl']['enabled'] = True
    config['ccca']['max_iter'] = MAX_ITER
    
    np.random.seed(42)
    optimizer = LLMRLCCCAOptimizer(
        cec_func, DIM, cec_func.bounds, config
    )
    _, results['SLIM-SACCCA'], _ = optimizer.optimize(verbose=False)
    print(f"  Result: {results['SLIM-SACCCA']:.6e}")
    
    # 2. RL-CCCA (no LLM)
    print("\n[2/3] RL-CCCA (No LLM)...")
    config = base_config.copy()
    config['llm']['enabled'] = False
    config['rl']['enabled'] = True
    config['ccca']['max_iter'] = MAX_ITER
    
    np.random.seed(42)
    optimizer = LLMRLCCCAOptimizer(
        cec_func, DIM, cec_func.bounds, config
    )
    _, results['RL-CCCA'], _ = optimizer.optimize(verbose=False)
    print(f"  Result: {results['RL-CCCA']:.6e}")
    
    # 3. Basic CCCA
    print("\n[3/3] CCCA (Baseline)...")
    ccca_config = {
        'N_pop': 30, 'max_iter': MAX_ITER, 'k_help': 20,
        'S_threshold': 10, 'R_helpers': 5,
        'use_enhanced': True, 'enable_shade_adaptation': True
    }
    
    np.random.seed(42)
    # Use EnhancedCCCA directly
    from core.enhanced_ccca import EnhancedCCCA
    optimizer = EnhancedCCCA(cec_func, DIM, cec_func.bounds, ccca_config)
    _, results['CCCA'], _ = optimizer.optimize(verbose=False)
    print(f"  Result: {results['CCCA']:.6e}")
    
    # Summary
    print("\n" + "=" * 70)
    print(" Summary")
    print("=" * 70)
    sorted_results = sorted(results.items(), key=lambda x: x[1])
    for i, (name, val) in enumerate(sorted_results, 1):
        marker = "[BEST]" if i == 1 else "      "
        print(f"  {marker} {name}: {val:.6e}")
    print("=" * 70)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Run LLM-enabled experiments')
    parser.add_argument('--api-key', type=str, default=None,
                       help='OpenAI API key (or set OPENAI_API_KEY env var)')
    parser.add_argument('--year', type=int, default=2020, choices=[2020, 2022],
                       help='CEC benchmark year')
    parser.add_argument('--func', type=int, default=1, help='CEC function ID')
    parser.add_argument('--dim', type=int, default=10, help='Problem dimension')
    parser.add_argument('--iter', type=int, default=100, help='Max iterations')
    parser.add_argument('--compare', action='store_true', 
                       help='Run comparison experiment')
    parser.add_argument('--test-only', action='store_true',
                       help='Only test LLM connection')
    
    args = parser.parse_args()
    
    # Get API key
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    
    if not api_key:
        print("\n[ERROR] No API key provided!")
        print("  Option 1: python run_with_llm.py --api-key YOUR_KEY")
        print("  Option 2: Set OPENAI_API_KEY environment variable")
        print("  Option 3: Create .env file with OPENAI_API_KEY=your-key")
        sys.exit(1)
    
    # Test connection
    print("\n[Testing LLM API connection...]")
    if not test_llm_connection(api_key):
        sys.exit(1)
    
    if args.test_only:
        print("\nConnection test passed. Exiting.")
        return
    
    # Run experiment
    if args.compare:
        run_comparison_experiment(api_key, year=args.year)
    else:
        run_llm_experiment(api_key, args.func, args.dim, args.iter, year=args.year)


if __name__ == "__main__":
    main()
