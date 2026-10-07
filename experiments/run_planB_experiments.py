"""
Main Entry Point for Plan B Experiments (Refactored)
====================================================

This script serves as the high-level coordinator for running all experiments
using the SLIM-SACCCA framework.

Key Responsibilities:
1.  Parse command-line arguments (`--mode`, `--runs`, etc.).
2.  Load the master configuration from `configs/default.yaml`.
3.  Apply command-line overrides to the configuration.
4.  Invoke the appropriate refactored functions from `unified_runner`.
5.  Aggregate and save the final results to a JSON file.

Usage:
    python experiments/run_planB_experiments.py --mode quick       # Quick test (3 runs)
    python experiments/run_planB_experiments.py --mode full        # Full suite (CEC+UAV+WSN)
    python experiments/run_planB_experiments.py --mode cec         # CEC2020+CEC2022 only
    python experiments/run_planB_experiments.py --mode app         # UAV+WSN only
    python experiments/run_planB_experiments.py --mode transfer    # UAV->WSN transfer
    python experiments/run_planB_experiments.py --mode ablation    # Ablation (Table VII)
    python experiments/run_planB_experiments.py --mode negative-transfer  # Negative transfer
    python experiments/run_planB_experiments.py --mode cost        # Cost-effectiveness
"""

import json
import argparse
import csv
import platform
import subprocess
from pathlib import Path
import numpy as np
import sys
from datetime import datetime, timezone

# Add project root to sys.path to allow for absolute imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Imports from project modules
import yaml
import logging
from collections import defaultdict

def load_config(path):
    """Load YAML configuration file."""
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def setup_logger(name):
    """Create a simple logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

from experiments.unified_runner import run_benchmark_suite, run_transfer_learning_suite
from experiments.paper_protocol import (
    display_algorithm_name,
    paper_protocol_metadata,
    reference_sha256,
    REFERENCE_RESULTS_PATH,
)
from utils.statistical_tests import AutomatedStatisticalAnalyzer


def _collect_raw_runs(all_results):
    """Remove scalar raw-run records from suite summaries and return them."""
    records = []

    def visit(node):
        if isinstance(node, dict):
            records.extend(node.pop('_raw_runs', []))
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(all_results)
    return records


def _git_provenance(root: Path):
    result = {'source_commit': None, 'source_dirty': None}
    try:
        result['source_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip()
        result['source_dirty'] = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


def write_raw_archive(records, config, mode, root: Path):
    """Write a release-oriented per-run archive separate from aggregate JSON."""
    tag = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    run_dir = root / 'results' / 'planB_runs' / f'{mode}_{tag}'
    run_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        'arm', 'problem', 'run', 'seed', 'best_fitness', 'fes',
        'final_fitness', 'computation_time', 'success', 'error',
        'llm_use_api', 'llm_api_calls', 'llm_input_tokens',
        'llm_output_tokens', 'llm_total_tokens', 'llm_cost_usd',
        'llm_request_attempts', 'llm_successful_calls', 'llm_failed_attempts',
        'llm_parse_successes', 'llm_parse_failures', 'llm_fallbacks',
    ]
    with (run_dir / 'raw_runs.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            usage = record.get('llm_usage') or {}
            writer.writerow({
                'arm': display_algorithm_name(record.get('algorithm', '')),
                'problem': f"{record.get('suite', '')}:{record.get('problem', '')}",
                'run': record.get('run_id', ''),
                'seed': record.get('seed', ''),
                'best_fitness': record.get('best_fitness', ''),
                'fes': record.get('fes', ''),
                'final_fitness': record.get('final_fitness', ''),
                'computation_time': record.get('computation_time', ''),
                'success': record.get('success', False),
                'error': record.get('error', ''),
                'llm_use_api': usage.get('use_api', False),
                # ``api_calls`` is retained as the compatibility field and
                # now means request attempts. Prefer the explicit field for
                # archives written by the budget-aware orchestrator.
                'llm_api_calls': usage.get('request_attempts', usage.get('api_calls', 0)),
                'llm_input_tokens': usage.get('input_tokens', 0),
                'llm_output_tokens': usage.get('output_tokens', 0),
                'llm_total_tokens': usage.get('total_tokens', 0),
                'llm_cost_usd': usage.get('estimated_cost_usd', 0.0),
                'llm_request_attempts': usage.get('request_attempts', usage.get('api_calls', 0)),
                'llm_successful_calls': usage.get('successful_calls', 0),
                'llm_failed_attempts': usage.get('failed_attempts', 0),
                'llm_parse_successes': usage.get('parse_successes', 0),
                'llm_parse_failures': usage.get('parse_failures', 0),
                'llm_fallbacks': usage.get('fallback_responses', 0),
            })

    grouped = defaultdict(list)
    for record in records:
        grouped[(display_algorithm_name(record.get('algorithm', '')),
                 f"{record.get('suite', '')}:{record.get('problem', '')}")].append(record)

    summary_fields = [
        'arm', 'problem', 'n_runs', 'mean_best_fitness', 'std_best_fitness',
        'best_fitness', 'worst_fitness', 'mean_fes', 'success_rate'
    ]
    with (run_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for (arm, problem), group in sorted(grouped.items()):
            values = np.asarray([float(item['best_fitness']) for item in group], dtype=float)
            writer.writerow({
                'arm': arm,
                'problem': problem,
                'n_runs': len(group),
                'mean_best_fitness': float(np.mean(values)),
                'std_best_fitness': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                'best_fitness': float(np.min(values)),
                'worst_fitness': float(np.max(values)),
                'mean_fes': float(np.mean([int(item['fes']) for item in group])),
                'success_rate': float(np.mean([bool(item['success']) for item in group])),
            })

    statistics = {
        'mode': mode,
        'n_records': len(records),
        'n_arms': len({item.get('algorithm', '') for item in records}),
        'n_problems': len({(item.get('suite', ''), item.get('problem', '')) for item in records}),
        'groups': len(grouped),
        'source': 'raw_runs.csv',
    }
    (run_dir / 'statistics.json').write_text(
        json.dumps(statistics, indent=2), encoding='utf-8'
    )
    (run_dir / 'report.md').write_text(
        '# Experiment archive\n\n'
        f'- Mode: `{mode}`\n'
        f'- Raw records: `{len(records)}`\n'
        f'- Arms: `{statistics["n_arms"]}`\n'
        f'- Problems: `{statistics["n_problems"]}`\n\n'
        'All aggregate values in `summary.csv` and `statistics.json` are derived '
        'from `raw_runs.csv`; they do not replace the raw records.\n',
        encoding='utf-8'
    )
    (run_dir / 'config_resolved.yaml').write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8'
    )
    # Histories are stored with the measured evaluation axis. They are not
    # interpolated or reconstructed from endpoint means and variances.
    with (run_dir / 'convergence.jsonl').open('w', encoding='utf-8') as curves, \
         (run_dir / 'objective_definitions.jsonl').open('w', encoding='utf-8') as definitions:
        for record in records:
            identity = {key: record.get(key) for key in
                        ('algorithm', 'suite', 'problem', 'run_id', 'seed')}
            values = record.get('convergence_history', [])
            fes = record.get('fe_history', [])
            if record.get('error') or not all(np.isfinite(v) for v in values):
                curves.write(json.dumps({**identity, 'error': record.get('error') or
                    'nonfinite_trace', 'fitness': [], 'fes': [], 'axis_available': False}) + '\n')
                continue
            if fes and len(fes) != len(values):
                raise ValueError(f"FE trace length mismatch: {identity}")
            curves.write(json.dumps({**identity, 'fitness': values, 'fes': fes,
                                     'axis_available': bool(fes)}, allow_nan=False) + '\n')
            definitions.write(json.dumps({**identity, 'objective': record.get(
                'objective_specification', {})}, allow_nan=False) + '\n')
    manifest = {
        'synthetic': False,
        'evidence_status': 'raw_objective_runs',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'mode': mode,
        'python': sys.version,
        'platform': platform.platform(),
        'argv': sys.argv,
        'budget': config.get('experiment', {}),
        'llm_enabled': bool(config.get('llm', {}).get('enabled', False)),
        'llm_api_available': any(
            bool((item.get('llm_usage') or {}).get('use_api', False))
            for item in records
            if item.get('algorithm') == 'SLIM-SACCCA'
        ),
        'llm_calls_recorded': int(sum(
            int((item.get('llm_usage') or {}).get(
                'request_attempts', (item.get('llm_usage') or {}).get('api_calls', 0)
            ) or 0)
            for item in records
        )),
        'llm_successful_calls_recorded': int(sum(
            int((item.get('llm_usage') or {}).get('successful_calls', 0) or 0)
            for item in records
        )),
        'llm_failed_attempts_recorded': int(sum(
            int((item.get('llm_usage') or {}).get('failed_attempts', 0) or 0)
            for item in records
        )),
        'rl_enabled': bool(config.get('rl', {}).get('enabled', False)),
        'seed_policy': 'seed = base_seed + 100 * run_id',
        'paper_protocol': paper_protocol_metadata(),
        'paper_reference_data': 'results/planB/planB_results.json',
        'paper_reference_sha256': (
            reference_sha256() if REFERENCE_RESULTS_PATH.exists() else None
        ),
        'paper_reference_status': 'frozen_aggregate_reference',
        'n_records': len(records),
        'archive_artifacts': [
            'raw_runs.csv', 'summary.csv', 'statistics.json',
            'config_resolved.yaml', 'manifest.json', 'report.md',
            'convergence.jsonl', 'objective_definitions.jsonl'
        ],
    }
    manifest.update(_git_provenance(root))
    (run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return run_dir

def main():
    parser = argparse.ArgumentParser(description='Plan B Experiments Runner (Refactored)')
    parser.add_argument('--mode', choices=[
                            'quick', 'cec', 'app', 'full',
                            'transfer', 'transfer-cec', 'negative-transfer',
                            'ablation', 'trap', 'cost'
                        ], default='full',
                        help='Experiment mode (paper Section V).')
    parser.add_argument('--runs', type=int, default=None,
                        help='Override the number of runs specified in the config.')
    parser.add_argument('--max-fes', type=int, default=None,
                        help='Override the objective-function evaluation cap (use a small value for smoke tests).')
    parser.add_argument('--no-llm', action='store_true', help='Disable the LLM module.')
    parser.add_argument('--no-rl', action='store_true', help='Disable the RL module.')
    args = parser.parse_args()

    logger = setup_logger('ExperimentRunner')

    # --- 1. Load Master Configuration ---
    # The single source of truth for configuration is now in the /config directory
    config_path = Path(__file__).parent.parent / 'configs' / 'default.yaml'
    logger.info(f"Loading configuration from: {config_path}")
    config = load_config(config_path)

    # --- 2. Apply Command-Line Overrides ---
    if args.no_llm:
        config['llm']['enabled'] = False
        logger.info("LLM module disabled via command line.")
    if args.no_rl:
        config['rl']['enabled'] = False
        logger.info("RL module disabled via command line.")
    
    if args.mode == 'quick':
        config['experiment']['n_runs'] = 3
        logger.info(f"Quick mode enabled. Overriding n_runs to {config['experiment']['n_runs']}.")
    if args.runs:
        config['experiment']['n_runs'] = args.runs
        logger.info(f"Overriding n_runs to {args.runs} from command line.")
    if args.max_fes:
        config['experiment']['max_fes'] = args.max_fes
        pop_size = int(config['experiment'].get('pop_size', 100))
        config['experiment']['max_iter'] = max(1, (args.max_fes - pop_size) // pop_size)
        config['ccca']['max_iter'] = config['experiment']['max_iter']
        logger.info(f"Overriding max_fes to {args.max_fes}; effective max_iter={config['experiment']['max_iter']}.")

    logger.info(f"Starting Plan B Experiments in '{args.mode.upper()}' mode.")

    # --- 3. Run Selected Experiment Suites ---
    all_results = {}
    output_dir = Path('results/planB_refactored')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.mode in ['quick', 'cec', 'full']:
        logger.info("--- Running CEC2020 Benchmark Suite ---")
        all_results['cec2020'] = run_benchmark_suite('cec2020', config)
        if args.mode != 'quick':
            logger.info("--- Running CEC2022 Benchmark Suite ---")
            all_results['cec2022'] = run_benchmark_suite('cec2022', config)

    if args.mode in ['quick', 'app', 'full']:
        logger.info("--- Running UAV Application Benchmark Suite ---")
        all_results['uav'] = run_benchmark_suite('uav', config)
        logger.info("--- Running WSN Application Benchmark Suite ---")
        all_results['wsn'] = run_benchmark_suite('wsn', config)

    if args.mode == 'trap':
        logger.info("--- Running Deceptive Trap Function Experiment ---")
        all_results['trap'] = run_benchmark_suite('trap', config)

    if args.mode == 'transfer':
        logger.info("--- Running Transfer Learning Suite (UAV -> WSN) ---")
        all_results['transfer_uav_to_wsn'] = run_transfer_learning_suite(
            source_domain='uav',
            target_domain='wsn',
            config=config,
            source_scale_for_kg='medium'
        )

    if args.mode == 'transfer-cec':
        logger.info("--- Running Transfer Learning Suite (CEC2020 -> CEC2022) ---")
        all_results['transfer_cec2020_to_cec2022'] = run_transfer_learning_suite(
            source_domain='cec2020',
            target_domain='cec2022',
            config=config,
            source_scale_for_kg='F4'
        )

    # ================================================================
    # Negative Transfer Experiment (Paper Section V-E)
    # CEC F1 -> F9: rho=0.25, expected degradation -13.2%
    # Validates the negative transfer threshold rho_critical ~ 0.4
    # ================================================================
    if args.mode == 'negative-transfer':
        logger.info("--- Running Negative Transfer Validation (CEC F1 -> F9) ---")
        all_results['negative_transfer_f1_to_f9'] = run_transfer_learning_suite(
            source_domain='cec2020',
            target_domain='cec2020',
            config=config,
            source_scale_for_kg='F1'
        )

    # ================================================================
    # Ablation Study (Paper Section V-D, Table VII)
    # 6 variants on CEC2020 + UAV + WSN:
    #   Full SLIM-SACCCA, w/o RL, w/o LLM, w/o KG, w/o CLSD, Base CCCA
    # ================================================================
    if args.mode == 'ablation':
        import copy
        logger.info("--- Running Full Ablation Study (Paper Table VII) ---")
        
        ablation_variants = config['problems']['ablation']['variants']
        ablation_suites = config['problems']['ablation'].get('suites', ['cec2020', 'uav', 'wsn'])
        
        ablation_results = {}
        for variant_name, settings in ablation_variants.items():
            logger.info(f"\n== Ablation Variant: {variant_name} ==")
            variant_config = copy.deepcopy(config)
            variant_config['llm']['enabled'] = settings.get('llm', True)
            variant_config['rl']['enabled'] = settings.get('rl', True)
            variant_config['enable_knowledge_graph'] = settings.get('kg', True)
            variant_config['enable_distillation'] = settings.get('clsd', True)
            
            variant_results = {}
            for suite in ablation_suites:
                logger.info(f"  Suite: {suite}")
                # Only run SLIM-SACCCA for ablation
                suite_config = copy.deepcopy(variant_config)
                suite_config['problems'][suite]['algorithms'] = ['SLIM-SACCCA']
                variant_results[suite] = run_benchmark_suite(suite, suite_config)
            
            ablation_results[variant_name] = variant_results
        
        all_results['ablation'] = ablation_results

    # ================================================================
    # Cost-Effectiveness Analysis (Paper Section V-F)
    # Track: avg LLM calls, tokens, cost per run, runtime overhead
    # ================================================================
    if args.mode == 'cost':
        import copy
        logger.info("--- Running Cost-Effectiveness Analysis ---")
        cost_config = copy.deepcopy(config)
        cost_config['problems']['cec2020']['algorithms'] = ['SLIM-SACCCA']
        cost_config['experiment']['n_runs'] = 5  # Fewer runs for cost analysis
        
        cost_results = run_benchmark_suite('cec2020', cost_config)
        all_results['cost_analysis'] = cost_results

    raw_records = _collect_raw_runs(all_results)
    raw_archive_dir = write_raw_archive(raw_records, config, args.mode, Path(__file__).resolve().parent.parent)
    logger.info(f"Raw per-run archive written to: {raw_archive_dir}")

    # --- 4. Generate Statistical Analysis Reports ---
    if config['experiment'].get('statistical_analysis', {}).get('enabled', False):
        logger.info("--- Generating Statistical Analysis Reports ---")
        analyzer = AutomatedStatisticalAnalyzer(output_dir=str(output_dir / 'statistical_analysis'))
        
        statistical_reports = {}
        for suite_name, suite_results in all_results.items():
            if isinstance(suite_results, dict) and len(suite_results) > 0:
                try:
                    analysis_results = analyzer.analyze_experiment_suite(suite_results, suite_name)
                    statistical_reports[suite_name] = analysis_results
                    logger.info(f"  Statistical analysis completed for {suite_name}")
                    
                    # Log key findings
                    if 'suite_wide' in analysis_results:
                        comparison_data = analysis_results['suite_wide'].get('comparison_data')
                        if comparison_data:
                            best_alg = comparison_data['friedman_test']['best_algorithm']
                            p_value = comparison_data['friedman_test']['p_value']
                            significant = comparison_data['friedman_test']['significant']
                            logger.info(f"    Best algorithm: {best_alg}")
                            logger.info(f"    Friedman test p-value: {p_value:.6f}")
                            logger.info(f"    Significant differences: {'Yes' if significant else 'No'}")
                            
                except Exception as e:
                    logger.error(f"  Statistical analysis failed for {suite_name}: {e}")
        
        # Add statistical reports to results
        all_results['_statistical_analysis'] = statistical_reports
    
    # --- 5. Save Results ---
    results_path = output_dir / f'planB_results_{args.mode}.json'
    
    # The live result tree intentionally contains optimizer objects for figure
    # generation and RunResult instances for the detailed result manager.  The
    # aggregate JSON is a portable summary, so these process-local objects must
    # be removed by key rather than passed through ``repr`` or a lossy fallback.
    def clean_for_json(value, key=None):
        if key in {'optimizer_instance', 'run_results'}:
            return None
        if isinstance(value, dict):
            cleaned = {}
            for child_key, child_value in value.items():
                child = clean_for_json(child_value, child_key)
                if child is not None:
                    cleaned[child_key] = child
            return cleaned
        if isinstance(value, list):
            return [clean_for_json(item) for item in value]
        if isinstance(value, tuple):
            return [clean_for_json(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        return value

    cleaned_results = clean_for_json(all_results)

    with open(results_path, 'w') as f:
        json.dump(cleaned_results, f, indent=2, allow_nan=True)
    
    logger.info(f"Results successfully saved to: {results_path}")
    
    # --- 5.5 Generate Paper Figures ---
    logger.info("--- Generating Paper Figures ---")
    figures_dir = Path(__file__).parent.parent / 'paper' / 'figures' / 'generated'
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 5.5a: Generate UAV/WSN optimizer visualizations (task assignment maps,
    #        node deployment maps) from live optimizer instances.  These are
    #        the actual images the paper's \includegraphics references.
    for app_suite in ['uav', 'wsn']:
        suite_data = all_results.get(app_suite, {})
        if not suite_data:
            continue
        for scale_name, scale_results in suite_data.items():
            if scale_name.startswith('_') or not isinstance(scale_results, dict):
                continue
            opt_data = scale_results.get('SLIM-SACCCA', {})
            opt_inst = opt_data.get('optimizer_instance')
            if opt_inst is None:
                continue
            try:
                img_path = str(figures_dir / f'{app_suite}_optimization_{scale_name}.png')
                if app_suite == 'uav' and hasattr(opt_inst, 'visualize_assignment'):
                    opt_inst.visualize_assignment(save_path=img_path, show=False)
                elif app_suite == 'wsn' and hasattr(opt_inst, 'visualize_deployment'):
                    opt_inst.visualize_deployment(save_path=img_path)
                logger.info(f"  {app_suite.upper()} {scale_name} visualization saved")
            except Exception as e:
                logger.warning(f"  {app_suite.upper()} {scale_name} visualization failed: {e}")

    # 5.5b: Combine per-scale images into combined figures for the paper
    try:
        from PIL import Image
        for app_suite in ['uav', 'wsn']:
            scale_imgs = []
            for scale in ['small', 'medium', 'large']:
                p = figures_dir / f'{app_suite}_optimization_{scale}.png'
                if p.exists():
                    scale_imgs.append(Image.open(p))
            if scale_imgs:
                widths = [img.size[0] for img in scale_imgs]
                heights = [img.size[1] for img in scale_imgs]
                padding = 20
                total_w = sum(widths) + padding * (len(scale_imgs) - 1)
                max_h = max(heights)
                combined = Image.new('RGB', (total_w, max_h), 'white')
                x_off = 0
                for img in scale_imgs:
                    y_off = (max_h - img.size[1]) // 2
                    combined.paste(img, (x_off, y_off))
                    x_off += img.size[0] + padding
                combined_png = figures_dir / f'{app_suite}_optimization_combined.png'
                combined.save(str(combined_png), 'PNG', dpi=(300, 300))
                combined.convert('RGB').save(
                    str(figures_dir / f'{app_suite}_optimization_combined.pdf'),
                    'PDF', resolution=300)
                logger.info(f"  {app_suite.upper()} combined figure saved")
    except ImportError:
        logger.warning("  Pillow not installed; skipping image combination.")
    except Exception as e:
        logger.warning(f"  Image combination failed: {e}")

    # 5.5c: Generate CEC convergence curves, ablation, cost, transfer figures
    try:
        from experiments.generate_paper_figures import (
            PaperFigureGenerator, extract_convergence_data, build_summary_from_live
        )
        
        # Build summary stats from live results (same schema as planB_results.json)
        summary = build_summary_from_live(all_results)
        
        # Extract per-iteration convergence histories from live data (if available)
        convergence_data = extract_convergence_data(all_results)
        
        gen = PaperFigureGenerator(
            results=summary,
            output_dir=str(figures_dir),
            convergence_data=convergence_data if convergence_data else None,
        )
        gen.generate_all()
        logger.info(f"Paper figures saved to: {figures_dir}")
    except Exception as e:
        logger.warning(f"Figure generation failed (non-fatal): {e}")
        logger.warning("You can generate figures later with: python experiments/generate_paper_figures.py")
    
    # --- 6. Summary Report ---
    logger.info("=" * 60)
    logger.info(" EXPERIMENT SUMMARY")
    logger.info("=" * 60)
    
    total_experiments = 0
    total_algorithms = set()
    
    for suite_name, suite_results in all_results.items():
        if suite_name.startswith('_'):
            continue
            
        if isinstance(suite_results, dict):
            problems = [k for k in suite_results.keys() if not k.startswith('_')]
            if problems:
                logger.info(f"\n{suite_name.upper()} Suite:")
                logger.info(f"  Problems: {len(problems)}")
                
                # Get algorithms from first problem
                first_problem = problems[0]
                algorithms = [k for k in suite_results[first_problem].keys() 
                             if not k.startswith('_') and isinstance(suite_results[first_problem][k], dict)]
                total_algorithms.update(algorithms)
                
                logger.info(f"  Algorithms: {len(algorithms)}")
                logger.info(f"  Total experiments: {len(problems) * len(algorithms) * config['experiment']['n_runs']}")
                total_experiments += len(problems) * len(algorithms) * config['experiment']['n_runs']
                
                # Show best performer per problem
                for problem in problems[:3]:  # Show first 3 problems
                    problem_results = suite_results[problem]
                    sorted_algs = sorted(
                        [(alg, metrics['mean']) for alg, metrics in problem_results.items() 
                         if isinstance(metrics, dict) and 'mean' in metrics],
                        key=lambda x: x[1]
                    )
                    if sorted_algs:
                        best_alg, best_score = sorted_algs[0]
                        logger.info(f"    {problem}: {best_alg} ({best_score:.2e})")
    
    logger.info(f"\nGrand Total:")
    logger.info(f"  Total Experiments: {total_experiments}")
    logger.info(f"  Unique Algorithms: {len(total_algorithms)}")
    logger.info(f"  Results Directory: {output_dir}")
    
    if config['experiment'].get('statistical_analysis', {}).get('enabled', False):
        logger.info(f"  Statistical Reports: {output_dir / 'statistical_analysis'}")
    
    logger.info("\nPlan B Experiments Complete.")

if __name__ == "__main__":
    main()
