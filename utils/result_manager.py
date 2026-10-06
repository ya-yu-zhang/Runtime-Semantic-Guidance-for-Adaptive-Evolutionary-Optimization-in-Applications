"""
Result Management System for SLIM-SACCCA Framework
==================================================

Provides standardized result storage, validation, and export functionality
following SCI publication requirements.

Key Features:
- Per-run data preservation with complete metadata
- Standard JSON/CSV/HDF5 export formats
- Data integrity validation
- Statistical summary generation
- Experiment reproducibility tracking

Author: SLIM-SACCCA Research Team
Date: December 2024
"""

import json
import csv
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from datetime import datetime, timezone
import hashlib
import logging
from dataclasses import dataclass, asdict
import uuid

logger = logging.getLogger(__name__)

@dataclass
class ExperimentMetadata:
    """Standard metadata for experiment results."""
    experiment_id: str
    timestamp: str
    algorithm_name: str
    problem_suite: str
    problem_name: str
    dimension: int
    budget_type: str  # "iterations" or "FEs"
    budget_value: int
    num_runs: int
    seed: Optional[int]
    config_hash: str
    framework_version: str
    python_version: str
    system_info: Dict[str, Any]

@dataclass
class RunResult:
    """Single run result with complete data."""
    run_id: int
    seed: int
    best_fitness: float
    final_fitness: float
    convergence_history: List[float]
    computation_time: float  # seconds
    function_evaluations: int
    success: bool  # if target achieved
    additional_metrics: Dict[str, Any]

class ExperimentResultManager:
    """
    Manages experiment results with standardized storage and validation.
    """
    
    def __init__(self, base_dir: Union[str, Path] = "results"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
    def create_experiment_id(self) -> str:
        """Generate unique experiment ID."""
        return f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        
    def compute_config_hash(self, config: Dict) -> str:
        """Compute reproducible hash of configuration."""
        # Remove non-reproducible elements
        clean_config = self._clean_config_for_hash(config)
        config_str = json.dumps(clean_config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
        
    def _clean_config_for_hash(self, config: Dict) -> Dict:
        """Remove timestamp and other non-reproducible elements."""
        clean = {}
        for key, value in config.items():
            if key in ['timestamp', 'experiment_id']:
                continue
            if isinstance(value, dict):
                clean[key] = self._clean_config_for_hash(value)
            else:
                clean[key] = value
        return clean
        
    def create_metadata(
        self,
        algorithm_name: str,
        problem_suite: str,
        problem_name: str,
        dimension: int,
        config: Dict,
        num_runs: int
    ) -> ExperimentMetadata:
        """Create standardized metadata."""
        import sys
        import platform
        
        return ExperimentMetadata(
            experiment_id=self.create_experiment_id(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            algorithm_name=algorithm_name,
            problem_suite=problem_suite,
            problem_name=problem_name,
            dimension=dimension,
            budget_type=config.get('experiment', {}).get('budget_type', 'iterations'),
            budget_value=config.get('experiment', {}).get('max_iter', 500),
            num_runs=num_runs,
            seed=config.get('experiment', {}).get('seed'),
            config_hash=self.compute_config_hash(config),
            framework_version="2.0.0",  # SLIM-SACCCA framework version
            python_version=sys.version,
            system_info={
                'platform': platform.platform(),
                'processor': platform.processor(),
                'python_implementation': platform.python_implementation(),
            }
        )
        
    def save_experiment_results(
        self,
        metadata: ExperimentMetadata,
        run_results: List[RunResult],
        config: Dict,
        additional_data: Optional[Dict] = None
    ) -> Path:
        """
        Save complete experiment results in standardized format.
        
        Returns:
            Path to saved results file
        """
        # Create experiment directory
        exp_dir = self.base_dir / metadata.experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare complete results
        results = {
            'metadata': asdict(metadata),
            'configuration': config,
            'run_results': [asdict(run) for run in run_results],
            'statistical_summary': self._compute_statistical_summary(run_results),
            'additional_data': additional_data or {}
        }
        
        # Save main results file
        results_file = exp_dir / 'results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=self._json_serializer)
            
        # Save human-readable summary
        self._save_summary_report(exp_dir, metadata, run_results)
        
        # Save raw data in CSV format
        self._save_csv_data(exp_dir, metadata, run_results)
        
        # Validate saved data
        if not self.validate_experiment_data(results_file):
            logger.warning(f"Data validation failed for {results_file}")
            
        logger.info(f"Experiment results saved to: {exp_dir}")
        return results_file
        
    def _compute_statistical_summary(self, run_results: List[RunResult]) -> Dict:
        """Compute comprehensive statistical summary."""
        fitness_values = [r.best_fitness for r in run_results]
        times = [r.computation_time for r in run_results]
        fes = [r.function_evaluations for r in run_results]
        
        return {
            'fitness_statistics': {
                'mean': float(np.mean(fitness_values)),
                'std': float(np.std(fitness_values, ddof=1)),
                'median': float(np.median(fitness_values)),
                'min': float(np.min(fitness_values)),
                'max': float(np.max(fitness_values)),
                'q25': float(np.percentile(fitness_values, 25)),
                'q75': float(np.percentile(fitness_values, 75)),
                'iqr': float(np.percentile(fitness_values, 75) - np.percentile(fitness_values, 25))
            },
            'performance_metrics': {
                'success_rate': sum(r.success for r in run_results) / len(run_results),
                'avg_computation_time': float(np.mean(times)),
                'avg_function_evaluations': float(np.mean(fes)),
                'total_runtime': float(np.sum(times))
            },
            'convergence_analysis': {
                'final_fitness_mean': float(np.mean([r.final_fitness for r in run_results])),
                'improvement_ratio': self._compute_improvement_ratio(run_results)
            }
        }
        
    def _compute_improvement_ratio(self, run_results: List[RunResult]) -> float:
        """Compute average improvement ratio from initial to final fitness."""
        ratios = []
        for run in run_results:
            if len(run.convergence_history) > 1:
                initial = run.convergence_history[0]
                final = run.convergence_history[-1]
                if initial != 0:
                    ratios.append((initial - final) / abs(initial))
        return float(np.mean(ratios)) if ratios else 0.0
        
    def _save_summary_report(self, exp_dir: Path, metadata: ExperimentMetadata, run_results: List[RunResult]):
        """Save human-readable summary report."""
        summary_file = exp_dir / 'summary.md'
        
        stats = self._compute_statistical_summary(run_results)
        
        with open(summary_file, 'w') as f:
            f.write(f"# Experiment Summary Report\n\n")
            f.write(f"**Experiment ID**: {metadata.experiment_id}\n")
            f.write(f"**Timestamp**: {metadata.timestamp}\n")
            f.write(f"**Algorithm**: {metadata.algorithm_name}\n")
            f.write(f"**Problem**: {metadata.problem_suite}/{metadata.problem_name}\n")
            f.write(f"**Dimension**: {metadata.dimension}\n")
            f.write(f"**Runs**: {metadata.num_runs}\n\n")
            
            f.write(f"## Results Summary\n\n")
            fs = stats['fitness_statistics']
            f.write(f"- **Best Fitness**: {fs['min']:.6e}\n")
            f.write(f"- **Mean ± Std**: {fs['mean']:.6e} ± {fs['std']:.6e}\n")
            f.write(f"- **Median**: {fs['median']:.6e}\n")
            f.write(f"- **Success Rate**: {stats['performance_metrics']['success_rate']:.2%}\n")
            f.write(f"- **Avg Runtime**: {stats['performance_metrics']['avg_computation_time']:.2f}s\n\n")
            
    def _save_csv_data(self, exp_dir: Path, metadata: ExperimentMetadata, run_results: List[RunResult]):
        """Save raw data in CSV format for easy analysis."""
        csv_file = exp_dir / 'raw_data.csv'
        
        # Prepare rows
        rows = []
        for run in run_results:
            rows.append({
                'run_id': run.run_id,
                'seed': run.seed,
                'best_fitness': run.best_fitness,
                'final_fitness': run.final_fitness,
                'computation_time': run.computation_time,
                'function_evaluations': run.function_evaluations,
                'success': run.success,
                'convergence_length': len(run.convergence_history)
            })
            
        # Write CSV
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
            
        # Save convergence histories separately
        conv_file = exp_dir / 'convergence_histories.csv'
        max_len = max(len(run.convergence_history) for run in run_results)
        
        with open(conv_file, 'w', newline='') as f:
            headers = ['iteration'] + [f'run_{i}' for i in range(len(run_results))]
            writer = csv.writer(f)
            writer.writerow(headers)
            
            for i in range(max_len):
                row = [i]
                for run in run_results:
                    if i < len(run.convergence_history):
                        row.append(run.convergence_history[i])
                    else:
                        row.append('')  # Empty for shorter runs
                writer.writerow(row)
                
    def validate_experiment_data(self, results_file: Path) -> bool:
        """Validate experiment data integrity."""
        try:
            with open(results_file) as f:
                data = json.load(f)
                
            # Check required fields
            required_fields = ['metadata', 'configuration', 'run_results', 'statistical_summary']
            if not all(field in data for field in required_fields):
                return False
                
            # Check metadata completeness
            metadata = data['metadata']
            required_meta = ['experiment_id', 'algorithm_name', 'problem_name', 'num_runs']
            if not all(field in metadata for field in required_meta):
                return False
                
            # Check run results consistency
            run_results = data['run_results']
            if len(run_results) != metadata['num_runs']:
                return False
                
            # Check each run has required fields
            required_run_fields = ['run_id', 'best_fitness', 'convergence_history']
            for run in run_results:
                if not all(field in run for field in required_run_fields):
                    return False
                    
            return True
            
        except Exception as e:
            logger.error(f"Validation error: {e}")
            return False
            
    def load_experiment_results(self, exp_id: str) -> Optional[Dict]:
        """Load experiment results by ID."""
        exp_dir = self.base_dir / exp_id
        results_file = exp_dir / 'results.json'
        
        if not results_file.exists():
            return None
            
        try:
            with open(results_file) as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load {results_file}: {e}")
            return None
            
    def export_to_format(self, exp_id: str, format_type: str = 'csv') -> Optional[Path]:
        """Export experiment data to specified format."""
        data = self.load_experiment_results(exp_id)
        if not data:
            return None
            
        exp_dir = self.base_dir / exp_id
        
        if format_type == 'csv':
            return exp_dir / 'raw_data.csv'  # Already created
        elif format_type == 'latex':
            return self._export_latex_table(exp_dir, data)
        else:
            logger.error(f"Unsupported export format: {format_type}")
            return None
            
    def _export_latex_table(self, exp_dir: Path, data: Dict) -> Path:
        """Export results summary as LaTeX table."""
        latex_file = exp_dir / 'results_table.tex'
        
        stats = data['statistical_summary']['fitness_statistics']
        metadata = data['metadata']
        
        latex_content = f"""
\\begin{{table}}[htbp]
\\centering
\\caption{{Results for {metadata['algorithm_name']} on {metadata['problem_name']}}}
\\begin{{tabular}}{{lc}}
\\toprule
Metric & Value \\\\
\\midrule
Mean & {stats['mean']:.2e} \\\\
Std Dev & {stats['std']:.2e} \\\\
Best & {stats['min']:.2e} \\\\
Worst & {stats['max']:.2e} \\\\
Median & {stats['median']:.2e} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
        
        with open(latex_file, 'w') as f:
            f.write(latex_content.strip())
            
        return latex_file
        
    def _json_serializer(self, obj):
        """Custom JSON serializer for numpy types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
        
    def get_experiment_summary(self, time_range: Optional[int] = None) -> Dict:
        """Get summary of recent experiments."""
        experiments = []
        
        for exp_dir in self.base_dir.iterdir():
            if exp_dir.is_dir() and exp_dir.name.startswith('exp_'):
                results_file = exp_dir / 'results.json'
                if results_file.exists():
                    data = self.load_experiment_results(exp_dir.name)
                    if data:
                        experiments.append({
                            'id': exp_dir.name,
                            'timestamp': data['metadata']['timestamp'],
                            'algorithm': data['metadata']['algorithm_name'],
                            'problem': data['metadata']['problem_name'],
                            'best_fitness': data['statistical_summary']['fitness_statistics']['min']
                        })
                        
        # Sort by timestamp (most recent first)
        experiments.sort(key=lambda x: x['timestamp'], reverse=True)
        
        if time_range:
            experiments = experiments[:time_range]
            
        return {
            'total_experiments': len(experiments),
            'recent_experiments': experiments
        }


if __name__ == "__main__":
    print("ExperimentResultManager - Usage")
    print("=" * 50)
    print("This module manages experiment results storage.")
    print("To generate real results, run the experiment pipeline:")
    print("  python experiments/run_planB_experiments.py")
    print()
    print("API example:")
    print("  manager = ExperimentResultManager()")
    print("  metadata = manager.create_metadata(...)")
    print("  manager.save_experiment_results(metadata, run_results, config)")
