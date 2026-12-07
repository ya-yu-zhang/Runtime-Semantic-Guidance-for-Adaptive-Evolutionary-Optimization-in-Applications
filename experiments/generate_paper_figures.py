"""
Generate Paper Figures from Experiment Results
===============================================

Reads planB_results.json (and optional convergence histories) to produce
data-driven figures for the paper.

Output directory: paper/figures/generated/

Figures produced by this script:
  - cec2020_convergence.pdf  (CEC2020 convergence curves or bar-chart fallback)
  - cec2022_convergence.pdf  (CEC2022 convergence curves or bar-chart fallback)
  - uav_comparison_bar.pdf   (UAV algorithm comparison – supplementary)
  - wsn_comparison_bar.pdf   (WSN algorithm comparison – supplementary)
  - ablation_study.pdf       (Ablation component contributions)
  - cost_analysis.pdf        (LLM cost-effectiveness metrics)
  - transfer_comparison.pdf  (Cross-domain knowledge transfer)

Note: The paper's UAV/WSN optimizer visualizations (task assignment maps,
node deployment maps → uav/wsn_optimization_combined.pdf) are generated
by run_planB_experiments.py from live optimizer instances, not by this script.

Usage:
  # Standalone from saved JSON:
  python experiments/generate_paper_figures.py

  # Programmatically after a full experiment run (with live histories):
  from experiments.generate_paper_figures import PaperFigureGenerator
  gen = PaperFigureGenerator(results, output_dir, convergence_data=conv)
  gen.generate_all()
"""

import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Any

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Style configuration – IEEE TEVC two-column, 300 DPI
# ---------------------------------------------------------------------------
ALGORITHM_ORDER = [
    'SLIM-SACCCA', 'MadDE', 'LSHADE-RSP', 'LLaMEA',
    'DE', 'GA', 'PSO', 'WOA', 'GWO'
]

COLORS = {
    'SLIM-SACCCA': '#D62728',
    'MadDE':       '#1F77B4',
    'LSHADE-RSP':  '#9467BD',
    'LLaMEA':      '#8C564B',
    'DE':          '#7F7F7F',
    'GA':          '#636363',
    'PSO':         '#BCBD22',
    'WOA':         '#E377C2',
    'GWO':         '#17BECF',
}

MARKERS = {
    'SLIM-SACCCA': 'o', 'MadDE': 's', 'LSHADE-RSP': '^', 'LLaMEA': 'D',
    'DE': 'v', 'GA': '<', 'PSO': '>', 'WOA': 'p', 'GWO': 'h',
}

ABLATION_ORDER = [
    'Full', 'No-RL', 'No-LLM', 'No-KG', 'No-CD', 'Base (SACCCA)'
]

ABLATION_COLORS = {
    'Full':           '#D62728',
    'No-RL':          '#FF7F0E',
    'No-LLM':         '#2CA02C',
    'No-KG':          '#1F77B4',
    'No-CD':          '#9467BD',
    'Base (SACCCA)':  '#7F7F7F',
}


def _setup_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 9,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 7,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.3,
    })


def _save(fig, path: Path):
    """Save figure as both PDF and PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.pdf'), format='pdf', bbox_inches='tight', dpi=300)
    fig.savefig(path.with_suffix('.png'), format='png', bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"  [OK] {path.with_suffix('.pdf').name}  +  {path.with_suffix('.png').name}")


def _ordered_algs(available: list) -> list:
    return [a for a in ALGORITHM_ORDER if a in available]


# ===================================================================
#  PaperFigureGenerator
# ===================================================================
class PaperFigureGenerator:
    """Generate all data-driven figures for the SLIM-SACCCA paper."""

    def __init__(
        self,
        results: Dict[str, Any],
        output_dir: str = 'paper/figures/generated',
        convergence_data: Optional[Dict] = None,
    ):
        """
        Args:
            results: Experiment results dict (same schema as planB_results.json).
            output_dir: Directory where figures are written.
            convergence_data: Optional dict with per-function convergence
                histories keyed like  {suite: {func: {alg: [list of lists]}}}.
                If provided, true convergence curves are plotted.
        """
        self.results = results
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.convergence_data = convergence_data or {}
        _setup_style()

    # ---------------------------------------------------------------
    #  CEC Benchmark figures
    # ---------------------------------------------------------------
    def _plot_cec_convergence(self, suite: str, funcs: List[str],
                              out_name: str, dim_label: str):
        """Plot convergence curves if history data is available,
        otherwise fall back to a grouped bar chart."""
        conv = self.convergence_data.get(suite)
        if conv:
            self._plot_cec_convergence_curves(conv, funcs, out_name, dim_label)
        else:
            self._plot_cec_bar_chart(suite, funcs, out_name, dim_label)

    def _plot_cec_convergence_curves(self, conv_data: Dict, funcs: List[str],
                                     out_name: str, dim_label: str):
        n = len(funcs)
        cols = min(5, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows))
        if rows == 1:
            axes = [axes] if cols == 1 else list(axes)
        else:
            axes = [ax for row in axes for ax in row]

        for idx, func in enumerate(funcs):
            ax = axes[idx]
            func_data = conv_data.get(func, {})
            algs = _ordered_algs(list(func_data.keys()))
            for alg in algs:
                runs = func_data[alg]  # list of lists
                arr = np.array(runs)
                mean = np.mean(arr, axis=0)
                std = np.std(arr, axis=0)
                x = np.arange(len(mean))
                lw = 2.0 if alg == 'SLIM-SACCCA' else 1.0
                ax.semilogy(x, np.maximum(mean, 1e-15),
                            color=COLORS.get(alg, '#888'),
                            linewidth=lw, label=alg)
                ax.fill_between(x,
                                np.maximum(mean - std, 1e-15),
                                mean + std,
                                color=COLORS.get(alg, '#888'), alpha=0.08)
            ax.set_title(func, fontweight='bold', fontsize=9)
            ax.set_xlabel('Iteration')
            if idx % cols == 0:
                ax.set_ylabel('Fitness')

        # Hide unused subplots
        for i in range(n, len(axes)):
            axes[i].set_visible(False)

        # Shared legend
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center',
                   ncol=min(len(labels), 5), fontsize=7,
                   bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f'{out_name.replace("_", " ").title()} ({dim_label})',
                     fontweight='bold', fontsize=12)
        fig.tight_layout(rect=[0, 0.04, 1, 0.96])
        _save(fig, self.output_dir / out_name)

    def _plot_cec_bar_chart(self, suite: str, funcs: List[str],
                            out_name: str, dim_label: str):
        """Grouped bar chart from summary statistics (mean ± std)."""
        data = self.results.get(suite, {})
        available_funcs = [f for f in funcs if f in data]
        if not available_funcs:
            print(f"  [SKIP] No data for {suite}")
            return

        first_func = available_funcs[0]
        algs = _ordered_algs(list(data[first_func].keys()))
        n_funcs = len(available_funcs)
        n_algs = len(algs)

        fig, ax = plt.subplots(figsize=(max(10, n_funcs * 1.2), 5))
        x = np.arange(n_funcs)
        width = 0.8 / n_algs

        for i, alg in enumerate(algs):
            means = []
            stds = []
            for func in available_funcs:
                entry = data[func].get(alg, {})
                means.append(entry.get('mean', 0))
                stds.append(entry.get('std', 0))
            offset = (i - n_algs / 2 + 0.5) * width
            lw = 1.5 if alg == 'SLIM-SACCCA' else 0.8
            edgecolor = '#8B0000' if alg == 'SLIM-SACCCA' else 'black'
            ax.bar(x + offset, means, width, yerr=stds, capsize=2,
                   label=alg, color=COLORS.get(alg, '#888'),
                   edgecolor=edgecolor, linewidth=lw, alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(available_funcs, fontsize=8)
        ax.set_ylabel('Mean Fitness (log scale)')
        ax.set_yscale('log')
        ax.set_title(f'{suite.upper()} Benchmark Comparison ({dim_label})',
                     fontweight='bold')
        ax.legend(fontsize=7, ncol=3, loc='upper right')
        fig.tight_layout()
        _save(fig, self.output_dir / out_name)

    def generate_cec2020(self):
        funcs = [f'F{i}' for i in range(1, 11)]
        self._plot_cec_convergence('cec2020', funcs,
                                   'cec2020_convergence', '30D')

    def generate_cec2022(self):
        funcs = [f'F{i}' for i in range(1, 13)]
        self._plot_cec_convergence('cec2022', funcs,
                                   'cec2022_convergence', '20D')

    # ---------------------------------------------------------------
    #  Application figures (UAV / WSN)
    # ---------------------------------------------------------------
    def _plot_app_combined(self, suite: str, out_name: str, title: str,
                           ylabel: str, invert: bool = False):
        """Multi-scale grouped bar chart for application benchmarks."""
        data = self.results.get(suite, {})
        scales = [s for s in ['small', 'medium', 'large'] if s in data]
        if not scales:
            print(f"  [SKIP] No data for {suite}")
            return

        algs = _ordered_algs(list(data[scales[0]].keys()))
        n_scales = len(scales)
        n_algs = len(algs)

        fig, axes = plt.subplots(1, n_scales, figsize=(4.5 * n_scales, 5),
                                 sharey=False)
        if n_scales == 1:
            axes = [axes]

        for si, scale in enumerate(scales):
            ax = axes[si]
            means = []
            stds = []
            colors_list = []
            labels_list = []
            for alg in algs:
                entry = data[scale].get(alg, {})
                m = entry.get('mean', 0)
                s = entry.get('std', 0)
                means.append(m)
                stds.append(s)
                colors_list.append(COLORS.get(alg, '#888'))
                labels_list.append(alg)

            x = np.arange(n_algs)
            bars = ax.bar(x, means, yerr=stds, capsize=3,
                          color=colors_list, edgecolor='black',
                          linewidth=0.8, alpha=0.85)
            # Highlight SLIM-SACCCA bar
            if 'SLIM-SACCCA' in algs:
                idx_ss = algs.index('SLIM-SACCCA')
                bars[idx_ss].set_edgecolor('#8B0000')
                bars[idx_ss].set_linewidth(2.0)

            ax.set_xticks(x)
            ax.set_xticklabels(labels_list, rotation=45, ha='right', fontsize=7)
            scale_info = self._get_scale_info(suite, scale)
            ax.set_title(f'({chr(97+si)}) {scale.capitalize()} Scale\n{scale_info}',
                         fontsize=9, fontweight='bold')
            ax.set_ylabel(ylabel if si == 0 else '')

            # Tighten y-axis for negative-valued data (e.g. WSN scores)
            if all(m < 0 for m in means):
                lo = min(m - s for m, s in zip(means, stds))
                hi = max(m + s for m, s in zip(means, stds))
                pad = (hi - lo) * 0.15
                ax.set_ylim(lo - pad, hi + pad)
            if invert:
                ax.invert_yaxis()

        fig.suptitle(title, fontweight='bold', fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        _save(fig, self.output_dir / out_name)

    def _get_scale_info(self, suite: str, scale: str) -> str:
        info_map = {
            'uav': {
                'small':  '5 UAVs, 20 Tasks',
                'medium': '8 UAVs, 50 Tasks',
                'large':  '15 UAVs, 100 Tasks',
            },
            'wsn': {
                'small':  '30 Nodes',
                'medium': '60 Nodes',
                'large':  '100 Nodes',
            },
        }
        return info_map.get(suite, {}).get(scale, '')

    def generate_uav(self):
        self._plot_app_combined(
            'uav', 'uav_comparison_bar',
            'Multi-UAV Task Assignment Optimization Results',
            'Mean Cost (lower is better)')

    def generate_wsn(self):
        self._plot_app_combined(
            'wsn', 'wsn_comparison_bar',
            'WSN Deployment Optimization Results',
            'Mean Score (higher magnitude is better)',
            invert=True)

    # ---------------------------------------------------------------
    #  Ablation study figure
    # ---------------------------------------------------------------
    def generate_ablation(self):
        abl = self.results.get('ablation', {})
        if not abl:
            print("  [SKIP] No ablation data")
            return

        # Group by domain to give each its own subplot (avoids scale mismatch)
        domain_groups = {}  # {domain_key: [(label, scale_data), ...]}
        for domain_key in ['uav', 'wsn']:
            domain_data = abl.get(domain_key, {})
            entries = []
            for scale in ['small', 'medium', 'large']:
                scale_data = domain_data.get(scale, {})
                if scale_data:
                    entries.append((scale.capitalize(), scale_data))
            if entries:
                domain_groups[domain_key] = entries

        if not domain_groups:
            print("  [SKIP] No ablation scale data")
            return

        all_scales = []
        for entries in domain_groups.values():
            all_scales.extend(entries)
        variants = [v for v in ABLATION_ORDER
                     if any(v in sd for _, sd in all_scales)]
        n_variants = len(variants)
        n_panels = len(domain_groups)

        fig, axes = plt.subplots(1, n_panels,
                                 figsize=(5.5 * n_panels, 4.5), sharey=False)
        if n_panels == 1:
            axes = [axes]

        for pi, (domain_key, entries) in enumerate(domain_groups.items()):
            ax = axes[pi]
            n_scales = len(entries)
            x = np.arange(n_scales)
            width = 0.8 / n_variants

            for i, var in enumerate(variants):
                means, stds = [], []
                for _, scale_data in entries:
                    entry = scale_data.get(var, {})
                    means.append(abs(entry.get('mean', 0)))
                    stds.append(entry.get('std', 0))
                offset = (i - n_variants / 2 + 0.5) * width
                ax.bar(x + offset, means, width, yerr=stds, capsize=2,
                       label=var if pi == 0 else '',
                       color=ABLATION_COLORS.get(var, '#888'),
                       edgecolor='black', linewidth=0.6, alpha=0.85)

            ax.set_xticks(x)
            ax.set_xticklabels([lbl for lbl, _ in entries], fontsize=9)
            ylabel = 'Mean Cost' if domain_key == 'uav' else '|Mean Score|'
            ax.set_ylabel(ylabel)
            ax.set_title(f'({chr(97+pi)}) {domain_key.upper()}',
                         fontweight='bold', fontsize=10)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center',
                   ncol=min(len(labels), 6), fontsize=7,
                   bbox_to_anchor=(0.5, -0.02))
        fig.suptitle('Ablation Study: Component Contributions',
                     fontweight='bold', fontsize=12)
        fig.tight_layout(rect=[0, 0.06, 1, 0.94])
        _save(fig, self.output_dir / 'ablation_study')

    # ---------------------------------------------------------------
    #  Cost analysis figure
    # ---------------------------------------------------------------
    def generate_cost_analysis(self):
        cost = self.results.get('cost_analysis', {})
        if not cost:
            print("  [SKIP] No cost_analysis data")
            return

        metrics = {
            'Avg LLM Calls/Run': cost.get('avg_llm_calls_per_run', 0),
            'API Cost ($/Run)':  cost.get('api_cost_per_run', 0),
            'Parse Rate (%)':    cost.get('parsing_success_rate', 0),
            'Overhead (%)':      cost.get('runtime_overhead_percent', 0),
            'Call Reduction (%)': cost.get('api_call_reduction_percent', 0),
        }

        fig, ax = plt.subplots(figsize=(8, 4))
        names = list(metrics.keys())
        vals = list(metrics.values())
        bars = ax.barh(names, vals, color='steelblue', edgecolor='navy',
                       linewidth=1.2, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_width() + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2,
                    f'{val:.2f}' if val < 10 else f'{val:.1f}',
                    va='center', fontsize=9, fontweight='bold')
        ax.set_xlabel('Value')
        ax.set_title('SLIM-SACCCA Cost-Effectiveness Metrics', fontweight='bold')
        fig.tight_layout()
        _save(fig, self.output_dir / 'cost_analysis')

    # ---------------------------------------------------------------
    #  Transfer learning figure
    # ---------------------------------------------------------------
    def generate_transfer(self):
        transfer = self.results.get('transfer', {})
        uav_wsn = transfer.get('uav_to_wsn', {})
        if not uav_wsn:
            print("  [SKIP] No transfer data")
            return

        cold = uav_wsn.get('cold_start', {})
        warm = uav_wsn.get('with_transfer', {})
        gain = uav_wsn.get('gain', {})

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # Panel (a): Score comparison
        ax = axes[0]
        labels = ['Cold Start', 'With Transfer']
        scores = [cold.get('mean_score', 0), warm.get('mean_score', 0)]
        stds = [cold.get('std_deviation', 0), warm.get('std_deviation', 0)]
        bars = ax.bar(labels, scores, yerr=stds, capsize=5,
                      color=['#7F7F7F', '#D62728'], edgecolor='black', alpha=0.85)
        ax.set_ylabel('Mean Score')
        ax.set_title('(a) Transfer Learning Effect', fontweight='bold')
        ax.invert_yaxis()

        # Panel (b): Convergence speed
        ax = axes[1]
        iters = [cold.get('convergence_iterations', 0),
                 warm.get('convergence_iterations', 0)]
        bars = ax.bar(labels, iters, color=['#7F7F7F', '#D62728'],
                      edgecolor='black', alpha=0.85)
        ax.set_ylabel('Convergence Iterations')
        ax.set_title(f'(b) Convergence Speedup: {gain.get("convergence_speedup", 0):.2f}x',
                     fontweight='bold')

        fig.suptitle('Cross-Domain Knowledge Transfer (MUCTA → WSN)',
                     fontweight='bold', fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        _save(fig, self.output_dir / 'transfer_comparison')

    # ---------------------------------------------------------------
    #  Master entry point
    # ---------------------------------------------------------------
    def generate_all(self):
        print("=" * 60)
        print(" GENERATING ALL PAPER FIGURES")
        print(f" Output: {self.output_dir.resolve()}")
        print("=" * 60)

        print("\n[1/6] CEC2020 comparison figure...")
        self.generate_cec2020()

        print("[2/6] CEC2022 comparison figure...")
        self.generate_cec2022()

        print("[3/6] UAV application figure...")
        self.generate_uav()

        print("[4/6] WSN application figure...")
        self.generate_wsn()

        print("[5/6] Ablation study figure...")
        self.generate_ablation()

        print("[6/6] Cost analysis figure...")
        self.generate_cost_analysis()

        # Bonus: transfer if data present
        if 'transfer' in self.results:
            print("[Bonus] Transfer learning figure...")
            self.generate_transfer()

        print("\n" + "=" * 60)
        print(" ALL FIGURES GENERATED SUCCESSFULLY")
        print(f" Location: {self.output_dir.resolve()}")
        print("=" * 60)


# ===================================================================
#  Helper: extract convergence data from live experiment results
# ===================================================================
def extract_convergence_data(live_results: Dict) -> Dict:
    """
    Extract convergence histories from the live results dict returned
    by unified_runner.run_benchmark_suite().

    Returns:
        {suite_name: {func_name: {alg_name: [[run0], [run1], ...]}}}
    """
    conv = {}
    for suite in ['cec2020', 'cec2022']:
        suite_data = live_results.get(suite, {})
        suite_conv = {}
        for func_name, func_results in suite_data.items():
            if func_name.startswith('_'):
                continue
            if not isinstance(func_results, dict):
                continue
            func_conv = {}
            for alg, alg_data in func_results.items():
                if not isinstance(alg_data, dict):
                    continue
                histories = alg_data.get('histories', [])
                if histories and len(histories) > 0:
                    func_conv[alg] = histories
            if func_conv:
                suite_conv[func_name] = func_conv
        if suite_conv:
            conv[suite] = suite_conv
    return conv


def build_summary_from_live(live_results: Dict) -> Dict:
    """
    Convert the live results dict (with histories, optimizer instances, etc.)
    into the same summary-stat schema as planB_results.json.
    """
    summary = {}
    for suite_name, suite_data in live_results.items():
        if suite_name.startswith('_'):
            continue
        if not isinstance(suite_data, dict):
            continue

        suite_summary = {}
        for key, key_data in suite_data.items():
            if key.startswith('_') or not isinstance(key_data, dict):
                continue
            key_summary = {}
            for alg, alg_data in key_data.items():
                if not isinstance(alg_data, dict) or 'mean' not in alg_data:
                    continue
                entry = {'mean': float(alg_data['mean']),
                         'std':  float(alg_data.get('std', 0))}
                if 'best' in alg_data:
                    entry['best'] = float(alg_data['best'])
                if 'worst' in alg_data:
                    entry['worst'] = float(alg_data['worst'])
                key_summary[alg] = entry
            if key_summary:
                suite_summary[key] = key_summary
        if suite_summary:
            summary[suite_name] = suite_summary

    # Pass through transfer, cost_analysis, _metadata as-is
    for k in ['transfer', 'cost_analysis', '_metadata']:
        if k in live_results:
            summary[k] = live_results[k]

    # Transpose ablation data from live format to JSON format.
    # Live: {variant: {suite: {scale: {'SLIM-SACCCA': {mean,...}}}}}
    # JSON: {suite:   {scale: {variant: {mean,...}}}}
    if 'ablation' in live_results:
        raw_abl = live_results['ablation']
        # Detect format: if first-level keys look like variant names, transpose
        variant_keys = list(raw_abl.keys())
        is_live_format = any(
            isinstance(raw_abl.get(vk), dict) and
            any(s in raw_abl[vk] for s in ['cec2020', 'uav', 'wsn'])
            for vk in variant_keys
        )
        if is_live_format:
            transposed: Dict[str, Dict] = {}
            for variant_name, variant_suites in raw_abl.items():
                if not isinstance(variant_suites, dict):
                    continue
                for suite_name, suite_results in variant_suites.items():
                    if not isinstance(suite_results, dict):
                        continue
                    if suite_name not in transposed:
                        transposed[suite_name] = {}
                    for scale_or_func, scale_data in suite_results.items():
                        if not isinstance(scale_data, dict):
                            continue
                        if scale_or_func not in transposed[suite_name]:
                            transposed[suite_name][scale_or_func] = {}
                        # Extract SLIM-SACCCA stats (ablation only runs one alg)
                        alg_stats = scale_data.get('SLIM-SACCCA', scale_data)
                        entry = {}
                        for stat_key in ['mean', 'std', 'best', 'worst']:
                            if stat_key in alg_stats:
                                entry[stat_key] = float(alg_stats[stat_key])
                        if entry:
                            transposed[suite_name][scale_or_func][variant_name] = entry
            summary['ablation'] = transposed
        else:
            # Already in JSON format
            summary['ablation'] = raw_abl

    return summary


# ===================================================================
#  CLI entry point
# ===================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='Generate all paper figures from experiment results')
    parser.add_argument('--results', type=str,
                        default='results/planB/planB_results.json',
                        help='Path to results JSON file')
    parser.add_argument('--output', type=str,
                        default='paper/figures/generated',
                        help='Output directory for figures')
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"ERROR: Results file not found: {results_path}")
        print("Run the full experiment first, or provide the correct path.")
        sys.exit(1)

    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)

    print(f"Loaded results from: {results_path}")
    gen = PaperFigureGenerator(results, output_dir=args.output)
    gen.generate_all()


if __name__ == '__main__':
    main()
