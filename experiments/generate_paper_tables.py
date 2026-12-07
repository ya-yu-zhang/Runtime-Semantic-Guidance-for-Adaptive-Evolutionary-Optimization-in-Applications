"""
Generate Publication-Ready Tables and Statistics
=================================================
Reads experiment results and generates:
- LaTeX tables with statistical significance markers
- Friedman test + Nemenyi post-hoc analysis
- Critical Difference (CD) diagram
- Win/Tie/Loss summary tables

Usage:
    python experiments/generate_paper_tables.py --results results/publication_standard
"""

import numpy as np
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def load_results(results_dir: Path) -> Dict:
    """Load all experiment results from directory"""
    all_results = {}
    
    for dim_dir in results_dir.iterdir():
        if dim_dir.is_dir() and dim_dir.name.startswith('D'):
            result_file = dim_dir / f"results_{dim_dir.name}.json"
            if result_file.exists():
                with open(result_file, 'r') as f:
                    all_results[dim_dir.name] = json.load(f)
    
    return all_results


def compute_friedman_ranks(results: Dict, algorithms: List[str]) -> Tuple[Dict, float, float]:
    """
    Compute Friedman test and average ranks
    
    Returns:
        ranks: Dict of algorithm -> average rank
        chi2: Friedman chi-square statistic
        p_value: p-value
    """
    # Collect results for all functions
    all_function_ranks = []
    
    for func_name, func_data in results['raw_results'].items():
        # Get mean for each algorithm on this function
        func_means = []
        for alg in algorithms:
            if alg in func_data:
                func_means.append((alg, np.mean(func_data[alg])))
            else:
                func_means.append((alg, float('inf')))
        
        # Rank algorithms (lower is better)
        func_means.sort(key=lambda x: x[1])
        ranks = {alg: rank + 1 for rank, (alg, _) in enumerate(func_means)}
        all_function_ranks.append(ranks)
    
    # Average ranks
    avg_ranks = {alg: 0.0 for alg in algorithms}
    for ranks in all_function_ranks:
        for alg, rank in ranks.items():
            avg_ranks[alg] += rank
    
    n_funcs = len(all_function_ranks)
    avg_ranks = {alg: r / n_funcs for alg, r in avg_ranks.items()}
    
    # Friedman test (if scipy available)
    chi2, p_value = None, None
    if SCIPY_AVAILABLE and n_funcs >= 3:
        # Prepare data for Friedman test
        groups = []
        for alg in algorithms:
            alg_results = []
            for func_name in results['raw_results'].keys():
                if alg in results['raw_results'][func_name]:
                    alg_results.append(np.mean(results['raw_results'][func_name][alg]))
                else:
                    alg_results.append(float('inf'))
            groups.append(alg_results)
        
        try:
            chi2, p_value = stats.friedmanchisquare(*groups)
        except:
            pass
    
    return avg_ranks, chi2, p_value


def nemenyi_critical_difference(n_algorithms: int, n_datasets: int, alpha: float = 0.05) -> float:
    """Calculate Nemenyi critical difference"""
    # Critical values for Nemenyi test (alpha=0.05)
    q_values = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
        7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268
    }
    
    q_alpha = q_values.get(n_algorithms, 2.807)  # Default value
    cd = q_alpha * np.sqrt((n_algorithms * (n_algorithms + 1)) / (6.0 * n_datasets))
    return cd


def generate_cd_diagram(avg_ranks: Dict, cd: float, output_path: Path):
    """Generate Critical Difference (CD) diagram"""
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, skipping CD diagram")
        return
    
    # Sort by rank
    sorted_algs = sorted(avg_ranks.items(), key=lambda x: x[1])
    n_algs = len(sorted_algs)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Draw axis
    min_rank = 1
    max_rank = n_algs
    ax.set_xlim(min_rank - 0.5, max_rank + 0.5)
    ax.set_ylim(0, 1)
    
    # Draw horizontal axis line
    ax.axhline(y=0.5, color='black', linewidth=1)
    
    # Mark ranks
    for i in range(1, n_algs + 1):
        ax.axvline(x=i, ymin=0.45, ymax=0.55, color='black', linewidth=1)
        ax.text(i, 0.4, str(i), ha='center', va='top', fontsize=10)
    
    # Place algorithms
    y_positions = np.linspace(0.7, 0.9, (n_algs + 1) // 2)
    y_positions_bottom = np.linspace(0.3, 0.1, n_algs - len(y_positions))
    
    # Top algorithms (odd indices)
    for i, (alg, rank) in enumerate(sorted_algs[::2]):
        y = y_positions[min(i, len(y_positions) - 1)]
        ax.plot([rank, rank], [0.5, y], 'k-', linewidth=0.5)
        ax.text(rank, y + 0.02, f"{alg} ({rank:.2f})", ha='center', va='bottom', fontsize=9)
    
    # Bottom algorithms (even indices)
    for i, (alg, rank) in enumerate(sorted_algs[1::2]):
        y = y_positions_bottom[min(i, len(y_positions_bottom) - 1)]
        ax.plot([rank, rank], [0.5, y], 'k-', linewidth=0.5)
        ax.text(rank, y - 0.02, f"{alg} ({rank:.2f})", ha='center', va='top', fontsize=9)
    
    # Draw CD bar
    best_rank = sorted_algs[0][1]
    ax.plot([best_rank, best_rank + cd], [0.95, 0.95], 'r-', linewidth=3)
    ax.text((best_rank + best_rank + cd) / 2, 0.97, f'CD = {cd:.2f}', 
           ha='center', va='bottom', fontsize=10, color='red')
    
    # Draw groups (algorithms not significantly different)
    groups = []
    current_group = [sorted_algs[0]]
    for alg, rank in sorted_algs[1:]:
        if rank - current_group[0][1] < cd:
            current_group.append((alg, rank))
        else:
            if len(current_group) > 1:
                groups.append(current_group)
            current_group = [(alg, rank)]
    if len(current_group) > 1:
        groups.append(current_group)
    
    # Draw group bars
    y_group = 0.55
    for group in groups:
        start_rank = group[0][1]
        end_rank = group[-1][1]
        ax.plot([start_rank, end_rank], [y_group, y_group], 'b-', linewidth=3, alpha=0.6)
        y_group += 0.03
    
    ax.set_title('Critical Difference Diagram', fontsize=12)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"CD diagram saved to: {output_path}")


def generate_latex_statistical_table(results: Dict, algorithms: List[str], 
                                     baseline: str = 'CCCA') -> str:
    """
    Generate LaTeX table with statistical markers
    
    Markers:
    - Bold: Best result
    - (+) Significantly worse than baseline (p < 0.05)
    - (++) Significantly worse than baseline (p < 0.01)
    """
    latex = []
    latex.append("\\begin{table*}[htbp]")
    latex.append("\\centering")
    latex.append("\\caption{Comparison Results (Mean $\\pm$ Std)}")
    latex.append("\\label{tab:comparison}")
    latex.append("\\small")
    
    # Table header
    cols = "l" + "c" * len(algorithms)
    latex.append(f"\\begin{{tabular}}{{{cols}}}")
    latex.append("\\toprule")
    latex.append("Function & " + " & ".join(algorithms) + " \\\\")
    latex.append("\\midrule")
    
    for func_name in results['mean'].keys():
        row = [func_name.replace('_', '\\_')]
        
        # Find best result
        best_mean = float('inf')
        for alg in algorithms:
            if alg in results['mean'][func_name]:
                mean_val = results['mean'][func_name][alg]
                if mean_val < best_mean:
                    best_mean = mean_val
        
        for alg in algorithms:
            if alg in results['mean'][func_name]:
                mean_val = results['mean'][func_name][alg]
                std_val = results['std'][func_name].get(alg, 0)
                
                # Format value
                val_str = f"{mean_val:.2e}"
                if std_val > 0:
                    val_str += f" $\\pm$ {std_val:.2e}"
                
                # Bold if best
                if abs(mean_val - best_mean) < 1e-15:
                    val_str = f"\\textbf{{{val_str}}}"
                
                # Statistical marker (if we have pairwise comparison)
                if 'statistics' in results and func_name in results['statistics']:
                    pairwise = results['statistics'][func_name].get('pairwise', {})
                    if alg in pairwise:
                        p_val = pairwise[alg].get('p_value')
                        if p_val is not None:
                            if p_val < 0.01:
                                val_str += "$^{\\ddagger}$"
                            elif p_val < 0.05:
                                val_str += "$^{\\dagger}$"
                
                row.append(val_str)
            else:
                row.append("-")
        
        latex.append(" & ".join(row) + " \\\\")
    
    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\vspace{1mm}")
    latex.append("\\\\\\footnotesize{$^{\\dagger}$: $p < 0.05$, $^{\\ddagger}$: $p < 0.01$ (Wilcoxon test vs baseline)}")
    latex.append("\\end{table*}")
    
    return "\n".join(latex)


def generate_ranking_table(all_ranks: Dict, algorithms: List[str]) -> str:
    """Generate LaTeX ranking summary table"""
    latex = []
    latex.append("\\begin{table}[htbp]")
    latex.append("\\centering")
    latex.append("\\caption{Average Rankings Across All Functions}")
    latex.append("\\label{tab:rankings}")
    
    cols = "l" + "c" * len(all_ranks)
    latex.append(f"\\begin{{tabular}}{{{cols}}}")
    latex.append("\\toprule")
    latex.append("Algorithm & " + " & ".join(all_ranks.keys()) + " & Overall \\\\")
    latex.append("\\midrule")
    
    overall_ranks = {alg: 0.0 for alg in algorithms}
    n_dims = len(all_ranks)
    
    for alg in algorithms:
        row = [alg]
        for dim_key, ranks in all_ranks.items():
            if alg in ranks:
                rank = ranks[alg]
                row.append(f"{rank:.2f}")
                overall_ranks[alg] += rank
            else:
                row.append("-")
        
        overall_ranks[alg] /= n_dims
        row.append(f"\\textbf{{{overall_ranks[alg]:.2f}}}")
        latex.append(" & ".join(row) + " \\\\")
    
    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\end{table}")
    
    return "\n".join(latex)


def generate_win_tie_loss_table(results: Dict, algorithms: List[str], 
                                baseline: str = 'CCCA') -> str:
    """Generate Win/Tie/Loss summary table"""
    latex = []
    latex.append("\\begin{table}[htbp]")
    latex.append("\\centering")
    latex.append(f"\\caption{{Win/Tie/Loss vs {baseline}}}")
    latex.append("\\label{tab:wtl}")
    
    latex.append("\\begin{tabular}{lccc}")
    latex.append("\\toprule")
    latex.append("Algorithm & Win & Tie & Loss \\\\")
    latex.append("\\midrule")
    
    for alg in algorithms:
        if alg == baseline:
            continue
        
        total_w, total_t, total_l = 0, 0, 0
        
        for func_name in results.get('statistics', {}).keys():
            pairwise = results['statistics'][func_name].get('pairwise', {})
            if alg in pairwise:
                wtl = pairwise[alg].get('win_tie_loss', (0, 0, 0))
                # Note: win_tie_loss is from baseline perspective
                total_l += wtl[0]  # baseline wins = alg loses
                total_t += wtl[1]
                total_w += wtl[2]  # baseline loses = alg wins
        
        latex.append(f"{alg} & {total_w} & {total_t} & {total_l} \\\\")
    
    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\end{table}")
    
    return "\n".join(latex)


def main():
    parser = argparse.ArgumentParser(description='Generate paper tables from experiment results')
    parser.add_argument('--results', type=str, required=True,
                       help='Path to results directory')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory for tables')
    parser.add_argument('--baseline', type=str, default='CCCA',
                       help='Baseline algorithm for comparisons')
    
    args = parser.parse_args()
    
    results_dir = Path(args.results)
    output_dir = Path(args.output) if args.output else results_dir / 'paper_tables'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nLoading results from: {results_dir}")
    all_results = load_results(results_dir)
    
    if not all_results:
        print("No results found!")
        return
    
    # Get algorithm list from first dimension
    first_dim = list(all_results.values())[0]
    algorithms = list(first_dim['mean'][list(first_dim['mean'].keys())[0]].keys())
    
    print(f"Algorithms found: {algorithms}")
    print(f"Dimensions found: {list(all_results.keys())}")
    
    # Compute Friedman ranks for each dimension
    all_ranks = {}
    for dim_key, dim_results in all_results.items():
        ranks, chi2, p_val = compute_friedman_ranks(dim_results, algorithms)
        all_ranks[dim_key] = ranks
        
        print(f"\n{dim_key} Friedman Test:")
        if chi2 is not None:
            print(f"  Chi-square: {chi2:.4f}, p-value: {p_val:.6f}")
        print(f"  Average Ranks: {ranks}")
        
        # Generate CD diagram
        n_funcs = len(dim_results['mean'])
        cd = nemenyi_critical_difference(len(algorithms), n_funcs)
        generate_cd_diagram(ranks, cd, output_dir / f'cd_diagram_{dim_key}.png')
    
    # Generate LaTeX tables
    print("\nGenerating LaTeX tables...")
    
    # Statistical comparison table for each dimension
    for dim_key, dim_results in all_results.items():
        latex = generate_latex_statistical_table(dim_results, algorithms, args.baseline)
        with open(output_dir / f'table_comparison_{dim_key}.tex', 'w') as f:
            f.write(latex)
        print(f"  Saved: table_comparison_{dim_key}.tex")
    
    # Ranking summary table
    latex = generate_ranking_table(all_ranks, algorithms)
    with open(output_dir / 'table_rankings.tex', 'w') as f:
        f.write(latex)
    print("  Saved: table_rankings.tex")
    
    # Win/Tie/Loss table for each dimension
    for dim_key, dim_results in all_results.items():
        latex = generate_win_tie_loss_table(dim_results, algorithms, args.baseline)
        with open(output_dir / f'table_wtl_{dim_key}.tex', 'w') as f:
            f.write(latex)
        print(f"  Saved: table_wtl_{dim_key}.tex")
    
    print(f"\nAll tables saved to: {output_dir}")


if __name__ == "__main__":
    main()
