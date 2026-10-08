"""Generate manuscript tables from the retained aggregate reference.

This command never generates runs, trajectories, run-level p-values, or new
experimental outcomes. Friedman/Nemenyi comparisons use functions as blocks.
Use --check in CI to detect stale tables without changing files.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import textwrap
from pathlib import Path

import numpy as np
from scipy.stats import chi2, rankdata

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/planB/planB_results.json"
OUTPUT = ROOT / "paper/eswa/generated"
ORDER = ("SLIM-SACCCA", "MadDE", "LSHADE-RSP", "LLaMEA", "DE", "GA", "PSO", "WOA", "GWO")
CEC2020_NAMES = ("Bent Cigar", "Schwefel", "Lunacek bi-Rastrigin",
                 "Expanded Rosenbrock--Griewank", "Hybrid 1", "Hybrid 2",
                 "Hybrid 3", "Composition 1", "Composition 2", "Composition 3")
CEC2022_NAMES = ("Unimodal", "Basic", "Basic", "Basic", "Basic", "Hybrid 1",
                 "Hybrid 2", "Hybrid 3", "Composition 1", "Composition 2",
                 "Composition 3", "Composition 4")


def label(name):
    return "LLaMEA-proxy" if name == "LLaMEA" else name


def rank_statistics(means):
    """Tie-corrected Friedman statistic and all-pairs Nemenyi threshold."""
    means = np.asarray(means, dtype=float)
    n, k = means.shape
    if n < 2 or k != 9 or not np.isfinite(means).all():
        raise ValueError("The reference comparison requires >=2 blocks and 9 finite arms")
    ranks = np.asarray([rankdata(row, method="average") for row in means])
    average = ranks.mean(axis=0)
    statistic = 12 * n / (k * (k + 1)) * float(np.sum(average ** 2)) - 3 * n * (k + 1)
    tie_sum = sum(float(np.sum(counts ** 3 - counts))
                  for row in means for counts in [np.unique(row, return_counts=True)[1]])
    correction = 1 - tie_sum / (n * (k ** 3 - k))
    statistic = max(0., statistic / correction) if correction > 0 else 0.
    # Demsar (2006), Table 5, alpha=.05, k=9; the table uses q/sqrt(2).
    critical_difference = 3.102 * math.sqrt(k * (k + 1) / (6 * n))
    return {
        "n_function_blocks": n, "n_algorithms": k,
        "per_function_ranks": ranks.tolist(), "average_ranks": average.tolist(),
        "friedman_chi_square": statistic, "df": k - 1,
        "friedman_p": float(chi2.sf(statistic, k - 1)),
        "nemenyi_alpha": .05, "nemenyi_q": 3.102,
        "nemenyi_critical_difference": critical_difference,
        "slim_comparisons": {
            label(ORDER[j]): {
                "rank_gap": float(average[j] - average[0]),
                "significant": bool(abs(average[j] - average[0]) > critical_difference),
            } for j in range(1, k)
        },
    }


def ablation_indices(data):
    result = {}
    for arm in ("No-RL", "No-LLM", "No-KG"):
        per_instance = {}
        for suite in ("uav", "wsn"):
            for scale in ("small", "medium", "large"):
                row = data["ablation"][suite][scale]
                base, full, removed = (row[key]["mean"] for key in ("Base (SACCCA)", "Full", arm))
                if base == full:
                    raise ValueError(f"Undefined Base--Full span: {suite}:{scale}")
                per_instance[f"{suite}:{scale}"] = 100 * (base - removed) / (base - full)
        retained = sum(per_instance.values()) / len(per_instance)
        result[arm] = {"per_instance_retained_percent": per_instance,
                       "retained_percent": retained, "removal_percent": 100 - retained}
    return result


def scientific(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def table(caption, table_label, header, rows, wide=True, resize=False):
    environment = "table*" if wide else "table"
    content = [f"\\begin{{{environment}}}[!t]", "\\centering", "\\small",
               f"\\caption{{{caption}}}", f"\\label{{{table_label}}}"]
    if resize:
        content.append(r"\resizebox{\textwidth}{!}{%")
    content.extend([f"\\begin{{tabular}}{{l{'c' * (len(header) - 1)}}}", r"\toprule",
                    " & ".join(header) + r" \\", r"\midrule"])
    content.extend(" & ".join(row) + r" \\" for row in rows)
    content.extend([r"\bottomrule", r"\end{tabular}" + ("}" if resize else ""),
                    f"\\end{{{environment}}}", ""])
    return "\n".join(content)


def cec_result_table(caption, table_label, rows):
    """Keep all nine arms readable without shrinking a wide matrix to 5 pt."""
    content = [r"\begin{table*}[!t]", r"\centering", r"\footnotesize",
               r"\setlength{\tabcolsep}{2.5pt}", f"\\caption{{{caption}}}",
               f"\\label{{{table_label}}}"]
    for panel, indices in enumerate((range(4), range(4, 9))):
        indices = list(indices)
        if panel:
            content.append(r"\par\medskip")
        content.extend([f"\\begin{{tabular}}{{l{'c' * len(indices)}}}", r"\toprule",
                        " & ".join(["Function"] + [label(ORDER[i]) for i in indices]) + r" \\",
                        r"\midrule"])
        content.extend(" & ".join([row[0]] + [row[i + 1] for i in indices]) + r" \\"
                       for row in rows)
        content.extend([r"\bottomrule", r"\end{tabular}"])
    content.extend([r"\end{table*}", ""])
    return "\n".join(content)


def generate(reference_path=REFERENCE):
    raw = Path(reference_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    files = {}
    statistics = {"source": "results/planB/planB_results.json", "sha256": digest,
                  "input_kind": "retained_reported_aggregates",
                  "n_runs_declaration": data["_metadata"]["n_runs"],
                  "statistical_unit": "function-level reported mean; not run-level observations",
                  "raw_runs_generated": False, "suites": {}, "ablation": ablation_indices(data)}
    for suite, names in (("cec2020", CEC2020_NAMES), ("cec2022", CEC2022_NAMES)):
        keys = [f"F{i}" for i in range(1, len(names) + 1)]
        means = [[data[suite][key][arm]["mean"] for arm in ORDER] for key in keys]
        stats = rank_statistics(means)
        statistics["suites"][suite] = stats
        result_rows, rank_rows = [], []
        wins, ties = [0] * len(ORDER), [0] * len(ORDER)
        for i, (key, name, ranks) in enumerate(zip(keys, names, stats["per_function_ranks"])):
            minimum = min(means[i])
            n_best = sum(v == minimum for v in means[i])
            cells = []
            for j, arm in enumerate(ORDER):
                row = data[suite][key][arm]
                cell = f"{scientific(row['mean'])}$\\pm${scientific(row['std'])}"
                if row['mean'] == minimum:
                    cell = f"\\textbf{{{cell}}}"
                    (wins if n_best == 1 else ties)[j] += 1
                cells.append(cell)
            result_rows.append([f"$F_{{{i+1}}}$ ({name})"] + cells)
            rank_rows.append([f"$F_{{{i+1}}}$"] + [f"{r:g}" for r in ranks])
        result_rows.append(["Best/tied/other"] + [f"{w}/{t}/{len(keys)-w-t}" for w, t in zip(wins, ties)])
        result_rows.append(["Average rank"] + [f"{v:.2f}" for v in stats["average_ranks"]])
        rank_rows.append(["Average rank"] + [f"{v:.2f}" for v in stats["average_ranks"]])
        dim = data['_metadata'][f'{suite}_dimension']
        caption = (f"{suite.upper()} reported results ({dim}D; declared 30 runs, 50,000-FE cap). "
                   r"Frozen historical mean$\pm$std fields (export contract unverified); smallest unrounded mean in \textbf{bold}. "
                   "Best/tied/other counts compare reported means and are not significance tests.")
        table_label = "tab:bolufe2020multi" if suite == "cec2020" else "tab:cec2022"
        files[f"{suite}_results.tex"] = cec_result_table(caption, table_label, result_rows)
        files[f"{suite}_ranks.tex"] = table(f"Function-level ranks for {suite.upper()} reported means.", f"tab:friedman_{suite}",
                                            ["Function"] + [label(a) for a in ORDER], rank_rows, wide=False, resize=True)
    for suite, sizes in (("uav", ("5 UAVs, 20 tasks", "8 UAVs, 50 tasks", "15 UAVs, 100 tasks")),
                         ("wsn", ("30 nodes", "60 nodes", "100 nodes"))):
        rows = []
        for arm in ORDER:
            cells = []
            for scale in ("small", "medium", "large"):
                row = data[suite][scale][arm]
                precision = 0 if suite == "uav" else 1
                cell = f"${row['mean']:.{precision}f}\\pm{row['std']:.{precision}f}$"
                if row['mean'] == min(data[suite][scale][a]['mean'] for a in ORDER):
                    cell = f"\\textbf{{{cell}}}"
                cells.append(cell)
            rows.append([label(arm)] + cells)
        caption = (f"{suite.upper()} reported mean$\\pm$std (declared 30 runs). Lower is better; "
                   "WSN scale mapping and statistical export contract remain unverified." if suite == "wsn" else
                   "UAV historical mean$\\pm$std (declared 30 runs; export contract unverified). Lower cost is better.")
        files[f"{suite}_results.tex"] = table(caption, f"tab:{suite}", ["Algorithm"] + list(sizes), rows)
    macros = [f"% Generated from frozen SHA256 {digest}", f"\\newcommand{{\\ReferenceDigest}}{{{digest}}}"]
    for suite, prefix in (("cec2020", "CECtwenty"), ("cec2022", "CECtwentytwo")):
        row = statistics['suites'][suite]
        macros += [f"\\newcommand{{\\{prefix}Friedman}}{{{row['friedman_chi_square']:.2f}}}",
                   f"\\newcommand{{\\{prefix}CD}}{{{row['nemenyi_critical_difference']:.3f}}}"]
    for arm, prefix in (("No-RL", "NoRL"), ("No-LLM", "NoLLM"), ("No-KG", "NoKG")):
        row = statistics['ablation'][arm]
        macros += [f"\\newcommand{{\\{prefix}Retained}}{{{row['retained_percent']:.1f}}}",
                   f"\\newcommand{{\\{prefix}Removal}}{{{row['removal_percent']:.1f}}}"]
    categories = {
        "Unimodal": [("cec2020", 1), ("cec2022", 1)],
        "Basic": [("cec2020", i) for i in range(2, 5)] + [("cec2022", i) for i in range(2, 6)],
        "Hybrid": [("cec2020", i) for i in range(5, 8)] + [("cec2022", i) for i in range(6, 9)],
        "Composition": [("cec2020", i) for i in range(8, 11)] + [("cec2022", i) for i in range(9, 13)],
    }
    statistics["function_categories"] = {}
    for category, functions in categories.items():
        best = sum(data[suite][f"F{i}"]["SLIM-SACCCA"]["mean"] ==
                   min(data[suite][f"F{i}"][arm]["mean"] for arm in ORDER)
                   for suite, i in functions)
        statistics["function_categories"][category.lower()] = {
            "n_functions": len(functions), "smallest_mean_count": best,
            "functions": [f"{suite}:F{i}" for suite, i in functions],
        }
        macros += [f"\\newcommand{{\\{category}BestCount}}{{{best}}}",
                   f"\\newcommand{{\\{category}FunctionCount}}{{{len(functions)}}}"]
    files['reference_values.tex'] = '\n'.join(macros) + '\n'
    files['reference_statistics.json'] = json.dumps(statistics, indent=2, sort_keys=True) + '\n'
    # Read the actual request wrapper for the appendix without making a call.
    source = (ROOT / 'core/llm_orchestrator.py').read_text(encoding='utf-8')
    module = ast.parse(source)
    owner = next(node for node in module.body if isinstance(node, ast.ClassDef)
                 and node.name == 'LLMOrchestrator')
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef)
                  and node.name == '_call_llm')
    files['llm_request_wrapper.py'] = textwrap.dedent('\n'.join(
        source.splitlines()[method.lineno - 1:method.end_lineno])) + '\n'
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    outputs = generate(args.reference)
    changed = [name for name, content in outputs.items()
               if not (args.output / name).is_file() or (args.output / name).read_text() != content]
    if args.check:
        print('Paper tables are current.' if not changed else 'Stale generated files: ' + ', '.join(changed))
        return int(bool(changed))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        (args.output / name).write_text(content, encoding='utf-8')
    print(f'Generated {len(outputs)} files from retained reference; no experiments or raw runs generated.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
