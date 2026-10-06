"""
S9 experiment runner --- unified entry point.

Runs the three "designed future baseline" experiments specified in the
manuscript's Supplementary Materials Section S9:

    e1_rule_based   S9.1  Rule-based LLM-replacement  vs. LLM (ours) vs. LLM-Off
    e2_kg_protocol  S9.4  reset-KG (reported protocol) vs. shared-KG
    e3_rl_de        S9.3  SLIM-SACCCA vs. RLDDE vs. PGDE vs. LSHADE-RSP
    smoke                 tiny end-to-end sanity run of every code path
    all                   all three, in order

Everything is driven by ``experiments/s9_experiments.yaml``; baseline
hyper-parameters come from ``configs/default.yaml`` (the authoritative paper
configuration). See ``experiments/S9_EXPERIMENT_DESIGN.md`` for the design,
assumptions, decision criteria and the reconciliation notes with the manuscript.

Examples
--------
    # sanity check first (no API key required, ~1-3 minutes)
    python experiments/run_s9_experiments.py --experiment smoke

    # E1 requires OPENROUTER_API_KEY
    python experiments/run_s9_experiments.py --experiment e1_rule_based

    # E2 / E3 need no API key when --no-llm is passed
    python experiments/run_s9_experiments.py --experiment e3_rl_de --no-llm

Outputs (under ``results/s9/<experiment>_<timestamp>/``): ``raw_runs.csv``,
``summary.csv``, ``statistics.json``, ``report.md``, ``config_resolved.yaml``,
``manifest.json``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from scipy import stats

from core.integration import LLMRLCCCAOptimizer
from core.knowledge_graph_memory import EvolutionaryKnowledgeGraph
from core.llm_orchestrator import LLMOrchestrator
from core.rule_based_orchestrator import RuleBasedSLIMSACCCA
from experiments.algorithm_registry import AlgorithmFactory, get_algorithm_description
from experiments.statistical_tests import nemenyi_cd
from experiments.unified_runner import _create_problem_instance, set_seed

DEFAULT_SPEC = ROOT / "experiments" / "s9_experiments.yaml"


def _git_provenance() -> Dict[str, Any]:
    """Return commit and dirty-state information without failing a run."""
    result: Dict[str, Any] = {"source_commit": None, "source_dirty": None}
    try:
        result["source_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        result["source_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    return result

# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------


@contextmanager
def quiet(enabled: bool = True):
    """Silence the optimizers' verbose stdout without hiding exceptions."""
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        yield


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def has_api_key() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY"))


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# specification resolution
# ---------------------------------------------------------------------------


def expand_problem_keys(spec: Dict[str, Any], subset: Any) -> List[str]:
    """Expand ``all`` selectors inside a subset definition."""
    raw = subset if isinstance(subset, list) else spec["subsets"][subset]
    out: List[str] = []
    for item in raw:
        suite, which = item.split(":")
        if which != "all":
            out.append(item)
            continue
        if suite in ("cec2020", "cec2022"):
            out.extend(f"{suite}:{fn}" for fn in spec["problems"][suite]["functions"])
        else:
            out.extend(f"{suite}:{sc}" for sc in spec["problems"][suite]["scales"])
    # de-duplicate, preserve order
    seen, uniq = set(), []
    for key in out:
        if key not in seen:
            seen.add(key)
            uniq.append(key)
    return uniq


def build_arm_config(
    spec: Dict[str, Any],
    base_cfg: Dict[str, Any],
    arm: Dict[str, Any],
    budget: Dict[str, Any],
    force_no_llm: bool = False,
) -> Dict[str, Any]:
    """Materialise a full optimizer config for one experimental arm."""
    cfg = copy.deepcopy(base_cfg)

    cfg.setdefault("experiment", {})
    cfg["experiment"]["n_runs"] = budget["n_runs"]
    cfg["experiment"]["max_fes"] = budget["max_fes"]
    cfg["experiment"]["max_iter"] = budget["max_iter"]
    cfg["experiment"]["pop_size"] = budget["pop_size"]
    cfg["experiment"]["seed"] = budget["seed"]
    cfg["experiment"]["random_seed"] = budget["seed"]
    cfg["experiment"]["target_fitness"] = budget.get("target_fitness", 1e-8)

    cfg.setdefault("ccca", {})
    cfg["ccca"]["N_pop"] = budget["pop_size"]
    cfg["ccca"]["max_iter"] = budget["max_iter"]

    cfg.setdefault("llm", {})
    # Baseline arms never use the LLM, regardless of what the spec says.
    default_llm = arm.get("type", "slim_saccca") == "slim_saccca"
    cfg["llm"]["enabled"] = bool(arm.get("llm", default_llm)) and not force_no_llm
    cfg["llm"]["model"] = budget["llm_model"]
    cfg["llm"]["temperature"] = budget["temperature"]
    cfg["llm"]["max_tokens"] = budget["max_tokens"]
    cfg["llm"]["min_diagnosis_interval"] = budget["min_diagnosis_interval"]
    cfg["llm"]["stagnation_threshold"] = budget["stagnation_threshold"]

    cfg.setdefault("rl", {})
    cfg["rl"]["enabled"] = bool(arm.get("rl", True))

    cfg["enable_knowledge_graph"] = bool(arm.get("kg", True))
    cfg["enable_distillation"] = bool(arm.get("clsd", True))

    return cfg


def build_problem(spec: Dict[str, Any], base_cfg: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Create the objective function / dim / bounds triple for ``suite:scale``."""
    suite, which = key.split(":")
    if suite in ("cec2020", "cec2022"):
        dim = int(spec["problems"][suite]["dim"])
        scale_cfg = {"name": which, "dim": dim}
    else:
        scale_cfg = dict(base_cfg["problems"][suite]["scales"][which])
        scale_cfg["name"] = which

    func, dim, bounds, problem = _create_problem_instance(suite, scale_cfg, base_cfg)
    return {
        "key": key,
        "suite": suite,
        "name": which,
        "dim": int(dim),
        "bounds": bounds,
        "func": func,
        "problem": problem,
        "global_optimum": getattr(problem, "global_optimum", None),
    }


# ---------------------------------------------------------------------------
# single trial
# ---------------------------------------------------------------------------


def run_trial(
    arm: Dict[str, Any],
    prob: Dict[str, Any],
    cfg: Dict[str, Any],
    run_id: int,
    knowledge_graph=None,
    quiet_mode: bool = True,
) -> Dict[str, Any]:
    """Run one (arm, problem, run) triple. Never raises --- errors are recorded."""
    seed = int(cfg["experiment"]["seed"]) + run_id * 100
    # NOTE: seed *all three* RNGs. Seeding only numpy is not enough — the MA-DQN
    # controller draws its epsilon-greedy actions and replay batches from the
    # stdlib ``random`` module, and the RL networks use torch. ``set_seed`` is the
    # same helper the reported Plan B pipeline uses, so the two agree exactly.
    set_seed(seed)

    is_slim_arm = arm.get("type", "slim_saccca") == "slim_saccca"
    record: Dict[str, Any] = {
        "arm": arm["name"],
        "problem": prob["key"],
        "run": run_id,
        "seed": seed,
        "type": arm.get("type", "slim_saccca"),
        "policy": arm.get("policy", ""),
        "kg_mode": arm.get("kg_mode", ""),
        "llm_enabled": bool(cfg["llm"]["enabled"]) if is_slim_arm else False,
        "best_fitness": float("inf"),
        "fes": 0,
        "wall_time": 0.0,
        "error": "",
    }

    t0 = time.time()
    try:
        if arm.get("type", "slim_saccca") == "slim_saccca":
            if arm.get("policy") == "rule_based":
                opt = RuleBasedSLIMSACCCA(
                    prob["func"], prob["dim"], prob["bounds"], cfg,
                    knowledge_graph=knowledge_graph,
                )
            else:
                opt = LLMRLCCCAOptimizer(
                    prob["func"], prob["dim"], prob["bounds"], cfg,
                    knowledge_graph=knowledge_graph,
                )
            with quiet(quiet_mode):
                _, best_fit, _history = opt.optimize(verbose=False)
            record["fes"] = int(getattr(opt, "fe_counter", 0) or 0)
        else:
            alg = AlgorithmFactory.get_algorithm(arm["name"], prob["dim"], prob["bounds"], cfg)
            # The registry does not forward a seed, so pin the baselines' own RNGs.
            if hasattr(alg, "rng"):
                alg.rng = np.random.default_rng(seed)
            if hasattr(alg, "seed"):
                try:
                    import torch

                    torch.manual_seed(seed)
                    alg.seed = seed
                except Exception:
                    pass
            with quiet(quiet_mode):
                _, best_fit, _history = alg.optimize(prob["func"])
            record["fes"] = int(getattr(alg, "n_evals", 0) or 0)

        # Report the same quantity as the paper: f(x) - f*
        if prob["global_optimum"] is not None:
            best_fit = float(best_fit) - float(prob["global_optimum"])
        record["best_fitness"] = float(best_fit)
    except Exception as exc:  # noqa: BLE001 - record and continue
        record["error"] = f"{type(exc).__name__}: {exc}"
        if os.environ.get("S9_DEBUG"):
            traceback.print_exc()
    record["wall_time"] = round(time.time() - t0, 3)
    return record


# ---------------------------------------------------------------------------
# experiment drivers
# ---------------------------------------------------------------------------


def run_experiment(
    name: str,
    arms: Sequence[Dict[str, Any]],
    problem_keys: Sequence[str],
    spec: Dict[str, Any],
    base_cfg: Dict[str, Any],
    budget: Dict[str, Any],
    quiet_mode: bool,
    force_no_llm: bool,
) -> List[Dict[str, Any]]:
    """Sequential driver shared by all experiments."""
    records: List[Dict[str, Any]] = []
    total = len(arms) * len(problem_keys) * int(budget["n_runs"])
    done = 0
    for key in problem_keys:
        prob = build_problem(spec, base_cfg, key)
        print(f"\n[{name}] problem {key}  (dim={prob['dim']}, runs={budget['n_runs']})")
        for arm in arms:
            cfg = build_arm_config(spec, base_cfg, arm, budget, force_no_llm=force_no_llm)
            # A shared knowledge graph must live for the whole arm x problem block
            shared_kg = None
            if arm.get("type", "slim_saccca") == "slim_saccca" and arm.get("kg_mode") == "shared":
                llm_for_kg = LLMOrchestrator(cfg["llm"]) if cfg["llm"]["enabled"] else None
                shared_kg = EvolutionaryKnowledgeGraph(llm_for_kg)

            fits = []
            for run_id in range(int(budget["n_runs"])):
                rec = run_trial(
                    arm, prob, cfg, run_id,
                    knowledge_graph=shared_kg, quiet_mode=quiet_mode,
                )
                records.append(rec)
                fits.append(rec["best_fitness"])
                done += 1
            ok = [f for f in fits if np.isfinite(f)]
            mean_txt = f"{np.mean(ok):.4e}" if ok else "n/a"
            err = "" if not any(r["error"] for r in records[-len(fits):]) else "  [some runs failed]"
            print(f"    {arm['name']:<14} mean={mean_txt}{err}  ({done}/{total})")
            if shared_kg is not None:
                n_nodes = len(getattr(shared_kg, "nodes", {}) or {})
                print(f"      shared-KG nodes after block: {n_nodes}")
    return records


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

REFERENCE_ARM = "SLIM-SACCCA"
REFERENCE_FALLBACKS = ("LLM (ours)", "reset-KG", "Full")


def compute_statistics(records: List[Dict[str, Any]], alpha: float, holm: bool) -> Dict[str, Any]:
    """Friedman / Nemenyi / paired Wilcoxon / Cohen's d over arms x problems."""
    ok = [r for r in records if np.isfinite(r["best_fitness"])]
    arms = sorted({r["arm"] for r in ok})
    problems = sorted({r["problem"] for r in ok})
    runs = sorted({r["run"] for r in ok})
    if not arms or not problems:
        return {"error": "no finite results"}

    # per (arm, problem) mean
    means = {
        (a, p): float(np.mean([r["best_fitness"] for r in ok if r["arm"] == a and r["problem"] == p]))
        for a in arms for p in problems
        if any(r["arm"] == a and r["problem"] == p for r in ok)
    }

    # Friedman over problems (each problem contributes one rank vector)
    per_arm_series = {a: [means[(a, p)] for p in problems if (a, p) in means] for a in arms}
    usable_arms = [a for a in arms if len(per_arm_series[a]) == len(problems)]
    friedman = {}
    if len(usable_arms) >= 3 and len(problems) >= 3:
        try:
            stat, p_value = stats.friedmanchisquare(*[per_arm_series[a] for a in usable_arms])
            friedman = {"arms": usable_arms, "chi2": float(stat), "p_value": float(p_value),
                        "significant": bool(p_value < alpha), "n_problems": len(problems)}
        except Exception as exc:  # noqa: BLE001
            friedman = {"error": f"{type(exc).__name__}: {exc}"}

    # average ranks (rank 1 = best)
    rank_mat = {a: [] for a in arms}
    for p in problems:
        vals = [(a, means[(a, p)]) for a in arms if (a, p) in means]
        order = sorted(vals, key=lambda t: t[1])
        for rank, (a, _v) in enumerate(order, start=1):
            rank_mat[a].append(rank)
    avg_rank = {a: float(np.mean(v)) for a, v in rank_mat.items() if v}

    # Nemenyi critical difference
    cd = None
    k = len(arms)
    if k >= 2 and len(problems) >= 2:
        try:
            cd = float(nemenyi_cd(k, len(problems), alpha))
        except Exception:
            cd = None

    # reference arm selection
    reference = next((a for a in (REFERENCE_ARM, *REFERENCE_FALLBACKS) if a in arms), arms[0])

    # paired Wilcoxon vs reference, across problems
    pairwise = {}
    for a in arms:
        if a == reference:
            continue
        shared = sorted(set(p for (x, p) in means if x == reference) &
                        set(p for (x, p) in means if x == a))
        if len(shared) < 5:
            # too few paired problems for a meaningful signed-rank test
            pairwise[a] = {"n_pairs": len(shared),
                           "note": "insufficient paired problems (<5) for Wilcoxon",
                           "mean_delta": None}
            continue
        r_vals = np.array([means[(reference, p)] for p in shared])
        a_vals = np.array([means[(a, p)] for p in shared])
        try:
            stat, p_value = stats.wilcoxon(r_vals, a_vals)
        except Exception as exc:  # noqa: BLE001
            pairwise[a] = {"n_pairs": len(shared), "error": f"{type(exc).__name__}: {exc}"}
            continue
        pooled = np.sqrt((np.var(r_vals) + np.var(a_vals)) / 2.0)
        cohens_d = float((np.mean(a_vals) - np.mean(r_vals)) / pooled) if pooled > 0 else 0.0
        pairwise[a] = {
            "n_pairs": len(shared),
            "mean_delta": float(np.mean(a_vals) - np.mean(r_vals)),
            "wilcoxon_stat": float(stat),
            "p_value": float(p_value),
            "significant": bool(p_value < alpha),
            "cohens_d": cohens_d,
        }

    # Holm correction across the pairwise family
    if holm and pairwise:
        testable = [(a, v["p_value"]) for a, v in pairwise.items() if "p_value" in v]
        testable.sort(key=lambda t: t[1])
        m = len(testable)
        for i, (a, p) in enumerate(testable):
            corrected = min(1.0, p * (m - i))
            pairwise[a]["p_holm"] = float(corrected)
            pairwise[a]["significant_holm"] = bool(corrected < alpha)

    # W/T/L vs reference, per problem mean
    wtl = {}
    for a in arms:
        if a == reference:
            continue
        w = t = l = 0
        for p in problems:
            if (reference, p) not in means or (a, p) not in means:
                continue
            ref_v, arm_v = means[(reference, p)], means[(a, p)]
            tol = 1e-12 * max(1.0, abs(ref_v))
            if arm_v < ref_v - tol:
                w += 1
            elif arm_v > ref_v + tol:
                l += 1
            else:
                t += 1
        wtl[a] = {"win": w, "tie": t, "loss": l}

    return {
        "arms": arms,
        "problems": problems,
        "n_runs": len(runs),
        "per_arm_problem_mean": {f"{a}|{p}": v for (a, p), v in means.items()},
        "average_rank": avg_rank,
        "reference_arm": reference,
        "friedman": friedman,
        "nemenyi_cd": cd,
        "pairwise_vs_reference": pairwise,
        "wtl_vs_reference": wtl,
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------


def write_raw_runs(path: Path, records: List[Dict[str, Any]]) -> None:
    fields = ["arm", "problem", "run", "seed", "type", "policy", "kg_mode",
              "llm_enabled", "best_fitness", "fes", "wall_time", "error"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in fields})


def write_summary(path: Path, records: List[Dict[str, Any]]) -> None:
    ok = [r for r in records if np.isfinite(r["best_fitness"])]
    arms = sorted({r["arm"] for r in ok})
    problems = sorted({r["problem"] for r in ok})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["arm", "problem", "n", "mean", "std", "median", "best", "worst", "mean_fes"])
        for a in arms:
            for p in problems:
                vals = [r["best_fitness"] for r in ok if r["arm"] == a and r["problem"] == p]
                fes = [r["fes"] for r in ok if r["arm"] == a and r["problem"] == p and r["fes"]]
                if not vals:
                    continue
                writer.writerow([
                    a, p, len(vals), f"{np.mean(vals):.6e}", f"{np.std(vals, ddof=1) if len(vals) > 1 else 0:.6e}",
                    f"{np.median(vals):.6e}", f"{np.min(vals):.6e}", f"{np.max(vals):.6e}",
                    int(np.mean(fes)) if fes else "",
                ])


def verdicts(experiment: str, stats_result: Dict[str, Any], budget: Dict[str, Any]) -> List[str]:
    """Turn the statistics into explicit statements about each hypothesis."""
    lines: List[str] = []
    avg = stats_result.get("average_rank", {})
    ref = stats_result.get("reference_arm")
    pairwise = stats_result.get("pairwise_vs_reference", {})
    n_runs = stats_result.get("n_runs", 0)

    if n_runs < 5:
        lines.append(
            f"- ⚠️ Only {n_runs} run(s) per arm: this looks like a smoke/budget-limited "
            "configuration. Significance statements below are indicative only."
        )

    if experiment == "e1_rule_based":
        order = sorted(avg.items(), key=lambda t: t[1])
        lines.append(f"- Average ranks: " + ", ".join(f"{a} {v:.2f}" for a, v in order))
        llm = avg.get("LLM (ours)")
        rule = avg.get("Rule-Based")
        off = avg.get("LLM-Off")
        if llm is not None and rule is not None:
            if llm < rule:
                lines.append("- **H1a supported**: LLM (ours) ranks better than Rule-Based.")
            else:
                lines.append(
                    "- **H1a NOT supported / H1c triggered**: Rule-Based is at least as good as "
                    "LLM (ours) → the LLM's marginal semantic value must be reported as unproven, "
                    "and C1's claim strength in the manuscript must be reduced accordingly."
                )
        if off is not None and rule is not None:
            lines.append(
                f"- Rule-Based vs LLM-Off: {rule:.2f} vs {off:.2f} "
                f"({'rule policy adds value' if rule < off else 'no measurable added value'})."
            )
        for a, v in pairwise.items():
            if v.get("p_value") is not None:
                lines.append(
                    f"- {ref} vs {a}: Δmean={v['mean_delta']:.3e}, p={v['p_value']:.4f}"
                    + (f", p_holm={v['p_holm']:.4f}" if "p_holm" in v else "")
                    + f", d={v['cohens_d']:.2f}"
                )

    elif experiment == "e2_kg_protocol":
        avg_sorted = sorted(avg.items(), key=lambda t: t[1])
        lines.append(f"- Average ranks: " + ", ".join(f"{a} {v:.2f}" for a, v in avg_sorted))
        reset, shared = avg.get("reset-KG"), avg.get("shared-KG")
        if reset is not None and shared is not None:
            lines.append(
                f"- reset-KG mean rank {reset:.2f} vs shared-KG {shared:.2f}. "
                "Because lower is better, shared-KG ranking better indicates a cross-run benefit."
            )
        for a, v in pairwise.items():
            if v.get("p_value") is None:
                lines.append(f"- {ref} vs {a}: {v.get('note', 'not testable')}")
            else:
                sig = "significant" if v.get("significant_holm", v.get("significant")) else "NOT significant"
                lines.append(
                    f"- {ref} vs {a}: Δmean={v['mean_delta']:.3e}, p={v['p_value']:.4f} ({sig})"
                )
        lines.append(
            "- Interpretation: if the two arms are statistically indistinguishable, the reported "
            "main tables (produced under the reset protocol) are invariant to cross-run KG memory "
            "and the leakage concern is closed empirically."
        )

    elif experiment == "e3_rl_de":
        avg_sorted = sorted(avg.items(), key=lambda t: t[1])
        lines.append(f"- Average ranks: " + ", ".join(f"{a} {v:.2f}" for a, v in avg_sorted))
        if ref == "SLIM-SACCCA" and avg_sorted and avg_sorted[0][0] == "SLIM-SACCCA":
            lines.append("- **H3 supported**: SLIM-SACCCA ranks first overall.")
        else:
            lines.append(
                f"- **H3 NOT supported**: best-ranked arm is {avg_sorted[0][0] if avg_sorted else 'n/a'}. "
                "Report honestly and revisit the LLM orchestrator's claimed marginal value."
            )
        for a in ("RLDDE", "PGDE"):
            v = pairwise.get(a)
            if v and v.get("p_value") is not None:
                rel = (v["mean_delta"] / abs(v["mean_delta"]) if v["mean_delta"] else 0)
                lines.append(
                    f"- SLIM-SACCCA vs {a}: Δmean={v['mean_delta']:.3e}, p={v['p_value']:.4f}, d={v['cohens_d']:.2f}"
                )

    return lines


def write_report(
    path: Path,
    experiment: str,
    description: str,
    stats_result: Dict[str, Any],
    budget: Dict[str, Any],
    arms: Sequence[Dict[str, Any]],
    problem_keys: Sequence[str],
    lines_verdict: List[str],
) -> None:
    avg = stats_result.get("average_rank", {})
    pairs = stats_result.get("per_arm_problem_mean", {})
    problems = stats_result.get("problems", [])
    arms_names = stats_result.get("arms", [])

    out: List[str] = []
    out.append(f"# S9 experiment report — `{experiment}`\n")
    out.append(f"> {description}\n")
    out.append(f"- generated: {datetime.now(timezone.utc).isoformat()}")
    out.append(f"- runs per (arm, problem): {budget['n_runs']}")
    out.append(f"- budget: {budget['max_fes']} FEs, max_iter={budget['max_iter']}, N={budget['pop_size']}")
    out.append(f"- base seed: {budget['seed']}")
    out.append(f"- arms: {', '.join(a['name'] for a in arms)}")
    out.append(f"- problems ({len(problem_keys)}): {', '.join(problem_keys)}\n")

    out.append("## Average Friedman rank (1 = best)\n")
    out.append("| Arm | Avg. rank |")
    out.append("|-----|-----------|")
    for a, v in sorted(avg.items(), key=lambda t: t[1]):
        out.append(f"| {a} | {v:.2f} |")
    out.append("")

    out.append("## Mean f(x) − f* per arm and problem\n")
    if problems and arms_names:
        header = "| Problem | " + " | ".join(arms_names) + " |"
        out.append(header)
        out.append("|" + "---|" * (len(arms_names) + 1))
        for p in problems:
            cells = []
            for a in arms_names:
                v = pairs.get(f"{a}|{p}")
                cells.append("—" if v is None else f"{v:.4e}")
            out.append(f"| {p} | " + " | ".join(cells) + " |")
        out.append("")

    fr = stats_result.get("friedman", {})
    out.append("## Global test\n")
    if "p_value" in fr:
        out.append(
            f"- Friedman: chi2={fr['chi2']:.3f}, p={fr['p_value']:.4g} "
            f"({'significant' if fr['significant'] else 'NOT significant'}), "
            f"k={len(fr.get('arms', []))} arms, N={fr.get('n_problems')} problems"
        )
    else:
        out.append(f"- Friedman: {fr.get('error', 'not computed (needs >= 3 arms and >= 3 problems)')}")
    cd = stats_result.get("nemenyi_cd")
    out.append(f"- Nemenyi critical difference (alpha={budget['alpha']}): "
               + (f"{cd:.3f}" if cd is not None else "n/a"))
    out.append("")

    out.append("## Pairwise vs reference\n")
    out.append("| Comparison | n pairs | Δmean | p | p(Holm) | Cohen's d |")
    out.append("|-----------|---------|-------|---|---------|-----------|")
    for a, v in stats_result.get("pairwise_vs_reference", {}).items():
        p = f"{v['p_value']:.4g}" if v.get("p_value") is not None else (v.get("note") or v.get("error") or "—")
        ph = f"{v['p_holm']:.4g}" if "p_holm" in v else "—"
        dm = f"{v['mean_delta']:.3e}" if v.get("mean_delta") is not None else "—"
        d = f"{v['cohens_d']:.2f}" if "cohens_d" in v else "—"
        out.append(f"| {stats_result.get('reference_arm')} vs {a} | {v.get('n_pairs', '—')} | {dm} | {p} | {ph} | {d} |")
    out.append("")

    out.append("## W/T/L vs reference (per-problem mean)\n")
    out.append("| Arm | W | T | L |")
    out.append("|-----|---|---|---|")
    for a, v in stats_result.get("wtl_vs_reference", {}).items():
        out.append(f"| {a} | {v['win']} | {v['tie']} | {v['loss']} |")
    out.append("")

    out.append("## Verdict against the pre-registered hypotheses\n")
    out.extend(lines_verdict or ["- (no verdict generated)"])
    out.append("")

    path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def budget_for(spec: Dict[str, Any], smoke: bool, args) -> Dict[str, Any]:
    g = dict(spec["global"])
    if smoke:
        s = spec["smoke"]
        g.update({"n_runs": s["n_runs"], "max_fes": s["max_fes"], "max_iter": s["max_iter"]})
    if args.runs:
        g["n_runs"] = args.runs
    if args.max_fes:
        g["max_fes"] = args.max_fes
        # Count the initial population as evaluations.  Therefore a fair
        # full-generation budget is N + max_iter*N <= max_fes, rather than
        # max_iter*N alone (which overshoots every baseline by one population).
        g["max_iter"] = max(1, (args.max_fes - int(g["pop_size"])) // int(g["pop_size"]))
    if args.seed is not None:
        g["seed"] = args.seed
    return g


def main() -> int:
    parser = argparse.ArgumentParser(description="S9 experiment runner")
    parser.add_argument("--experiment", default="smoke",
                        choices=["smoke", "e1_rule_based", "e2_kg_protocol", "e3_rl_de", "all"])
    parser.add_argument("--spec", default=str(DEFAULT_SPEC))
    parser.add_argument("--out", default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--max-fes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-llm", action="store_true",
                        help="force llm.enabled=False on every arm (no API key needed)")
    parser.add_argument("--allow-no-api", action="store_true",
                        help="with --experiment e1_rule_based: skip the LLM(ours) arm instead of aborting")
    parser.add_argument("--verbose", action="store_true", help="do not silence optimizer output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    spec = load_yaml(Path(args.spec))
    base_cfg = load_yaml(ROOT / spec["base_config"])

    plan: List[Tuple[str, List[Dict[str, Any]], List[str], str, bool]] = []

    if args.experiment in ("smoke",):
        smoke = spec["smoke"]
        plan.append(("smoke", smoke["arms"], expand_problem_keys(spec, smoke["subset"]),
                     "End-to-end sanity run of every code path", False))
    if args.experiment in ("e1_rule_based", "all"):
        e = spec["experiments"]["e1_rule_based"]
        plan.append(("e1_rule_based", e["arms"], expand_problem_keys(spec, e["subset"]),
                     e["description"], False))
    if args.experiment in ("e2_kg_protocol", "all"):
        e = spec["experiments"]["e2_kg_protocol"]
        plan.append(("e2_kg_protocol", e["arms"], expand_problem_keys(spec, e["subset"]),
                     e["description"], False))
    if args.experiment in ("e3_rl_de", "all"):
        e = spec["experiments"]["e3_rl_de"]
        plan.append(("e3_rl_de", e["arms"], expand_problem_keys(spec, e["subset"]),
                     e["description"], False))

    # ---- guards -----------------------------------------------------------
    if not has_api_key():
        wants_full = sorted({
            name for name, arms, *_ in plan
            for a in arms
            if a.get("llm") and a.get("policy", "llm") == "llm"
        })
        if wants_full and not args.no_llm:
            msg = (
                "OPENROUTER_API_KEY / OPENAI_API_KEY is not set, but at least one arm requests "
                f"the real LLM policy ({sorted(set(wants_full))}). Without a key the LLM arm "
                "silently degrades to the rule-based policy and the comparison becomes "
                "meaningless.\n  -> export the key, or re-run with --no-llm, or with "
                "--allow-no-api to skip those arms."
            )
            if args.allow_no_api:
                print("[WARN] " + msg)
            else:
                print("[ERROR] " + msg)
                return 2

    # ---- dry run ----------------------------------------------------------
    if args.dry_run:
        for name, arms, keys, desc, _ in plan:
            b = budget_for(spec, name == "smoke", args)
            print(f"\n[{name}] {desc}")
            print(f"  arms     : {[a['name'] for a in arms]}")
            print(f"  problems : {keys}")
            print(f"  runs={b['n_runs']}  max_fes={b['max_fes']}  max_iter={b['max_iter']}  seed={b['seed']}")
        print("\n[dry-run] nothing executed.")
        return 0

    # ---- execute ----------------------------------------------------------
    overall_rc = 0
    for name, arms, keys, desc, _ in plan:
        smoke = (name == "smoke")
        budget = budget_for(spec, smoke, args)
        budget.setdefault("alpha", spec["global"]["alpha"])
        budget.setdefault("target_fitness", spec["global"]["target_fitness"])
        budget.setdefault("llm_model", spec["global"]["llm_model"])
        budget.setdefault("temperature", spec["global"]["temperature"])
        budget.setdefault("max_tokens", spec["global"]["max_tokens"])
        budget.setdefault("min_diagnosis_interval", spec["global"]["min_diagnosis_interval"])
        budget.setdefault("stagnation_threshold", spec["global"]["stagnation_threshold"])

        # skip LLM arms in E1 if requested and no key
        if args.allow_no_api and not has_api_key():
            arms = [a for a in arms if not (a.get("llm") and a.get("policy", "llm") == "llm")]

        out_root = Path(args.out) if args.out else ROOT / spec["output"]["root"]
        run_dir = out_root / f"{name}_{_now_tag()}"
        run_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*78}\n[{name}] {desc}\n  -> {run_dir}\n{'='*78}")

        records = run_experiment(
            name, arms, keys, spec, base_cfg, budget,
            quiet_mode=not args.verbose, force_no_llm=args.no_llm,
        )

        write_raw_runs(run_dir / "raw_runs.csv", records)
        write_summary(run_dir / "summary.csv", records)
        stats_result = compute_statistics(records, budget["alpha"], spec["global"]["holm_correction"])
        (run_dir / "statistics.json").write_text(json.dumps(stats_result, indent=2), encoding="utf-8")

        vlines = verdicts(name, stats_result, budget)
        write_report(run_dir / "report.md", name, desc, stats_result, budget, arms, keys, vlines)

        resolved = {a["name"]: build_arm_config(spec, base_cfg, a, budget, force_no_llm=args.no_llm)
                    for a in arms}
        (run_dir / "config_resolved.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        manifest = {
            "experiment": name,
            "synthetic": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "argv": sys.argv,
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "spec": str(Path(args.spec)),
            "base_config": spec["base_config"],
            "budget": budget,
            "arms": [a["name"] for a in arms],
            "problems": keys,
            "api_key_present": has_api_key(),
            "force_no_llm": bool(args.no_llm),
            "llm_enabled": any(bool(a.get("llm", False)) for a in arms) and not args.no_llm,
        }
        manifest.update(_git_provenance())
        try:
            import torch
            manifest["torch"] = torch.__version__
        except Exception:
            pass
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        errors = [r for r in records if r["error"]]
        if errors:
            overall_rc = 1
            print(f"  [WARN] {len(errors)} run(s) failed; first error: {errors[0]['error']}")
        print(f"  wrote: raw_runs.csv, summary.csv, statistics.json, report.md, "
              f"config_resolved.yaml, manifest.json")

    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
