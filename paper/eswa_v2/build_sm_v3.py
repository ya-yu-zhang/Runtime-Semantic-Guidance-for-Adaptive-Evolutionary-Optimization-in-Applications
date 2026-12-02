"""Supplementary material for the v3 manuscript, generated from the released records and the code.

    python paper/eswa_v2/build_sm_v3.py      ->  paper/eswa_v2/SLIM_SACCCA_ESWA_v3_sm.tex

S1  per-problem median and IQR of the final log10 gap (E1, all arms)
S2  per-problem paired comparisons of the gated optimizer: Wilcoxon signed-rank over seeds with Holm
    correction across the 18 problems of each comparison, Vargha--Delaney A12, +/=/- summary
S3  diagnosis quality of the advisor (verifier rejections, prediction hit rates)
S4  advisor-facing problem cards and action / operator descriptions
S5  hyperparameters and experiment configurations
"""
import json
import sys
from collections import Counter, defaultdict
from dataclasses import fields
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "results" / "tca"
sys.path.insert(0, str(ROOT))

CEC2022_OPT = [300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700]
ARMS = ["gated", "rl_only", "always_follow", "fixed_mix", "tca_exp4", "lshade_rsp", "jso", "madde", "cmaes"]
SHORT = {"gated": "Gated", "rl_only": "Policy", "always_follow": "Follow", "fixed_mix": "Mix",
         "tca_exp4": "EXP4", "lshade_rsp": "LSHADE-RSP", "jso": "jSO", "madde": "MadDE", "cmaes": "CMA-ES"}


def esc(s):
    return str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&") \
        .replace("#", "\\#").replace("$", "\\$").replace("{", "\\{").replace("}", "\\}")


def lb(r):
    if r["family"] == "cec2022":
        return float(CEC2022_OPT[int(r["problem"].split(":")[1].lstrip("f")) - 1])
    return {"train": 0.0, "uav": 0.0, "wsn": -58.0}[r["family"]]


def load(d):
    q, recs = {}, {}
    for line in open(R / d / "runs.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok":
            q[(r["arm"], r["problem"], r["seed"])] = np.log10(max(r["best"] - lb(r), 0) + 1e-8)
            recs[(r["arm"], r["problem"], r["seed"])] = r
    return q, recs


def sortkey(p):
    k = p.split(":")
    return (0, int(k[1][1:]), "") if k[0] == "cec2022" else (1 if k[0] == "uav" else 2, 0, p)


def pname(p):
    k = p.split(":")
    if k[0] == "cec2022":
        return f"CEC22 $F_{{{k[1][1:]}}}$"
    return f"{k[0].upper()} {k[1]} {k[2].replace('test', 't')}"


def a12(x, y):
    """P(X < Y) + 0.5 P(X = Y) for minimization: probability that x (gated) is better than y."""
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] < y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def s1(q):
    probs = sorted({k[1] for k in q}, key=sortkey)
    rows = []
    for p in probs:
        cells = []
        best = min(np.median([v for k, v in q.items() if k[0] == a and k[1] == p]) for a in ARMS)
        for a in ARMS:
            v = np.array([val for k, val in q.items() if k[0] == a and k[1] == p])
            med, (lo, hi) = np.median(v), np.percentile(v, [25, 75])
            c = f"{med:.3f} ({hi - lo:.3f})"
            cells.append(f"{c}$^{{*}}$" if abs(med - best) < 1e-12 else c)
        rows.append(f"{pname(p)} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{table}[pos=htbp]\n\\centering\\scriptsize\n\\caption{E1: median (IQR) of the final $\\log_{10}$ "
            "gap over 20 runs; best median marked with $^{*}$. Lower is better.}\n\\label{tab:s1}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "r" * len(ARMS) + "}\n\\toprule\nProblem & "
            + " & ".join(SHORT[a] for a in ARMS) + " \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def s2(q):
    from scipy.stats import wilcoxon
    probs = sorted({k[1] for k in q}, key=sortkey)
    others = [a for a in ARMS if a != "gated"]
    cell = defaultdict(dict)
    summary = {}
    for o in others:
        ps, aa, dirs = [], [], []
        for p in probs:
            seeds = sorted(k[2] for k in q if k[0] == "gated" and k[1] == p and (o, p, k[2]) in q)
            x = np.array([q[("gated", p, s)] for s in seeds])
            y = np.array([q[(o, p, s)] for s in seeds])
            d = y - x
            ps.append(wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else 1.0)
            aa.append(a12(x, y))
            dirs.append(np.median(d))
        adj = holm(ps)
        cnt = Counter()
        for p, pa, A, dm in zip(probs, adj, aa, dirs):
            sym = "=" if pa >= 0.05 else ("+" if dm > 0 else "$-$")
            cnt[sym] += 1
            cell[p][o] = f"{A:.2f}{'' if sym == '=' else ('$^{+}$' if sym == '+' else '$^{-}$')}"
        summary[o] = f"{cnt['+']}/{cnt['=']}/{cnt['$-$']}"
    rows = [f"{pname(p)} & " + " & ".join(cell[p][o] for o in others) + " \\\\" for p in probs]
    rows.append("\\midrule\n$+/=/-$ & " + " & ".join(summary[o] for o in others) + " \\\\")
    return ("\\begin{table}[pos=htbp]\n\\centering\\scriptsize\n\\caption{E1: per-problem comparison of the gated "
            "optimizer with each arm. Entries are the Vargha--Delaney $A_{12}$ (probability that a gated run ends "
            "with a lower gap; 0.5: no difference). Superscripts mark a significant paired Wilcoxon signed-rank test "
            "over the 20 seeds after Holm correction across the 18 problems ($\\alpha=0.05$): $+$ gated better, $-$ "
            "gated worse. Last row: number of problems on which the gated optimizer is better / not different / "
            "worse.}\n\\label{tab:s2}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "r" * len(others) +
            "}\n\\toprule\nProblem & " + " & ".join(SHORT[o] for o in others) + " \\\\\n\\midrule\n" +
            "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def s3(recs):
    out = []
    for arm in ("always_follow", "fixed_mix", "tca_exp4"):
        for fam, lab in (("cec2022", "CEC 2022"), ("uav", "UAV"), ("wsn", "WSN")):
            R_ = [r for k, r in recs.items() if k[0] == arm and r["family"] == fam]
            chk = sum(r["advisor"]["verifier"]["checked"] for r in R_)
            rej = sum(r["advisor"]["verifier"]["rejected"] for r in R_)
            reasons = Counter()
            for r in R_:
                reasons.update(r["advisor"]["verifier"]["reasons"])
            preds = [p for r in R_ for p in r["advisor"].get("prediction_log", [])]
            by = defaultdict(list)
            for p in preds:
                by[p["indicator"]].append(p["hit"])
            hits = " / ".join(f"{np.mean(by[i]):.2f} ({len(by[i])})" for i in
                              ("best_improvement", "diversity", "success_rate"))
            top = ", ".join(f"{esc(k)} {v}" for k, v in reasons.most_common(2)) or "--"
            out.append(f"{esc(arm.replace('_', ' '))} & {lab} & {chk} & {100 * rej / max(chk, 1):.1f}\\% & {top} & "
                       f"{np.mean([p['hit'] for p in preds]):.2f} & {hits} \\\\")
    labels = defaultdict(Counter)
    calls = R / "v2_e1_main" / "llm_calls.jsonl"
    for line in open(calls, encoding="utf-8"):
        c = json.loads(line)
        try:
            lab = json.loads(c.get("text") or "")["label"]
        except Exception:
            continue
        fam = c["problem"].split(":")[0]
        labels[fam][lab] += 1
    lrows = []
    for fam, lab in (("cec2022", "CEC 2022"), ("uav", "UAV"), ("wsn", "WSN")):
        tot = sum(labels[fam].values())
        lrows.append(f"{lab} & " + " & ".join(f"{100 * labels[fam][l] / tot:.0f}\\%" for l in
                                               ("premature_convergence", "basin_stagnation", "slow_progress",
                                                "multi_basin_exploration", "healthy_progress")) + f" & {tot} \\\\")
    return ("Table~\\ref{tab:s3} reports the verifier's rejection rate and the hit rate of the advisor's falsifiable "
            "short-horizon predictions for the three arms that query at every candidate point (E1); the gated arm "
            "queries selectively and does not score predictions. A prediction is a hit if the named indicator moves in "
            "the stated direction within the stated horizon. Most predictions concern the best value and say that it will "
            "improve, which happens in most intervals anyway; these hit rates therefore mainly reflect that base rate, "
            "and only the diversity and success-rate predictions are informative. Table~\\ref{tab:s3b} gives the distribution of diagnosis "
            "labels over all E1 responses.\n\n"
            "\\begin{table}[pos=htbp]\n\\centering\\scriptsize\n\\caption{Diagnosis quality in E1. Hit rates per "
            "indicator: best improvement / diversity / success rate (number of predictions in parentheses).}\n"
            "\\label{tab:s3}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{llrrlrl}\n\\toprule\nArm & Family & "
            "Checked & Rejected & Main rejection reasons & Hit rate & Hit rate per indicator \\\\\n\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n\n"
            "\\begin{table}[pos=htbp]\n\\centering\\scriptsize\n\\caption{Distribution of diagnosis labels in all "
            "E1 advisor responses.}\n\\label{tab:s3b}\n\\begin{tabular}{lrrrrrr}\n\\toprule\nFamily & premature & "
            "basin stagn. & slow progr. & multi-basin & healthy & responses \\\\\n\\midrule\n" + "\n".join(lrows) +
            "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def s4():
    from core.tca.advisors import ACTION_DESCRIPTIONS
    from experiments.tca.problems import make_problem
    parts = []
    for spec, lab in (("uav:medium:test1", "UAV task assignment (medium, test instance 1)"),
                      ("wsn:medium:test1", "WSN deployment (medium, test instance 1)")):
        P = make_problem(spec)
        parts.append(f"\\medskip\\noindent\\textbf{{Problem card: {lab}.}}\n\\begin{{lstlisting}}\n{P.problem_text.strip()}\n\\end{{lstlisting}}\n"
                     "Domain operators:\n\\begin{itemize}\n" +
                     "\n".join(f"\\item \\texttt{{{esc(k)}}}: {esc(v)}" for k, v in P.domain.descriptions.items()) +
                     "\n\\end{itemize}\n")
    gen = "\\begin{itemize}\n" + "\n".join(f"\\item \\texttt{{{k}}}: {esc(v)}" for k, v in ACTION_DESCRIPTIONS.items()) \
          + "\n\\end{itemize}\n"
    return ("The generic macro-strategies are described to the advisor as follows:\n" + gen +
            "For black-box functions and in the anonymized condition the problem card is replaced by a generic "
            "description giving only the dimension and the bounds, the solution summary is omitted, and domain "
            "operators are shown as \\texttt{op1}, \\texttt{op2}, \\ldots{} with the description \\emph{problem-specific "
            "operator (no description available)}. The application cards and operators are:\n\n" + "\n".join(parts))


def s5():
    from core.tca.optimizer import TCAConfig
    from core.tca import gate as G
    import inspect
    defaults = "\n".join(f"{f.name} = {f.default!r}" for f in fields(TCAConfig)
                         if not callable(getattr(f, "default_factory", None)) or f.name in ())
    gbm = inspect.getsource(G._model).strip()
    sha = (R / "gate_v2" / "FROZEN_SHA256.txt").read_text().split()[0] if (R / "gate_v2" / "FROZEN_SHA256.txt").exists() else "n/a"
    cfgs = []
    for name in ("v2_e1_main", "v2_e2_gate_ablation", "v2_e3_semantic", "v2_e4_corruption", "v2_e5_budget",
                 "v2_e6_robustness", "v2_gate_validation_pool", "v3_online_dev", "v3_online_test"):
        txt = (ROOT / "experiments" / "tca" / "configs" / f"{name}.yaml").read_text(encoding="utf-8").strip()
        cfgs.append(f"\\medskip\\noindent\\textbf{{Configuration {esc(name)}.yaml}}\n\\begin{{lstlisting}}\n{txt}\n\\end{{lstlisting}}\n")
    return ("\\noindent\\textbf{Optimizer defaults (TCAConfig).}\n\\begin{lstlisting}\n" + defaults +
            "\n\\end{lstlisting}\n\\noindent\\textbf{Gate models.} Each of the three models is\n\\begin{lstlisting}\n" + gbm +
            "\n\\end{lstlisting}\nThe frozen gate file \\texttt{results/tca/gate\\_v2/gate.pkl} has SHA-256 \\texttt{"
            + sha[:32] + "}\\allowbreak\\texttt{" + sha[32:] + "}.\n\n"
            "\\noindent\\textbf{Seeds.} E1, E2 and E3 (full input) use seeds 100--119. Seeds 110--119 of the "
            "anonymized arm of E3, of $B=5$ on the applications and of the gate with gpt-oss-20b, and part of the "
            "per-segment runs of E2, were cut off by the spending limit of the API key and are excluded; these arms "
            "therefore use seeds 100--109. $c=\\pm0.02$ use 100--119, $B=20$ and the $200{,}000$-FE runs "
            "100--109, E4 and the online-check arms 100--109. All comparisons are paired by problem and seed.\n\n" + "\n".join(cfgs))


def main():
    q, recs = load("v2_e1_main")
    pre = (HERE / "SLIM_SACCCA_ESWA_v3.tex").read_text(encoding="utf-8")
    pre = pre[:pre.index("\\begin{document}")]
    body = (pre + "\\begin{document}\n\\ExplSyntaxOn\n\\bool_gset_true:N \\g_stm_nologo_bool\n\\ExplSyntaxOff\n"
            "\\shorttitle{Supplementary material}\n\\shortauthors{}\n"
            "\\title[mode=title]{Supplementary Material for ``When Is Large Language Model Advice Worth Asking For?''}\n"
            "\\begin{abstract}\nPer-problem results and statistics, diagnosis-quality measures, the advisor inputs, "
            "and all hyperparameters and experiment configurations of the main paper. All tables are generated from "
            "the released per-run records.\n\\end{abstract}\n"
            "\\maketitle\n\\renewcommand{\\thetable}{S\\arabic{table}}\n"
            "\\section*{S1. Per-problem results of E1}\n" + s1(q) +
            "\\section*{S2. Per-problem statistical comparison}\n" + s2(q) +
            "\\section*{S3. Diagnosis quality}\n" + s3(recs) +
            "\\section*{S4. Advisor inputs}\n" + s4() +
            "\\section*{S5. Hyperparameters and configurations}\n" + s5() +
            "\n\\noindent\\textit{Generative-AI declaration.} The tools used in preparing the manuscript and the "
            "analysis code, and the language models studied, are declared in the main manuscript.\n\\end{document}\n")
    (HERE / "SLIM_SACCCA_ESWA_v3_sm.tex").write_text(body, encoding="utf-8")
    print("written", HERE / "SLIM_SACCCA_ESWA_v3_sm.tex")


if __name__ == "__main__":
    main()
