"""Assemble SLIM_SACCCA_ESWA_v3.tex from v3_body_template.tex, shared parts of the v2 draft and
result tables generated from the per-run / counterfactual records (no hand-typed numbers).

    python paper/eswa_v2/build_v3.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "results" / "tca"


def v2_parts():
    lines = (HERE / "SLIM_SACCCA_ESWA_v2.tex").read_text(encoding="utf-8").split("\n")

    def block(start_pat, end_pat):
        i = next(k for k, l in enumerate(lines) if re.search(start_pat, l))
        j = next(k for k in range(i + 1, len(lines)) if re.search(end_pat, lines[k]))
        return "\n".join(lines[i:j]).rstrip()

    pre = block(r"\\documentclass", r"\\shorttitle")
    aff = block(r"\\author\[1\]\{Shu-Chuan", r"\\begin\{abstract\}")
    rw = block(r"\\subsection\{Large language models for evolutionary", r"\\subsection\{Positioning\}")
    ex = block(r"^The SACCCA executor performs", r"\\subsection\{Evidence card")
    gr = block(r"^\\textbf\{Evidence card\.\}", r"^\\textbf\{Advice persistence")
    # in v3 the verifier's quality measures are not a research question of their own
    gr = gr.replace(" (RQ5)", "")
    gr = gr.replace("The rejection rate and the prediction hit rate are reported as diagnosis-quality measures.",
                    "The rejection rate and the prediction hit rate are reported in the supplementary material "
                    "(Table S3).")
    ex = ex.replace(" (Supplementary Table~\\todo{S-ref})", " (listed in the released configuration)")
    rw = rw.replace("TCA keeps", "Our method keeps").replace("TCA instead", "Our method instead") \
           .replace("TCA combines", "Our method combines").replace("TCA follows", "Our method follows")
    assert "TCA" not in rw
    pre = pre.replace("\\usepackage{array}",
                      "\\usepackage{array}\n\\usepackage{listings}\n\\usepackage{capt-of}\n\\usepackage{tikz}\n"
                      "\\usetikzlibrary{arrows.meta,positioning,fit,backgrounds}\n"
                      "\\renewcommand{\\topfraction}{0.9}\\renewcommand{\\textfraction}{0.07}"
                      "\\renewcommand{\\floatpagefraction}{0.75}\\setcounter{topnumber}{3}\\setcounter{totalnumber}{5}\n"
                      "\\renewcommand{\\dbltopfraction}{0.9}\\renewcommand{\\dblfloatpagefraction}{0.7}"
                      "\\setcounter{dbltopnumber}{3}\n"
                      "\\lstset{basicstyle=\\scriptsize\\ttfamily,breaklines=true,columns=fullflexible,"
                      "frame=single,framesep=2pt,xleftmargin=2pt,xrightmargin=2pt,upquote=true}")
    # ESWA: author-year references (APA-like, cas-model2-names); no draft-only macros
    pre = pre.replace("\\usepackage[numbers,sort&compress]{natbib}", "\\usepackage[authoryear]{natbib}")
    pre = pre.replace("\\newcommand{\\todo}[1]{\\textcolor{red}{\\textbf{[TODO: #1]}}}\n", "")
    assert "authoryear" in pre and "todo" not in pre
    # double-anonymized review: the CAS class option hides authors, e-mails, ORCIDs and footer names
    pre = pre.replace("[a4paper,fleqn]{cas-sc}", "[a4paper,fleqn,doubleblind]{cas-sc}")
    assert "doubleblind" in pre
    rw = rw.replace("labelled", "labeled").replace("labelling", "labeling").replace("behaviour", "behavior")
    ex = ex.replace("behaviour", "behavior")
    return dict(PRE=pre, RW=rw, EXEC=ex, GROUND=gr)


def fmt(x, nd=3):
    return f"{x:+.{nd}f}".replace("+-", "-")


def rq1():
    rows = []
    for name, d, fams in (("training / development", ["gate_data_train", "gate_data_train_v2"], None),
                          ("held-out", ["gate_data_holdout", "gate_data_holdout_v2"], None)):
        import numpy as np
        seen = {}
        for dd in d:
            p = R / dd / "jobs.json"
            if not p.exists():
                continue
            for j in json.loads(p.read_text()):
                fam = j["spec"].split(":")[0]
                # black-box labels come from the first collection, application labels only from the
                # hardness-stratified v2 collection
                if (fam == "train") == dd.endswith("_v2"):
                    continue
                seen.setdefault(fam, []).extend(c for c in j["checkpoints"] if c.get("ok"))
        for fam, lab in (("train", "black-box"), ("uav", "UAV"), ("wsn", "WSN")):
            C = seen.get(fam, [])
            if not C:
                continue
            dA = np.array([np.mean(c["out"]["A"]) - np.mean(c["out"]["P"]) for c in C])
            dM = np.array([np.mean(c["out"]["M"]) - np.mean(c["out"]["P"]) for c in C])
            P = np.array([np.mean(c["out"]["P"]) for c in C])
            better = worse = 0
            for c in C:
                o = {b: np.asarray(c["out"][b]) for b in "PAM"}
                sig = False
                for b in "AM":
                    x = o[b] - o["P"]
                    se = x.std(ddof=1) / np.sqrt(len(x))
                    sig |= bool(x.mean() > 2 * se and x.mean() > 0)
                better += sig
                x = o["A"] - o["P"]
                worse += bool(x.mean() < -2 * x.std(ddof=1) / np.sqrt(len(x)))
            rows.append(f"{name} & {lab} & {len(C)} & {fmt(P.mean())} & {fmt(dA.mean())} & {fmt(dM.mean())} & "
                        f"{100 * better / len(C):.0f}\\% & {100 * worse / len(C):.0f}\\% \\\\")
    gate = json.loads((R / "gate_v2" / "gate_report.json").read_text())
    grows = []
    for fam, lab in (("blackbox", "black-box"), ("uav", "UAV"), ("wsn", "WSN"), ("all", "all")):
        h = gate["holdout"].get(fam)
        if h:
            grows.append(f"{lab} & {h['n']} & {h['spearman_dA']:.2f} & {fmt(h['always_follow'])} & {fmt(h['always_mix'])} & "
                         f"{fmt(h['full_gate'])} [{fmt(h['full_gate_ci'][0])}, {fmt(h['full_gate_ci'][1])}] & "
                         f"{h['ask_rate']:.2f} \\\\")
    return (
        "Table~\\ref{tab:cf} summarizes the counterfactual labels. On black-box functions following the advice "
        "shortens the gap-reduction of the next segment on average and is significantly worse than the learned "
        "policy in a large share of states, while being significantly better in very few. On UAV instances the "
        "advice improves the segment on average and is almost never significantly worse; on WSN instances the effect is "
        "small but positive. The value of advice is therefore strongly context dependent.\n\n"
        "\\begin{table}[!t]\n\\centering\\small\n"
        "\\caption{Counterfactual value of LLM advice per search segment ($H=6$ decisions, $R=4$ paired repetitions). "
        "$\\bar\\Delta_P$: gap reduction (decades) under the learned policy; $\\hat v_1$, $\\hat v_{1/2}$: mean "
        "difference of following or mixing in the advice; better / worse: share of states in which following or "
        "mixing (better) or following (worse) differs from the policy by more than two standard errors.}\n"
        "\\label{tab:cf}\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{llrrrrrr}\n\\toprule\n"
        "Split & Family & States & $\\bar\\Delta_P$ & $\\hat v_1$ & $\\hat v_{1/2}$ & Better & Worse \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n\n"
        "The value is also predictable. Table~\\ref{tab:gateseg} evaluates the gate, fitted on the training and "
        "development labels, on held-out states: the Spearman correlation between predicted and realized $\\hat v_1$, "
        "and the realized segment value of the gate's decisions (asking and choosing $\\lambda$; zero when it does not "
        "ask or the advice is rejected).\n\n"
        "\\begin{table}[!t]\n\\centering\\small\n"
        "\\caption{Segment-level evaluation of the gate on held-out states (decades per segment relative to the "
        "learned policy; bootstrap 95\\% CI).}\n\\label{tab:gateseg}\n\\resizebox{\\columnwidth}{!}{%\n"
        "\\begin{tabular}{lrrrrlr}\n\\toprule\nFamily & States & $\\rho$ & Always follow & Always mix & Gate [CI] & Ask rate \\\\\n"
        "\\midrule\n" + "\n".join(grows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def paired_table(analysis_path, ref, others, label, caption, head="Gated vs.", flip=False, star=True):
    """Rows: comparisons ref vs other.  flip=True reports other vs ref (wins of the row arm)."""
    a = json.loads(Path(analysis_path).read_text())
    rows = []
    for o in others:
        cells = []
        for fam in ("blackbox", "uav", "wsn", "all"):
            c = a["compare"].get(f"{fam}:{ref}_vs_{o[0]}")
            if c is None:
                cells.append("--")
                continue
            w, l, m = c["wins"], c["losses"], c["mean_decades"]
            if flip:
                w, l, m = l, w, -m
            cells.append(f"{w}/{l} ({fmt(m, 2)}, $p={c['p_wilcoxon']:.2g}$)")
        rows.append(f"{o[1]} & " + " & ".join(cells) + " \\\\")
    env = "table*" if star else "table"
    width = "\\textwidth" if star else "\\columnwidth"
    return ("\\begin{" + env + "}[!t]\n\\centering\\small\n\\caption{" + caption + "}\n\\label{" + label + "}\n"
            "\\resizebox{" + width + "}{!}{%\n\\begin{tabular}{lllll}\n\\toprule\n"
            + head + " & Black-box & UAV & WSN & All \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n\\end{" + env + "}\n")


def calls_note(path, arms, names):
    a = json.loads(Path(path).read_text())
    return ", ".join(f"{names.get(x, x)} {a['calls_per_run'].get(x, 0):.1f}" for x in arms)


def rq3_6():
    A = R / "v2_analysis"
    out = {}
    if (A / "e2.json").exists():
        nm = {"ask_always": "ask always", "ask_random": "ask at random", "trust_follow": "follow once asked",
              "trust_mix": "mix once asked", "per_segment": "per-segment decisions",
              "gated_rule": "rule advisor behind gate", "rl_only": "learned policy only", "gated": "gated"}
        out["E2"] = (paired_table(A / "e2.json", "gated", [(k, nm[k]) for k in
                                  ("ask_always", "ask_random", "trust_follow", "trust_mix", "per_segment",
                                   "gated_rule")],
                                  "tab:e2", "E2: gate ablations on the test set (20 seeds, paired with E1; per-segment: valid runs only). "
                                  "Wins/losses of the full gate, mean difference in decades "
                                  "(positive: full gate better), Wilcoxon $p$. LLM calls per run: "
                                  + calls_note(A / "e2.json", ["gated", "ask_always", "ask_random", "trust_follow",
                                                               "trust_mix", "per_segment"], nm) + "."))
    if (A / "e3.json").exists():
        out["E3"] = paired_table(A / "e3.json", "gated", [("gated_anon", "anonymized advisor input"),
                                                          ("rl_only", "learned policy only")],
                                 "tab:e3", "E3: semantic context on the test applications (anonymized arm: 10 valid seeds). "
                                 "Wins/losses of the gate with full advisor input.", star=False)
    if (A / "e4.json").exists():
        out["E4"] = paired_table(A / "e4.json", "rl_only",
                                 [("gated", "gated, $p=0$"), ("gated_p05", "gated, $p=0.5$"),
                                  ("gated_p1", "gated, $p=1$"), ("always_follow", "always follow, $p=0$"),
                                  ("follow_p05", "always follow, $p=0.5$"), ("follow_p1", "always follow, $p=1$"),
                                  ("tca_exp4", "EXP4, $p=0$"), ("exp4_p1", "EXP4, $p=1$")],
                                 "tab:e4", "E4: adversarial advice (a fraction $p$ of accepted advice is replaced "
                                 "by all mass on the least-advised action). Wins/losses of each arm against the "
                                 "learned policy alone; mean difference in decades (positive: arm better).",
                                 head="Arm vs.\\ policy", flip=True)
    if (A / "e5.json").exists():
        nm = {"gated_b5": "$B=5$", "gated_b20": "$B=20$", "gated_c_hi": "$c=0.02$", "gated_c_lo": "$c=-0.02$",
              "gated": "default"}
        t = paired_table(A / "e5.json", "gated", [(k, nm[k]) for k in ("gated_b5", "gated_b20", "gated_c_hi",
                                                                         "gated_c_lo")],
                         "tab:e5", "E5: call budget $B$ and threshold $c$ (default $B=10$, $c=0$; 20 seeds for $c=\\pm0.02$, 10 for $B=20$, 10 on the applications for $B=5$). Wins/losses of "
                         "the default gate. LLM calls per run: " + calls_note(A / "e5.json", list(nm), nm) + ".")
        if (A / "e5_200k.json").exists():
            b = json.loads((A / "e5_200k.json").read_text())["compare"]
            t += ("\nAt $200{,}000$ FEs (10 seeds) the gate remains ahead of the learned policy: " + ", ".join(
                f"{lab} {b[f'{f}:gated_200k_vs_rl_only_200k']['wins']}/{b[f'{f}:gated_200k_vs_rl_only_200k']['losses']}"
                f" ($p={b[f'{f}:gated_200k_vs_rl_only_200k']['p_wilcoxon']:.2g}$)"
                for f, lab in (("blackbox", "black-box"), ("uav", "UAV"), ("wsn", "WSN"), ("all", "all"))) + ".\n")
        out["E5"] = t
    if (A / "e6.json").exists():
        out["E6"] = paired_table(A / "e6.json", "gated_alt_model",
                                 [("follow_alt_model", "always follow (gpt-oss-20b)"), ("rl_only", "learned policy only"),
                                  ("gated", "gate with GLM-5.3-Flash"), ("always_follow", "always follow (GLM)")],
                                 "tab:e6", "E6: advice from gpt-oss-20b behind the unchanged gate (10 valid seeds; always-follow with gpt-oss-20b "
                                 "10 seeds). "
                                 "Wins/losses of the gate with gpt-oss-20b advice.", head="Gate (gpt-oss) vs.")
    if (A / "online.json").exists():
        rows = []
        for f, ref, items in (("online_p1.json", "online_p1", [("gated_p1", "corrupted ($p=1$): gate without check"),
                                                               ("exp4_p1", "corrupted ($p=1$): EXP4"),
                                                               ("rl_only", "corrupted ($p=1$): learned policy only")]),
                              ("online.json", "online", [("gated", "honest: gate without check"),
                                                         ("rl_only", "honest: learned policy only")]),
                              ("online_alt.json", "online_alt", [("gated_alt_model", "gpt-oss-20b: gate without check"),
                                                                 ("rl_only", "gpt-oss-20b: learned policy only")])):
            a = json.loads((A / f).read_text())
            for o, lab in items:
                cells = []
                for fam in ("blackbox", "uav", "wsn", "all"):
                    c = a["compare"][f"{fam}:{ref}_vs_{o}"]
                    cells.append(f"{c['wins']}/{c['losses']} ({fmt(c['mean_decades'], 2)}, $p={c['p_wilcoxon']:.2g}$)")
                rows.append(lab + " & " + " & ".join(cells) + " \\\\")
        cpr = {k: json.loads((A / f).read_text())["calls_per_run"]
               for k, f in (("p1", "online_p1.json"), ("h", "online.json"), ("alt", "online_alt.json"))}
        out["ONLINE"] = ("\\begin{table*}[!t]\n\\centering\\small\n\\caption{Online check on top of the gate "
                         "($\\eta=1$, chosen on development instances; test set, 10 seeds). Wins/losses of the gate "
                         "with online check against each arm under the same advice condition, mean difference in "
                         "decades (positive: online check better), Wilcoxon $p$. LLM calls per run with/without check: "
                         f"corrupted {cpr['p1']['online_p1']:.1f}/{cpr['p1']['gated_p1']:.1f}, "
                         f"honest {cpr['h']['online']:.1f}/{cpr['h']['gated']:.1f}, "
                         f"gpt-oss-20b {cpr['alt']['online_alt']:.1f}/{cpr['alt']['gated_alt_model']:.1f}.}}\n"
                         "\\label{tab:online}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lllll}\n\\toprule\n"
                         "Online check vs. & Black-box & UAV & WSN & All \\\\\n\\midrule\n" + "\n".join(rows) +
                         "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
    return out


def validation():
    p = R / "v2_gate_validation_pool" / "analysis.json"
    if not p.exists():
        return "\\todo{validation}"
    a = json.loads(p.read_text())
    tab = paired_table(p, "gated_pool", [("rl_only", "learned policy only"), ("always_follow", "always follow"),
                                         ("fixed_mix", "fixed mix $\\lambda=\\tfrac12$"),
                                         ("gated", "per-segment gate")],
                       "tab:devval", "Final quality on held-out development instances (16 problems, 10 seeds, "
                       "$50{,}000$ FEs): wins/losses of the pooled gate, mean difference in decades (positive: gate "
                       "better) and Wilcoxon $p$.")
    cpr = a["calls_per_run"]
    return ("Segment-level value does not automatically become final-quality value. On held-out development instances "
            "the per-segment gate matched the learned policy on black-box functions but was worse than always following "
            "the advice on UAV instances, because it switched $\\lambda$ between segments and thereby gave up the "
            "cumulative effect of consistent advice. Pooling the gate's predictions within the run removed this "
            "deficit (Table~\\ref{tab:devval}); the pooled gate was selected on these development results before any "
            f"test run. It made {cpr.get('gated_pool', 0):.1f} calls per run against {cpr.get('always_follow', 0):.0f} "
            "for periodic advice.\n\n" + tab)


def pilot():
    p = R / "gate_test_pilot" / "analysis.json"
    if not p.exists():
        return "\\todo{pilot}"
    return ("The first gate (fitted on six development instances per application) was run once on the original test "
            "instances with five seeds per problem. Table~\\ref{tab:pilot} reports the paired comparisons. The black-box "
            "result (no harm relative to the learned policy, large gains over advice-following arms) carried over to "
            "unseen CEC~2022 functions; the application gains seen on development instances did not appear, because the "
            "advice itself was not useful on the original large UAV test instance, whose features lay in the tail of the "
            "development data.\n\n" +
            paired_table(p, "gated", [("rl_only", "learned policy only"), ("always_follow", "always follow"),
                                      ("fixed_mix", "fixed mix"), ("tca_exp4", "EXP4 design")],
                         "tab:pilot", "Test pilot on the original test instances (first gate, 5 seeds)."))


def ranks_table(analysis_path, label, caption, names):
    a = json.loads(Path(analysis_path).read_text())
    arms = sorted(a["ranks"]["all"]["mean_rank"], key=lambda k: a["ranks"]["all"]["mean_rank"][k])
    rows = []
    for arm in arms:
        cells = [f"{a['ranks'][f]['mean_rank'][arm]:.2f}" for f in ("blackbox", "uav", "wsn", "all")]
        rows.append(f"{names.get(arm, arm)} & " + " & ".join(cells) + f" & {a['calls_per_run'].get(arm, 0):.1f} \\\\")
    ps = " & ".join(f"{a['ranks'][f]['friedman_p']:.1g}" for f in ("blackbox", "uav", "wsn", "all"))
    return ("\\begin{table}[!t]\n\\centering\\small\n\\caption{" + caption + "}\n\\label{" + label + "}\n"
            "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{lrrrrr}\n\\toprule\n"
            "Method & Black-box & UAV & WSN & All & Calls/run \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\midrule\nFriedman $p$ & " + ps + " & \\\\\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


NAMES = {"gated": "Gated (ours)", "rl_only": "Learned policy only", "always_follow": "Always follow",
         "fixed_mix": "Fixed mix $\\lambda=\\tfrac12$", "tca_exp4": "EXP4 trust learning", "jso": "jSO",
         "cmaes": "CMA-ES", "lshade_rsp": "LSHADE-RSP", "madde": "MadDE"}


def e1():
    p = R / "v2_analysis" / "e1.json"
    if not p.exists():
        return "\\todo{E1}"
    return (paired_table(p, "gated", [("rl_only", "learned policy only"), ("always_follow", "always follow"),
                                      ("fixed_mix", "fixed mix $\\lambda=\\tfrac12$"),
                                      ("tca_exp4", "EXP4 trust learning"), ("lshade_rsp", "LSHADE-RSP"),
                                      ("jso", "jSO"), ("madde", "MadDE"), ("cmaes", "CMA-ES")],
                         "tab:e1", "E1 on the test set (18 problems, 20 seeds, $50{,}000$ FEs): wins/losses of the "
                         "gated optimizer, mean difference in decades (positive: gated better) and Wilcoxon $p$.")
            + "\n" + ranks_table(p, "tab:e1rank", "E1 mean ranks (lower is better) over (problem, seed) cases "
                                 "and LLM calls per run.", NAMES))


def prompt_appendix():
    """System prompt, output schema and verifier conditions from the code; one logged request--response
    pair reproduced by experiments/tca/dump_prompt_example.py (served from the response cache)."""
    import sys
    sys.path.insert(0, str(ROOT))
    from core.tca.advisors import LABEL_DESCRIPTIONS, SYSTEM_PROMPT
    from core.tca.evidence import CUTPOINTS
    ex_p = R / "prompt_example.json"
    ex = json.loads(ex_p.read_text(encoding="utf-8")) if ex_p.exists() else None
    cut = ", ".join("\\texttt{" + k.replace("_", "\\_") + f"}} ({a:.3g}, {b:.3g})" for k, (a, b) in CUTPOINTS.items())
    conds = "\n".join(
        f"\\texttt{{{lab.replace('_', chr(92) + '_')}}} & "
        f"{d.split('[requires: ')[1].rstrip(']').replace('>=', '$\\ge$').replace('<', '$<$').replace('_', chr(92) + '_')} \\\\"
        for lab, d in LABEL_DESCRIPTIONS.items())
    schema = ('{"label": one of the five labels,\n "evidence": [names of evidence-card fields],\n'
              ' "advice": {action: probability for every action},\n'
              ' "prediction": {"indicator": "diversity" | "success_rate" | "best_improvement",\n'
              '                "direction": "up" | "down", "horizon": integer 1-5},\n'
              ' "rationale": string}')
    out = ("The advisor receives a fixed system prompt and a user prompt assembled from the problem card, the "
           "action descriptions, the diagnosis labels with their necessary evidence conditions, the evidence card, "
           "and (applications only) the domain summary of the current best solution. Responses are constrained "
           "by a JSON schema with the fields below; each action's probability is required.\n\n"
           "\\textbf{System prompt.}\n\\begin{lstlisting}\n" + SYSTEM_PROMPT + "\n\\end{lstlisting}\n\n"
           "\\textbf{Output schema (abridged).}\n\\begin{lstlisting}\n" + schema + "\n\\end{lstlisting}\n\n"
           "\\textbf{Verifier.} A response is rejected if it cannot be parsed, if the advice is not a valid "
           "distribution over the actions (non-negative weights with a positive sum are normalized), if the label "
           "is unknown, if an evidence field does not exist or none is given, if the label's necessary condition "
           "(Table~\\ref{tab:verifier}) is false on the card, or if the prediction uses an unknown indicator or "
           "direction. Levels are low/medium/high with cut-points " + cut + ".\n\n"
           "\\begin{table}[!h]\n\\centering\\small\n\\caption{Necessary evidence conditions of the diagnosis "
           "labels; the same text appears in the prompt.}\n\\label{tab:verifier}\n"
           "\\begin{tabular}{p{0.36\\columnwidth}p{0.56\\columnwidth}}\n\\toprule\nLabel & Condition \\\\\n"
           "\\midrule\n" + conds + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    if ex:
        out += ("\n\\textbf{Logged example.} The first accepted call of the gated optimizer on "
                f"\\texttt{{{ex['problem']}}}, seed {ex['seed']} (E1), reproduced from the run's seed and served "
                "from the response cache; the response is identical to the one in the released call log. The gate "
                f"set $\\lambda={ex['trust']:g}$ for this advice.\n\n"
                "\\begin{lstlisting}\n" + ex["user"] + "\n\\end{lstlisting}\n\n"
                "\\begin{lstlisting}\n" + ex["response"] + "\n\\end{lstlisting}\n")
    return out


def main():
    body = (HERE / "v3_body_template.tex").read_text(encoding="utf-8")
    parts = v2_parts()
    parts.update(RQ1_TABLE=rq1(), VALIDATION=validation(), PILOT=pilot(), E1=e1())
    parts.update(rq3_6())
    parts["PROMPT_APPX"] = prompt_appendix()
    for k, v in parts.items():
        body = body.replace("{{" + k + "}}", v)
    # all citations in this manuscript are parenthetical
    body = re.sub(r"\\cite\{", r"\\citep{", body)
    body = body.replace("\\tfrac12", "1/2")
    assert "\\todo" not in body and "Chu et al" not in body and "github" not in body.lower()
    left = re.findall(r"\{\{[A-Z0-9_]+\}\}", body)
    assert not left, left
    (HERE / "SLIM_SACCCA_ESWA_v3.tex").write_text(body, encoding="utf-8")
    print("written", HERE / "SLIM_SACCCA_ESWA_v3.tex")


if __name__ == "__main__":
    main()
