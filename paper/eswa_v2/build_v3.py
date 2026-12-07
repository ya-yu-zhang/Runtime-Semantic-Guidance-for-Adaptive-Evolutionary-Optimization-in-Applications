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
    aff = block(r"\\author\[1\]\{Author-A", r"\\begin\{abstract\}")
    rw = block(r"\\subsection\{Large language models for evolutionary", r"\\subsection\{Positioning\}")
    ex = block(r"^The SACCCA executor performs", r"\\subsection\{Evidence card")
    gr = block(r"^\\textbf\{Evidence card\.\}", r"^\\textbf\{Advice persistence")
    # in v3 the verifier's quality measures are not a research question of their own
    gr = gr.replace(" (RQ5)", "")
    gr = gr.replace("The rejection rate and the prediction hit rate are reported as diagnosis-quality measures.",
                    "The rejection rate and the prediction hit rate are reported in the supplementary material "
                    "(Table S3).")
    # v3: state the division of labour between the verifier and the learned gate (reviewer question)
    gr = gr.replace("it removes diagnoses that are inconsistent with the observed evidence.",
                    "it removes diagnoses that are inconsistent with the observed evidence. The two components "
                    "therefore serve complementary roles: the verifier is a fast syntactic and logical consistency "
                    "filter against self-contradictory hallucinations, whereas the gate evaluates \\emph{strategic "
                    "utility}, suppressing diagnoses ($\\lambda=0$) that are logically consistent with the numerical "
                    "indicators yet unhelpful because the advisor has no problem semantics to read.")
    ex = ex.replace(" (Supplementary Table~\\todo{S-ref})", " (listed in the experiment configurations)")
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
                      "aboveskip=4pt,belowskip=4pt,"
                      "frame=single,framesep=2pt,xleftmargin=2pt,xrightmargin=2pt,upquote=true}")
    # ESWA: APA 7 references (biblatex-apa + biber); no draft-only macros
    pre = pre.replace("\\usepackage[numbers,sort&compress]{natbib}",
                      "\\usepackage[style=apa,backend=biber,language=american]{biblatex}\n"
                      "\\DeclareLanguageMapping{american}{american-apa}\n"
                      "\\addbibresource{../eswa/references.bib}\n"
                      "\\addbibresource{references_v2_additions.bib}\n"
                      "\\addbibresource{references_v3_additions.bib}")
    pre = pre.replace("\\newcommand{\\todo}[1]{\\textcolor{red}{\\textbf{[TODO: #1]}}}\n", "")
    assert "biblatex" in pre and "natbib" not in pre and "todo" not in pre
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


def paired_table(analysis_path, ref, others, label, caption, head="Gated vs.", flip=False, star=True,
                 missing="--"):
    """Rows: comparisons ref vs other.  flip=True reports other vs ref (wins of the row arm)."""
    a = json.loads(Path(analysis_path).read_text())
    rows = []
    for o in others:
        cells = []
        for fam in ("blackbox", "uav", "wsn", "all"):
            c = a["compare"].get(f"{fam}:{ref}_vs_{o[0]}")
            if c is None:
                cells.append(missing)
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
                                 "Wins/losses of the gate with full advisor input; the anonymized condition removes the "
                                 "problem card, so it is not defined for black-box functions (n/a).", star=False,
                                 missing="n/a")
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
        out["ONLINE"] = ("\\begin{table*}[!t]\n\\centering\\small\n\\caption{Online reward safeguard on top of the gate "
                         "($\\eta=1$, chosen on development instances; test set, 10 seeds). Wins/losses of the gate "
                         "with online safeguard against each arm under the same advice condition, mean difference in "
                         "decades (positive: online safeguard better), Wilcoxon $p$. LLM calls per run with/without safeguard: "
                         f"corrupted {cpr['p1']['online_p1']:.1f}/{cpr['p1']['gated_p1']:.1f}, "
                         f"honest {cpr['h']['online']:.1f}/{cpr['h']['gated']:.1f}, "
                         f"gpt-oss-20b {cpr['alt']['online_alt']:.1f}/{cpr['alt']['gated_alt_model']:.1f}.}}\n"
                         "\\label{tab:online}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lllll}\n\\toprule\n"
                         "Online safeguard vs. & Black-box & UAV & WSN & All \\\\\n\\midrule\n" + "\n".join(rows) +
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
                "from the response cache; the response is identical to the one in the per-call records. The gate "
                f"set $\\lambda={ex['trust']:g}$ for this advice.\n\n"
                "{\\lstset{basicstyle=\\tiny\\ttfamily}\\begin{lstlisting}\n" + ex["user"] + "\n\\end{lstlisting}\n\n"
                "\\begin{lstlisting}\n" + ex["response"] + "\n\\end{lstlisting}\n}")
    return out


def cost_ledger():
    """Wall-clock time and API cost per problem family from results/tca/v2_analysis/cost.json
    (experiments/tca/analyze_cost.py): executor time of the policy-only arm, live latency and price of
    the advisor calls, calls per run, one-time cost of the counterfactual labels, API spend."""
    p = R / "v2_analysis" / "cost.json"
    if not p.exists():
        missing = "\\todo{cost}"
        return dict(block=missing, label_cost=missing, alt_advice=missing, alt_trust=missing,
                    nstates=missing, traincost=missing)
    c = json.loads(p.read_text())
    glm = c["calls"]["z-ai/glm-5.3-flash"]
    alt = c["calls"].get("openai/gpt-oss-20b", {}).get("all")
    ex, cg, cp = c["executor"], c["calls_per_run"]["gated"], c["calls_per_run"]["always_follow"]
    fams = (("cec2022", "black-box"), ("uav", "UAV"), ("wsn", "WSN"))
    rt_p, rt_g, llm_p, llm_g, usd_p, usd_g = {}, {}, {}, {}, {}, {}
    rows = {"exec": [], "msfe": [], "lat": [], "fes": [], "price": [], "calls": [], "llm": [], "run": [],
            "share": [], "usd": []}
    for f, lab in fams:
        e, q = ex[f], glm[f]
        llm_p[f], llm_g[f] = cp[f] * q["lat_median"], cg[f] * q["lat_median"]
        rt_p[f], rt_g[f] = e["wall_median"] + llm_p[f], e["wall_median"] + llm_g[f]
        usd_p[f], usd_g[f] = cp[f] * q["cost_mean"], cg[f] * q["cost_mean"]
        rows["exec"].append(f"{e['wall_median']:.1f}")
        rows["msfe"].append(f"{e['ms_per_fe_median']:.2f}")
        rows["lat"].append(f"{q['lat_median']:.1f} [{q['lat_p90']:.1f}]")
        rows["fes"].append(texnum(float(f"{1000 * q['lat_median'] / e['ms_per_fe_median']:.2g}")))
        rows["price"].append(f"{q['cost_mean']:.5f}")
        rows["calls"].append(f"{cp[f]:.0f} / {cg[f]:.1f}")
        rows["llm"].append(f"{llm_p[f]:.1f} $\\to$ {llm_g[f]:.1f}")
        rows["run"].append(f"{rt_p[f]:.0f} $\\to$ {rt_g[f]:.0f}")
        rows["share"].append(f"{100 * llm_p[f] / rt_p[f]:.0f}\\% $\\to$ {100 * llm_g[f] / rt_g[f]:.0f}\\%")
        rows["usd"].append(f"{usd_p[f]:.4f} $\\to$ {usd_g[f]:.4f}")

    def row(name, key):
        return name + " & " + " & ".join(rows[key]) + " \\\\"

    n_exec = ex["cec2022"]["runs"]
    n_call = glm["all"]["n"]
    table = ("\\begin{table}[!t]\n\\centering\\small\n"
             "\\caption{Cost ledger per problem family ($50{,}000$ FEs; GLM-5.3-Flash). Executor time: policy-only "
             f"arm of E1 ({n_exec} runs per family, medians). Latency and price: the {n_call:,} successful live "
             "calls of E1 (median; 90th percentile in brackets). Run time is the executor time plus calls $\\times$ median "
             "latency; periodic: advice at every candidate point; gated: the proposed gate (calls per run of "
             "E1).}\n\\label{tab:cost}\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{lrrr}\n\\toprule\n"
             " & Black-box & UAV & WSN \\\\\n\\midrule\n"
             + row("Executor time per run, no advisor (s)", "exec") + "\n"
             + row("Time per FE (ms)", "msfe") + "\n"
             + row("Advisor latency per call (s)", "lat") + "\n"
             + row("One call, in FEs of executor time", "fes") + "\n"
             + row("Price per call (USD)", "price") + "\n\\midrule\n"
             + row("Calls per run: periodic / gated", "calls") + "\n"
             + row("Advisor time per run (s): periodic $\\to$ gated", "llm") + "\n"
             + row("Run time (s): periodic $\\to$ gated", "run") + "\n"
             + row("Advisor share of run time: periodic $\\to$ gated", "share") + "\n"
             + row("API cost per run (USD): periodic $\\to$ gated", "usd") + "\n"
             "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    # test-set averages (six problems per family)
    saved_calls = sum(cp[f] - cg[f] for f, _ in fams) / 3
    saved_s = sum(llm_p[f] - llm_g[f] for f, _ in fams) / 3
    saved_usd = sum(usd_p[f] - usd_g[f] for f, _ in fams) / 3
    bb_saving = 100 * (rt_p["cec2022"] - rt_g["cec2022"]) / rt_p["cec2022"]
    wsn_saving_s = rt_p["wsn"] - rt_g["wsn"]
    off = c["gate_overhead_max_s"]
    L, S = c["labelling"], c["spend"]
    meas = c["e1_wall_median"]
    fes_one = {f: texnum(float(f"{1000 * glm[f]['lat_median'] / ex[f]['ms_per_fe_median']:.2g}")) for f, _ in fams}
    e1n = texnum(S["per_experiment"]["v2_e1_main"]["live_calls"])
    lc, st = texnum(L["live_calls"]), texnum(L["states_total"])
    off_txt = f"{off['cec2022']:.0f} s on black-box functions, {off['uav']:.0f} s on UAV and {off['wsn']:.0f} s on WSN instances"
    iqr_txt = (f"{ex['cec2022']['wall_p25']:.0f}--{ex['cec2022']['wall_p75']:.0f}, "
               f"{ex['uav']['wall_p25']:.0f}--{ex['uav']['wall_p75']:.0f} and "
               f"{ex['wsn']['wall_p25']:.0f}--{ex['wsn']['wall_p75']:.0f} s")
    share_bb, share_uav = 100 * llm_p["cec2022"] / rt_p["cec2022"], 100 * llm_p["uav"] / rt_p["uav"]
    share_txt = (f"{share_bb:.0f}\\% of its run time waiting for the advisor on black-box functions and on UAV instances"
                 if round(share_bb) == round(share_uav) else
                 f"{share_bb:.0f}\\% of its run time waiting for the advisor on black-box functions and {share_uav:.0f}\\% on UAV instances")
    text = (
        "Table~\\ref{{tab:cost}} converts calls into time and money. With {ms[cec2022]:.2f} ms per FE on the black-box "
        "functions and {ms[uav]:.2f} ms on the UAV instances, one advisor call of {lat[cec2022]:.1f}--{lat[uav]:.1f} s "
        "costs as much wall-clock time as about {fes[cec2022]} FEs of the executor, nearly a whole run; the WSN "
        "evaluations are an order of magnitude more expensive, and one call corresponds to about {fes[wsn]} FEs "
        "there. An arm that asks at every candidate point spends {share}. The gate asks {cg[cec2022]:.1f} "
        "times per run on black-box functions and cuts the run time there from about {rtp[cec2022]:.0f} to "
        "{rtg[cec2022]:.0f} s ({bb:.0f}\\%); on the applications it asks at nearly every candidate point, and the "
        "saving in time is small (none on UAV, {wsn:.0f} s on WSN). Averaged over the test set, {sc:.1f} fewer calls "
        "per run save {ss:.0f} s and USD {su:.4f} per run. The gate's own overhead is not measurable: across E2--E6 "
        "and the online safeguard, the executor time of the gated arms (wall time minus advisor latency) differed from "
        "the policy-only arm's median by at most {off}, within the run-to-run spread of the policy-only arm "
        "(interquartile ranges {iqr}). Run times in the table are composed from "
        "the executor time of the policy-only arm and the live latency of the calls, because the runs of an "
        "experiment execute concurrently on one machine; the measured median wall time of the always-follow arm of "
        "E1 ({m[cec2022]:.0f}, {m[uav]:.0f} and {m[wsn]:.0f} s) agrees with this accounting. The advisor fees were "
        "small throughout: USD {e1c:.2f} for the {e1n} live calls of E1 ({e1ok} successful, {e1fail} network "
        "failures at no charge), USD {testc:.2f} for all test experiments and "
        "USD {allc:.2f} for every recorded run including pilots and model screening. The counterfactual labels are a "
        "one-time cost: the {st} labeled states of Table~\\ref{{tab:cf}} required {lc} advisor calls (USD {lcost:.2f}, "
        "of which USD {tcost:.2f} for the training and development labels from which the gate is fitted) and about "
        "{ch:.0f} core-hours of executor time. The second advisor of E6, gpt-oss-20b, was cheaper per call "
        "(USD {ac:.5f}) but slower (median {al:.1f} s)."
    ).format(ms={f: ex[f]["ms_per_fe_median"] for f, _ in fams},
             lat={f: glm[f]["lat_median"] for f, _ in fams},
             fes=fes_one, share=share_txt,
             cg=cg, rtp=rt_p, rtg=rt_g, bb=bb_saving, wsn=wsn_saving_s,
             sc=saved_calls, ss=saved_s, su=saved_usd, off=off_txt, iqr=iqr_txt,
             m={f: meas[f"always_follow:{f}"] for f, _ in fams},
             e1c=S["per_experiment"]["v2_e1_main"]["cost"], e1n=e1n, e1ok=texnum(n_call),
             e1fail=texnum(S["per_experiment"]["v2_e1_main"]["live_calls"] - n_call),
             testc=S["test_experiments"]["cost"], allc=S["all_runs"]["cost"],
             st=st, lc=lc, lcost=L["cost"], tcost=L["train_cost"], ch=L["core_hours"],
             ac=(alt or {}).get("cost_mean", float("nan")), al=(alt or {}).get("lat_median", float("nan")))
    # sentence fragments reused in the Limitations (numbers from the same record)
    label_cost = (f"the {st} labeled states of this study took {lc} advisor calls, USD {L['cost']:.2f} in fees and "
                  f"about {L['core_hours']:.0f} core-hours of executor time (Table~\\ref{{tab:cost}})")
    prof = c.get("advice_profile", {})
    gp, ap = prof.get("z-ai/glm-5.3-flash", {}), prof.get("openai/gpt-oss-20b", {})
    if gp.get("uav") and ap.get("uav"):
        alt_advice = (f"GLM-5.3-Flash puts its top mass on a named domain operator in "
                      f"{100 * gp['uav']['top_domain']:.0f}\\% of its UAV advice and "
                      f"{100 * gp['wsn']['top_domain']:.0f}\\% of its WSN advice, gpt-oss-20b in "
                      f"{100 * ap['uav']['top_domain']:.0f}\\% and {100 * ap['wsn']['top_domain']:.0f}\\% "
                      "(always-follow arms of E1 and E6)")
    else:
        alt_advice = "the two advisors differ in the advice they return"
    tp = c.get("trust_profile", {})
    if tp.get("gated") and tp.get("gated_alt_model"):
        g, a = tp["gated"], tp["gated_alt_model"]
        alt_trust = ("the frozen gate follows the second model's advice about as often as the first's "
                     f"($\\lambda=1$ for {100 * a['uav']['lambda1']:.0f}\\% against {100 * g['uav']['lambda1']:.0f}\\% of the "
                     f"accepted advice on UAV and {100 * a['wsn']['lambda1']:.0f}\\% against {100 * g['wsn']['lambda1']:.0f}\\% on WSN)")
    else:
        alt_trust = "the frozen gate follows the second model's advice about as often as the first's"
    return dict(block=table + "\n" + text, label_cost=label_cost, alt_advice=alt_advice, alt_trust=alt_trust,
                nstates=texnum(L["states_total"]), traincost=f"{L['train_cost']:.2f}")


def texnum(x):
    """Integer with LaTeX-safe thousands separators."""
    return f"{x:,.0f}".replace(",", "{,}")


def main():
    body = (HERE / "v3_body_template.tex").read_text(encoding="utf-8")
    parts = v2_parts()
    parts.update(RQ1_TABLE=rq1(), VALIDATION=validation(), PILOT=pilot(), E1=e1())
    cost = cost_ledger()
    parts.update(COST=cost["block"], LABEL_COST=cost["label_cost"], ALT_ADVICE=cost["alt_advice"],
                 ALT_TRUST=cost["alt_trust"], NSTATES=cost["nstates"], TRAINCOST=cost["traincost"])
    parts.update(rq3_6())
    parts["PROMPT_APPX"] = prompt_appendix()
    for k, v in parts.items():
        body = body.replace("{{" + k + "}}", v)
    # all citations in this manuscript are parenthetical
    body = re.sub(r"\\cite\{", r"\\parencite{", body)
    # impersonal voice, and no "new/novel" wording for the proposed method (blocks inherited from v2)
    body = body.replace("To our knowledge", "To the best of the authors' knowledge")
    body = body.replace("Our method", "The proposed method")
    body = body.replace("evaluates no new candidate", "evaluates no additional candidate")
    body = body.replace("\\tfrac12", "1/2")
    assert "\\todo" not in body and "Chu et al" not in body
    # anonymity: no repository address, host or account name (a generic mention of GitHub is allowed)
    assert "github.com" not in body.lower() and "anonymous-account" not in body.lower()
    left = re.findall(r"\{\{[A-Z0-9_]+\}\}", body)
    assert not left, left
    (HERE / "SLIM_SACCCA_ESWA_v3.tex").write_text(body, encoding="utf-8")
    print("written", HERE / "SLIM_SACCCA_ESWA_v3.tex")


if __name__ == "__main__":
    main()
