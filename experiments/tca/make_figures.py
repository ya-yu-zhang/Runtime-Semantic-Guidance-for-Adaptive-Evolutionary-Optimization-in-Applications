"""Result figures for the v3 manuscript, generated from the released per-run / counterfactual records.

    python -m experiments.tca.make_figures [--out paper/eswa_v2/figs]

All figures are vector PDFs sized for the full text width (6.6 in) so that text is set at 8 pt
in print; fonts match the manuscript (STIX).  Colors: fixed categorical order, validated for colour
vision deficiency; every series also has its own marker so identity is never colour alone.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "tca"

# fixed categorical order (validated reference palette, light mode); policy reference in neutral gray
COL = {"gated": "#2a78d6", "always_follow": "#eb6834", "fixed_mix": "#1baf7a", "tca_exp4": "#eda100",
       "rl_only": "#52514e", "lshade_rsp": "#6250d6"}
MARK = {"gated": "o", "always_follow": "s", "fixed_mix": "^", "tca_exp4": "D", "rl_only": "v", "lshade_rsp": "P"}
NAME = {"gated": "Gated (ours)", "always_follow": "Always follow", "fixed_mix": "Fixed mix ($\\lambda=1/2$)",
        "tca_exp4": "EXP4 trust learning", "rl_only": "Learned policy only", "lshade_rsp": "LSHADE-RSP"}
FAMS = [("blackbox", "Black-box (CEC 2022)"), ("uav", "UAV task assignment"), ("wsn", "WSN deployment")]
CEC2022_OPT = [300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def fam_of(problem):
    k = problem.split(":")[0]
    return "blackbox" if k in ("train", "cec2022") else k


def lower_bound(r):
    if r["family"] == "cec2022":
        return float(CEC2022_OPT[int(r["problem"].split(":")[1].lstrip("f")) - 1])
    return {"train": 0.0, "uav": 0.0, "wsn": -58.0}[r["family"]]


def lgap(f, lb):
    return np.log10(max(f - lb, 0.0) + 1e-8)


def load_runs(dirs, keep_conv=False):
    out = {}
    for d in dirs:
        for line in open(R / d / "runs.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            lb = lower_bound(r)
            rec = dict(q=lgap(r["best"], lb), fam=fam_of(r["problem"]))
            if keep_conv:
                rec["conv"] = np.array([[fe, lgap(f, lb)] for fe, f in r["convergence"]])
            out[(r["arm"], r["problem"], r["seed"])] = rec
    return out


def calls_per_run(dirs):
    calls, runs = defaultdict(int), defaultdict(int)
    for d in dirs:
        for line in open(R / d / "llm_calls.jsonl", encoding="utf-8"):
            calls[json.loads(line)["arm"]] += 1
        for line in open(R / d / "runs.jsonl", encoding="utf-8"):
            runs[json.loads(line)["arm"]] += 1
    return {a: calls[a] / runs[a] for a in runs}


def boot_ci(x, rng, n=4000):
    x = np.asarray(x, float)
    b = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


# ---------------------------------------------------------------- Fig. 2: counterfactual value
def fig_counterfactual(out):
    import matplotlib.pyplot as plt
    src = {"blackbox": ["gate_data_train", "gate_data_holdout"],
           "uav": ["gate_data_train_v2", "gate_data_holdout_v2"], "wsn": ["gate_data_train_v2", "gate_data_holdout_v2"]}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.0), gridspec_kw=dict(wspace=0.35))
    for ax, (fam, title) in zip(axes, FAMS):
        vA, vM = [], []
        for d in src[fam]:
            for j in json.loads((R / d / "jobs.json").read_text()):
                if fam_of(j["spec"]) != fam:
                    continue
                for c in j["checkpoints"]:
                    if c.get("ok"):
                        P = np.mean(c["out"]["P"])
                        vA.append(np.mean(c["out"]["A"]) - P)
                        vM.append(np.mean(c["out"]["M"]) - P)
        data = [vM, vA]
        cols = [COL["fixed_mix"], COL["always_follow"]]
        bp = ax.boxplot(data, vert=False, widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, linewidth=1.0), whiskerprops=dict(color=INK2, linewidth=0.7),
                        capprops=dict(color=INK2, linewidth=0.7), boxprops=dict(linewidth=0.7, edgecolor=INK2))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.35)
        rng = np.random.default_rng(0)
        for i, (v, c) in enumerate(zip(data, cols), start=1):
            m = np.mean(v)
            lo, hi = boot_ci(v, rng)
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="D", ms=4, color=c, mec=INK, mew=0.5,
                        elinewidth=1.0, capsize=2, zorder=5)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_yticks([1, 2], ["mix ($\\hat v_{1/2}$)", "follow ($\\hat v_1$)"] if fam == "blackbox" else ["", ""])
        ax.set_title(f"{title}  (n = {len(vA)})", loc="left")
        ax.grid(axis="y", visible=False)
        lo = min(np.percentile(vA, 5), np.percentile(vM, 5), -0.02)
        hi = max(np.percentile(vA, 95), np.percentile(vM, 95), 0.02)
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    axes[1].set_xlabel("Value of advice per segment (decades of gap reduction relative to the learned policy)")
    fig.savefig(out / "fig_counterfactual.pdf")
    plt.close(fig)


# ------------------------------------------------- Fig. 3: final quality relative to the policy
def fig_vs_policy(out):
    import matplotlib.pyplot as plt
    q = load_runs(["v2_e1_main"])
    arms = ["gated", "always_follow", "fixed_mix", "tca_exp4"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.9), sharey=True, gridspec_kw=dict(wspace=0.12))
    rng = np.random.default_rng(1)
    for ax, (fam, title) in zip(axes, FAMS):
        for i, a in enumerate(arms):
            keys = [k[1:] for k in q if k[0] == "rl_only" and q[k]["fam"] == fam and (a,) + k[1:] in q]
            d = np.array([q[("rl_only",) + k]["q"] - q[(a,) + k]["q"] for k in keys])   # > 0: arm better
            m = d.mean()
            lo, hi = boot_ci(d, rng)
            y = len(arms) - 1 - i
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=MARK[a], ms=5, color=COL[a], mec=INK, mew=0.5,
                        elinewidth=1.2, capsize=2.5)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(arms)), [NAME[a] for a in reversed(arms)])
    axes[0].set_ylim(-0.6, len(arms) - 0.4)
    axes[1].set_xlabel("Mean improvement over the learned policy (decades of final gap; 95% bootstrap CI)")
    fig.savefig(out / "fig_vs_policy.pdf")
    plt.close(fig)


# --------------------------------------------------------------- Fig. 4: cost-quality frontier
def fig_cost(out):
    import matplotlib.pyplot as plt
    dirs = ["v2_e1_main", "v2_e2_gate_ablation", "v2_e5_budget"]
    q = load_runs(dirs)
    cpr = calls_per_run(dirs)
    seeds = set(range(100, 110))       # seeds shared by all arms
    pts = [("gated", "gate, $B=10$, $c=0$", "gated"), ("gated_b5", "$B=5$", "gated"),
           ("gated_b20", "$B=20$", "gated"), ("gated_c_hi", "$c=0.02$", "gated"),
           ("gated_c_lo", "$c=-0.02$", "gated"), ("ask_always", "ask always", "gated"),
           ("always_follow", "always follow", "always_follow"), ("fixed_mix", "fixed mix", "fixed_mix"),
           ("tca_exp4", "EXP4", "tca_exp4")]
    # label offsets (points) chosen per panel to avoid collisions; black-box gate variants share one label
    off_app = {"gated": (-6, 8, "right"), "gated_b5": (6, -2, "left"), "gated_b20": (-6, 0, "right"),
               "gated_c_hi": (0, -11, "center"), "gated_c_lo": (-4, 9, "right"), "ask_always": (6, 6, "left"),
               "always_follow": (6, -6, "left"), "fixed_mix": (6, -2, "left"), "tca_exp4": (6, -2, "left")}
    off_bb = {"always_follow": (6, -2, "left"), "fixed_mix": (6, -2, "left"), "tca_exp4": (6, -2, "left")}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw=dict(wspace=0.3))
    for ax, (fams, title, offs) in zip(axes, [(("uav", "wsn"), "Applications (UAV, WSN)", off_app),
                                              (("blackbox",), "Black-box (CEC 2022)", off_bb)]):
        for arm, lab, col in pts:
            keys = [k[1:] for k in q if k[0] == "rl_only" and q[k]["fam"] in fams and k[2] in seeds
                    and (arm,) + k[1:] in q]
            if not keys:
                continue
            d = np.mean([q[("rl_only",) + k]["q"] - q[(arm,) + k]["q"] for k in keys])
            mk = "o" if col == "gated" else MARK[col]
            filled = arm == "gated" or col != "gated"
            ax.plot(cpr.get(arm, 0), d, mk, ms=6, color=COL[col] if filled else "white",
                    mec=COL[col] if not filled else INK, mew=0.9 if not filled else 0.5, zorder=4)
            if arm in offs:
                dx, dy, ha = offs[arm]
                ax.annotate(lab, (cpr.get(arm, 0), d), xytext=(dx, dy), textcoords="offset points",
                            fontsize=6.8, color=INK2, ha=ha, va="center")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("LLM calls per run")
        ax.set_xlim(0, 16.5)
    axes[1].annotate("all gate variants ($B$, $c$, ask always)", (5.2, 0.0), xytext=(1.0, -0.2),
                     fontsize=6.8, color=INK2, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    axes[0].set_ylabel("Mean improvement over\nlearned policy (decades)")
    fig.savefig(out / "fig_cost.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 5: convergence curves
def fig_convergence(out):
    import matplotlib.pyplot as plt
    q = load_runs(["v2_e1_main"], keep_conv=True)
    probs = [("cec2022:f4:d20", "CEC 2022 $F_4$ ($D=20$)"), ("uav:large:test1", "UAV large, test 1"),
             ("wsn:large:test1", "WSN large, test 1")]
    arms = ["rl_only", "gated", "always_follow", "lshade_rsp"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.1), gridspec_kw=dict(wspace=0.3))
    for ax, (p, title) in zip(axes, probs):
        for a in arms:
            C = [q[k]["conv"] for k in q if k[0] == a and k[1] == p]
            fe = C[0][:, 0]
            Y = np.stack([c[:, 1] for c in C])
            med = np.median(Y, 0)
            lo, hi = np.percentile(Y, [25, 75], axis=0)
            ls = "--" if a == "rl_only" else "-"
            ax.plot(fe / 1000, med, ls, color=COL[a], linewidth=1.3, label=NAME[a])
            ax.fill_between(fe / 1000, lo, hi, color=COL[a], alpha=0.15, linewidth=0)
            ax.plot(fe[-1] / 1000, med[-1], MARK[a], color=COL[a], mec=INK, mew=0.4, ms=4)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Function evaluations ($\\times 10^3$)")
        ax.set_xlim(0, 51)
        y_end = np.concatenate([np.stack([q[k]["conv"][:, 1] for k in q if k[1] == p and k[0] in arms])[:, 10:]])
        ax.set_ylim(np.percentile(y_end, 0.5) - 0.05, np.percentile(y_end, 99.5) + 0.05)
    axes[0].set_ylabel("$\\log_{10}$ gap (median, IQR)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    fig.savefig(out / "fig_convergence.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper" / "eswa_v2" / "figs"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    fig_counterfactual(out)
    fig_vs_policy(out)
    fig_cost(out)
    fig_convergence(out)
    print("written", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
