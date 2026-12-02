"""Cost ledger of the manuscript: wall-clock time of the executor, latency and price of the advisor
calls, calls per run, one-time cost of the counterfactual labelling and the API spend of every
experiment, all from the released per-run and per-call records.

    python -m experiments.tca.analyze_cost --out results/tca/v2_analysis/cost.json

Medians are reported next to means because the runs of an experiment execute concurrently on one
machine (the wall time of a run includes the contention of the other workers), whereas the latency
of a call is a network measurement.  Memoized responses have no latency and no cost and are excluded
from the call statistics; the number of calls per run counts them.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "tca"
FAMILIES = (("cec2022", "blackbox"), ("uav", "uav"), ("wsn", "wsn"))


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def executor_time(dirs, arm):
    """Wall time of the runs of one arm (no advisor) per family: median / mean over runs."""
    out = {}
    W = defaultdict(list)
    for d in dirs:
        for r in jsonl(Path(d) / "runs.jsonl"):
            if r["arm"] == arm and r["status"] == "ok" and (r.get("advisor") or {}).get("queries", 0) == 0:
                W[r["family"]].append((r["wall_time"], r["fes"]))
    for fam, _ in FAMILIES:
        w = np.array([x[0] for x in W[fam]])
        out[fam] = dict(runs=len(w), wall_median=float(np.median(w)), wall_mean=float(w.mean()),
                        wall_p25=float(np.percentile(w, 25)), wall_p75=float(np.percentile(w, 75)),
                        wall_p90=float(np.percentile(w, 90)), fes=float(np.mean([x[1] for x in W[fam]])))
        out[fam]["ms_per_fe_median"] = 1e3 * out[fam]["wall_median"] / out[fam]["fes"]
        out[fam]["ms_per_fe_mean"] = 1e3 * out[fam]["wall_mean"] / out[fam]["fes"]
    return out


def call_stats(dirs):
    """Live (uncached, successful) calls per model and family."""
    S = defaultdict(lambda: defaultdict(list))
    C = defaultdict(lambda: defaultdict(list))
    T = defaultdict(lambda: defaultdict(list))
    for d in dirs:
        p = Path(d) / "llm_calls.jsonl"
        if not p.exists():
            continue
        for c in jsonl(p):
            if c.get("cached") or c.get("error"):
                continue
            fam = c["problem"].split(":")[0]
            S[c["model"]][fam].append(c["latency"])
            C[c["model"]][fam].append(c["cost"])
            T[c["model"]][fam].append((c.get("prompt_tokens") or 0, c.get("completion_tokens") or 0))
    out = {}
    for m in S:
        out[m] = {}
        for fam, _ in FAMILIES:
            lat = np.array(S[m][fam])
            if not len(lat):
                continue
            tok = np.array(T[m][fam])
            out[m][fam] = dict(n=int(len(lat)), lat_median=float(np.median(lat)), lat_mean=float(lat.mean()),
                               lat_p90=float(np.percentile(lat, 90)), cost_mean=float(np.mean(C[m][fam])),
                               cost_sum=float(np.sum(C[m][fam])), prompt_tokens=float(tok[:, 0].mean()),
                               completion_tokens=float(tok[:, 1].mean()))
        allat = np.concatenate([S[m][f] for f, _ in FAMILIES if len(S[m][f])])
        out[m]["all"] = dict(n=int(len(allat)), lat_median=float(np.median(allat)), lat_mean=float(allat.mean()),
                             lat_p90=float(np.percentile(allat, 90)),
                             cost_mean=float(np.mean(np.concatenate([C[m][f] for f, _ in FAMILIES if len(C[m][f])]))))
    return out


def calls_per_run(dirs, arms):
    out = {}
    Q = defaultdict(list)
    for d in dirs:
        for r in jsonl(Path(d) / "runs.jsonl"):
            if r["status"] == "ok" and r["arm"] in arms:
                Q[(r["arm"], r["family"])].append((r.get("advisor") or {}).get("queries", 0))
    for a in arms:
        out[a] = {fam: float(np.mean(Q[(a, fam)])) for fam, _ in FAMILIES if Q[(a, fam)]}
        out[a]["all"] = float(np.mean([q for (arm, _), v in Q.items() if arm == a for q in v])) if any(
            arm == a for (arm, _) in Q) else 0.0
    return out


def segment_fes(dir, arm="rl_only"):
    """FEs of one continuation of H decisions (the unit of a counterfactual label)."""
    H = 6
    seg = []
    for r in jsonl(Path(dir) / "runs.jsonl"):
        if r["arm"] != arm or r["status"] != "ok" or "decision_log" not in r:
            continue
        dl = r["decision_log"]
        seg.extend(sum(dl[t]["fe_used"] for t in range(i, i + H)) for i in range(0, len(dl) - H + 1, H))
    return float(np.mean(seg))


def labelling(exec, seg_fes, repetitions=12, H=6):
    """One-time cost of the counterfactual labels used by the gate (training/development and
    held-out states; the same selection as the manuscript's counterfactual table)."""
    collections = {}
    states = defaultdict(int)
    for name, ds in (("train", ["gate_data_train", "gate_data_train_v2"]),
                     ("holdout", ["gate_data_holdout", "gate_data_holdout_v2"])):
        for d in ds:
            jobs = json.loads((R / d / "jobs.json").read_text())
            cost = sum(j["cost"] for j in jobs)
            api = sum(j["api"] for j in jobs)
            n = 0
            for j in jobs:
                fam = j["spec"].split(":")[0]
                if (fam == "train") == d.endswith("_v2"):
                    continue
                for cp in j["checkpoints"]:
                    if cp.get("ok"):
                        n += 1
                        states["blackbox" if fam == "train" else fam] += 1
            collections[d] = dict(jobs=len(jobs), live_calls=api, cost=cost, states=n)
    fes_per_state = repetitions * seg_fes
    exec_of = {"blackbox": "cec2022", "uav": "uav", "wsn": "wsn"}
    core_seconds = sum(n * fes_per_state * exec[exec_of[fam]]["ms_per_fe_median"] / 1e3 for fam, n in states.items())
    return dict(collections=collections, states=dict(states), states_total=int(sum(states.values())),
                live_calls=sum(c["live_calls"] for c in collections.values()),
                cost=sum(c["cost"] for c in collections.values()),
                train_cost=sum(collections[d]["cost"] for d in ("gate_data_train", "gate_data_train_v2")),
                fes_per_state=fes_per_state, core_hours=core_seconds / 3600.0,
                continuation_repetitions=repetitions, horizon=H)


def spend():
    out = {}
    for p in sorted(R.glob("*/runs.jsonl")):
        cost = api = n = 0
        for r in jsonl(p):
            n += 1
            adv = r.get("advisor") or {}
            cost += adv.get("cost", 0)
            api += adv.get("api_calls", 0)
        if api or cost:
            out[p.parent.name] = dict(runs=n, live_calls=api, cost=cost)
    test = ["v2_e1_main", "v2_e2_gate_ablation", "v2_e3_semantic", "v2_e4_corruption", "v2_e5_budget",
            "v2_e6_robustness", "v3_online_test"]
    return dict(per_experiment=out,
                test_experiments=dict(cost=sum(out[e]["cost"] for e in test if e in out),
                                      live_calls=sum(out[e]["live_calls"] for e in test if e in out)),
                all_runs=dict(cost=sum(v["cost"] for v in out.values()),
                              live_calls=sum(v["live_calls"] for v in out.values())))


def gate_overhead(dirs, exec_):
    """Executor time of gated arms (wall time minus advisor latency, median) against the policy-only
    arm, over the experiments that ran without concurrent load (E2-E6, online check)."""
    R_ = defaultdict(list)
    for d in dirs:
        for r in jsonl(Path(d) / "runs.jsonl"):
            if r["status"] != "ok" or "decision_log" not in r:
                continue
            if r["arm"] == "rl_only" or "gated" in r["arm"] or r["arm"].startswith("online"):
                R_[(r["arm"], r["family"])].append(r["wall_time"] - (r.get("advisor") or {}).get("latency", 0))
    out = {}
    for (arm, fam), v in sorted(R_.items()):
        out[f"{arm}:{fam}"] = float(np.median(v) - exec_[fam]["wall_median"])
    return out


GENERIC = {"explore", "exploit", "diversify", "intensify", "restart"}


def _advice(text):
    """Advice distribution parsed from a recorded response (None if it has no advice block)."""
    m = re.search(r'"advice"\s*:\s*\{(.*?)\}', text or "", re.S)
    if not m:
        return None
    try:
        d = {k: float(v) for k, v in re.findall(r'"([^"]+)"\s*:\s*([-+0-9.eE]+)', m.group(1))}
    except ValueError:
        return None
    s = sum(d.values())
    return {k: v / s for k, v in d.items()} if s > 0 else None


def advice_profile(specs):
    """Profile of the advice of each advisor on the honest always-follow arm: normalized entropy,
    top mass, share of responses whose top action is a named domain operator, completion tokens."""
    S = defaultdict(lambda: defaultdict(list))
    for d, arm in specs:
        p = Path(d) / "llm_calls.jsonl"
        if not p.exists():
            continue
        for c in jsonl(p):
            if c["arm"] != arm or c.get("error") or c.get("cached"):
                continue
            q = _advice(c.get("text"))
            if not q:
                continue
            top = max(q, key=q.get)
            pr = np.array([v for v in q.values() if v > 0])
            entropy = float(-(pr * np.log(pr)).sum() / np.log(len(q))) if len(q) > 1 else 0.0
            S[c["model"]][c["problem"].split(":")[0]].append(
                (entropy, q[top], top not in GENERIC, c.get("completion_tokens") or 0))
    out = {}
    for m, fams in S.items():
        out[m] = {fam: dict(n=len(v), entropy=float(np.mean([x[0] for x in v])), top_mass=float(np.mean([x[1] for x in v])),
                            top_domain=float(np.mean([x[2] for x in v])), completion_tokens=float(np.mean([x[3] for x in v])))
                  for fam, v in fams.items() if len(v)}
    return out


def trust_profile(specs):
    """Trust (lambda) that the frozen gate assigns to accepted advice, per arm and family."""
    T = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for d, arm in specs:
        for r in jsonl(Path(d) / "runs.jsonl"):
            if r["arm"] != arm or r["status"] != "ok" or "decision_log" not in r:
                continue
            for dec in r["decision_log"]:
                if dec.get("accepted"):
                    T[arm][r["family"]][{1.0: 0, 0.5: 1}.get(round(float(dec["trust"]), 1), 2)] += 1
    return {arm: {fam: dict(accepted=sum(v), lambda1=v[0] / sum(v), lambda_half=v[1] / sum(v), lambda0=v[2] / sum(v))
                  for fam, v in fams.items()} for arm, fams in T.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default="results/tca/v2_e1_main")
    ap.add_argument("--e6", default="results/tca/v2_e6_robustness")
    ap.add_argument("--out", default="results/tca/v2_analysis/cost.json")
    a = ap.parse_args(argv)
    e1, e6 = (str(ROOT / a.e1), str(ROOT / a.e6))
    exec_ = executor_time([e1], "rl_only")
    rep = dict(executor=exec_, calls=call_stats([e1, e6]), calls_per_run=calls_per_run([e1], ["gated", "always_follow"]),
               segment_fes=segment_fes(e1))
    rep["labelling"] = labelling(exec_, rep["segment_fes"])
    rep["spend"] = spend()
    # wall time of every arm of E1, for transparency (the gated arm's runs of E1 overlap with another
    # process on the machine; the ledger therefore composes run times from executor time and call latency)
    W = defaultdict(list)
    for r in jsonl(Path(e1) / "runs.jsonl"):
        if r["status"] == "ok":
            W[(r["arm"], r["family"])].append(r["wall_time"])
    rep["e1_wall_median"] = {f"{arm}:{fam}": float(np.median(w)) for (arm, fam), w in W.items()}
    later = [str(R / d) for d in ("v2_e2_gate_ablation", "v2_e3_semantic", "v2_e4_corruption", "v2_e5_budget",
                                   "v2_e6_robustness", "v3_online_test") if (R / d / "runs.jsonl").exists()]
    G = gate_overhead(later, exec_)
    rep["gate_overhead_median_s"] = G
    rep["gate_overhead_max_s"] = {fam: max(abs(v) for k, v in G.items()
                                          if k.endswith(":" + fam) and not k.split(":")[0].endswith("_200k"))
                                  for fam, _ in FAMILIES}
    rep["advice_profile"] = advice_profile([(e1, "always_follow"), (e6, "follow_alt_model")])
    rep["trust_profile"] = trust_profile([(e1, "gated"), (e6, "gated_alt_model")])
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print("executor (median s / ms per FE):", {f: (round(v["wall_median"], 1), round(v["ms_per_fe_median"], 3))
                                              for f, v in exec_.items()})
    for m, v in rep["calls"].items():
        print(m, {f: (round(x["lat_median"], 2), round(x["cost_mean"], 6), x["n"]) for f, x in v.items()})
    print("calls/run:", {k: {f: round(x, 2) for f, x in v.items()} for k, v in rep["calls_per_run"].items()})
    L = rep["labelling"]
    print(f"labelling: {L['states_total']} states, {L['live_calls']} live calls, USD {L['cost']:.4f} "
          f"(train USD {L['train_cost']:.4f}), {L['fes_per_state']:.0f} FEs per state, {L['core_hours']:.1f} core-hours")
    print("spend:", {k: round(v["cost"], 4) for k, v in rep["spend"].items() if isinstance(v, dict) and "cost" in v})
    print("gate executor-time offset vs policy-only (median s, max abs over E2-E6/online):",
          {f: round(v, 1) for f, v in rep["gate_overhead_max_s"].items()})
    for m, v in rep["advice_profile"].items():
        print("advice profile", m, {f: (round(x["entropy"], 2), round(x["top_mass"], 2), round(x["top_domain"], 2), x["n"])
                                    for f, x in v.items()})
    for a, v in rep["trust_profile"].items():
        print("trust profile", a, {f: (x["accepted"], round(x["lambda1"], 2), round(x["lambda_half"], 2), round(x["lambda0"], 2))
                                   for f, x in v.items()})
    print("written", out)


if __name__ == "__main__":
    main()
