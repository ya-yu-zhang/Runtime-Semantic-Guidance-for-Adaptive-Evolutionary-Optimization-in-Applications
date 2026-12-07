"""T1: counterfactual value of macro-level LLM advice (training and development instances only).

From a policy-only trajectory, at 10 checkpoints per run (FE progress 0.05, 0.15, ..., 0.95, the
mid-points used by the query schedule), the advisor is asked once for the current evidence card.
The full optimizer state is cloned and continued for H decisions in three branches:

    P  actions sampled from the learned policy only
    A  actions sampled from the (smoothed) advice q
    M  50 / 50 mixture of policy and advice

Each branch is rolled out R times with common random numbers (rollout r uses the same seeds in
every branch).  The outcome of a segment is the improvement of the best value in decades of the gap
to a known lower bound (training functions: 0; UAV: 0; WSN: -58).

Decision rule (fixed before running): macro advice has room for a learned gate if
  (i)  in at least 25% of the checkpoints with accepted advice, A or M is better than P by more than
       two standard errors of the paired rollout difference, and
  (ii) the cross-fitted oracle gate (choose P / A / M on rollouts {0,1}, evaluate on {2,3}, and vice
       versa) improves on P with a 95% bootstrap CI above 0 and by at least 10% of P's mean gain.

    python -m experiments.tca.counterfactual --workers 14 --out results/tca/t1_counterfactual
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TRAIN = [f"train:{f}:d10:i0" for f in ("rosenbrock", "rastrigin", "schwefel", "griewank", "ackley", "weierstrass")] + \
        [f"train:{f}:d20:i1" for f in ("rosenbrock", "rastrigin", "schwefel", "ackley")]
DEV = ["uav:medium:dev1", "uav:medium:dev2", "wsn:medium:dev1", "wsn:medium:dev2"]
# data for the learned advice-value gate (route A); the hold-out instances are never used for fitting
GATE_TRAIN = [f"train:{f}:d10:i1" for f in ("sphere", "elliptic", "rosenbrock", "rastrigin", "schwefel",
                                            "griewank", "ackley", "weierstrass")] + \
             [f"train:{f}:d20:i2" for f in ("rosenbrock", "rastrigin", "schwefel", "ackley")] + \
             [f"uav:medium:dev{k}" for k in (1, 2, 3, 4)] + [f"uav:large:dev{k}" for k in (1, 2)] + \
             [f"wsn:medium:dev{k}" for k in (1, 2, 3, 4)] + [f"wsn:large:dev{k}" for k in (1, 2)]
GATE_HOLDOUT = [f"train:{f}:d20:i7" for f in ("sphere", "rosenbrock", "rastrigin", "griewank")] + \
               [f"uav:medium:dev{k}" for k in (5, 6)] + ["uav:large:dev3"] + \
               [f"wsn:medium:dev{k}" for k in (5, 6)] + ["wsn:large:dev3"]
LOWER = {"train": 0.0, "uav": 0.0, "wsn": -58.0}
BRANCHES = ("P", "A", "M")


def gain(f0, f1, lb):
    g0, g1 = max(f0 - lb, 0.0) + 1e-8, max(f1 - lb, 0.0) + 1e-8
    return float(np.log10(g0) - np.log10(g1))


def run_job(args):
    import warnings
    warnings.filterwarnings("ignore")
    spec, seed, cfg = args
    from core.tca import TCAConfig, TCAOptimizer
    from core.tca.evidence import EvidenceTracker, level, normalized_entropy
    from core.tca.llm_client import LLMClient
    from core.tca.optimizer import online_reward
    from core.tca.verifier import DiagnosisVerifier
    from experiments.tca.problems import make_problem

    P = make_problem(spec)
    lb = LOWER[P.family]
    client = LLMClient(cfg["model"], mode=cfg["llm_mode"], reasoning_effort=cfg.get("reasoning_effort"),
                       max_tokens=800, cache_dir=cfg["cache_dir"])
    tc = TCAConfig(max_fes=cfg["max_fes"], seed=seed, advisor="llm", policy_path=cfg["policy"])
    opt = TCAOptimizer(P.objective, P.dim, P.bounds, tc, domain=P.domain, problem_text=P.problem_text,
                       llm_client=client)
    verifier = DiagnosisVerifier(opt.K)
    c = opt.ccca
    c.initialize()
    state = dict(tracker=EvidenceTracker(opt.lb, opt.ub, opt.dim), iteration=0, gains=[])
    u = np.full(opt.K, 1.0 / opt.K)

    def card_now(o, st):
        cd = st["tracker"].card(o.ccca.population, o.ccca.fitness, o.ccca.n_evals / tc.max_fes)
        pi = o.policy.probs(cd.policy_state())
        H = normalized_entropy(pi)
        cd.values["policy_entropy"] = H
        cd.levels["policy_entropy"] = level("policy_entropy", H)
        return cd, pi

    def step(o, st, dist):
        b0 = float(o.ccca.best_fitness)
        a = int(o.rng.choice(o.K, p=dist))
        st["iteration"] = o.execute_action(o.actions[a], st["iteration"])
        r = online_reward(b0, float(o.ccca.best_fitness), st["gains"], tc.reward_window)
        o.policy.adapt(a, r)
        return a

    checkpoints, next_k = [], 0
    while opt._budget_left() > 0:
        prog = c.n_evals / tc.max_fes
        card, pi = card_now(opt, state)
        if next_k < 10 and prog >= (next_k + 0.5) / 10:
            next_k += 1
            ctx = dict(decision=next_k, advice_history=[])
            if opt.domain is not None:
                ctx["solution_lines"] = opt.domain.solution_summary(c.best_position)
            adv = opt.advisor.advise(card, ctx)
            ok, reason = verifier.check(adv, card)
            rec = dict(spec=spec, seed=seed, k=next_k, progress=prog, ok=bool(ok), reason=reason,
                       label=adv.label, best=float(c.best_fitness), family=P.family,
                       card={kk: float(v) for kk, v in card.values.items()}, pi=pi.tolist(),
                       actions_names=list(opt.actions),
                       summary=(opt.domain.summary_features(c.best_position) if opt.domain is not None else {}))
            if ok:
                q = (1 - tc.eps) * np.asarray(adv.q, float) + tc.eps * u
                rec["q"] = q.tolist()
                rec["top_action"] = opt.actions[int(np.argmax(q))]
                rec["out"] = {b: [] for b in BRANCHES}
                rec["actions"] = {b: [] for b in BRANCHES}
                for r in range(cfg["rollouts"]):
                    for b in BRANCHES:
                        o2 = copy.deepcopy(opt)
                        st2 = copy.deepcopy(state)
                        rs = 100003 * (seed + 1) + 1009 * next_k + r
                        o2.rng = np.random.default_rng(rs)
                        o2.ccca.random_state = np.random.RandomState(rs % (2 ** 31))
                        f0 = float(o2.ccca.best_fitness)
                        acts = []
                        for _ in range(cfg["horizon"]):
                            if o2._budget_left() <= 0:
                                break
                            _, pi2 = card_now(o2, st2)
                            dist = {"P": pi2, "A": q, "M": 0.5 * pi2 + 0.5 * q}[b]
                            acts.append(o2.actions[step(o2, st2, dist / dist.sum())])
                        rec["out"][b].append(gain(f0, float(o2.ccca.best_fitness), lb))
                        rec["actions"][b].append(acts)
            checkpoints.append(rec)
        step(opt, state, pi)
    calls = opt.advisor.call_records
    return dict(spec=spec, seed=seed, final=float(c.best_fitness), checkpoints=checkpoints,
                cost=sum(r.get("cost") or 0.0 for r in calls), api=sum(1 for r in calls if not r.get("cached")))


def analyze(jobs, out: Path):
    rows = [cp for j in jobs for cp in j["checkpoints"] if cp.get("ok")]
    n_all = sum(len(j["checkpoints"]) for j in jobs)
    rng = np.random.default_rng(0)
    report = dict(checkpoints=n_all, accepted=len(rows), groups={})
    for fam in ("train", "uav", "wsn", "all"):
        R = [cp for cp in rows if fam == "all" or cp["spec"].startswith(fam)]
        if not R:
            continue
        better, worse, gate, base, adv_mean = 0, 0, [], [], []
        for cp in R:
            o = {b: np.asarray(cp["out"][b]) for b in BRANCHES}
            sig = False
            for b in ("A", "M"):
                d = o[b] - o["P"]
                se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.inf
                if d.mean() > 2 * se and d.mean() > 0:
                    sig = True
            better += sig
            dA = o["A"] - o["P"]
            seA = dA.std(ddof=1) / np.sqrt(len(dA))
            worse += bool(dA.mean() < -2 * seA)
            adv_mean.append(dA.mean())
            h = len(o["P"]) // 2
            g = []
            for sel, ev in ((slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))):
                choice = max(BRANCHES, key=lambda b: o[b][sel].mean())
                g.append(o[choice][ev].mean() - o["P"][ev].mean())
            gate.append(np.mean(g))
            base.append(o["P"].mean())
        gate = np.asarray(gate)
        boot = [rng.choice(gate, len(gate)).mean() for _ in range(5000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        share = better / len(R)
        rule_i = share >= 0.25
        rule_ii = lo > 0 and gate.mean() >= 0.10 * max(np.mean(base), 1e-12)
        report["groups"][fam] = dict(
            n=len(R), share_advice_better=share, share_advice_worse=worse / len(R),
            mean_A_minus_P=float(np.mean(adv_mean)), mean_P_gain=float(np.mean(base)),
            gate_gain=float(gate.mean()), gate_ci=[float(lo), float(hi)],
            gate_gain_rel=float(gate.mean() / max(np.mean(base), 1e-12)),
            rule_i=bool(rule_i), rule_ii=bool(rule_ii), passes=bool(rule_i and rule_ii))
    report["cost"] = sum(j["cost"] for j in jobs)
    report["api_calls"] = sum(j["api"] for j in jobs)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "tca" / "t1_counterfactual"))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--max-fes", type=int, default=50000)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--llm-mode", default="live")
    ap.add_argument("--problems", default=None, help="comma-separated specs (default: training + dev)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(model="z-ai/glm-5.3-flash", reasoning_effort="low", llm_mode=args.llm_mode,
               cache_dir=str(ROOT / "results" / "tca" / "llm_cache"), max_fes=args.max_fes,
               policy=str(ROOT / "results" / "tca" / "policy" / "policy.pt"),
               rollouts=args.rollouts, horizon=args.horizon)
    groups = {"t1": TRAIN + DEV, "gate_train": GATE_TRAIN, "gate_holdout": GATE_HOLDOUT}
    pool = ROOT / "results" / "tca" / "dev_pool" / "pool.json"
    if pool.exists():   # v2: application instances stratified by hardness (experiments/tca/dev_pool.py)
        sel = json.loads(pool.read_text())["selection"]
        groups["gate_train_v2_apps"], groups["gate_holdout_v2_apps"] = sel["gate_train"], sel["gate_holdout"]
    specs = groups[args.problems] if args.problems in groups else \
        (args.problems.split(",") if args.problems else TRAIN + DEV)
    jobs = [(s, 9100 + k, cfg) for s in specs for k in range(args.seeds)]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(run_job, jobs), 1):
            results.append(res)
            print(f"  {i}/{len(jobs)} {res['spec']} seed {res['seed']} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    (out / "jobs.json").write_text(json.dumps(results))
    print(json.dumps(analyze(results, out), indent=1))


if __name__ == "__main__":
    main()
