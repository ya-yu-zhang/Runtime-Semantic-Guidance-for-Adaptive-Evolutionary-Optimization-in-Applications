"""T2: generate domain operators with the advisor LLM and screen them on development instance 1.

For each domain (UAV, WSN) the LLM receives the problem card, the solution API (see
core/tca/generated_ops.py), the existing operators and a summary of an elite solution of the
development instance, and writes one operator per request.  Later requests list the earlier
operators and ask for a different idea.  Each candidate is screened in a separate process:

  * it compiles in the restricted namespace and returns a valid solution for 40 inputs,
  * the mean run time per call is below 20 ms,
  * on elite solutions of a short policy-only run it improves the objective in >= 5% of calls.

Accepted operators are written to results/tca/t2_ops/<domain>_gen<k>.json.  Evaluation is done on
development instance 2 only (configs/t2_eval.yaml).

    python -m experiments.tca.generate_ops --n 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEV = {"uav": "uav:medium:dev1", "wsn": "wsn:medium:dev1"}

API = {
    "uav": """ctx.m (number of UAVs), ctx.n (number of tasks), ctx.tpos (n x 2 task coordinates, metres),
ctx.tprio (n integers, 1 low ... 4 critical), ctx.base (2,) base coordinates, ctx.R (range limit per UAV, metres)
ctx.decode(x) -> list of m routes; each route is a list of task ids in visiting order
ctx.encode(routes) -> new x (every task id must appear exactly once over all routes)
ctx.route_length(route) -> flown distance base -> tasks -> base
ctx.arrivals(route) -> list of flown distances at which each task of the route is reached""",
    "wsn": """ctx.n (number of sensors), ctx.W, ctx.H (area size, metres), ctx.rs (sensing range), ctx.rc (communication range),
ctx.base (2,) base-station coordinates, ctx.min_dist (interference distance),
ctx.area_pts (M x 2 coverage sample points), ctx.risk_pts (K x 2 high-risk sample points)
ctx.positions(x) -> n x 2 array of sensor coordinates (a copy you may modify)
ctx.encode(P) -> new x from an n x 2 array (clipped to the area)
ctx.coverage_mask(P) -> boolean array over area_pts (covered by some sensor)
ctx.risk_mask(P) -> boolean array over risk_pts
ctx.connected(P) -> boolean array over sensors (connected to the base-station component)""",
}

SYSTEM = """You design small, fast local-improvement operators for a population-based optimizer.
Write exactly one Python function

def operator(x, rng, ctx):
    ...
    return x_new

x is a 1-D numpy array (a candidate solution), rng is a numpy Generator, ctx gives problem data and
helpers. Use only numpy (as np), math and the ctx helpers; no import statements, no file or network
access, no printing. The function must return a modified copy of x of the same shape quickly (well
under 20 ms). It must NOT evaluate the objective; it should make one targeted, structure-aware change
that is likely to improve the cost terms described in the problem. Answer with one ```python code block
followed by one line starting with DESCRIPTION: that says in at most 25 words what the operator does."""


def build_prompt(domain_name, P, summary, existing, generated):
    lines = ["## Problem", P.problem_text.strip(), "", "## Solution API (ctx)", API[domain_name], "",
             "## Existing operators (do not duplicate)"]
    lines += [f"- {k}: {v}" for k, v in existing.items()]
    acc = [g for g in generated if g["accepted"]]
    rej = [g for g in generated if not g["accepted"]]
    lines += [f"- {g['name']}: {g['description']}" for g in acc]
    if rej:
        lines += ["", "## Earlier attempts that were rejected (do not repeat these ideas)"]
        for g in rej:
            sc = g["screen"]
            why = (f"improved the cost in {100 * sc.get('improve_rate', 0):.0f}% of applications to elite solutions"
                   if sc.get("ok") else f"failed: {sc.get('error')}")
            lines.append(f"- {g['description']} -> {why}")
    lines += ["", "## A typical elite solution of this instance"] + summary
    lines += ["", "Write a new operator that targets a different weakness than the existing ones."]
    return "\n".join(lines)


def _screen_worker(code, spec, elites, conn):
    import warnings
    warnings.filterwarnings("ignore")
    try:
        from core.tca.generated_ops import compile_operator, make_context, wrap_operator
        from experiments.tca.problems import make_problem
        P = make_problem(spec)
        ctx = make_context(P.domain)
        fn = compile_operator(code)
        op = wrap_operator(fn, ctx, P.bounds[0], P.bounds[1])
        rng = np.random.default_rng(0)
        raw_fail, t = 0, 0.0
        X = [rng.uniform(P.bounds[0], P.bounds[1], P.dim) for _ in range(20)] + [np.asarray(e) for e in elites[:20]]
        for x in X:
            t0 = time.perf_counter()
            try:
                y = np.asarray(fn(x.copy(), rng, ctx), float)
                if y.shape != x.shape or not np.all(np.isfinite(y)):
                    raw_fail += 1
            except Exception:
                raw_fail += 1
            t += time.perf_counter() - t0
        improve, changed = 0, 0
        for e in elites:
            e = np.asarray(e)
            f0 = P.objective(e)
            for _ in range(3):
                y = op(e.copy(), rng)
                changed += bool(np.any(np.abs(y - e) > 1e-12))
                improve += P.objective(y) < f0 - 1e-12
        n = 3 * len(elites)
        conn.send(dict(ok=True, raw_fail=raw_fail, ms=1000 * t / len(X), improve_rate=improve / n,
                       change_rate=changed / n))
    except Exception as exc:
        conn.send(dict(ok=False, error=f"{type(exc).__name__}: {exc}"))


def screen(code, spec, elites, timeout=120):
    a, b = mp.Pipe(duplex=False)
    p = mp.Process(target=_screen_worker, args=(code, spec, elites, b))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        return dict(ok=False, error="timeout")
    return a.recv() if a.poll() else dict(ok=False, error="no result")


def elite_solutions(spec, k=15):
    """Elite solutions from short policy-only runs (development instance 1)."""
    from core.tca import TCAConfig, TCAOptimizer
    from experiments.tca.problems import make_problem
    P = make_problem(spec)
    out = []
    for seed in range(3):
        opt = TCAOptimizer(P.objective, P.dim, P.bounds,
                           TCAConfig(max_fes=15000, seed=500 + seed, policy_path=str(ROOT / "results/tca/policy/policy.pt")),
                           domain=P.domain, problem_text=P.problem_text)
        opt.optimize()
        c = opt.ccca
        for i in np.argsort(c.fitness)[:k // 3]:
            out.append(c.population[i].tolist())
    return P, out


def main(argv=None):
    import warnings
    warnings.filterwarnings("ignore")
    from core.tca.generated_ops import extract_code
    from core.tca.llm_client import LLMClient
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="candidates per domain")
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--out", default=str(ROOT / "results" / "tca" / "t2_ops"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = LLMClient(args.model, mode="live", reasoning_effort="low", structured="none", max_tokens=4000,
                       cache_dir=str(ROOT / "results" / "tca" / "llm_cache"))
    log = []
    for dom, spec in DEV.items():
        P, elites = elite_solutions(spec)
        summary = P.domain.solution_summary(np.asarray(elites[0]))
        existing = dict(P.domain.descriptions)
        reference = {}
        for name, op in P.domain.operators().items():          # hand-written operators, same screen
            rng = np.random.default_rng(0)
            imp = sum(P.objective(op(np.asarray(e), rng)) < P.objective(np.asarray(e)) - 1e-12
                      for e in elites for _ in range(3))
            reference[name] = imp / (3 * len(elites))
        accepted, attempts = [], []
        for k in range(args.n):
            prompt = build_prompt(dom, P, summary, existing, attempts)
            rec = client.complete(SYSTEM, prompt, None)
            text = rec.get("text") or ""
            code = extract_code(text)
            desc = ""
            for line in text.splitlines():
                if line.strip().upper().startswith("DESCRIPTION:"):
                    desc = line.split(":", 1)[1].strip()
            res = dict(ok=False, error="no code") if code is None else screen(code, spec, elites)
            ok = bool(res.get("ok") and res.get("raw_fail", 1) == 0 and res.get("ms", 1e9) < 20
                      and res.get("improve_rate", 0) >= 0.05)
            entry = dict(domain=dom, k=k, name=f"{dom}_gen{k}", description=desc or f"generated operator {k}",
                         code=code, screen=res, accepted=ok, cost=rec.get("cost"), error=rec.get("error"))
            log.append(entry)
            attempts.append(entry)
            print(json.dumps({kk: v for kk, v in entry.items() if kk != "code"}), flush=True)
            if ok:
                accepted.append(entry)
                (out / f"{entry['name']}.json").write_text(json.dumps(entry, indent=1), encoding="utf-8")
        log.append(dict(domain=dom, reference_improve_rate=reference))
        print(dom, "hand-written operators, improve rate on the same elites:", reference, flush=True)
    (out / "generation_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
