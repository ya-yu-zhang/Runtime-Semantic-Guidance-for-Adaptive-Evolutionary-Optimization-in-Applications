"""Run a TCA experiment defined by a YAML config.

Usage
-----
    python -m experiments.tca.run --config experiments/tca/configs/e2_controls.yaml --workers 8
    python -m experiments.tca.run --config ... --dry-run          # counts and call estimate only
    python -m experiments.tca.run --config ... --llm-mode mock    # offline smoke run

Outputs (``results/tca/<name>/``):
    manifest.json   code version, environment, resolved config
    runs.jsonl      one record per (arm, problem, seed); the runner resumes from it
    llm_calls.jsonl one record per advisor call (prompt hash, tokens, cost, latency, text)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.tca.problems import expand, make_problem  # noqa: E402

EXTERNAL = {"NL-SHADE-LBC", "EA4eig", "LDE", "RL-DAS", "GLEET", "LLaMEA-official", "EoH"}


class BudgetExhausted(Exception):
    pass


class BudgetedObjective:
    """Counts true objective calls, tracks best-so-far and enforces the cap."""

    def __init__(self, f, max_fes: int, hard: bool, n_points: int = 100):
        self.f = f
        self.max_fes = int(max_fes)
        self.hard = hard
        self.calls = 0
        self.best = float("inf")
        self.best_x = None
        self.trace = []
        self.every = max(1, self.max_fes // n_points)

    def __call__(self, x):
        if self.calls >= self.max_fes:
            if self.hard:
                raise BudgetExhausted()
            return float("inf")
        self.calls += 1
        v = float(self.f(x))
        if v < self.best:
            self.best, self.best_x = v, np.array(x, float)
        if self.calls % self.every == 0 or self.calls == 1:
            self.trace.append((self.calls, self.best))
        return v


# ------------------------------------------------------------------ helpers
def git_info():
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return dict(commit=run("rev-parse", "HEAD"), branch=run("rev-parse", "--abbrev-ref", "HEAD"),
                dirty=bool(run("status", "--porcelain", "--untracked-files=no")))


def resolve_jobs(cfg: dict, args) -> list:
    problems = []
    for g in cfg["problems"]:
        problems += expand(g)
    if args.problems:
        keep = set(args.problems.split(","))
        problems = [p for p in problems if p in keep or any(p.startswith(k) for k in keep)]
    seeds_cfg = cfg.get("seeds", {"start": 0, "count": 30})
    n = args.limit_seeds or seeds_cfg["count"]
    start = seeds_cfg.get("start", 0) if args.seed_start is None else args.seed_start
    seeds = [start + i for i in range(n)]
    arms = cfg["arms"]
    if args.arms:
        arms = {k: v for k, v in arms.items() if k in args.arms.split(",")}
    jobs = []
    for arm, spec in arms.items():
        for prob in problems:
            if spec.get("only") and not any(prob.startswith(o) for o in spec["only"]):
                continue
            for s in seeds:
                jobs.append(dict(arm=arm, spec=spec, problem=prob, seed=s))
    return jobs


def job_key(j):
    return f"{j['arm']}|{j['problem']}|{j['seed']}"


def run_job(job: dict, cfg: dict) -> dict:
    """Executed in a worker process."""
    import warnings
    warnings.filterwarnings("ignore")
    from core.tca import TCAConfig, TCAOptimizer
    from core.tca.llm_client import LLMClient

    spec = job["spec"]
    P = make_problem(job["problem"])
    max_fes = int(spec.get("max_fes", cfg["max_fes"]))
    seed = int(job["seed"])
    rec = dict(arm=job["arm"], problem=job["problem"], seed=seed, family=P.family, fclass=P.fclass,
               dim=P.dim, max_fes=max_fes, method=spec["method"], status="ok")
    t0 = time.time()
    try:
        if spec["method"] == "tca":
            fields = {k: v for k, v in spec.items() if k not in ("method", "only", "max_fes", "llm", "extra_ops", "keep_base_ops")}
            fields.setdefault("policy_path", cfg.get("policy_path"))
            if fields.get("policy_path") and not Path(fields["policy_path"]).exists():
                raise FileNotFoundError(f"policy file {fields['policy_path']} not found; run train_policy first")
            tc = TCAConfig(max_fes=max_fes, seed=seed, **fields)
            client = None
            if tc.advisor == "llm":
                llm = dict(cfg.get("llm", {}))
                llm.update(spec.get("llm", {}))
                mode = llm.pop("mode", "live")
                model = llm.pop("model")
                client = LLMClient(model, mode=mode, **llm)   # mock answers are set by the optimizer
            if spec.get("extra_ops") and P.domain is not None:
                from core.tca.generated_ops import load_generated
                fam = P.family
                paths = [q for q in spec["extra_ops"] if Path(q).name.startswith(fam + "_")]
                P.domain = load_generated(P.domain, paths, P.bounds[0], P.bounds[1],
                                          keep_base=spec.get("keep_base_ops", True))
            obj = BudgetedObjective(P.objective, max_fes, hard=False)
            opt = TCAOptimizer(obj, P.dim, P.bounds, tc, domain=P.domain,
                               problem_text=P.problem_text, llm_client=client)
            out = opt.optimize()
            calls = out.pop("llm_calls")
            rec.update(best=out["best_fitness"], fes=obj.calls, executor_fes=out["fes"],
                       decisions=out["decisions"], advisor=out["advisor"], trust_final=out["trust_final"],
                       decision_log=out["decision_log"], convergence=obj.trace)
            rec["_calls"] = calls
        elif spec["method"] == "baseline":
            name = spec["name"]
            if name in EXTERNAL:
                raise NotImplementedError(f"{name} requires the external implementation (see experiments/tca/README.md)")
            np.random.seed(seed)
            obj = BudgetedObjective(P.objective, max_fes, hard=True)
            opt = make_baseline(name, P, max_fes, seed, spec)
            try:
                opt.optimize(obj)
            except BudgetExhausted:
                pass
            rec.update(best=obj.best, fes=obj.calls, convergence=obj.trace)
        else:
            raise ValueError(spec["method"])
    except Exception as exc:
        rec.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-2000:])
    rec["wall_time"] = time.time() - t0
    return rec


def make_baseline(name, P, max_fes, seed, spec):
    from baselines.jso import JSO
    from baselines.cmaes import CMAES
    if name == "jSO":
        return JSO(P.dim, P.bounds, max_fes=max_fes, seed=seed)
    if name == "CMA-ES":
        return CMAES(P.dim, P.bounds, max_fes=max_fes, seed=seed)
    from experiments.algorithm_registry import AlgorithmFactory
    conf = {"experiment": {"max_iter": 10 ** 7, "max_fes": max_fes},
            "ccca": {"N_pop": int(spec.get("pop_size", 100))}}
    return AlgorithmFactory.get_algorithm(name, P.dim, P.bounds, conf)


# ---------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--arms", default=None)
    ap.add_argument("--problems", default=None)
    ap.add_argument("--limit-seeds", type=int, default=None)
    ap.add_argument("--seed-start", type=int, default=None, help="override the config's first seed")
    ap.add_argument("--max-spend", type=float, default=None,
                    help="stop starting new jobs once the API cost recorded in --spend-file reaches this (USD)")
    ap.add_argument("--spend-file", default=None, help="JSON ledger of API cost shared across invocations")
    ap.add_argument("--max-fes", type=int, default=None)
    ap.add_argument("--llm-mode", choices=["live", "replay", "mock"], default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.max_fes:
        cfg["max_fes"] = args.max_fes
    if args.llm_mode:
        cfg.setdefault("llm", {})["mode"] = args.llm_mode
    out = Path(args.out or ROOT / "results" / "tca" / cfg["name"])
    jobs = resolve_jobs(cfg, args)

    llm_jobs = [j for j in jobs if j["spec"].get("method") == "tca" and j["spec"].get("advisor") == "llm"]
    est_calls = sum(int(j["spec"].get("budget", 10)) for j in llm_jobs)
    ext = sorted({j["spec"]["name"] for j in jobs if j["spec"].get("name") in EXTERNAL})
    print(f"{cfg['name']}: {len(jobs)} runs, {len(llm_jobs)} with an LLM advisor, "
          f"at most {est_calls} advisor calls (before memoization)")
    if ext:
        print("  external baselines not yet available:", ", ".join(ext))
    if args.dry_run:
        return

    out.mkdir(parents=True, exist_ok=True)
    runs_path, calls_path = out / "runs.jsonl", out / "llm_calls.jsonl"
    done = set()
    if runs_path.exists():
        with open(runs_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add(f"{r['arm']}|{r['problem']}|{r['seed']}")
    todo = [j for j in jobs if job_key(j) not in done]
    import numpy, scipy, torch  # noqa: F401  (versions for the manifest)
    manifest = dict(name=cfg["name"], started=time.strftime("%Y-%m-%dT%H:%M:%S"), git=git_info(),
                    python=sys.version.split()[0], platform=platform.platform(),
                    numpy=numpy.__version__, scipy=scipy.__version__, torch=torch.__version__,
                    config=cfg, n_jobs=len(jobs), n_todo=len(todo))
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  {len(done)} already done, {len(todo)} to run -> {out}")

    # spend cap: the ledger accumulates the cost of live (uncached) calls over invocations; once the cap is
    # reached, jobs that have not started are cancelled (running jobs finish, so the overshoot is small)
    spend_path = Path(args.spend_file) if args.spend_file else None
    spent = json.loads(spend_path.read_text())["spent"] if spend_path and spend_path.exists() else 0.0
    if args.max_spend is not None and spent >= args.max_spend:
        print(f"  spend cap reached before start (${spent:.4f} >= ${args.max_spend:.2f}); nothing run")
        return
    t0 = time.time()
    n_err = n_llm_err = 0
    capped = False
    with open(runs_path, "a", encoding="utf-8") as fr, open(calls_path, "a", encoding="utf-8") as fc, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_job, j, cfg): j for j in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            if fut.cancelled():
                continue
            rec = fut.result()
            call_errors = []
            for c in rec.pop("_calls", []) or []:
                c.update(arm=rec["arm"], problem=rec["problem"], seed=rec["seed"])
                fc.write(json.dumps(c, ensure_ascii=False) + "\n")
                if not c.get("cached"):
                    spent += c.get("cost") or 0.0
                if c.get("error"):
                    call_errors.append(str(c["error"])[:200])
            # a run whose advisor calls failed (key limit, provider outage, ...) is not a valid run of
            # its arm: it is recorded with status llm_error (re-run on resume), and after a few such
            # runs the remaining jobs are cancelled instead of silently running without advice
            fatal_err = any(k in e.lower() for e in call_errors
                            for k in ("key limit", "limit exceeded", "insufficient credits", "402", "401"))
            if (fatal_err or len(call_errors) >= 3) and rec["status"] == "ok":
                rec.update(status="llm_error", error=f"{len(call_errors)} failed LLM calls: {call_errors[0]}")
                n_llm_err += 1
                if n_llm_err >= 5 and not capped:
                    capped = True
                    n_cancel = sum(f.cancel() for f in futs if not f.done())
                    print(f"  LLM CALLS FAILING ({call_errors[0]}); cancelled {n_cancel} jobs that had not started")
            if spend_path:
                spend_path.write_text(json.dumps(dict(spent=spent)))
            if args.max_spend is not None and spent >= args.max_spend and not capped:
                capped = True
                n_cancel = sum(f.cancel() for f in futs if not f.done())
                print(f"  SPEND CAP reached (${spent:.4f}); cancelled {n_cancel} jobs that had not started")
            fr.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fr.flush(); fc.flush()
            if rec["status"] != "ok":
                n_err += 1
                print(f"  ERROR {job_key(futs[fut])}: {rec['error']}")
            if i % max(1, len(todo) // 20) == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} done, {el / 60:.1f} min elapsed, ~{el / i * (len(todo) - i) / 60:.1f} min left")
    n_cancelled = sum(f.cancelled() for f in futs)
    print(f"finished: {len(todo) - n_err - n_cancelled} ok, {n_err} errors, {n_cancelled} cancelled by the spend cap"
          + (f"; live API spend in ledger ${spent:.4f}" if spend_path else ""))


if __name__ == "__main__":
    main()
