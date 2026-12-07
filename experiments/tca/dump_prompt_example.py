"""Reproduce one logged advisor request--response pair for the paper appendix.

Re-runs a test run of v2_e1_main (gated arm) with the same seed; the prompts are identical, so every
advisor call is answered from the response cache (no new API call; the script fails if one is made).

    python -m experiments.tca.dump_prompt_example --problem uav:medium:test1 --seed 100
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    import warnings
    warnings.filterwarnings("ignore")
    import yaml
    from core.tca import TCAConfig, TCAOptimizer
    from core.tca.advisors import SYSTEM_PROMPT, LLMAdvisor
    from core.tca.llm_client import LLMClient
    from experiments.tca.problems import make_problem
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="uav:medium:test1")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--config", default=str(ROOT / "experiments/tca/configs/v2_e1_main.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results/tca/prompt_example.json"))
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    arm = dict(cfg["arms"]["gated"])
    llm = cfg["llm"]
    P = make_problem(args.problem)
    client = LLMClient(llm["model"], mode="replay", reasoning_effort=llm.get("reasoning_effort"),
                       max_tokens=llm.get("max_tokens", 800), cache_dir=str(ROOT / llm["cache_dir"]))
    fields = {k: v for k, v in arm.items() if k not in ("method", "only", "llm")}
    tc = TCAConfig(max_fes=cfg["max_fes"], seed=args.seed, policy_path=str(ROOT / cfg["policy_path"]),
                   **{k: (str(ROOT / v) if k == "gate_path" else v) for k, v in fields.items()})
    captured = []
    orig = LLMAdvisor.build_user_prompt

    def spy(self, card, context):
        u = orig(self, card, context)
        captured.append(u)
        return u

    LLMAdvisor.build_user_prompt = spy
    o = TCAOptimizer(P.objective, P.dim, P.bounds, tc, domain=P.domain, problem_text=P.problem_text,
                     llm_client=client)
    out = o.optimize()
    recs = o.advisor.call_records
    assert all(r.get("cached") for r in recs), "a call was not served from the cache"
    logged = [json.loads(l) for l in open(ROOT / "results/tca/v2_e1_main/llm_calls.jsonl", encoding="utf-8")]
    logged = [l for l in logged if l["arm"] == "gated" and l["problem"] == args.problem and l["seed"] == args.seed]
    k = next(i for i, d in enumerate(out["decision_log"]) if d.get("accepted"))
    idx = sum(1 for d in out["decision_log"][:k] if d.get("called"))
    ex = dict(problem=args.problem, seed=args.seed, system=SYSTEM_PROMPT, user=captured[idx],
              response=recs[idx]["text"], trust=out["decision_log"][k]["trust"],
              logged_response_matches=any(l.get("text") == recs[idx]["text"] for l in logged),
              final=out["best_fitness"] if "best_fitness" in out else None)
    Path(args.out).write_text(json.dumps(ex, indent=1, ensure_ascii=False), encoding="utf-8")
    print(ex["user"]); print("----"); print(ex["response"]); print("matches log:", ex["logged_response_matches"],
                                                                   "lambda:", ex["trust"])


if __name__ == "__main__":
    main()
