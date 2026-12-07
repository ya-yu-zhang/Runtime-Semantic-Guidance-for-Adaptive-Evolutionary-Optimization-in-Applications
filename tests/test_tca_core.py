"""Tests for the trust-calibrated advising (TCA) implementation."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.tca.actions import GENERIC_ACTIONS
from core.tca.advisors import RuleAdvisor, mock_llm_response, parse_advice
from core.tca.evidence import EvidenceCard, EvidenceTracker
from core.tca.fusion import EXP4Fusion
from core.tca.llm_client import LLMClient, LLMUnavailable
from core.tca.query import AdviceMemory, BudgetPacedQuery
from core.tca.verifier import Advice, DiagnosisVerifier, PredictionLedger
from core.tca import TCAConfig, TCAOptimizer


def sphere(x):
    return float(np.sum(np.asarray(x) ** 2))


class Counter:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, x):
        self.n += 1
        return self.f(x)


def make_card(**over):
    v = dict(progress=0.2, diversity=0.02, diversity_trend=0.0, fdc=0.3, dispersion=0.6,
             nbc_ratio=1.0, skewness=0.0, success_rate=0.4, stagnation=0.0, policy_entropy=0.9)
    v.update(over)
    return EvidenceCard(values=v)


# ------------------------------------------------------------------ evidence
def test_evidence_card_needs_no_evaluations_and_detects_collapse():
    rng = np.random.default_rng(0)
    tr = EvidenceTracker(-5, 5, 4)
    pop = rng.uniform(-5, 5, (30, 4))
    c1 = tr.card(pop, np.array([sphere(x) for x in pop]), 0.1)
    collapsed = np.full((30, 4), 1.0) + rng.normal(0, 1e-3, (30, 4))
    c2 = tr.card(collapsed, np.array([sphere(x) for x in collapsed]), 0.2)
    assert c1.levels["diversity"] in ("medium", "high")
    assert c2.levels["diversity"] == "low"
    assert c2.policy_state().shape == (9,)


# ------------------------------------------------------------------ verifier
def test_verifier_rejects_contradiction_and_accepts_consistent_advice():
    ver = DiagnosisVerifier(5)
    card = make_card(diversity=0.02, progress=0.2)
    q = np.full(5, 0.2)
    pred = dict(indicator="diversity", direction="up", horizon=2)
    ok, _ = ver.check(Advice("premature_convergence", ["diversity", "progress"], q, pred), card)
    assert ok
    ok, reason = ver.check(Advice("multi_basin_exploration", ["nbc_ratio"], q, pred), card)
    assert not ok and reason == "label_contradicts_evidence"
    ok, reason = ver.check(Advice("premature_convergence", ["made_up_field"], q, pred), card)
    assert not ok
    ok, reason = ver.check(Advice("premature_convergence", ["diversity"], np.array([1, 1, 0, 0, 0.]), pred), card)
    assert not ok and reason == "invalid_distribution"
    assert ver.stats()["rejected"] == 3


def test_prediction_ledger_scores_after_horizon():
    led = PredictionLedger()
    led.add(0, dict(indicator="best_improvement", direction="up", horizon=1), make_card(), best=10.0, source="t")
    led.update(1, make_card(), best=5.0)
    assert led.stats()["hits"] == 1


# -------------------------------------------------------------------- fusion
def _simulate(advisor_good: bool, steps=600, seed=0):
    rng = np.random.default_rng(seed)
    K = 5
    means = np.array([0.2, 0.3, 0.4, 0.5, 0.9])
    fus = EXP4Fusion(K, gamma=0.1, lambda0=0.3)
    fus.activate_advisor()
    pi = np.full(K, 1 / K)
    q = np.eye(K)[4] if advisor_good else np.eye(K)[0]
    q = 0.96 * q + 0.04 / K
    for _ in range(steps):
        p = fus.distribution(pi, q)
        a = rng.choice(K, p=p)
        fus.update(a, float(rng.random() < means[a]))
    return fus.trust


def test_exp4_trust_rises_for_good_and_falls_for_bad_advice():
    assert _simulate(True) > 0.6
    assert _simulate(False) < 0.15


def test_full_trust_and_policy_only_modes():
    f = EXP4Fusion(3, mode="full_trust")
    f.activate_advisor()
    assert np.allclose(f.distribution(np.ones(3) / 3, np.array([0.2, 0.3, 0.5]), np.array([0, 0, 1.])), [0, 0, 1])
    g = EXP4Fusion(3, mode="policy_only")
    g.activate_advisor()
    assert np.allclose(g.distribution(np.array([1, 0, 0.]), np.array([0, 0, 1.])), [1, 0, 0])


# --------------------------------------------------------------------- query
def test_budget_paced_query_respects_budget():
    q = BudgetPacedQuery(budget=5, horizon=100, cooldown=1)
    card = make_card(stagnation=5.0)
    rng = np.random.default_rng(0)
    used = []
    for t in range(100):
        called = q.decide(t, card, 1.0, rng, progress=(t + 1) / 100)
        q.register(t, called)
        used.append(q.calls)
    assert q.calls == 5
    assert used[29] <= 3                     # calls are spread over the run (ceil(5 * 0.3) + 1)


def test_sleeping_advisor_trust_only_learns_while_advice_is_in_force():
    f = EXP4Fusion(3, gamma=0.1)
    f.activate_advisor()
    lw = f.logw.copy()
    f.distribution(np.ones(3) / 3, np.ones(3) / 3, None, awake=False)
    f.update(0, 1.0)
    assert f.logw[1] - f.logw[0] <= lw[1] - lw[0] + 1e-12      # advisor not rewarded while asleep
    p = f.distribution(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), None, awake=True)
    assert p[1] > 0.2


def test_memory_reuses_only_useful_advice():
    m = AdviceMemory(threshold=0.99)
    card = make_card()
    m.add(card, np.eye(5)[1], "slow_progress", t=0)
    assert m.lookup(card) is None                  # no utility evidence yet
    m.record_reward(3, 0.1, advice_active=False)
    m.record_reward(1, 0.9, advice_active=True)
    assert m.lookup(card) is not None


# ---------------------------------------------------------------- advisors/LLM
def test_parse_advice_handles_wrapped_and_invalid_json():
    txt = 'Sure:\n```json\n{"label":"slow_progress","evidence":["success_rate"],' \
          '"advice":{"explore":0.2,"exploit":0.2,"diversify":0.2,"intensify":0.2,"restart":0.2},' \
          '"prediction":{"indicator":"success_rate","direction":"up","horizon":2},"rationale":"x"}\n```'
    a = parse_advice(txt, GENERIC_ACTIONS, "llm")
    assert a.parse_ok and a.label == "slow_progress" and abs(a.q.sum() - 1) < 1e-9
    assert not parse_advice("no json here", GENERIC_ACTIONS, "llm").parse_ok


def test_llm_client_cache_and_replay(tmp_path, monkeypatch):
    c = LLMClient("m", mode="replay", cache_dir=str(tmp_path))
    with pytest.raises(LLMUnavailable):
        c.complete("s", "u")
    body = c._request_body("s", "u", None)
    key = c.request_hash(body)
    c._cache_put(key, dict(text='{"a":1}', provider="p", prompt_tokens=3, completion_tokens=2,
                           reasoning_tokens=0, cost=0.1, model="m"))
    rec = c.complete("s", "u")
    assert rec["cached"] and rec["text"] == '{"a":1}' and rec["cost"] == 0.0
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-value")
    live = LLMClient("m", mode="live", cache_dir=str(tmp_path))
    rec = live.complete("s", "u")                    # served from cache, no network
    assert "secret-value" not in json.dumps(rec)


def test_rule_and_mock_advice_pass_verifier():
    card = make_card(diversity=0.02, progress=0.2)
    adv = RuleAdvisor(GENERIC_ACTIONS).advise(card, {})
    assert DiagnosisVerifier(5).check(adv, card)[0]
    text = mock_llm_response(GENERIC_ACTIONS)("", "\n".join(card.to_prompt_lines()))
    a = parse_advice(text, GENERIC_ACTIONS, "llm")
    assert DiagnosisVerifier(5).check(a, card)[0]


# ----------------------------------------------------------------- optimizer
@pytest.mark.parametrize("kw", [dict(advisor="none"), dict(advisor="rule"),
                                dict(advisor="llm", corruption_p=0.5), dict(advisor="llm", fusion="full_trust")])
def test_optimizer_respects_fe_budget_exactly(kw):
    f = Counter(sphere)
    cfg = TCAConfig(max_fes=6000, pop_size=30, seed=3, **kw)
    client = LLMClient("mock", mode="mock", cache_dir=None)
    out = TCAOptimizer(f, 5, (-5, 5), cfg, llm_client=client).optimize()
    assert f.n == out["fes"] == 6000
    assert out["best_fitness"] < 1.0


def test_optimizer_is_deterministic_for_fixed_seed():
    def run():
        cfg = TCAConfig(max_fes=4000, pop_size=20, seed=11, advisor="llm")
        return TCAOptimizer(sphere, 4, (-5, 5), cfg, llm_client=LLMClient("mock", mode="mock", cache_dir=None)).optimize()
    a, b = run(), run()
    assert a["best_fitness"] == b["best_fitness"]
    assert [d["action"] for d in a["decision_log"]] == [d["action"] for d in b["decision_log"]]


# ------------------------------------------------------------- applications
def test_fast_wsn_objective_matches_released_evaluator():
    from experiments.tca.problems import make_problem
    from wsn.fast_objective import FastWSNObjective
    P = make_problem("wsn:small")
    w = P.domain.w
    F = FastWSNObjective(w)
    rng = np.random.default_rng(5)
    for _ in range(5):
        x = rng.uniform(-50, 1050, P.dim)
        assert F(x) == pytest.approx(w.enhanced_objective_function(x), abs=1e-9)


@pytest.mark.parametrize("spec", ["uav:small", "wsn:small"])
def test_domain_operators_stay_in_bounds(spec):
    from experiments.tca.problems import make_problem
    P = make_problem(spec)
    rng = np.random.default_rng(0)
    x = rng.uniform(*P.bounds, P.dim)
    for name, op in P.domain.operators().items():
        y = op(x.copy(), rng)
        assert y.shape == x.shape
        assert np.all(y >= P.bounds[0] - 1e-9) and np.all(y <= P.bounds[1] + 1e-9), name
    assert "Decision variables" in P.problem_text


def test_new_baselines_respect_budget():
    from baselines.jso import JSO
    from baselines.cmaes import CMAES
    for A in (JSO, CMAES):
        f = Counter(sphere)
        A(5, (-5, 5), max_fes=3000, seed=1).optimize(f)
        assert f.n == 3000


def test_problem_groups_exclude_defective_benchmarks():
    from experiments.tca.problems import DEFECTIVE, expand
    for g in ("core", "cec2022_d10", "cec2022_d20", "cec2020_d20"):
        assert not set(expand(g)) & DEFECTIVE
    assert len(expand("core")) == 10


def test_runner_job_smoke():
    from experiments.tca.run import run_job
    cfg = {"max_fes": 3000, "llm": {"model": "mock", "mode": "mock", "cache_dir": None}}
    rec = run_job(dict(arm="tca", spec={"method": "tca", "advisor": "llm"}, problem="cec2022:f1:d10", seed=0), cfg)
    assert rec["status"] == "ok", rec.get("error")
    assert rec["fes"] == 3000
    rec = run_job(dict(arm="jso", spec={"method": "baseline", "name": "jSO"}, problem="cec2022:f1:d10", seed=0), cfg)
    assert rec["status"] == "ok" and rec["fes"] == 3000


def test_runner_accepts_per_arm_llm_override():
    from experiments.tca.run import run_job
    cfg = {"max_fes": 3000, "llm": {"mode": "mock", "cache_dir": None}}
    rec = run_job(dict(arm="m", spec={"method": "tca", "advisor": "llm", "llm": {"model": "mock-model"}},
                       problem="cec2022:f1:d10", seed=0), cfg)
    assert rec["status"] == "ok", rec.get("error")


def test_rewards():
    from core.tca.optimizer import online_reward, log_gap_reward
    g = []
    assert online_reward(10.0, 10.0, g) == 0.0 and g == []          # no improvement
    assert online_reward(10.0, 9.0, g) == 0.5                       # first gain: neutral
    assert online_reward(9.0, 8.0, g) == 0.5                        # equal to recent median
    assert online_reward(8.0, 5.0, g) == pytest.approx(0.75)        # 3 / (3 + 1)
    assert online_reward(-5.0, -6.0, []) == 0.5                     # shift-free, works below zero
    assert log_gap_reward(100.0, 1.0) == pytest.approx(2.0)         # two decades
    r = sum(log_gap_reward(a, b) for a, b in [(1e3, 1e2), (1e2, 50.0), (50.0, 1e-3)])
    assert r == pytest.approx(log_gap_reward(1e3, 1e-3))            # telescoping


def test_greedy_competition_never_worsens_population():
    from core.enhanced_ccca import EnhancedCCCA
    c = EnhancedCCCA(sphere, 6, (-5, 5), dict(N_pop=20, greedy_competition=True, cache_fitness=False), random_state=0)
    c.initialize()
    c.population[:] = c.population[0] + np.random.default_rng(0).normal(0, 1e-6, c.population.shape)
    c.fitness = np.array([sphere(x) for x in c.population])
    before = c.fitness.copy()
    c.eta = -1.0                                                      # force the competition to run
    c.competition_phase()
    assert np.all(np.sort(c.fitness) <= np.sort(before) + 1e-15)
    assert all(c.fitness[i] == pytest.approx(sphere(c.population[i])) for i in range(c.N))


def test_prompt_label_conditions_match_verifier():
    """Each label's stated [requires] condition must agree with the verifier on random cards."""
    import re
    from core.tca.advisors import LABEL_DESCRIPTIONS
    from core.tca.evidence import level
    from core.tca.verifier import LABELS, _cond
    rng = np.random.default_rng(0)

    def stated(label, lv, v):
        cond = re.search(r"\[requires: (.*)\]", LABEL_DESCRIPTIONS[label]).group(1)
        expr = cond.replace(" AND ", " and ").replace(" OR ", " or ")
        expr = re.sub(r"(\w+) level not (\w+)", r"lv['\1'] != '\2'", expr)
        expr = re.sub(r"(\w+) level (\w+)", r"lv['\1'] == '\2'", expr)
        expr = re.sub(r"(\w+) (>=|<) ([\d.]+)", r"v['\1'] \2 \3", expr)
        return eval(expr)

    for _ in range(3000):
        v = dict(progress=rng.random(), diversity=rng.random() * 0.4, success_rate=rng.random(),
                 nbc_ratio=rng.random() * 4, dispersion=rng.random(), stagnation=float(rng.integers(0, 5)))
        lv = {k: level(k, x) for k, x in v.items()}
        for lab in LABELS:
            assert stated(lab, lv, v) == _cond(lab, lv, v), (lab, v)


def test_parse_advice_normalizes_nonnegative_weights():
    txt = '{"label":"slow_progress","evidence":["success_rate"],"advice":{"explore":0.3,"exploit":0.3,' \
          '"diversify":0.2,"intensify":0.2,"restart":0.2}}'
    a = parse_advice(txt, GENERIC_ACTIONS, "llm")
    assert a.parse_ok and abs(a.q.sum() - 1) < 1e-12 and a.meta["normalized"]


def test_tca_uav_problem_is_feasible_and_vectorized_correctly():
    from uav.tca_problem import TCAUAVProblem
    P = TCAUAVProblem(5, 20, 1101)
    assert P.components(P.sweep_solution())["overrun"] == 0.0          # a feasible solution exists
    x = np.random.default_rng(3).random(P.dim)
    c = P.components(x)
    for u, r in P.decode_solution(x).items():
        cur, d = P.base, 0.0
        for t in r:
            d += np.linalg.norm(P.tpos[t] - cur)
            assert c["arrival"][t] == pytest.approx(d)
            cur = P.tpos[t]
        assert c["lengths"][u] == pytest.approx(d + np.linalg.norm(cur - P.base) if r else 0.0)


def test_solution_summary_reaches_prompt_only_in_card_mode():
    from experiments.tca.problems import make_problem
    P = make_problem("uav:small:dev1")
    seen = {}
    for mode in ("card", "anon"):
        client = LLMClient("mock", mode="mock", cache_dir=None)
        prompts = []
        cfg = TCAConfig(max_fes=4000, pop_size=20, seed=1, advisor="llm", semantic=mode, budget=3)
        opt = TCAOptimizer(P.objective, P.dim, P.bounds, cfg, domain=P.domain,
                           problem_text=P.problem_text, llm_client=client)
        orig = opt.advisor.build_user_prompt
        opt.advisor.build_user_prompt = lambda card, ctx: prompts.append(orig(card, ctx)) or prompts[-1]
        opt.optimize()
        seen[mode] = prompts
    assert seen["card"] and all("## Current best solution" in p for p in seen["card"])
    assert seen["anon"] and not any("Current best solution" in p or "UAV" in p for p in seen["anon"])


def test_paced_query_spends_budget_in_optimizer():
    from experiments.tca.problems import make_problem
    P = make_problem("wsn:small:dev1")
    cfg = TCAConfig(max_fes=30000, seed=0, advisor="rule", budget=10, pop_size=50)
    out = TCAOptimizer(P.objective, P.dim, P.bounds, cfg, domain=P.domain, problem_text=P.problem_text).optimize()
    assert out["advisor"]["queries"] >= 8


def test_gated_mode_asks_at_checkpoints_and_applies_lambda(tmp_path):
    from sklearn.dummy import DummyRegressor
    from core.tca.gate import AdviceGate, pre_features
    from experiments.tca.problems import make_problem
    P = make_problem("uav:small:dev1")
    g = AdviceGate(threshold=0.0)
    X = np.zeros((2, 40))
    g.mV = DummyRegressor(strategy="constant", constant=1.0).fit(X, [1, 1])
    g.mA = DummyRegressor(strategy="constant", constant=1.0).fit(X, [1, 1])
    g.mM = DummyRegressor(strategy="constant", constant=0.0).fit(X, [0, 0])
    path = tmp_path / "gate.pkl"
    g.save(path)
    cfg = TCAConfig(max_fes=8000, pop_size=20, seed=0, advisor="llm", budget=5, gate_path=str(path))
    out = TCAOptimizer(P.objective, P.dim, P.bounds, cfg, domain=P.domain, problem_text=P.problem_text,
                       llm_client=LLMClient("mock", mode="mock", cache_dir=None)).optimize()
    assert 1 <= out["advisor"]["queries"] <= 5
    assert any(d["trust"] == 1.0 for d in out["decision_log"])
    g.threshold = 2.0                                   # value below threshold: never ask
    g.save(path)
    out = TCAOptimizer(P.objective, P.dim, P.bounds, cfg, domain=P.domain, problem_text=P.problem_text,
                       llm_client=LLMClient("mock", mode="mock", cache_dir=None)).optimize()
    assert out["advisor"]["queries"] == 0


def test_gate_ablation_switches(tmp_path):
    """gate_ask = always ignores V; gate_trust = fixed lambda ignores the post models."""
    from sklearn.dummy import DummyRegressor
    from core.tca.gate import AdviceGate
    from experiments.tca.problems import make_problem
    P = make_problem("uav:small:dev1")
    g = AdviceGate(threshold=2.0)                       # model would never ask
    X = np.zeros((2, 40))
    g.mV = DummyRegressor(strategy="constant", constant=1.0).fit(X, [1, 1])
    g.mA = DummyRegressor(strategy="constant", constant=1.0).fit(X, [1, 1])
    g.mM = DummyRegressor(strategy="constant", constant=0.0).fit(X, [0, 0])
    path = tmp_path / "gate.pkl"
    g.save(path)
    mk = lambda **kw: TCAOptimizer(P.objective, P.dim, P.bounds,
                                   TCAConfig(max_fes=8000, pop_size=20, seed=0, advisor="llm", budget=5,
                                             gate_path=str(path), **kw),
                                   domain=P.domain, problem_text=P.problem_text,
                                   llm_client=LLMClient("mock", mode="mock", cache_dir=None)).optimize()
    out = mk(gate_ask="always", gate_trust=0.5)
    assert out["advisor"]["queries"] >= 1
    lams = {d["trust"] for d in out["decision_log"]}
    assert lams <= {0.0, 0.5} and 0.5 in lams
    assert mk(gate_ask="random", gate_ask_rate=0.0)["advisor"]["queries"] == 0


def test_gate_online_check(tmp_path):
    """gate_online: off reproduces the gate; on keeps a weight trace, scales lambda and can veto asking."""
    from sklearn.dummy import DummyRegressor
    from core.tca.gate import AdviceGate
    from experiments.tca.problems import make_problem
    P = make_problem("uav:small:dev1")
    g = AdviceGate(threshold=-1.0)                      # always ask, always follow
    X = np.zeros((2, 40))
    g.mV = DummyRegressor(strategy="constant", constant=1.0).fit(X, [1, 1])
    g.mA = DummyRegressor(strategy="constant", constant=1.0).fit(X, [1, 1])
    g.mM = DummyRegressor(strategy="constant", constant=0.0).fit(X, [0, 0])
    path = tmp_path / "gate.pkl"
    g.save(path)
    mk = lambda **kw: TCAOptimizer(P.objective, P.dim, P.bounds,
                                   TCAConfig(max_fes=8000, pop_size=20, seed=0, advisor="llm", budget=5,
                                             gate_path=str(path), **kw),
                                   domain=P.domain, problem_text=P.problem_text,
                                   llm_client=LLMClient("mock", mode="mock", cache_dir=None)).optimize()
    off = mk()
    assert off["gate_online_trace"] == []
    on = mk(gate_online=True, gate_online_prior=0.9)
    tr = on["gate_online_trace"]
    assert tr and all(0.0 < w < 1.0 for w in tr)
    assert max(d["trust"] for d in on["decision_log"]) <= 1.0
    # a weight floor above the prior vetoes every call
    veto = mk(gate_online=True, gate_online_prior=0.5, gate_online_min=0.6)
    assert veto["advisor"]["queries"] == 0
    assert any(d["reason"] == "online_veto" for d in veto["decision_log"])
