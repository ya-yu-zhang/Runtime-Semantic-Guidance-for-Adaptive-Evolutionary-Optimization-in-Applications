"""SLIM-SACCCA with trust-calibrated advising: the decision loop (Algorithm 1)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Union

import numpy as np

from core.enhanced_ccca import EnhancedCCCA

from .actions import DOMAIN_PRESET, GENERIC_ACTIONS, MACRO_PRESETS
from .advisors import ACTION_DESCRIPTIONS, LLMAdvisor, RandomAdvisor, RuleAdvisor
from .domain_ops import ANON_OP_DESCRIPTION, ANON_OP_NAMES, anonymized_card
from .evidence import EvidenceTracker, level, normalized_entropy
from .fusion import EXP4Fusion
from .policy import MacroPolicy
from .query import AdviceMemory, make_query_rule
from .verifier import DiagnosisVerifier, PredictionLedger


def online_reward(best_before: float, best_after: float, recent_gains: List[float], window: int = 5) -> float:
    """Scale- and shift-free decision reward in [0, 1) that needs no known optimum.

    r = d / (d + m), where d >= 0 is the improvement of the best value in this decision and
    m is the median of the last ``window`` positive improvements of the run.  No improvement
    gives 0; matching the recent typical gain gives 0.5.  ``recent_gains`` is updated in place.
    """
    d = max(0.0, best_before - best_after)
    if not np.isfinite(d) or d <= 1e-12 * max(1.0, abs(best_before)):
        return 0.0
    m = float(np.median(recent_gains[-window:])) if recent_gains else d
    recent_gains.append(d)
    return float(d / (d + m)) if d + m > 0 else 0.0


def log_gap_reward(best_before: float, best_after: float, f_star: float = 0.0, eps: float = 1e-8) -> float:
    """Training reward: decades of improvement of the gap to a known optimum (telescoping)."""
    g0 = max(best_before - f_star, 0.0) + eps
    g1 = max(best_after - f_star, 0.0) + eps
    return float(np.log10(g0) - np.log10(g1))


@dataclass
class TCAConfig:
    max_fes: int = 200_000
    pop_size: int = 100
    delta: int = 10                    # executor iterations per decision
    advisor: str = "none"              # none | llm | rule | random
    budget: int = 10                   # advisor queries per run
    query_rule: str = "paced"          # paced | periodic | stagnation | random | never
    query_kwargs: Dict = field(default_factory=dict)
    fusion: str = "exp4"               # exp4 | fixed | full_trust | policy_only
    fixed_lambda: float = 0.5
    lambda0: float = 0.3
    gamma: Optional[float] = None
    verifier: bool = True
    memory: bool = True
    memory_threshold: float = 0.97
    corruption_p: float = 0.0
    kappa: float = 1.0                 # advice ageing per decision (1.0: hold until the next query)
    eps: float = 0.05                  # advice smoothing
    semantic: str = "card"             # card | anon (only for domain problems)
    use_domain_ops: bool = True
    domain_k: int = 3                  # elites modified per iteration by a domain operator
    history_items: int = 1
    policy_path: Optional[str] = None
    policy_bias_lr: float = 0.1
    reward_window: int = 5
    gate_path: Optional[str] = None    # learned advice-value gate (route A); replaces query rule and EXP4
    gate_threshold: Optional[float] = None
    gate_ask: str = "model"            # model | always | random   (ablations of "when to ask")
    gate_ask_rate: float = 0.5
    gate_pool: bool = False            # decide ask / trust from the run's mean predictions so far (less myopic)         # call probability per candidate point for gate_ask = random
    gate_trust: Union[str, float] = "model"   # model | fixed lambda   (ablation of "how much to trust")
    # online check on top of the gate: EXP4-style weights over two experts, the policy pi and the
    # gate's mixture g = (1-lambda) pi + lambda q, learned from the run's own rewards.  The gate's
    # decision is the prior (initial weight of g); the online weight w_g scales lambda and the
    # gate stops asking once w_g < gate_online_min.
    gate_online: bool = False
    gate_online_prior: float = 0.9     # initial weight of the gate's mixture
    gate_online_eta: float = 0.3       # learning rate of the importance-weighted update
    gate_online_gamma: float = 0.1     # uniform exploration while advice is in force
    gate_online_min: float = 0.1       # stop asking below this weight
    seed: int = 0
    executor: Dict = field(default_factory=dict)


class TCAOptimizer:
    def __init__(self, objective: Callable, dim: int, bounds, config: TCAConfig,
                 domain=None, problem_text: Optional[str] = None, llm_client=None,
                 policy: Optional[MacroPolicy] = None, transition_hook: Optional[Callable] = None):
        self.f = objective
        self.dim = dim
        self.lb, self.ub = float(bounds[0]), float(bounds[1])
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        np.random.seed(config.seed % (2 ** 32))     # executor parts use the global RNG

        self.domain = domain if (domain is not None and config.use_domain_ops) else None
        if self.domain is not None:
            self.domain_ops = list(self.domain.operators().items())
        else:
            self.domain_ops = []
        self.actions = GENERIC_ACTIONS + [n for n, _ in self.domain_ops]
        self.K = len(self.actions)

        # names/descriptions shown to the advisor (anonymized condition hides semantics)
        anon = config.semantic == "anon"
        self.advisor_names = list(GENERIC_ACTIONS)
        descr = dict(ACTION_DESCRIPTIONS)
        for i, (n, _) in enumerate(self.domain_ops):
            shown = ANON_OP_NAMES[i] if anon else n
            self.advisor_names.append(shown)
            descr[shown] = ANON_OP_DESCRIPTION if anon else self.domain.descriptions[n]
        if anon or problem_text is None:
            problem_text = anonymized_card(dim, self.lb, self.ub)

        self.policy = policy or MacroPolicy.load(config.policy_path, self.K, bias_lr=config.policy_bias_lr)
        if self.policy.K != self.K:
            raise ValueError("policy action count does not match the problem's action space")
        self.transition_hook = transition_hook
        self.gate = None
        if config.gate_path:
            from .gate import AdviceGate
            self.gate = AdviceGate.load(config.gate_path)
            if config.gate_threshold is not None:
                self.gate.threshold = float(config.gate_threshold)

        self.advisor = None
        if config.advisor == "llm":
            if llm_client is None:
                raise ValueError("advisor 'llm' requires an llm_client")
            if llm_client.mode == "mock" and llm_client.mock_fn is None:
                from .advisors import mock_llm_response
                llm_client.mock_fn = mock_llm_response(self.advisor_names)
            self.advisor = LLMAdvisor(self.advisor_names, llm_client, descr, problem_text,
                                      history_items=config.history_items)
        elif config.advisor == "rule":
            self.advisor = RuleAdvisor(self.advisor_names)
        elif config.advisor == "random":
            self.advisor = RandomAdvisor(self.advisor_names, self.rng)
        elif config.advisor != "none":
            raise ValueError(config.advisor)

        # greedy_competition: the competition move is kept only if it does not worsen the
        # candidate (the original move overwrote elites).  The executor's own stagnation
        # restart is off because restarting is one of the controller's actions.
        exec_cfg = dict(N_pop=config.pop_size, max_iter=1000, cache_fitness=False,
                        z_elimination=10, N_min=max(4, config.pop_size // 10),
                        greedy_competition=True, enable_smart_restart=False)
        exec_cfg.update(config.executor)
        self.ccca = EnhancedCCCA(self.f, dim, (self.lb, self.ub), exec_cfg,
                                 random_state=int(config.seed % (2 ** 31)))
        self.ccca.max_fes = config.max_fes
        self.base_z = exec_cfg["z_elimination"]

    # ------------------------------------------------------------- helpers
    def _evaluate(self, x):
        return self.ccca._evaluate_fitness(x)

    def _budget_left(self) -> int:
        return self.cfg.max_fes - self.ccca.n_evals

    def _apply_reinit(self, ratio: float, reflect: bool):
        c = self.ccca
        n = int(c.N * ratio)
        if n <= 0:
            return
        worst = np.argsort(c.fitness)[c.N - n:]
        best = c.population[np.argmin(c.fitness)]
        center = (self.lb + self.ub) / 2
        span = self.ub - self.lb
        for i in worst:
            if self._budget_left() <= 0:
                break
            if reflect:
                x = 2 * center - best + self.rng.uniform(-0.3, 0.3, self.dim) * span
            else:
                x = self.rng.uniform(self.lb, self.ub, self.dim)
            x = np.clip(x, self.lb, self.ub)
            c.population[i] = x
            c.fitness[i] = self._evaluate(x)
            c.omega[i] = self.rng.uniform(0.1, 0.9)

    def _apply_domain_op(self, op):
        c = self.ccca
        k = min(self.cfg.domain_k, c.N)
        for i in np.argsort(c.fitness)[:k]:
            if self._budget_left() <= 0:
                return
            x = np.clip(op(c.population[i].copy(), self.rng), self.lb, self.ub)
            fx = self._evaluate(x)
            if fx < c.fitness[i]:
                c.population[i], c.fitness[i] = x, fx
            else:
                w = int(np.argmax(c.fitness))
                if fx < c.fitness[w]:
                    c.population[w], c.fitness[w] = x, fx

    def _sync_best(self):
        c = self.ccca
        j = int(np.argmin(c.fitness))
        if c.fitness[j] < c.best_fitness:
            c.best_fitness = float(c.fitness[j])
            c.best_position = c.population[j].copy()

    def execute_action(self, name: str, iteration: int) -> int:
        """Run the executor for one decision interval (delta iterations) under action ``name``."""
        cfg, c = self.cfg, self.ccca
        preset = MACRO_PRESETS.get(name, DOMAIN_PRESET)
        c.z = max(1, int(round(self.base_z * preset["elim"])))
        if preset["reinit"] > 0:
            self._apply_reinit(preset["reinit"], reflect=(name == "restart"))
        op = dict(self.domain_ops).get(name)
        for _ in range(cfg.delta):
            if self._budget_left() <= 0:
                break
            if op is not None:
                self._apply_domain_op(op)
            # keep LPSR and periodic schedules aligned with FE progress
            prog = max(c.n_evals / cfg.max_fes, 1e-6)
            c.max_iter = max(iteration + 1, int(iteration / prog)) if iteration > 0 else 1000
            c.saccca_step(iteration, F_bias=preset["F_bias"], CR_bias=preset["CR_bias"],
                          coop_w=preset["coop_w"], comp_w=preset["comp_w"])
            iteration += 1
        self._sync_best()
        return iteration

    # ----------------------------------------------------------------- run
    def optimize(self) -> Dict:
        cfg, c = self.cfg, self.ccca
        t0 = time.time()
        c.initialize()
        tracker = EvidenceTracker(self.lb, self.ub, self.dim)
        est_decisions = max(1, int(cfg.max_fes / max(1, 2.2 * 0.55 * cfg.pop_size * cfg.delta)))
        fusion = EXP4Fusion(self.K, mode=("policy_only" if self.advisor is None else cfg.fusion),
                            gamma=cfg.gamma, horizon=est_decisions, lambda0=cfg.lambda0,
                            fixed_lambda=cfg.fixed_lambda)
        budget = cfg.budget if self.advisor is not None else 0
        query = make_query_rule(cfg.query_rule, budget, est_decisions, **cfg.query_kwargs)
        verifier = DiagnosisVerifier(self.K, enabled=cfg.verifier)
        memory = AdviceMemory(enabled=cfg.memory and self.advisor is not None,
                              threshold=cfg.memory_threshold)
        ledger = PredictionLedger()

        u = np.full(self.K, 1.0 / self.K)
        q_raw, t_q = None, None
        advice_history: List[Dict] = []
        pending_outcome = None
        decisions: List[Dict] = []
        convergence = [(int(c.n_evals), float(c.best_fitness))]
        iteration = 0
        t = 0
        corrupted = 0
        recent_gains: List[float] = []
        gate_k, gate_lam = 0, 0.0
        gate_hist = dict(V=[], A=[], M=[])   # per-run predictions (gate_pool)
        p0 = min(max(cfg.gate_online_prior, 1e-6), 1 - 1e-6)
        onl_logw = np.log(np.array([1.0 - p0, p0]))   # [policy, gate mixture]
        onl_last = None
        onl_trace: List[float] = []

        def onl_wg() -> float:
            w = np.exp(onl_logw - onl_logw.max())
            return float(w[1] / w.sum())

        while self._budget_left() > 0:
            progress = c.n_evals / cfg.max_fes
            card = tracker.card(c.population, c.fitness, progress)
            state = card.policy_state()
            pi = self.policy.probs(state)
            H = normalized_entropy(pi)
            card.values["policy_entropy"] = H
            card.levels["policy_entropy"] = level("policy_entropy", H)
            ledger.update(t, card, float(c.best_fitness))

            # ---------------- when to ask
            asked = called = accepted = mem_hit = False
            label = reason = None
            gate_lambda = None
            if self.gate is not None and self.advisor is not None:
                # learned gate: candidate query points at the FE-progress mid-points of B segments;
                # advice expires at every candidate point and is asked for only if its predicted value
                # exceeds the threshold; the trust weight lambda comes from the post-advice model
                if gate_k < cfg.budget and progress >= (gate_k + 0.5) / max(1, cfg.budget):
                    gate_k += 1
                    q_raw, t_q, gate_lam = None, None, 0.0
                    from .gate import post_features, pre_features, problem_type
                    summ = self.domain.summary_features(c.best_position) if (
                        self.domain is not None and hasattr(self.domain, 'summary_features')) else {}
                    x_pre = pre_features(card.values, pi, self.actions, summ, problem_type(self.domain)
                                         if self.domain is not None else 'blackbox')
                    gate_value = self.gate.value_of_asking(x_pre)
                    if cfg.gate_ask == "always":
                        ask_now = True
                    elif cfg.gate_ask == "random":         # ablation: same call rate, no learned timing
                        ask_now = bool(self.rng.random() < cfg.gate_ask_rate)
                    elif cfg.gate_pool:                    # pooled: mean predicted value so far in this run
                        gate_hist["V"].append(gate_value)
                        ask_now = float(np.mean(gate_hist["V"])) > self.gate.threshold
                    else:
                        ask_now = gate_value > self.gate.threshold
                    online_veto = cfg.gate_online and ask_now and onl_wg() < cfg.gate_online_min
                    if online_veto:                        # the run's own rewards contradict the gate
                        ask_now = False
                    if ask_now:
                        asked = called = True
                        query.calls += 1
                        ctx = dict(decision=t, advice_history=advice_history)
                        if self.domain is not None and cfg.semantic != 'anon' and hasattr(self.domain, 'solution_summary'):
                            ctx['solution_lines'] = self.domain.solution_summary(c.best_position)
                        advice = self.advisor.advise(card, ctx)
                        ok, reason = verifier.check(advice, card)
                        label = advice.label
                        if ok:
                            accepted = True
                            q_new = np.asarray(advice.q, float)
                            if cfg.corruption_p > 0 and self.rng.random() < cfg.corruption_p:
                                q_new = np.zeros(self.K)       # adversarial: all mass on the least-advised action
                                q_new[int(np.argmin(advice.q))] = 1.0
                                corrupted += 1
                            qs = (1 - cfg.eps) * q_new + cfg.eps * u
                            if cfg.gate_trust == "model" and cfg.gate_pool:
                                xp = post_features(x_pre, pi, qs, self.actions)[None]
                                gate_hist["A"].append(float(self.gate.mA.predict(xp)[0]))
                                gate_hist["M"].append(float(self.gate.mM.predict(xp)[0]))
                                gate_lam = self.gate.choose(float(np.mean(gate_hist["A"])),
                                                            float(np.mean(gate_hist["M"])))
                            elif cfg.gate_trust == "model":
                                gate_lam = self.gate.trust(post_features(x_pre, pi, qs, self.actions))
                            else:                              # ablation: fixed trust once asked
                                gate_lam = float(cfg.gate_trust)
                            if gate_lam > 0:
                                q_raw, t_q = q_new, t
                    else:
                        reason = 'online_veto' if online_veto else 'gate_skip'
                gate_lambda = gate_lam
            elif self.advisor is not None and query.decide(t, card, fusion.trust, self.rng, progress):
                asked = True
                q_raw, t_q = None, None            # the previous advice expires at a new query
                hit = memory.lookup(card)
                if hit is not None:
                    mem_hit = True
                    q_raw, t_q, label = hit.q.copy(), t, hit.label
                    reason = "memory_hit"
                else:
                    ctx = dict(decision=t, advice_history=advice_history)
                    if self.domain is not None and cfg.semantic != "anon" and hasattr(self.domain, "solution_summary"):
                        # domain-level description of the current best solution (already evaluated;
                        # no new candidate is evaluated, so no FE is consumed)
                        ctx["solution_lines"] = self.domain.solution_summary(c.best_position)
                    advice = self.advisor.advise(card, ctx)
                    called = True
                    ok, reason = verifier.check(advice, card)
                    label = advice.label
                    if ok:
                        accepted = True
                        q_new = np.asarray(advice.q, float)
                        if cfg.corruption_p > 0 and self.rng.random() < cfg.corruption_p:
                            q_new = np.zeros(self.K)
                            q_new[int(np.argmin(advice.q))] = 1.0
                            corrupted += 1
                        q_raw, t_q = q_new, t
                        fusion.activate_advisor()
                        memory.add(card, q_raw, label, t)
                        ledger.add(t, advice.prediction, card, float(c.best_fitness), advice.source)
                        pending_outcome = dict(label=label, top_action=self.advisor_names[int(np.argmax(q_raw))], t=t)
            if self.advisor is not None and self.gate is None:
                query.register(t, called)          # every decision: the dual price must also fall

            # ---------------- how much to trust
            # advice stays in force until the next query (kappa = 1: no ageing by default)
            if q_raw is not None:
                age = cfg.kappa ** (t - t_q)
                q = age * ((1 - cfg.eps) * q_raw + cfg.eps * u) + (1 - age) * u
            else:
                q = u
            onl_last = None
            if gate_lambda is not None:
                p = (1 - gate_lambda) * pi + gate_lambda * q if q_raw is not None else np.asarray(pi, float)
                p = p / p.sum()
                if cfg.gate_online and q_raw is not None and gate_lambda > 0:
                    g, pi_a = p, np.asarray(pi, float)
                    wg = onl_wg()
                    p = (1 - cfg.gate_online_gamma) * ((1 - wg) * pi_a + wg * g) + cfg.gate_online_gamma * u
                    p = p / p.sum()
                    onl_last = (pi_a, g, p)
            else:
                p = fusion.distribution(pi, q, q_raw, awake=q_raw is not None)
            a = int(self.rng.choice(self.K, p=p))
            name = self.actions[a]

            # ---------------- execute for delta iterations
            best_before = float(c.best_fitness)
            fe_before = c.n_evals
            iteration = self.execute_action(name, iteration)

            # ---------------- reward and learning
            best_after = float(c.best_fitness)
            reward = online_reward(best_before, best_after, recent_gains, cfg.reward_window)
            fusion.update(a, reward)
            if onl_last is not None:   # importance-weighted EXP4 update of [policy, gate mixture]
                pi_a, g, p_used = onl_last
                r_hat = float(np.clip(reward, 0.0, 1.0)) / max(float(p_used[a]), 1e-12)
                onl_logw = onl_logw + cfg.gate_online_eta * np.array([pi_a[a], g[a]]) * r_hat
                onl_logw -= onl_logw.max()
            if cfg.gate_online:
                onl_trace.append(onl_wg())
            self.policy.adapt(a, reward)
            advice_active = q_raw is not None and t_q is not None and t - t_q <= memory.follow_window
            memory.record_reward(t, reward, advice_active)
            if self.transition_hook is not None:
                self.transition_hook(state, a, pi, reward, best_before, best_after)
            if pending_outcome is not None and t > pending_outcome["t"]:
                base = float(np.mean([d["reward"] for d in decisions])) if decisions else 0.5
                pending_outcome["outcome"] = ("higher than average" if reward > base + 0.05 else
                                              "lower than average" if reward < base - 0.05 else "about average")
                advice_history.append(pending_outcome)
                pending_outcome = None

            decisions.append(dict(
                t=t, fe=int(c.n_evals), fe_used=int(c.n_evals - fe_before), best=float(c.best_fitness),
                action=name, p_action=float(p[a]),
                trust=float((gate_lambda * (onl_wg() if cfg.gate_online else 1.0)) if gate_lambda is not None
                            else fusion.trust), reward=float(reward),
                asked=asked, called=called, accepted=accepted, memory_hit=mem_hit, label=label,
                reason=reason, mu=float(getattr(query, "mu", 0.0)), g=float(getattr(query, "last_g", 0.0)),
                entropy=float(H), pop=int(c.N)))
            convergence.append((int(c.n_evals), float(c.best_fitness)))
            t += 1

        calls = self.advisor.call_records if isinstance(self.advisor, LLMAdvisor) else []
        return dict(
            best_fitness=float(c.best_fitness), best_x=c.best_position.tolist(),
            fes=int(c.n_evals), decisions=len(decisions), iterations=iteration,
            wall_time=time.time() - t0, actions=self.actions, convergence=convergence,
            decision_log=decisions,
            advisor=dict(
                type=cfg.advisor, queries=query.calls, memory=memory.stats(),
                verifier=verifier.stats(), predictions=ledger.stats(),
                prediction_log=ledger.scored, corrupted=corrupted,
                api_calls=sum(1 for r in calls if not r.get("cached")),
                cache_hits=sum(1 for r in calls if r.get("cached")),
                errors=sum(1 for r in calls if r.get("error")),
                prompt_tokens=sum(r.get("prompt_tokens") or 0 for r in calls),
                completion_tokens=sum(r.get("completion_tokens") or 0 for r in calls),
                cost=sum(r.get("cost") or 0.0 for r in calls),
                latency=sum(r.get("latency") or 0.0 for r in calls)),
            llm_calls=calls,
            trust_final=float(fusion.trust),
            gate_online_trace=onl_trace,
            config=asdict(cfg),
        )
