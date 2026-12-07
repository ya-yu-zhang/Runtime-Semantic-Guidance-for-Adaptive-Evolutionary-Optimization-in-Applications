"""
Deterministic rule-based policy source for the S9.1 ablation.

Purpose
-------
Provide the ``Rule-Based`` control arm of the "rule-based LLM-replacement"
experiment: a controller that occupies exactly the same slot as the LLM
orchestrator --- same 12-dimensional state input, same KG context, same output
contract (diagnosis dict + strategy dict with the four strategy-level weights)
--- but whose policy is a fixed, deterministic rule table instead of a language
model.

Because the downstream SLIM-SACCCA pipeline (trigger logic, strategy-to-parameter
mapping, RL consumption, KG writes) is *identical* in both arms, the comparison
isolates the policy source alone, which is what makes the S9.1 experiment
interpretable.

Implementation strategy
-----------------------
``RuleBasedOrchestrator`` subclasses :class:`LLMOrchestrator` and merely forces
``use_api = False``. Every ``LLMOrchestrator`` public method already branches on
``self.use_api`` and, when it is ``False``, delegates to the deterministic rule
tables in :mod:`core.llm_orchestrator`
(``_rule_based_analysis`` / ``_rule_based_diagnosis`` / ``_rule_based_strategy``).
Delegating rather than re-implementing guarantees the two arms share one code
path, and this module additionally overrides ``_call_llm`` so that no HTTP
request can ever be issued from the rule-based arm.

Rule tables actually used (single source of truth --- keep
``experiments/S9_EXPERIMENT_DESIGN.md`` section 2.3 and the manuscript's S9.1
text in sync with this)

State diagnosis -> urgency::

    expected_min_diversity = max(0.05, 0.3 * (1 - r_iter))
    diversity < expected_min_diversity:
        improving                -> attention
        r_iter > 0.7             -> normal
        otherwise                -> critical
    elif diversity < 0.2 and not improving -> attention
    n_stag > 20:  improving -> attention | otherwise -> critical
    elif n_stag > 10:          -> attention
    f_std < 1e-10:  within 5% of the known optimum -> normal | otherwise critical

Phase / macro-strategy::

    phase = exploration (r_iter < 0.3) | balanced (r_iter < 0.7) | exploitation
    macro-strategy:
        urgency == critical and n_stag > 15  -> Restart
        diversity < 0.15 and not improving   -> Diversification
        r_iter > 0.7 and improving           -> Intensification
        r_iter < 0.3                         -> Exploration
        otherwise                            -> Exploitation

Strategy-level parameters (cooperation, competition, elimination, help_freq)::

    critical + diversity issue -> (0.3, 0.7, 1.5, 1.0)   confidence 0.90
    critical + stagnation issue-> (0.2, 0.8, 2.0, 1.0)   confidence 0.85
    phase == exploration       -> (0.4, 0.6, 1.2, 0.8)   confidence 0.80
    phase == exploitation      -> (0.6, 0.4, 0.8, 1.2)   confidence 0.80
    otherwise (balanced)       -> (0.5, 0.5, 1.0, 1.0)   confidence 0.70

Usage
-----
    from core.rule_based_orchestrator import RuleBasedSLIMSACCCA
    opt = RuleBasedSLIMSACCCA(func, dim, func.bounds, config)
    best_pos, best_fit, history = opt.optimize(verbose=False)

Only ``_rule_based_*`` code paths are reachable; ``opt.llm.use_api is False`` is
asserted in the constructor.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

from .integration import LLMRLCCCAOptimizer
from .llm_orchestrator import LLMOrchestrator

__all__ = ["RuleBasedOrchestrator", "RuleBasedSLIMSACCCA"]


class RuleBasedOrchestrator(LLMOrchestrator):
    """``LLMOrchestrator`` with the policy source pinned to the rule tables.

    The public surface is intentionally unchanged: ``analyze_problem``,
    ``diagnose_state``, ``generate_strategy``, ``record_strategy_outcome``,
    ``generate_report`` and ``get_usage_statistics`` are all inherited and
    behave exactly as in the LLM arm, except that the API branch is never taken.
    """

    policy_source = "rule_based"

    def __init__(self, llm_config: Optional[Dict[str, Any]] = None) -> None:
        cfg: Dict[str, Any] = dict(llm_config or {})
        # Keep the component "enabled" so the orchestrator stage still runs,
        # but strip every credential that could enable the API path.
        # Disable initialization-time API creation.  The parent class falls
        # back to ambient environment credentials, so setting only an empty
        # config key is not sufficient for a strict no-network ablation.
        cfg["enabled"] = False
        cfg["api_key"] = ""
        for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
            cfg.pop(key, None)
        super().__init__(cfg)
        self.enabled = True
        # Hard guarantee: even if an ambient API key was picked up during
        # super().__init__(), the rule-based arm must never issue a request.
        self.use_api = False
        self.api_key = ""
        self.client = None

    def _call_llm(self, prompt, system_prompt=None, response_format="json"):
        """Defensive override: the rule-based arm issues no HTTP requests."""
        return ""


class RuleBasedSLIMSACCCA(LLMRLCCCAOptimizer):
    """SLIM-SACCCA whose LLM orchestrator is replaced by the rule table.

    Every consumer of the orchestrator inside the optimizer is re-pointed at the
    rule-based policy, so the knowledge graph and the CLSD distiller also stop
    calling the API (both check ``llm.use_api`` before doing so).
    """

    def __init__(
        self,
        objective_func,
        dim: int,
        bounds: Tuple[float, float],
        config: Dict[str, Any],
        knowledge_graph=None,
    ) -> None:
        cfg = copy.deepcopy(config)
        llm_cfg = dict(cfg.get("llm", {}))
        # Parent initialization must not see an enabled LLM: otherwise an
        # ambient OPENAI/OPENROUTER key can trigger a real request before the
        # rule-based orchestrator is installed.
        llm_cfg["enabled"] = False
        llm_cfg["api_key"] = ""
        cfg["llm"] = llm_cfg

        super().__init__(objective_func, dim, bounds, cfg, knowledge_graph=knowledge_graph)

        # Re-point every orchestrator consumer at the deterministic policy.
        rule_cfg = dict(llm_cfg)
        rule_cfg["enabled"] = False
        self.llm = RuleBasedOrchestrator(rule_cfg)
        self.llm_enabled = True
        self.config["llm"]["enabled"] = True
        # The KG and the distiller were constructed with the previous orchestrator
        # instance; keep them on the same policy source so the arm is coherent.
        if getattr(self, "enable_kg", False) and getattr(self, "knowledge_graph", None) is not None:
            self.knowledge_graph.llm = self.llm
        if getattr(self, "distiller", None) is not None:
            self.distiller.llm = self.llm

        # Recompute the initial (rule-based) problem analysis so that
        # llm_recommendations is consistent with the swapped policy source.
        try:
            analysis = self.llm.analyze_problem(
                getattr(objective_func, "name", "unknown"), dim, bounds
            )
            self.llm_recommendations = analysis.get("recommendations", {}) or {}
        except Exception:
            self.llm_recommendations = {}

        assert self.llm.use_api is False, "rule-based arm must not use the API"
