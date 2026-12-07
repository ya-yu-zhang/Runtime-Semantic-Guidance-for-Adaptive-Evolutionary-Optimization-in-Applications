"""Advisors: LLM, rule-based and random.  All return :class:`Advice`."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

from .evidence import CUTPOINTS, EvidenceCard
from .verifier import Advice, LABELS, PREDICTION_DIRECTIONS, PREDICTION_INDICATORS, _cond

ACTION_DESCRIPTIONS = {
    "explore": "larger mutation steps and stronger competition to search new regions",
    "exploit": "stronger cooperation and smaller steps around good solutions",
    "diversify": "re-initialize the worst 30% of the population at random",
    "intensify": "local refinement around the elite solutions",
    "restart": "re-initialize the worst 50% of the population away from the current best",
}

LABEL_DESCRIPTIONS = {
    "premature_convergence": "population collapsed early around one region "
                             "[requires: diversity level low AND progress level not high]",
    "basin_stagnation": "the best solution has stopped improving "
                        "[requires: stagnation >= 1]",
    "slow_progress": "improvement continues but slowly while diversity is still present "
                     "[requires: success_rate level not high AND diversity level not low]",
    "multi_basin_exploration": "elites are spread over several basins "
                               "[requires: nbc_ratio level high OR dispersion level high]",
    "healthy_progress": "steady improvement, no intervention needed "
                        "[requires: success_rate level not low AND stagnation < 1]",
}
# The bracketed conditions are exactly the necessary conditions checked by the
# verifier (core/tca/verifier.py: _cond); a test keeps the two in sync.

SYSTEM_PROMPT = """You advise a population-based evolutionary optimizer that minimizes an objective.
Every few generations you receive an evidence card computed from the current population
and must recommend how to weight the next macro-action.

Rules:
1. Choose exactly one diagnosis label from the list provided; its [requires] condition
   must hold on the evidence card, otherwise the advice is discarded.
2. In "evidence", list only field names that appear on the evidence card and support your label.
3. "advice" must give a probability for every action; the probabilities must sum to 1.
4. "prediction" states what will happen within "horizon" decision intervals (1-5) if the
   advice is followed: indicator is one of diversity, success_rate, best_improvement;
   direction is up or down (for best_improvement, up means the best value improves).
5. Answer with the JSON object only."""


def action_schema(actions: Sequence[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": list(LABELS)},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "advice": {"type": "object",
                       "properties": {a: {"type": "number"} for a in actions},
                       "required": list(actions), "additionalProperties": False},
            "prediction": {"type": "object",
                           "properties": {"indicator": {"type": "string", "enum": PREDICTION_INDICATORS},
                                          "direction": {"type": "string", "enum": PREDICTION_DIRECTIONS},
                                          "horizon": {"type": "integer"}},
                           "required": ["indicator", "direction", "horizon"],
                           "additionalProperties": False},
            "rationale": {"type": "string"},
        },
        "required": ["label", "evidence", "advice", "prediction", "rationale"],
        "additionalProperties": False,
    }


def _extract_json(text: Optional[str]) -> Optional[dict]:
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def parse_advice(text: Optional[str], actions: Sequence[str], source: str) -> Advice:
    obj = _extract_json(text)
    K = len(actions)
    if not isinstance(obj, dict) or not isinstance(obj.get("advice"), dict):
        return Advice(None, [], np.full(K, 1.0 / K), None, source=source, raw=text, parse_ok=False)
    adv = obj["advice"]
    q = np.array([float(adv.get(a, 0.0) or 0.0) for a in actions])
    normalized = False
    # non-negative weights with a positive sum are normalized (the flag is recorded);
    # negative, non-finite or all-zero weights stay invalid and are rejected by the verifier
    if np.all(np.isfinite(q)) and np.all(q >= 0) and q.sum() > 0 and abs(q.sum() - 1.0) > 1e-3:
        q, normalized = q / q.sum(), True
    pred = obj.get("prediction") if isinstance(obj.get("prediction"), dict) else None
    ev = obj.get("evidence") if isinstance(obj.get("evidence"), list) else []
    return Advice(label=obj.get("label"), evidence=[str(e) for e in ev], q=q, prediction=pred,
                  source=source, rationale=str(obj.get("rationale", ""))[:500], raw=text,
                  parse_ok=True, meta=dict(normalized=normalized))


class BaseAdvisor:
    source = "base"

    def __init__(self, actions: Sequence[str]):
        self.actions = list(actions)
        self.K = len(self.actions)

    def advise(self, card: EvidenceCard, context: Dict) -> Advice:
        raise NotImplementedError


class LLMAdvisor(BaseAdvisor):
    source = "llm"

    def __init__(self, actions: Sequence[str], client, action_descriptions: Dict[str, str],
                 problem_text: str, history_items: int = 1):
        super().__init__(actions)
        self.client = client
        self.action_descriptions = action_descriptions
        self.problem_text = problem_text
        self.history_items = history_items
        self.schema = action_schema(self.actions)
        self.call_records: List[dict] = []

    def build_user_prompt(self, card: EvidenceCard, context: Dict) -> str:
        lines = ["## Problem", self.problem_text.strip(), "", "## Actions"]
        lines += [f"- {a}: {self.action_descriptions[a]}" for a in self.actions]
        lines += ["", "## Diagnosis labels"]
        lines += [f"- {l}: {LABEL_DESCRIPTIONS[l]}" for l in LABELS]
        lines += ["", "## Evidence card (value, level, meaning)"] + card.to_prompt_lines()
        if context.get("solution_lines"):
            lines += ["", "## Current best solution"] + list(context["solution_lines"])
        hist = context.get("advice_history", [])[-self.history_items:] if self.history_items else []
        if hist:
            lines += ["", "## Outcome of your previous advice"]
            lines += [f"- advised {h['top_action']} ({h['label']}); reward afterwards was {h['outcome']}"
                      for h in hist]
        lines += ["", "Return the JSON object."]
        return "\n".join(lines)

    def advise(self, card: EvidenceCard, context: Dict) -> Advice:
        user = self.build_user_prompt(card, context)
        rec = self.client.complete(SYSTEM_PROMPT, user, self.schema)
        rec = dict(rec)
        rec["decision"] = context.get("decision")
        self.call_records.append(rec)
        if rec.get("error"):
            a = Advice(None, [], np.full(self.K, 1.0 / self.K), None, source=self.source,
                       raw=None, parse_ok=False, meta=dict(error=rec["error"]))
        else:
            a = parse_advice(rec.get("text"), self.actions, self.source)
        a.meta["call"] = {k: rec.get(k) for k in ("prompt_hash", "cached", "cost", "latency")}
        return a


# Rule table on the same evidence card (control arm "rule").
_RULE_Q = {
    "premature_convergence": {"diversify": 0.45, "explore": 0.35, "restart": 0.10, "exploit": 0.05, "intensify": 0.05},
    "basin_stagnation": {"restart": 0.35, "diversify": 0.30, "explore": 0.25, "exploit": 0.05, "intensify": 0.05},
    "slow_progress": {"exploit": 0.40, "intensify": 0.30, "explore": 0.20, "diversify": 0.05, "restart": 0.05},
    "multi_basin_exploration": {"explore": 0.40, "exploit": 0.25, "diversify": 0.15, "intensify": 0.15, "restart": 0.05},
    "healthy_progress": {"exploit": 0.45, "intensify": 0.35, "explore": 0.10, "diversify": 0.05, "restart": 0.05},
}
_RULE_PRED = {
    "premature_convergence": ("diversity", "up", 2),
    "basin_stagnation": ("best_improvement", "up", 3),
    "slow_progress": ("success_rate", "up", 2),
    "multi_basin_exploration": ("best_improvement", "up", 3),
    "healthy_progress": ("best_improvement", "up", 2),
}
_RULE_EVIDENCE = {
    "premature_convergence": ["diversity", "progress"],
    "basin_stagnation": ["stagnation"],
    "slow_progress": ["success_rate", "diversity"],
    "multi_basin_exploration": ["nbc_ratio", "dispersion"],
    "healthy_progress": ["success_rate", "stagnation"],
}


def rule_label(card: EvidenceCard) -> str:
    for label in ["premature_convergence", "basin_stagnation", "multi_basin_exploration",
                  "slow_progress", "healthy_progress"]:
        if _cond(label, card.levels, card.values):
            return label
    return "slow_progress"


class RuleAdvisor(BaseAdvisor):
    source = "rule"

    def __init__(self, actions: Sequence[str], domain_share: float = 0.3):
        super().__init__(actions)
        self.domain = [a for a in self.actions if a not in _RULE_Q["slow_progress"]]
        self.domain_share = domain_share if self.domain else 0.0

    def advise(self, card: EvidenceCard, context: Dict) -> Advice:
        label = rule_label(card)
        base = _RULE_Q[label]
        q = np.array([base.get(a, 0.0) * (1 - self.domain_share) for a in self.actions])
        for i, a in enumerate(self.actions):
            if a in self.domain:
                q[i] = self.domain_share / len(self.domain)
        q = q / q.sum()
        ind, d, h = _RULE_PRED[label]
        return Advice(label, list(_RULE_EVIDENCE[label]), q,
                      dict(indicator=ind, direction=d, horizon=h), source=self.source)


class RandomAdvisor(BaseAdvisor):
    source = "random"

    def __init__(self, actions: Sequence[str], rng: np.random.Generator):
        super().__init__(actions)
        self.rng = rng

    def advise(self, card: EvidenceCard, context: Dict) -> Advice:
        consistent = [l for l in LABELS if _cond(l, card.levels, card.values)] or ["slow_progress"]
        label = str(self.rng.choice(consistent))
        q = self.rng.dirichlet(np.ones(self.K))
        pred = dict(indicator=str(self.rng.choice(PREDICTION_INDICATORS)),
                    direction=str(self.rng.choice(PREDICTION_DIRECTIONS)),
                    horizon=int(self.rng.integers(1, 6)))
        return Advice(label, list(_RULE_EVIDENCE[label]), q, pred, source=self.source)


def mock_llm_response(actions: Sequence[str]):
    """Deterministic offline stand-in for the LLM used by tests and smoke runs.

    It reads the levels from the prompt and answers like the rule table with a
    small bias toward domain actions, so it exercises the full parsing,
    verification and fusion path without any network access.
    """
    actions = list(actions)

    def fn(system: str, user: str) -> str:
        levels = dict(re.findall(r"- (\w+) = [^()]*\((low|medium|high)\)", user))
        values = {k: float(v) for k, v in re.findall(r"- (\w+) = ([-+0-9.eE]+)", user)}

        class _C:  # minimal card-like object for the rule label
            pass
        c = _C()
        c.levels = {k: levels.get(k, "medium") for k in CUTPOINTS}
        c.values = {k: values.get(k, 0.0) for k in CUTPOINTS}
        label = rule_label(c)
        adv = RuleAdvisor(actions).advise(c, {})
        return json.dumps(dict(label=label, evidence=adv.evidence,
                               advice={a: float(p) for a, p in zip(actions, adv.q)},
                               prediction=adv.prediction, rationale="mock"))
    return fn
