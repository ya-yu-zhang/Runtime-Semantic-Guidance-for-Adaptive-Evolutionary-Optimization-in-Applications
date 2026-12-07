"""Trust-calibrated advising (TCA) for SLIM-SACCCA.

The package implements the v2 manuscript design:

* :mod:`evidence`  -- zero-FE evidence card and numerical policy state
* :mod:`verifier`  -- evidence-consistency checks and prediction scoring
* :mod:`fusion`    -- EXP4 aggregation of policy, advisor and uniform experts
* :mod:`query`     -- budget-paced query rule and within-run advice memory
* :mod:`advisors`  -- LLM, rule-based, random and corrupted advisors
* :mod:`llm_client`-- OpenRouter client with response memoization and call logs
* :mod:`domain_ops`-- problem cards and domain operators for UAV and WSN
* :mod:`policy`    -- macro-strategy policy network and PPO training utilities
* :mod:`optimizer` -- the decision loop around the SACCCA executor
"""

from .actions import GENERIC_ACTIONS, MACRO_PRESETS
from .evidence import EvidenceCard, EvidenceTracker
from .verifier import Advice, DiagnosisVerifier, PredictionLedger, LABELS
from .fusion import EXP4Fusion
from .query import BudgetPacedQuery, AdviceMemory, make_query_rule
from .optimizer import TCAOptimizer, TCAConfig

__all__ = [
    "GENERIC_ACTIONS", "MACRO_PRESETS",
    "EvidenceCard", "EvidenceTracker",
    "Advice", "DiagnosisVerifier", "PredictionLedger", "LABELS",
    "EXP4Fusion",
    "BudgetPacedQuery", "AdviceMemory", "make_query_rule",
    "TCAOptimizer", "TCAConfig",
]
