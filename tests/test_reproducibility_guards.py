"""Regression tests for submission-critical reproducibility contracts."""

import os
from types import SimpleNamespace

import numpy as np

from baselines.de import DE
from core.integration import LLMRLCCCAOptimizer
from core.knowledge_graph_memory import EvolutionaryKnowledgeGraph
from core.rule_based_orchestrator import RuleBasedOrchestrator
from models.ma_dqn import MultiAgentDQN


def test_ma_dqn_agent_state_matches_declared_dimension():
    agent = MultiAgentDQN(num_agents=4, state_dim=12, action_dim=6, config={})
    population = np.arange(20, dtype=np.float32).reshape(4, 5)
    fitness = np.array([4.0, 2.0, 3.0, 1.0], dtype=np.float32)
    omega = np.full(4, 0.5, dtype=np.float32)

    state = agent.get_agent_state(0, population, fitness, omega)

    assert state.shape == (12,)
    assert np.isfinite(state).all()
    assert 0 <= agent.select_action(0, state, explore=False) < 6


def test_successful_knowledge_graph_trajectory_creates_pattern():
    kg = EvolutionaryKnowledgeGraph()
    kg.add_optimization_trajectory(
        {
            "state": {"phase": "exploration", "diversity": 0.4, "urgency": "normal", "stagnation": 0},
            "action": {"strategy": "exploration"},
            "outcome": {"fitness_improvement": 0.25},
            "context": {"problem": "synthetic"},
        }
    )

    assert len(kg.nodes["sakr"]) == 1
    assert len(kg.nodes["patterns"]) == 1


def test_rule_based_orchestrator_never_uses_ambient_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "ambient-test-key")

    orchestrator = RuleBasedOrchestrator({"enabled": True})

    assert orchestrator.use_api is False
    assert orchestrator.client is None


def test_baseline_evaluation_counter_is_fair():
    optimizer = DE(dim=3, bounds=(-1.0, 1.0), pop_size=5, max_iter=2)
    optimizer.optimize(lambda x: float(np.sum(x * x)))

    # Initialization plus one trial per individual per generation.
    assert optimizer.n_evals == 5 + 2 * 5


def test_integrated_optimizer_respects_global_fe_budget_with_rl():
    """RL-side evaluations must share the same hard cap as SACCCA."""
    config = {
        "llm": {"enabled": False},
        "rl": {
            "enabled": True,
            "ppo": {"hidden_size": 16, "learning_rate": 3e-4, "epochs": 1,
                     "clip_epsilon": 0.2, "gamma": 0.99},
            "actor_critic": {"hidden_size": 16, "actor_lr": 1e-4,
                              "critic_lr": 1e-3, "gamma": 0.99},
            "ma_dqn": {"state_dim": 12, "batch_size": 4, "replay_size": 32,
                       "target_update": 10},
        },
        "ccca": {
            "N_pop": 10, "max_iter": 6, "k_help": 3, "S_threshold": 3,
            "R_helpers": 2, "sigma": 0.4, "eta": 0.8, "theta": 0.6,
            "omega_min": 0.1, "omega_max": 0.9, "z_eliminate": 2,
            "enable_shade_adaptation": True, "enable_lpsr": True,
            "enable_archive": True, "enable_smart_restart": True,
            "enable_self_adaptation": True, "H": 4, "arc_rate": 1.4,
            "N_min": 4, "restart_threshold": 20,
        },
        "experiment": {"max_fes": 25, "random_seed": 42},
        "enable_knowledge_graph": False,
        "enable_distillation": False,
        "enable_landscape_analysis": False,
        "enable_transfer": False,
        "enable_prediction": False,
    }
    optimizer = LLMRLCCCAOptimizer(
        lambda x: float(np.sum(x * x)), 5, (-5.0, 5.0), config
    )
    optimizer.optimize(verbose=False)

    assert optimizer.fe_counter == 25
    # The integrated path also evaluates candidates for macro-actions and
    # the individual RL controller.  Those objective calls belong to the
    # global counter but not to EnhancedCCCA's local counter.
    assert 0 < optimizer.ccca.n_evals <= optimizer.fe_counter


def test_llm_request_budget_counts_failed_retries():
    """The hard cap must count HTTP attempts, not only successful responses."""
    from core.llm_orchestrator import LLMOrchestrator

    orchestrator = LLMOrchestrator({
        "enabled": False,
        "max_api_calls": 2,
        "max_retries": 3,
    })
    orchestrator.use_api = True
    orchestrator.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: (_ for _ in ()).throw(RuntimeError("synthetic failure"))
            )
        )
    )

    response = orchestrator._call_llm("test", stage="budget-test")
    stats = orchestrator.get_usage_statistics()

    assert response == ""
    assert stats["request_attempts"] == 2
    assert stats["successful_calls"] == 0
    assert stats["failed_attempts"] == 2
    assert stats["budget_remaining_attempts"] == 0


def test_ablation_flags_make_clsd_explicit():
    """Component-removal arms must not silently disable CLSD in the full arm."""
    from experiments.run_ablation_study import ABLATION_CONFIGS

    assert ABLATION_CONFIGS["Full"]["flags"]["distill"] is True
    assert ABLATION_CONFIGS["No-LLM"]["flags"]["distill"] is True
    assert ABLATION_CONFIGS["No-RL"]["flags"]["distill"] is True
    assert ABLATION_CONFIGS["No-KG"]["flags"]["distill"] is True
    assert ABLATION_CONFIGS["No-CLSD"]["flags"]["distill"] is False
    assert ABLATION_CONFIGS["Base-CCCA"]["flags"]["distill"] is False
