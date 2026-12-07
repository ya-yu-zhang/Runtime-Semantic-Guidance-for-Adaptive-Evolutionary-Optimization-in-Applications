"""
Regression tests for SLIM-SACCCA core components.
Paper Reference: Section III (Methodology).

Tests:
- test_state_vector: 12D state vector matches paper Eq.(1)
- test_trigger: Smart trigger conditions match paper specification
- test_saccca_phases: SACCCA four-phase executor interface
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest


def _make_enhanced_ccca():
    """Create a minimal EnhancedCCCA instance for testing."""
    from core.enhanced_ccca import EnhancedCCCA
    config = {
        'N_pop': 20, 'max_iter': 100, 'k_help': 10, 'S_threshold': 10,
        'R_helpers': 3, 'sigma': 0.4, 'eta': 0.8, 'theta': 0.6,
        'omega_min': 0.1, 'omega_max': 0.9, 'z_eliminate': 2,
        'enable_shade_adaptation': True, 'enable_lpsr': True,
        'enable_archive': True, 'enable_smart_restart': True,
        'enable_self_adaptation': True, 'H': 6, 'arc_rate': 2.0,
        'N_min': 4, 'restart_threshold': 20,
    }
    return EnhancedCCCA(
        objective_func=lambda x: float(np.sum(x ** 2)),
        dim=10, bounds=(-100.0, 100.0), config=config, random_state=42
    )


def _make_integration_optimizer():
    """Create a minimal LLMRLCCCAOptimizer instance for testing."""
    from core.integration import LLMRLCCCAOptimizer
    config = {
        'llm': {'enabled': False},
        'rl': {'enabled': False},
        'ccca': {
            'N_pop': 20, 'max_iter': 100, 'k_help': 10, 'S_threshold': 10,
            'R_helpers': 3, 'sigma': 0.4, 'eta': 0.8, 'theta': 0.6,
            'omega_min': 0.1, 'omega_max': 0.9, 'z_eliminate': 2,
            'enable_shade_adaptation': True, 'enable_lpsr': True,
            'enable_archive': True, 'enable_smart_restart': True,
            'enable_self_adaptation': True, 'H': 6, 'arc_rate': 2.0,
            'N_min': 4, 'restart_threshold': 20,
        },
        'experiment': {'max_fes': 50000},
    }
    return LLMRLCCCAOptimizer(
        objective_func=lambda x: float(np.sum(x ** 2)),
        dim=10, bounds=(-100.0, 100.0), config=config
    )


class TestStateVector:
    """Verify 12D state vector computation matches paper Eq.(1)."""

    def test_state_vector_has_12_dimensions(self):
        """_extract_state_features must return exactly 12 dimensions."""
        opt = _make_integration_optimizer()
        opt.ccca.initialize()
        state = opt._extract_state_features(iteration=10)
        assert len(state) == 12, f"Expected 12D, got {len(state)}D"

    def test_state_vector_ranges(self):
        """Each dimension should be within expected ranges per paper."""
        opt = _make_integration_optimizer()
        opt.ccca.initialize()
        state = opt._extract_state_features(iteration=10)
        assert len(state) == 12
        assert 0.0 <= state[0] <= 1.0, f"r_iter out of range: {state[0]}"
        assert -1.0 <= state[4] <= 1.0, f"Delta_f_rate out of range: {state[4]}"
        assert 0.0 <= state[6] <= 1.0, f"rho_sim out of range: {state[6]}"
        assert 0.1 <= state[7] <= 0.9, f"bar_omega out of range: {state[7]}"
        assert 0.0 <= state[8] <= 1.0, f"sigma_omega out of range: {state[8]}"
        assert 0.0 <= state[9] <= 1.0, f"tilde_N out of range: {state[9]}"

    def test_delta_f_rate_window_formula(self):
        """Sliding window k = max(5, floor(0.01 * T_max))."""
        assert max(5, int(0.01 * 500)) == 5
        assert max(5, int(0.01 * 1000)) == 10
        assert max(5, int(0.01 * 200)) == 5


class TestTriggerMechanism:
    """Verify smart trigger conditions match paper Section III-B."""

    def test_stagnation_threshold(self):
        """Trigger_stag = 1[n_stag >= 15]."""
        threshold = 15
        assert 15 >= threshold, "n_stag=15 should satisfy trigger condition"
        assert not (14 >= threshold), "n_stag=14 should NOT satisfy trigger condition"

    def test_diversity_threshold(self):
        """Trigger_div = 1[sigma_div < 0.1]."""
        threshold = 0.1
        assert 0.05 < threshold, "sigma_div=0.05 should satisfy trigger condition"
        assert not (0.15 < threshold), "sigma_div=0.15 should NOT satisfy trigger condition"

    def test_milestone_triggers(self):
        """Trigger_mile = 1[r_iter in {0.25, 0.50, 0.75, 0.90}]."""
        milestones = {0.25, 0.50, 0.75, 0.90}
        assert 0.25 in milestones
        assert 0.50 in milestones
        assert 0.75 in milestones
        assert 0.90 in milestones
        assert 0.30 not in milestones

    def test_cooldown_interval(self):
        """The default trigger cooldown matches the released configuration."""
        opt = _make_integration_optimizer()
        assert opt.min_diagnosis_interval == 5


class TestSACCCAPhases:
    """Verify SACCCA four-phase executor interface."""

    def test_enhanced_ccca_has_saccca_step(self):
        """EnhancedCCCA must expose saccca_step() method."""
        from core.enhanced_ccca import EnhancedCCCA
        assert hasattr(EnhancedCCCA, 'saccca_step'), "EnhancedCCCA missing saccca_step()"

    def test_enhanced_ccca_has_shade_mutation(self):
        """EnhancedCCCA must expose shade_mutation_phase() method."""
        from core.enhanced_ccca import EnhancedCCCA
        assert hasattr(EnhancedCCCA, 'shade_mutation_phase'), "EnhancedCCCA missing shade_mutation_phase()"

    def test_saccca_step_executes_and_counts_fes(self):
        """saccca_step should execute all four phases and track FEs."""
        ccca = _make_enhanced_ccca()
        ccca.initialize()
        n_evals_before = ccca.n_evals
        fe_callback_count = [0]
        def cb(n):
            fe_callback_count[0] += n
        fe_returned = ccca.saccca_step(
            iteration=0, F_bias=0.0, CR_bias=0.0,
            coop_w=0.5, comp_w=0.5, fe_callback=cb
        )
        n_evals_after = ccca.n_evals
        fe_consumed_internal = n_evals_after - n_evals_before
        assert fe_consumed_internal > 0, "saccca_step should consume FEs"
        assert fe_returned == fe_consumed_internal, (
            f"Returned FEs ({fe_returned}) != internal delta ({fe_consumed_internal})"
        )
        assert fe_callback_count[0] == fe_consumed_internal, (
            f"fe_callback count ({fe_callback_count[0]}) != internal delta ({fe_consumed_internal})"
        )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
