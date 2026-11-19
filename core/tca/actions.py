"""Macro-strategy action space shared by the policy, advisors and executor."""

GENERIC_ACTIONS = ["explore", "exploit", "diversify", "intensify", "restart"]

# Executor settings applied while a macro-strategy is active.  The values are
# the presets of the original SLIM-SACCCA controller (core/integration.py) so
# that the executor behaviour per macro-strategy is unchanged.
MACRO_PRESETS = {
    "explore":   dict(coop_w=0.3, comp_w=0.7, elim=1.2, F_bias=0.15, CR_bias=-0.10, reinit=0.0),
    "exploit":   dict(coop_w=0.7, comp_w=0.3, elim=0.8, F_bias=-0.10, CR_bias=0.15, reinit=0.0),
    "diversify": dict(coop_w=0.3, comp_w=0.5, elim=1.8, F_bias=0.20, CR_bias=-0.15, reinit=0.3),
    "intensify": dict(coop_w=0.8, comp_w=0.2, elim=0.6, F_bias=-0.15, CR_bias=0.20, reinit=0.0),
    "restart":   dict(coop_w=0.5, comp_w=0.5, elim=1.0, F_bias=0.00, CR_bias=0.00, reinit=0.5),
}

# Executor setting used while a domain operator is the active action: the
# operator is applied to the elite solutions and the executor runs in a
# neutral, mildly exploitative mode.
DOMAIN_PRESET = dict(coop_w=0.6, comp_w=0.4, elim=1.0, F_bias=0.0, CR_bias=0.05, reinit=0.0)
