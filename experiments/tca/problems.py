"""Problem factory for the TCA experiments.

Problem specifications are strings so that they can be listed in YAML configs:

* ``cec2022:f6:d20``          CEC 2022 F6 at D=20
* ``cec2020:f5:d20``          CEC 2020 F5 at D=20
* ``train:rastrigin:d10:i3``  training instance 3 (random shift + rotation)
* ``uav:medium``              multi-UAV task assignment, fixed instance
* ``wsn:large``               forest-fire WSN deployment, fixed instance
* ``uav:medium:dev1``         development variant (other instance seed), never used for testing
* ``uav:medium:test1``        fresh test instance (v2 test set, seeds 9000+ / 9500+), never used for development

Application and training instances are generated from fixed instance seeds,
independent of the run seed, so every algorithm sees the same instance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

UAV_SCALES = {"small": (5, 20), "medium": (8, 50), "large": (15, 100)}
WSN_SCALES = {"small": 30, "medium": 60, "large": 100}
UAV_INSTANCE_SEED = {"small": 1101, "medium": 1102, "large": 1103}
WSN_SAMPLING_SEED = 42
WSN_ZONES = [{"x": 200, "y": 200, "radius": 120, "priority": "high"},
             {"x": 800, "y": 800, "radius": 100, "priority": "high"}]

TRAIN_FUNCTIONS = ["sphere", "elliptic", "rosenbrock", "rastrigin", "schwefel",
                   "griewank", "ackley", "weierstrass"]

# CEC 2022 function classes used for diagnosis-label agreement (E6)
CEC2022_CLASS = {1: "unimodal", 2: "basic", 3: "basic", 4: "basic", 5: "basic",
                 6: "hybrid", 7: "hybrid", 8: "hybrid",
                 9: "composition", 10: "composition", 11: "composition", 12: "composition"}
CEC2020_CLASS = {1: "unimodal", 2: "basic", 3: "basic", 4: "basic", 5: "hybrid",
                 6: "hybrid", 7: "hybrid", 8: "composition", 9: "composition", 10: "composition"}


@dataclass
class ProblemInstance:
    spec: str
    objective: Callable
    dim: int
    bounds: tuple
    domain: Optional[object] = None          # UAVDomain / WSNDomain
    problem_text: Optional[str] = None       # problem card (None for black-box problems)
    family: str = ""
    fclass: str = ""


class ShiftedRotated:
    def __init__(self, base, dim: int, seed: int):
        rng = np.random.default_rng(seed)
        lb, ub = base.bounds if hasattr(base, "bounds") else base.get_bounds()
        self.base = base
        self.bounds = (float(lb), float(ub))
        self.shift = rng.uniform(0.6 * lb, 0.6 * ub, dim)
        q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
        self.R = q * np.sign(np.diag(r))

    def __call__(self, x):
        z = self.R @ (np.asarray(x, float) - self.shift)
        lb, ub = self.bounds
        return float(self.base(np.clip(z, lb, ub)))


def _with_global_seed(seed: int, fn):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return fn()
    finally:
        np.random.set_state(state)


def make_problem(spec: str) -> ProblemInstance:
    parts = spec.split(":")
    kind = parts[0]
    if kind.startswith("cec"):
        from utils.benchmark_functions import get_function
        fn = int(parts[1].lstrip("f"))
        dim = int(parts[2].lstrip("d"))
        f = get_function(f"{kind}_f{fn}", dim)
        cls = (CEC2022_CLASS if kind == "cec2022" else CEC2020_CLASS)[fn]
        return ProblemInstance(spec, f, dim, f.bounds, family=kind, fclass=cls)
    if kind == "train":
        from utils.benchmark_functions import get_function
        name, dim, inst = parts[1], int(parts[2].lstrip("d")), int(parts[3].lstrip("i"))
        base = get_function(name, dim)
        seed = 5000 + 97 * TRAIN_FUNCTIONS.index(name) + 13 * dim + inst
        f = ShiftedRotated(base, dim, seed)
        return ProblemInstance(spec, f, dim, f.bounds, family="train", fclass=name)
    if kind == "uav":
        # feasible, priority-aware variant (see uav/tca_problem.py); the instance generator
        # and the solution encoding are those of the released UAV problem
        from uav.tca_problem import TCAUAVProblem
        from core.tca.domain_ops import UAVDomain
        scale = parts[1]
        m, n = UAV_SCALES[scale]
        seed = UAV_INSTANCE_SEED[scale]
        if len(parts) > 2 and parts[2].startswith("dev"):   # development variant: different instance seed
            seed = 7000 + int(parts[2][3:]) * 10 + list(UAV_SCALES).index(scale)
        elif len(parts) > 2 and parts[2].startswith("test"):  # fresh test set (v2), fixed before any run
            seed = 9000 + int(parts[2][4:]) * 10 + list(UAV_SCALES).index(scale)
        prob = TCAUAVProblem(m, n, seed)
        dom = UAVDomain(prob)
        return ProblemInstance(spec, prob.evaluate, prob.dim, prob.bounds, dom, dom.problem_card(),
                               family="uav", fclass=scale)
    if kind == "wsn":
        import logging
        from wsn.wsn_optimizer import ForestFireWSNOptimizer
        from wsn.fast_objective import FastWSNObjective
        from core.tca.domain_ops import WSNDomain
        logging.getLogger("wsn.wsn_optimizer").setLevel(logging.WARNING)
        scale = parts[1]
        nodes = WSN_SCALES[scale]
        zones, sseed = WSN_ZONES, WSN_SAMPLING_SEED
        if len(parts) > 2:                       # dev / fresh-test variant: other risk zones and sampling seed
            k = int(parts[2][3:]) if parts[2].startswith("dev") else int(parts[2][4:])
            base = 7500 if parts[2].startswith("dev") else 9500
            zr = np.random.default_rng(base + k)
            zones = [{"x": int(zr.integers(150, 850)), "y": int(zr.integers(150, 850)),
                      "radius": int(zr.integers(80, 140)), "priority": "high"} for _ in range(2)]
            sseed = base + 100 + k
        cfg = {"num_nodes": nodes, "sensing_range": 50, "communication_range": 100,
               "sampling": {"seed": sseed, "coverage_points": 500, "risk_points_per_zone": 50}}
        area = {"width": 1000, "height": 1000, "terrain": "mountainous", "vegetation": "dense"}
        w = ForestFireWSNOptimizer(forest_area=area, fire_risk_zones=[dict(z) for z in zones], config=cfg)
        dom = WSNDomain(w)
        # FastWSNObjective is numerically identical to w.enhanced_objective_function
        return ProblemInstance(spec, FastWSNObjective(w), 2 * nodes, (0.0, 1000.0), dom,
                               dom.problem_card(), family="wsn", fclass=scale)
    raise ValueError(f"unknown problem spec {spec}")


# opfunu 1.0.1 returns values BELOW the documented optimum for these functions
# (found by experiments/tca/check_benchmarks.py with a jSO probe).  They are
# excluded from every named group until a verified implementation is used.
DEFECTIVE = {"cec2020:f2:d20", "cec2020:f5:d20", "cec2020:f8:d20",
             "cec2022:f10:d10", "cec2022:f7:d20", "cec2022:f10:d20"}


def expand(group: str) -> List[str]:
    """Named problem groups used by the configs (defective functions removed)."""
    return [p for p in _expand(group) if p not in DEFECTIVE]


def _expand(group: str) -> List[str]:
    if group == "cec2022_d10":
        return [f"cec2022:f{i}:d10" for i in range(1, 13)]
    if group == "cec2022_d20":
        return [f"cec2022:f{i}:d20" for i in range(1, 13)]
    if group == "cec2020_d20":
        return [f"cec2020:f{i}:d20" for i in range(1, 11)]
    if group == "apps":
        return [f"{k}:{s}" for k in ("uav", "wsn") for s in ("small", "medium", "large")]
    if group == "core":
        # CEC functions from the pre-stated screen in results/tca/cec_screen (non-LLM arms, 50k FEs):
        # keep those with >= 50% distinct final values over 15 runs (F1, F3, F5, F9 end on shared plateaus)
        return [f"cec2022:f{i}:d20" for i in (2, 4, 6, 8, 11, 12)] + \
               ["uav:medium", "uav:large", "wsn:medium", "wsn:large"]
    if group == "core_v2":
        # fresh test set fixed after the route-A test pilot on "core": same CEC functions (the gate was
        # never tuned on them), new application instances drawn from the same generators
        return [f"cec2022:f{i}:d20" for i in (2, 4, 6, 8, 11, 12)] +                [f"{k}:{s}:test{t}" for k in ("uav", "wsn") for s in ("medium", "large") for t in (1, 2, 3)]
    if group == "train_d10":
        return [f"train:{f}:d10:i{i}" for f in TRAIN_FUNCTIONS for i in range(3)]
    if group == "train_d20":
        return [f"train:{f}:d20:i{i}" for f in TRAIN_FUNCTIONS for i in range(3)]
    if group == "train_e0":
        return [f"train:{f}:d10:i0" for f in ("rosenbrock", "rastrigin", "schwefel", "griewank", "ackley", "weierstrass")]
    if group == "apps_dev":
        return [f"{k}:{s}:dev{i}" for k in ("uav", "wsn") for s in ("medium",) for i in (1, 2)]
    if group == "heldout":
        return [f"train:{f}:d20:i{i}" for f in TRAIN_FUNCTIONS for i in (7,)]
    return [group]
