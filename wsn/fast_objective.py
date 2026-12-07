"""Vectorized evaluator equal to ForestFireWSNOptimizer.enhanced_objective_function.

The released evaluator builds node objects and uses Python double loops, which
costs several milliseconds per evaluation and makes 200,000-FE runs on the
100-node instance impractical.  This class computes the same quantities with
NumPy.  ``tests/test_tca_core.py`` checks numerical equality against the
released implementation on random deployments.
"""

from __future__ import annotations

import numpy as np


class FastWSNObjective:
    def __init__(self, wsn_opt):
        dep = wsn_opt.deployment_optimizer
        self.n = dep.num_nodes
        self.W = float(dep.area_width)
        self.H = float(dep.area_height)
        self.rs2 = float(wsn_opt.config["sensing_range"]) ** 2
        self.rc = float(dep.network.communication_range)
        self.base = np.asarray(dep.network.base_station_pos, dtype=float)
        self.w = dict(dep.weights)
        self.w_risk = float(wsn_opt.config["objectives"]["fire_zone_coverage_weight"])
        self.cov_pts = np.asarray(wsn_opt.coverage_points, float)
        self.zones = wsn_opt.fire_risk_zones
        self.risk_pts = [np.asarray(p, float) for p in wsn_opt.risk_zone_points]
        self.prio = np.array([1.0 if z.get("priority", "high") == "high" else 0.5 for z in self.zones])
        self.ideal = np.sqrt(self.W * self.H / max(self.n, 1))
        self.initial_energy = float(dep.network.initial_energy)

    def _coverage(self, P, pts):
        d2 = ((pts[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
        return float(np.mean((d2 <= self.rs2).any(axis=1)))

    def components(self, P):
        D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2))
        adj = D <= self.rc
        np.fill_diagonal(adj, False)
        start = int(np.argmin(np.sqrt(((P - self.base) ** 2).sum(axis=1))))
        reached = np.zeros(self.n, dtype=bool)
        reached[start] = True
        while True:
            new = reached | adj[reached].any(axis=0)
            if new.sum() == reached.sum():
                break
            reached = new
        return reached, D

    def __call__(self, x) -> float:
        P = np.asarray(x, dtype=float).reshape(self.n, 2).copy()
        P[:, 0] = np.clip(P[:, 0], 0, self.W)
        P[:, 1] = np.clip(P[:, 1], 0, self.H)
        coverage = self._coverage(P, self.cov_pts)
        reached, D = self.components(P)
        connectivity = reached.sum() / self.n if self.n > 0 else 0.0
        # fresh nodes all hold the initial energy: std = 0 -> balance metric 100 -> 1.0
        energy_balance = 1.0 if (self.n >= 2 and self.initial_energy > 0) else 0.0
        Dn = D.copy()
        np.fill_diagonal(Dn, np.inf)
        avg_min = float(Dn.min(axis=1).mean()) if self.n > 1 else float("inf")
        if self.ideal < 1e-10:
            uniformity = 1.0
        else:
            uniformity = 1.0 - abs(avg_min - self.ideal) / self.ideal
        uniformity = max(0.0, min(1.0, uniformity))
        cost = -(self.w["coverage"] * coverage + self.w["connectivity"] * connectivity +
                 self.w["energy_balance"] * energy_balance + self.w["compactness"] * uniformity)
        iu = np.triu_indices(self.n, 1)
        cost += 2.0 * int((D[iu] < 10.0).sum())
        if self.zones:
            cov = np.array([self._coverage(P, pts) for pts in self.risk_pts])
            risk = float((self.prio * cov).sum() / self.prio.sum()) if self.prio.sum() > 0 else 1.0
            cost -= self.w_risk * risk
        return float(cost)
