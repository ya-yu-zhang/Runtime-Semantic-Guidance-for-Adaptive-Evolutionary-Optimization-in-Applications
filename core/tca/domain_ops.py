"""Problem cards and domain operators for the application problems.

Each operator maps a solution vector to a modified copy (no evaluation here;
the optimizer evaluates and counts the FE).  Operators are deterministic given
the RNG, keep solutions inside the bounds, and are available to every control
arm, so their presence alone cannot explain differences between advisors.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

DomainOp = Callable[[np.ndarray, np.random.Generator], np.ndarray]


# ---------------------------------------------------------------------- UAV
class UAVDomain:
    names = ["uav_rebalance", "uav_route_2opt", "uav_priority_first"]
    descriptions = {
        "uav_rebalance": "move one task from the vehicle with the longest route to the vehicle with the shortest route",
        "uav_route_2opt": "apply the best 2-opt reversal to the longest vehicle route",
        "uav_priority_first": "reorder one vehicle's route so that higher-priority tasks are visited first",
    }

    def __init__(self, problem):
        self.p = problem
        self.m = problem.num_uavs
        self.n = problem.num_targets
        if hasattr(problem, "tpos"):                       # uav.tca_problem.TCAUAVProblem
            self.uav_pos = np.asarray(problem.uav_pos, float)
            self.base = np.asarray(problem.base, float)
            self.tpos = np.asarray(problem.tpos, float)
            self.tprio = np.asarray(problem.tprio)
        else:                                               # released UAVTaskAssignmentProblem
            self.uav_pos = np.array([u.position for u in problem.swarm.uavs], dtype=float)
            self.base = np.asarray(problem.swarm.base_position, dtype=float)
            self.tpos = np.array([problem.environment.get_target_by_id(t).position for t in range(self.n)],
                                 dtype=float)
            self.tprio = np.array([problem.environment.get_target_by_id(t).priority.value for t in range(self.n)])

    def problem_card(self) -> str:
        R = getattr(self.p, "R", None)
        return (
            f"Multi-UAV task assignment for civilian emergency monitoring.\n"
            f"{self.m} UAVs start and end at a base in the centre of a {self.p.area:.0f} m x {self.p.area:.0f} m area "
            f"and must visit all {self.n} task points.\n"
            f"Each UAV can fly at most {R:.0f} m per sortie (range limit).\n"
            f"Decision variables (dimension {2 * self.n}, each in [0, 1]): the first {self.n} values assign each task\n"
            f"to a UAV, the last {self.n} values order the tasks within each UAV's route.\n"
            "Minimized cost = 0.35 total flown distance + 0.25 longest route (makespan)\n"
            "+ 0.40 priority-weighted arrival distance (critical tasks should be reached early; weights 1, 2, 4, 8\n"
            "for priority low, medium, high, critical) + 10 x total range overrun; all terms are divided by the range.\n"
            "Any range overrun dominates the cost."
        )

    def solution_summary(self, x) -> List[str]:
        c = self.p.components(x)
        L, arr = c["lengths"], c["arrival"]
        routes = self._routes(x)
        crit = np.nonzero(self.tprio == 4)[0]
        late = [t for t in crit if arr[t] > 0.5 * self.p.R]
        loads = [len(r) for r in routes.values()]
        return [
            f"- route lengths: max {L.max():.0f} m, min {L.min():.0f} m, mean {L.mean():.0f} m (range limit {self.p.R:.0f} m)",
            f"- UAVs over the range limit: {c['n_over']} (total overrun {c['overrun']:.0f} m)",
            f"- tasks per UAV: min {min(loads)}, max {max(loads)}",
            f"- critical tasks reached after half the range has been flown: {len(late)} of {len(crit)}",
            f"- priority-weighted mean arrival distance: {c['latency']:.0f} m",
        ]

    def _routes(self, x):
        return self.p.decode_solution(x)

    def _route_len(self, u: int, route: List[int]) -> float:
        pts = [self.uav_pos[u]] + [self.tpos[t] for t in route] + [self.base]
        return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))

    def rebalance(self, x, rng):
        x = x.copy()
        routes = self._routes(x)
        lens = {u: self._route_len(u, r) for u, r in routes.items()}
        heavy = max(lens, key=lens.get)
        light = min(lens, key=lens.get)
        if heavy == light or not routes[heavy]:
            return x
        # move the task of the heavy route that is closest to the light vehicle
        anchor = self.tpos[routes[light][-1]] if routes[light] else self.uav_pos[light]
        t = min(routes[heavy], key=lambda k: np.linalg.norm(self.tpos[k] - anchor))
        x[t] = (light + 0.5) / self.m
        x[self.n + t] = min(1.0, max(0.0, max([x[self.n + k] for k in routes[light]], default=0.5) + 1e-3))
        return x

    def route_2opt(self, x, rng):
        x = x.copy()
        routes = self._routes(x)
        u = max(routes, key=lambda k: self._route_len(k, routes[k]))
        r = routes[u]
        if len(r) < 4:
            return x
        best, best_len = r, self._route_len(u, r)
        for i in range(len(r) - 1):
            for j in range(i + 2, len(r) + 1):
                cand = r[:i] + r[i:j][::-1] + r[j:]
                L = self._route_len(u, cand)
                if L < best_len - 1e-9:
                    best, best_len = cand, L
        keys = sorted(x[self.n + k] for k in r)
        for k, key in zip(best, keys):
            x[self.n + k] = key
        return x

    def priority_first(self, x, rng):
        x = x.copy()
        routes = self._routes(x)
        cand = [u for u, r in routes.items() if len(r) >= 2]
        if not cand:
            return x
        u = cand[int(rng.integers(len(cand)))]
        r = routes[u]
        new = sorted(r, key=lambda k: -self.tprio[k])          # stable sort keeps order within a priority
        keys = sorted(x[self.n + k] for k in r)
        for k, key in zip(new, keys):
            x[self.n + k] = key
        return x

    def operators(self) -> Dict[str, DomainOp]:
        return {"uav_rebalance": self.rebalance, "uav_route_2opt": self.route_2opt,
                "uav_priority_first": self.priority_first}


# ---------------------------------------------------------------------- WSN
class WSNDomain:
    names = ["wsn_fill_gap", "wsn_cover_risk", "wsn_reconnect", "wsn_separate"]
    descriptions = {
        "wsn_cover_risk": "move the sensor with the least unique coverage into the largest uncovered high-risk area",
        "wsn_reconnect": "move sensors that are disconnected from the base-station component toward that component",
        "wsn_separate": "push apart sensor pairs that are closer than the interference distance",
        "wsn_fill_gap": "move the sensor with the least unique coverage into the largest uncovered part of the area",
    }

    def __init__(self, wsn_opt):
        self.w = wsn_opt
        self.n = wsn_opt.deployment_optimizer.num_nodes
        self.W = float(wsn_opt.forest_area["width"])
        self.H = float(wsn_opt.forest_area["height"])
        self.rs = float(wsn_opt.config["sensing_range"])
        self.rc = float(wsn_opt.config["communication_range"])
        self.base = np.asarray(wsn_opt.deployment_optimizer.network.base_station_pos, dtype=float)
        self.risk = np.vstack(wsn_opt.risk_zone_points) if wsn_opt.risk_zone_points else np.zeros((0, 2))
        self.area_pts = wsn_opt.coverage_points
        self.min_dist = 10.0

    def problem_card(self) -> str:
        zones = "; ".join(f"centre ({z['x']}, {z['y']}) radius {z['radius']} m"
                          for z in self.w.fire_risk_zones)
        return (
            f"Wireless sensor network deployment for forest-fire monitoring in a {self.W:.0f} m x {self.H:.0f} m area.\n"
            f"Decision variables (dimension {2 * self.n}): x and y coordinates of {self.n} sensors.\n"
            f"Effective sensing range {self.rs:.0f} m, communication range {self.rc:.0f} m; base station at "
            f"({self.base[0]:.0f}, {self.base[1]:.0f}).\n"
            f"High-risk fire zones: {zones}.\n"
            "Minimized score = -(10 area coverage + 15 connectivity to the base station + 3 energy balance\n"
            "+ 5 spatial uniformity + 25 high-risk-zone coverage) + 2 per sensor pair closer than 10 m.\n"
            "Each benefit lies in [0, 1], so the best possible score is -58."
        )

    def _xy(self, x):
        return np.asarray(x, float).reshape(self.n, 2).copy()

    def _clip(self, P):
        P[:, 0] = np.clip(P[:, 0], 0, self.W)
        P[:, 1] = np.clip(P[:, 1], 0, self.H)
        return P

    def cover_risk(self, x, rng):
        P = self._xy(x)
        if len(self.risk) == 0:
            return x.copy()
        d_risk = np.linalg.norm(self.risk[:, None, :] - P[None, :, :], axis=2)
        covered = d_risk <= self.rs
        unc = self.risk[~covered.any(axis=1)]
        if len(unc) == 0:
            return x.copy()
        d_area = np.linalg.norm(self.area_pts[:, None, :] - P[None, :, :], axis=2) <= self.rs
        allcov = np.vstack([covered, d_area])
        count = allcov.sum(axis=1)
        unique = (allcov & (count[:, None] == 1)).sum(axis=0)
        i = int(np.argmin(unique))
        # target: uncovered risk point with most uncovered neighbours within the sensing range
        dd = np.linalg.norm(unc[:, None, :] - unc[None, :, :], axis=2) <= self.rs
        target = unc[int(np.argmax(dd.sum(axis=1)))]
        P[i] = target + rng.normal(0, 0.1 * self.rs, 2)
        return self._clip(P).ravel()

    def _component(self, P):
        adj = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) <= self.rc
        start = int(np.argmin(np.linalg.norm(P - self.base, axis=1)))
        seen, stack = {start}, [start]
        while stack:
            i = stack.pop()
            for j in np.nonzero(adj[i])[0]:
                if j not in seen:
                    seen.add(int(j))
                    stack.append(int(j))
        return seen

    def reconnect(self, x, rng):
        P = self._xy(x)
        comp = self._component(P)
        out = [i for i in range(self.n) if i not in comp]
        if not out:
            return x.copy()
        inside = np.array(sorted(comp))
        for i in out:
            d = np.linalg.norm(P[inside] - P[i], axis=1)
            j = inside[int(np.argmin(d))]
            vec = P[i] - P[j]
            norm = np.linalg.norm(vec)
            if norm > 1e-9:
                P[i] = P[j] + vec / norm * 0.9 * self.rc
        return self._clip(P).ravel()

    def separate(self, x, rng):
        P = self._xy(x)
        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
        np.fill_diagonal(D, np.inf)
        pairs = np.argwhere(np.triu(D < self.min_dist))
        for i, j in pairs:
            ang = rng.uniform(0, 2 * np.pi)
            P[j] = P[i] + 1.5 * self.min_dist * np.array([np.cos(ang), np.sin(ang)])
        return self._clip(P).ravel()

    def _move_least_useful_to(self, P, targets, rng):
        """Move the sensor with the least unique coverage to the densest uncovered target cluster."""
        if len(targets) == 0:
            return P
        allcov = np.linalg.norm(self.area_pts[:, None, :] - P[None, :, :], axis=2) <= self.rs
        if len(self.risk):
            allcov = np.vstack([np.linalg.norm(self.risk[:, None, :] - P[None, :, :], axis=2) <= self.rs, allcov])
        count = allcov.sum(axis=1)
        unique = (allcov & (count[:, None] == 1)).sum(axis=0)
        i = int(np.argmin(unique))
        dd = np.linalg.norm(targets[:, None, :] - targets[None, :, :], axis=2) <= self.rs
        P[i] = targets[int(np.argmax(dd.sum(axis=1)))] + rng.normal(0, 0.1 * self.rs, 2)
        return P

    def fill_gap(self, x, rng):
        P = self._xy(x)
        cov = (np.linalg.norm(self.area_pts[:, None, :] - P[None, :, :], axis=2) <= self.rs).any(axis=1)
        unc = self.area_pts[~cov]
        if len(unc) == 0:
            return x.copy()
        return self._clip(self._move_least_useful_to(P, unc, rng)).ravel()

    def solution_summary(self, x) -> List[str]:
        P = self._clip(self._xy(x))
        cov = (np.linalg.norm(self.area_pts[:, None, :] - P[None, :, :], axis=2) <= self.rs).any(axis=1).mean()
        disc = self.n - len(self._component(P))
        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
        close = int((D[np.triu_indices(self.n, 1)] < self.min_dist).sum())
        lines = [f"- area coverage: {cov:.2f} (upper bound about {min(1.0, self.n * np.pi * self.rs ** 2 / (self.W * self.H)):.2f} "
                 f"for {self.n} sensors without overlap)",
                 f"- sensors disconnected from the base-station component: {disc}",
                 f"- sensor pairs closer than {self.min_dist:.0f} m: {close}"]
        if len(self.risk):
            rc = (np.linalg.norm(self.risk[:, None, :] - P[None, :, :], axis=2) <= self.rs).any(axis=1).mean()
            lines.insert(1, f"- high-risk zone coverage: {rc:.2f}")
        return lines

    def operators(self) -> Dict[str, DomainOp]:
        return {"wsn_fill_gap": self.fill_gap, "wsn_cover_risk": self.cover_risk, "wsn_reconnect": self.reconnect,
                "wsn_separate": self.separate}


def anonymized_card(dim: int, lb, ub) -> str:
    return (f"Black-box minimization problem with {dim} continuous decision variables "
            f"in [{np.min(lb):g}, {np.max(ub):g}]. No further information is available.")


ANON_OP_NAMES = ["op1", "op2", "op3", "op4"]
ANON_OP_DESCRIPTION = "problem-specific operator (no description available)"


# ------------------------------------------------------------ numeric summary features
# Numeric counterparts of solution_summary(), normalized to comparable scales; used as
# inputs of the learned advice-value model.  They decompose an already-evaluated solution.
def _uav_summary_features(self, x) -> Dict[str, float]:
    c = self.p.components(x)
    L, arr, R = c["lengths"], c["arrival"], float(self.p.R)
    crit = np.nonzero(self.tprio == 4)[0]
    late = float(np.mean(arr[crit] > 0.5 * R)) if len(crit) else 0.0
    return dict(over_frac=c["n_over"] / self.m, overrun_rel=c["overrun"] / (self.m * R),
                makespan_rel=float(L.max() / R), imbalance_rel=float((L.max() - L.min()) / R),
                late_critical=late, latency_rel=c["latency"] / R)


def _wsn_summary_features(self, x) -> Dict[str, float]:
    P = self._clip(self._xy(x))
    cov = float((np.linalg.norm(self.area_pts[:, None, :] - P[None, :, :], axis=2) <= self.rs).any(axis=1).mean())
    ub = min(1.0, self.n * np.pi * self.rs ** 2 / (self.W * self.H))
    rc = float((np.linalg.norm(self.risk[:, None, :] - P[None, :, :], axis=2) <= self.rs).any(axis=1).mean()) \
        if len(self.risk) else 1.0
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    close = int((D[np.triu_indices(self.n, 1)] < self.min_dist).sum())
    return dict(coverage_rel=cov / ub, risk_coverage=rc, disconnected_frac=(self.n - len(self._component(P))) / self.n,
                close_frac=close / self.n)


UAVDomain.summary_features = _uav_summary_features
WSNDomain.summary_features = _wsn_summary_features
