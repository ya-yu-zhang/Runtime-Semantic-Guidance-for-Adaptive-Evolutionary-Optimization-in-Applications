"""Feasible, priority-aware multi-UAV task assignment used by the TCA experiments.

The released ``UAVTaskAssignmentProblem`` is kept unchanged for the old results.  It has
three defects that make it unsuitable for studying problem-aware guidance:

* the base sits in a corner and the range is 1000 m while targets are on average 700-830 m
  away, so every solution violates the battery constraint and the objective is dominated
  by the overrun penalty;
* every target is always assigned, so the "priority" and "coverage" terms are constants;
* "workload balance" is 1 / (1 + std of route lengths in metres), effectively 0.

This class keeps the instance generator (target positions and priorities) and the
solution encoding, and defines:

* base at the centre of the area, all vehicles start and end there;
* range R = 1.2 x the longest route of a sweep heuristic, so feasible solutions exist
  but the constraint binds;
* cost = 0.35 total distance / (m R) + 0.25 makespan / R
         + 0.40 priority-weighted arrival latency / R
         + 10 * total range overrun / R,
  where latency = sum_i w_i * d_i / sum_i w_i with d_i the flown distance at which task i
  is reached and w = 1, 2, 4, 8 for priorities low ... critical.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

PRIORITY_WEIGHT = {1: 1.0, 2: 2.0, 3: 4.0, 4: 8.0}
W_DIST, W_MAKESPAN, W_LATENCY, W_OVERRUN = 0.35, 0.25, 0.40, 10.0


class TCAUAVProblem:
    def __init__(self, num_uavs: int, num_targets: int, instance_seed: int,
                 area: float = 1000.0, range_factor: float = 1.2):
        from uav.task_environment import TaskEnvironment
        state = np.random.get_state()
        np.random.seed(instance_seed)
        try:
            env = TaskEnvironment(area_size=(area, area), num_targets=num_targets, random_seed=instance_seed)
        finally:
            np.random.set_state(state)
        self.num_uavs = int(num_uavs)
        self.num_targets = int(num_targets)
        self.area = float(area)
        self.tpos = np.array([env.get_target_by_id(t).position[:2] for t in range(num_targets)], float)
        self.tprio = np.array([int(env.get_target_by_id(t).priority.value) for t in range(num_targets)])
        self.w = np.array([PRIORITY_WEIGHT[p] for p in self.tprio])
        self.base = np.array([area / 2, area / 2])
        self.uav_pos = np.tile(self.base, (self.num_uavs, 1))
        self.dim = 2 * self.num_targets
        self.bounds = (0.0, 1.0)
        self.R = range_factor * max(self.route_lengths(self.sweep_solution()))

    # ------------------------------------------------------------ encoding
    def decode_solution(self, x) -> Dict[int, List[int]]:
        x = np.asarray(x, float)
        a = (np.clip(x[:self.num_targets], 0, 1) * self.num_uavs).astype(int) % self.num_uavs
        order = np.lexsort((x[self.num_targets:], a))
        routes = {u: [] for u in range(self.num_uavs)}
        for t in order:
            routes[int(a[t])].append(int(t))
        return routes

    def _legs(self, x):
        """Vectorized route geometry: per-UAV length and per-task arrival distance."""
        x = np.asarray(x, float)
        n, m = self.num_targets, self.num_uavs
        a = (np.clip(x[:n], 0, 1) * m).astype(int) % m
        order = np.lexsort((x[n:], a))
        u = a[order]
        P = self.tpos[order]
        first = np.r_[True, u[1:] != u[:-1]]
        prev = np.where(first[:, None], self.base, np.r_[[self.base], P[:-1]])
        leg = np.linalg.norm(P - prev, axis=1)
        # cumulative flown distance within each route
        csum = np.cumsum(leg)
        start = np.maximum.accumulate(np.where(first, np.arange(n), 0))
        offset = np.r_[0.0, csum][start]
        arrival = csum - offset
        last = np.r_[u[1:] != u[:-1], True]
        lengths = np.zeros(m)
        np.add.at(lengths, u[last], arrival[last] + np.linalg.norm(P[last] - self.base, axis=1))
        arr = np.empty(n)
        arr[order] = arrival
        return lengths, arr

    def route_lengths(self, x) -> np.ndarray:
        return self._legs(x)[0]

    # ------------------------------------------------------------ objective
    def components(self, x) -> Dict[str, float]:
        L, arr = self._legs(x)
        over = np.maximum(0.0, L - self.R)
        return dict(total=float(L.sum()), makespan=float(L.max()),
                    latency=float((self.w * arr).sum() / self.w.sum()),
                    overrun=float(over.sum()), n_over=int((over > 0).sum()), lengths=L, arrival=arr)

    def evaluate(self, x) -> float:
        c = self.components(x)
        return float(W_DIST * c["total"] / (self.num_uavs * self.R) + W_MAKESPAN * c["makespan"] / self.R
                     + W_LATENCY * c["latency"] / self.R + W_OVERRUN * c["overrun"] / self.R)

    __call__ = evaluate

    # ------------------------------------------------------------ reference
    def sweep_solution(self) -> np.ndarray:
        """Angular sweep into m sectors of equal task count, nearest-neighbour order in each."""
        n, m = self.num_targets, self.num_uavs
        ang = np.arctan2(self.tpos[:, 1] - self.base[1], self.tpos[:, 0] - self.base[0])
        by_angle = np.argsort(ang)
        x = np.zeros(2 * n)
        for u, group in enumerate(np.array_split(by_angle, m)):
            rest, cur, k = list(group), self.base, 0
            while rest:
                j = min(rest, key=lambda t: np.linalg.norm(self.tpos[t] - cur))
                rest.remove(j)
                x[j] = (u + 0.5) / m
                x[n + j] = (k + 0.5) / max(1, len(group))
                cur, k = self.tpos[j], k + 1
        return x
