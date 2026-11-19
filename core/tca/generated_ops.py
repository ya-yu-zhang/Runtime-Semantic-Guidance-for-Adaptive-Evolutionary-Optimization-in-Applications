"""LLM-generated domain operators: solution API, sandboxed execution and loading.

A generated operator is the source of one function ``operator(x, rng, ctx) -> x_new``.  It runs
with numpy (``np``) and ``math`` only, a reduced set of builtins and no import statement, and it
sees the problem only through ``ctx`` (below).  The operator never evaluates the objective: the
executor evaluates its output, and every evaluation counts as an FE.

UAV ctx:  m, n, tpos (n x 2), tprio (n, 1 low ... 4 critical), base (2,), R (range per UAV);
          decode(x) -> list of m routes (task ids in visiting order); encode(routes) -> x;
          route_length(route) -> float (base -> tasks -> base); arrivals(route) -> list of flown
          distance at which each task of the route is reached.
WSN ctx:  n, W, H, rs (sensing range), rc (communication range), base (2,), min_dist,
          area_pts (M x 2 coverage sample points), risk_pts (K x 2 high-risk points);
          positions(x) -> n x 2 array (copy); encode(P) -> x (clipped to the area);
          coverage_mask(P) -> bool per area point; risk_mask(P) -> bool per risk point;
          connected(P) -> bool per sensor (in the base-station component).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                 for k in ("abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int",
                           "isinstance", "len", "list", "map", "max", "min", "range", "reversed", "round",
                           "set", "sorted", "sum", "tuple", "zip", "Exception", "ValueError", "IndexError",
                           "KeyError", "ZeroDivisionError")}
FORBIDDEN = re.compile(r"\b(import|open|exec|eval|compile|__\w+__|globals|locals|getattr|setattr|"
                       r"delattr|input|breakpoint|os|sys|subprocess)\b")


class UAVOpContext:
    def __init__(self, dom):
        self._d = dom
        p = dom.p
        self.m, self.n = dom.m, dom.n
        self.tpos, self.tprio, self.base, self.R = dom.tpos.copy(), dom.tprio.copy(), dom.base.copy(), float(p.R)

    def decode(self, x) -> List[List[int]]:
        r = self._d.p.decode_solution(np.asarray(x, float))
        return [list(r[u]) for u in range(self.m)]

    def encode(self, routes) -> np.ndarray:
        x = np.zeros(2 * self.n)
        seen = set()
        for u, route in enumerate(routes):
            for k, t in enumerate(route):
                t = int(t)
                x[t] = (u + 0.5) / self.m
                x[self.n + t] = (k + 1) / (len(route) + 1)
                seen.add(t)
        if len(seen) != self.n:
            raise ValueError("encode: every task must appear exactly once")
        return x

    def route_length(self, route) -> float:
        pts = [self.base] + [self.tpos[int(t)] for t in route] + [self.base]
        return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))

    def arrivals(self, route) -> List[float]:
        out, cur, d = [], self.base, 0.0
        for t in route:
            d += float(np.linalg.norm(self.tpos[int(t)] - cur))
            cur = self.tpos[int(t)]
            out.append(d)
        return out


class WSNOpContext:
    def __init__(self, dom):
        self._d = dom
        self.n, self.W, self.H = dom.n, dom.W, dom.H
        self.rs, self.rc, self.base, self.min_dist = dom.rs, dom.rc, dom.base.copy(), dom.min_dist
        self.area_pts = np.asarray(dom.area_pts, float).copy()
        self.risk_pts = np.asarray(dom.risk, float).copy()

    def positions(self, x) -> np.ndarray:
        return np.asarray(x, float).reshape(self.n, 2).copy()

    def encode(self, P) -> np.ndarray:
        P = np.asarray(P, float).reshape(self.n, 2).copy()
        P[:, 0] = np.clip(P[:, 0], 0, self.W)
        P[:, 1] = np.clip(P[:, 1], 0, self.H)
        return P.ravel()

    def coverage_mask(self, P) -> np.ndarray:
        return (np.linalg.norm(self.area_pts[:, None, :] - np.asarray(P)[None, :, :], axis=2) <= self.rs).any(axis=1)

    def risk_mask(self, P) -> np.ndarray:
        if len(self.risk_pts) == 0:
            return np.zeros(0, bool)
        return (np.linalg.norm(self.risk_pts[:, None, :] - np.asarray(P)[None, :, :], axis=2) <= self.rs).any(axis=1)

    def connected(self, P) -> np.ndarray:
        comp = self._d._component(np.asarray(P, float))
        mask = np.zeros(self.n, bool)
        mask[list(comp)] = True
        return mask


def make_context(domain):
    from .domain_ops import UAVDomain, WSNDomain
    if isinstance(domain, UAVDomain):
        return UAVOpContext(domain)
    if isinstance(domain, WSNDomain):
        return WSNOpContext(domain)
    raise TypeError(type(domain))


def extract_code(text: str) -> Optional[str]:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    code = m.group(1) if m else text
    return code if code and "def operator" in code else None


def compile_operator(code: str) -> Callable:
    """Compile generated source in a restricted namespace; raises on forbidden constructs."""
    bad = FORBIDDEN.search(code)
    if bad:
        raise ValueError(f"forbidden construct: {bad.group(0)}")
    ns = {"np": np, "math": math, "__builtins__": SAFE_BUILTINS}
    exec(compile(code, "<generated_operator>", "exec"), ns)
    fn = ns.get("operator")
    if not callable(fn):
        raise ValueError("no function named operator")
    return fn


def wrap_operator(fn: Callable, ctx, lb, ub) -> Callable:
    """Operator in the executor's signature op(x, rng); failures leave x unchanged."""
    def op(x, rng):
        try:
            y = np.asarray(fn(np.asarray(x, float).copy(), rng, ctx), float).reshape(np.shape(x))
            if not np.all(np.isfinite(y)):
                return np.asarray(x, float).copy()
            return np.clip(y, lb, ub)
        except Exception:
            return np.asarray(x, float).copy()
    return op


class ExtendedDomain:
    """A domain with additional generated operators (problem card and summary unchanged)."""

    def __init__(self, base, extra: Dict[str, Callable], descriptions: Dict[str, str], keep_base: bool = True):
        self.base = base
        self._extra = extra
        self.descriptions = dict(base.descriptions) if keep_base else {}
        self.descriptions.update(descriptions)
        self.keep_base = keep_base

    def operators(self):
        ops = dict(self.base.operators()) if self.keep_base else {}
        ops.update(self._extra)
        return ops

    def problem_card(self):
        return self.base.problem_card()

    def solution_summary(self, x):
        return self.base.solution_summary(x)

    def __getattr__(self, item):
        return getattr(self.base, item)


def load_generated(domain, paths: List[str], lb, ub, keep_base: bool = True) -> ExtendedDomain:
    import json
    ctx = make_context(domain)
    extra, desc = {}, {}
    for p in paths:
        meta = json.loads(Path(p).read_text(encoding="utf-8"))
        fn = compile_operator(meta["code"])
        extra[meta["name"]] = wrap_operator(fn, ctx, lb, ub)
        desc[meta["name"]] = meta["description"]
    return ExtendedDomain(domain, extra, desc, keep_base)
