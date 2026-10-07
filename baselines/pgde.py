"""
PGDE: Policy-Gradient Differential Evolution (baseline).

Reference
---------
Guo et al. (2025), "Reinforcement learning for parameter adaptation in
differential evolution" --- referred to in the SLIM-SACCCA manuscript as
"Guo et al. (2025)'s PGDE": a policy-gradient (PPO-style) controller with a
*continuous* action space that adapts the DE control parameters ``(F, CR)``
online.

Independence / fidelity statement
---------------------------------
This is an **independent re-implementation from the published specification**,
not the authors' original code. It follows the paper's setting --- a proximal
policy optimisation controller over continuous actions, trained online from
scratch within each optimisation run, with no pre-training and no transfer ---
with the network sized to a small MLP so that it matches the compute envelope of
the other baselines. Any deviation from the original is limited to network width
and the exact state features, both documented below.

Design
------
State (5-dim, all bounded to [0, 1])::

    [ progress, diversity, cv_fitness, improvement_rate, fitness_spread ]

    progress          = generation / max_iter
    diversity         = mean per-dim population std / box width  (search space)
    cv_fitness        = std(f) / (|mean(f)| + eps), clipped to [0, 1]
    improvement_rate  = (best_prev - best_new) / (|best_prev| + eps), clipped
    fitness_spread    = (max(f) - min(f)) / (|mean(f)| + eps), clipped to [0, 1]

Policy: Gaussian over an unconstrained 2-D action ``a``,
    a ~ N(mu_theta(s), sigma_theta),  then deterministically squashed to the
    legal DE ranges:  F = 0.1 + 0.9 * sigmoid(a_0),  CR = sigmoid(a_1)
Squashing is treated as part of the environment action map, so the log-density
needs no Jacobian correction --- the policy is exactly Gaussian in ``a``.

Learning: PPO with clipping. One transition per generation is appended to a
small ring buffer (default 8); every ``update_every`` generations the buffer is
consumed for ``epochs`` full-batch passes using
    A_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    L   = -min(rho A, clip(rho, 1-eps, 1+eps) A) + c_v * (V - R)^2 - c_e * H

Budget: ``pop_size * (1 + max_iter)`` evaluations (same convention as the other
DE baselines), or fewer if ``max_fes`` is given.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .base import BaseOptimizer

try:  # torch is a hard requirement for this baseline
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only when torch is missing
    _TORCH_AVAILABLE = False

__all__ = ["PGDE"]


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


class PGDE(BaseOptimizer):
    """Differential Evolution with a PPO policy-gradient parameter controller."""

    def __init__(
        self,
        dim: int,
        bounds: Tuple[float, float],
        pop_size: int = 50,
        max_iter: int = 500,
        hidden: int = 32,
        lr: float = 3e-4,
        gamma: float = 0.99,
        clip_eps: float = 0.20,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        epochs: int = 4,
        buffer_size: int = 8,
        max_fes: Optional[int] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(dim, bounds, pop_size, max_iter)
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "PGDE requires PyTorch. Install torch (CPU build is sufficient) "
                "or exclude PGDE from the experiment arm list."
            )

        self.hidden = int(hidden)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.clip_eps = float(clip_eps)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.epochs = int(epochs)
        self.buffer_size = int(buffer_size)
        self.max_fes = max_fes

        self.seed = seed
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(int(seed))

        self.device = torch.device("cpu")
        self.net = self._build_network().to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        self.buffer: List[dict] = []
        self.action_log: List[dict] = []

    # ------------------------------------------------------------------ network
    def _build_network(self) -> "nn.Module":
        hidden = self.hidden

        class ActorCritic(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk = nn.Sequential(
                    nn.Linear(5, hidden), nn.Tanh(),
                    nn.Linear(hidden, hidden), nn.Tanh(),
                )
                self.mu_head = nn.Linear(hidden, 2)
                self.v_head = nn.Linear(hidden, 1)
                # state-independent log standard deviation of the Gaussian policy
                self.log_std = nn.Parameter(torch.full((2,), -0.5))

            def forward(self, s: "torch.Tensor"):
                h = self.trunk(s)
                return self.mu_head(h), self.v_head(h).squeeze(-1)

        return ActorCritic()

    # ------------------------------------------------------------------ helpers
    def _diversity(self, population: np.ndarray) -> float:
        span = float(self.ub - self.lb)
        if span <= 0:
            return 0.0
        return float(np.mean(np.std(population, axis=0)) / span)

    def _state_vector(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        best_prev: float,
        best_new: float,
    ) -> np.ndarray:
        mean_f = float(np.mean(fitness))
        std_f = float(np.std(fitness))
        denom = abs(mean_f) + 1e-12
        improvement = (best_prev - best_new) / (abs(best_prev) + 1e-12)
        state = np.array(
            [
                generation / max(1, self.max_iter),
                self._diversity(population),
                _clip01(std_f / denom),
                _clip01(improvement),
                _clip01((float(np.max(fitness)) - float(np.min(fitness))) / denom),
            ],
            dtype=np.float32,
        )
        return state

    def _act(self, state: np.ndarray, deterministic: bool = False):
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            mu, value = self.net(s)
            std = torch.exp(self.net.log_std).clamp(1e-3, 1.0)
            if deterministic:
                a = mu
                logp = torch.zeros(1, device=self.device)
            else:
                dist = torch.distributions.Normal(mu, std)
                a = dist.sample()
                logp = dist.log_prob(a).sum(-1)
        a_np = a.squeeze(0).cpu().numpy()
        F = 0.1 + 0.9 / (1.0 + np.exp(-a_np[0]))
        CR = 1.0 / (1.0 + np.exp(-a_np[1]))
        return a_np.astype(np.float32), float(logp.item()), float(value.item()), float(F), float(CR)

    def _maybe_update(self) -> Optional[float]:
        if len(self.buffer) < self.buffer_size:
            return None
        states = torch.as_tensor(np.stack([t["s"] for t in self.buffer]), dtype=torch.float32)
        actions = torch.as_tensor(np.stack([t["a"] for t in self.buffer]), dtype=torch.float32)
        old_logp = torch.as_tensor([t["logp"] for t in self.buffer], dtype=torch.float32)
        rewards = torch.as_tensor([t["r"] for t in self.buffer], dtype=torch.float32)
        next_states = torch.as_tensor(np.stack([t["s2"] for t in self.buffer]), dtype=torch.float32)
        dones = torch.as_tensor([t["done"] for t in self.buffer], dtype=torch.float32)

        with torch.no_grad():
            _, next_values = self.net(next_states)
            returns = rewards + self.gamma * next_values * (1.0 - dones)

        last_loss = None
        for _ in range(self.epochs):
            mu, values = self.net(states)
            std = torch.exp(self.net.log_std).clamp(1e-3, 1.0)
            dist = torch.distributions.Normal(mu, std)
            new_logp = dist.log_prob(actions).sum(-1)
            entropy = dist.entropy().sum(-1).mean()

            advantages = returns - values.detach()
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            ratio = torch.exp(new_logp - old_logp)
            unclipped = ratio * advantages
            clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = torch.nn.functional.mse_loss(values, returns)
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optimizer.step()
            last_loss = float(loss.item())

        self.buffer.clear()
        return last_loss

    def _budget_left(self) -> bool:
        return self.max_fes is None or self.n_evals < self.max_fes

    # ------------------------------------------------------------------- main
    def optimize(self, objective_func: Callable) -> Tuple[np.ndarray, float, list]:
        self._start_run()
        population = self.initialize_population()
        fitness = np.array([self._evaluate(ind, objective_func) for ind in population])

        best_idx = int(np.argmin(fitness))
        best = population[best_idx].copy()
        best_fitness = float(fitness[best_idx])
        self.history = [best_fitness]
        self.history_fes = [self.n_evals]

        for generation in range(self.max_iter):
            if not self._budget_left():
                break

            state = self._state_vector(
                generation, population, fitness, best_fitness, best_fitness
            )
            action, logp, value, F, CR = self._act(state)

            for i in range(self.pop_size):
                if not self._budget_left():
                    break
                candidates = [j for j in range(self.pop_size) if j != i]
                a, b, c = self.rng.choice(candidates, 3, replace=False)

                mutant = population[a] + F * (population[b] - population[c])
                mutant = self.clip_bounds(mutant)

                trial = population[i].copy()
                j_rand = int(self.rng.integers(self.dim))
                mask = self.rng.random(self.dim) < CR
                mask[j_rand] = True
                trial[mask] = mutant[mask]

                trial_fitness = self._evaluate(trial, objective_func)
                if trial_fitness < fitness[i]:
                    population[i] = trial
                    fitness[i] = trial_fitness

            new_best = float(np.min(fitness))
            if new_best < best_fitness:
                best = population[int(np.argmin(fitness))].copy()

            reward = (best_fitness - new_best) / (abs(best_fitness) + 1e-12)
            reward = float(np.clip(reward, 0.0, 1.0))

            next_state = self._state_vector(
                generation + 1, population, fitness, best_fitness, new_best
            )
            done = 1.0 if (generation + 1 >= self.max_iter or not self._budget_left()) else 0.0
            self.buffer.append(
                {"s": state, "a": action, "logp": logp, "r": reward,
                 "s2": next_state, "done": done}
            )
            self.action_log.append({"generation": generation, "F": F, "CR": CR, "reward": reward})

            self._maybe_update()

            best_fitness = new_best
            self.history.append(best_fitness)
            self.history_fes.append(self.n_evals)

        # Final update on any residual transitions
        if self.buffer:
            self.buffer_size = len(self.buffer)
            self._maybe_update()

        return best, best_fitness, self.history

