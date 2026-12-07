"""
RLDDE: Reinforcement-Learning-based Differential Evolution (baseline).

Reference
---------
Sharma, M., Komninos, A., Lopez-Ibanez, M., & Kazakov, D. (2019).
"Deep reinforcement learning based parameter control in differential evolution."
Proceedings of the Genetic and Evolutionary Computation Conference (GECCO '19).
(Also referred to in the SLIM-SACCCA manuscript as "Sharma et al. (2019)'s RLDDE".)

Independence / fidelity statement
---------------------------------
This is an **independent re-implementation from the published specification**,
not the authors' original code. The controller follows the paper's design:
a *tabular Q-learning* agent selects the DE control parameters ``(F, CR)``
online, from a discrete grid, using the observed search state as the state
signal and the per-generation fitness improvement as the reward. The state
discretisation and the discrete action grid used here are documented below;
any deviation from the original is deliberate and limited to (a) the exact
state features (which the original derives from "dimension and parameter
selection" statistics) and (b) the Q-learning hyper-parameters, which are set
to standard values because the original does not report all of them.

Design
------
State  (3 x 3 = 9 states):  (progress level) x (diversity level)
    progress  = generation / max_iter          -> 3 equal bins
    diversity = mean per-dimension population standard deviation measured in
                *search space* units, normalised by the box width -> 3 bins
Action (9):  F in {0.5, 0.7, 0.9}  x  CR in {0.1, 0.5, 0.9}
Reward:      relative best-fitness improvement of the generation,
             r = (best_prev - best_new) / (|best_prev| + eps), clipped to [0, 1]
Update:      Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
Exploration: epsilon-greedy with multiplicative decay

The algorithm consumes exactly ``pop_size * (1 + max_iter)`` function
evaluations (identical bookkeeping convention to the other DE baselines in this
repository), or fewer if ``max_fes`` is given.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from .base import BaseOptimizer

__all__ = ["RLDDE"]


class RLDDE(BaseOptimizer):
    """Differential Evolution with Q-learning parameter control."""

    DEFAULT_F_GRID: Sequence[float] = (0.5, 0.7, 0.9)
    DEFAULT_CR_GRID: Sequence[float] = (0.1, 0.5, 0.9)

    def __init__(
        self,
        dim: int,
        bounds: Tuple[float, float],
        pop_size: int = 50,
        max_iter: int = 500,
        f_grid: Sequence[float] = DEFAULT_F_GRID,
        cr_grid: Sequence[float] = DEFAULT_CR_GRID,
        alpha: float = 0.10,          # Q-learning step size
        gamma: float = 0.90,          # Q-learning discount
        epsilon_start: float = 1.00,  # initial exploration rate
        epsilon_end: float = 0.05,    # floor for the exploration rate
        epsilon_decay: float = 0.99,  # multiplicative decay per generation
        levels: int = 3,              # bins per state dimension (progress, diversity)
        max_fes: Optional[int] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(dim, bounds, pop_size, max_iter)
        self.f_grid = tuple(float(f) for f in f_grid)
        self.cr_grid = tuple(float(cr) for cr in cr_grid)
        self.actions = [(f, cr) for f in self.f_grid for cr in self.cr_grid]
        self.n_actions = len(self.actions)

        self.levels = int(levels)
        self.n_states = self.levels * self.levels
        self.Q = np.zeros((self.n_states, self.n_actions), dtype=float)

        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.max_fes = max_fes

        self.rng = np.random.default_rng(seed)
        # Diagnostics for the experiment report
        self.action_counts = np.zeros(self.n_actions, dtype=int)
        self.update_log: list = []

    # ------------------------------------------------------------------ helpers
    def _diversity(self, population: np.ndarray) -> float:
        """Mean per-dimension std in search-space units, normalised to [0, 1]."""
        span = float(self.ub - self.lb)
        if span <= 0:
            return 0.0
        return float(np.mean(np.std(population, axis=0)) / span)

    def _discretise(self, value: float) -> int:
        idx = int(np.floor(value * self.levels))
        return max(0, min(self.levels - 1, idx))

    def _state_index(self, progress: float, diversity: float) -> int:
        return self._discretise(progress) * self.levels + self._discretise(diversity)

    def _select_action(self, state: int, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.Q[state]))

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

            progress = generation / max(1, self.max_iter)
            diversity = self._diversity(population)
            state = self._state_index(progress, diversity)

            action = self._select_action(state)
            self.action_counts[action] += 1
            F, CR = self.actions[action]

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

            new_best_fitness = float(np.min(fitness))
            if new_best_fitness < best_fitness:
                best = population[int(np.argmin(fitness))].copy()

            # Q-learning update on the generation-level transition
            reward = (best_fitness - new_best_fitness) / (abs(best_fitness) + 1e-12)
            reward = float(np.clip(reward, 0.0, 1.0))
            next_progress = min(1.0, (generation + 1) / max(1, self.max_iter))
            next_state = self._state_index(next_progress, self._diversity(population))
            td_target = reward + self.gamma * float(np.max(self.Q[next_state]))
            self.Q[state, action] += self.alpha * (td_target - self.Q[state, action])
            self.update_log.append(
                {"generation": generation, "state": state, "action": action,
                 "F": F, "CR": CR, "reward": reward}
            )

            best_fitness = new_best_fitness
            self.history.append(best_fitness)
            self.history_fes.append(self.n_evals)
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return best, best_fitness, self.history

