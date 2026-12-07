"""
GA-Inspired Operators for SLIM-SACCCA

Provides Simulated Binary Crossover (SBX) and Polynomial Mutation
as a mixin class, used by the main optimizer for hybrid GA phases.

Paper Reference:
    Section 4.5: GA Hybrid Phase for Enhanced Exploration
"""

import numpy as np
from typing import Tuple


class GAOperatorsMixin:
    """
    Mixin providing GA operators (SBX crossover, polynomial mutation, GA hybrid phase).

    Requires the host class to have:
        - self.dim: int
        - self.bounds: Tuple[float, float]
        - self.ccca: object with .N, .population, .fitness attributes
        - self._counted_evaluate: Callable (FEs-counted evaluation)
        - self.fe_counter: int
        - self.max_fes: int
    """

    def _sbx_crossover(self, parent1: np.ndarray, parent2: np.ndarray,
                       eta_c: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulated Binary Crossover (SBX) - GA's key strength for combinatorial problems.

        Args:
            parent1: First parent
            parent2: Second parent
            eta_c: Distribution index (higher = children closer to parents)

        Returns:
            Two offspring
        """
        child1 = parent1.copy()
        child2 = parent2.copy()

        for i in range(self.dim):
            if np.random.rand() < 0.5:
                if abs(parent1[i] - parent2[i]) > 1e-10:
                    if parent1[i] < parent2[i]:
                        y1, y2 = parent1[i], parent2[i]
                    else:
                        y1, y2 = parent2[i], parent1[i]

                    lb, ub = self.bounds

                    beta1 = 1.0 + (2.0 * (y1 - lb) / (y2 - y1 + 1e-10))
                    beta2 = 1.0 + (2.0 * (ub - y2) / (y2 - y1 + 1e-10))

                    alpha1 = 2.0 - beta1 ** (-(eta_c + 1.0))
                    alpha2 = 2.0 - beta2 ** (-(eta_c + 1.0))

                    u = np.random.rand()

                    if u <= 1.0 / alpha1:
                        betaq1 = (u * alpha1) ** (1.0 / (eta_c + 1.0))
                    else:
                        betaq1 = (1.0 / (2.0 - u * alpha1)) ** (1.0 / (eta_c + 1.0))

                    if u <= 1.0 / alpha2:
                        betaq2 = (u * alpha2) ** (1.0 / (eta_c + 1.0))
                    else:
                        betaq2 = (1.0 / (2.0 - u * alpha2)) ** (1.0 / (eta_c + 1.0))

                    child1[i] = 0.5 * ((y1 + y2) - betaq1 * (y2 - y1))
                    child2[i] = 0.5 * ((y1 + y2) + betaq2 * (y2 - y1))

        child1 = np.clip(child1, self.bounds[0], self.bounds[1])
        child2 = np.clip(child2, self.bounds[0], self.bounds[1])

        return child1, child2

    def _polynomial_mutation(self, individual: np.ndarray,
                             eta_m: float = 20.0, prob: float = None) -> np.ndarray:
        """
        Polynomial Mutation - GA's adaptive mutation operator.

        Args:
            individual: Individual to mutate
            eta_m: Distribution index (higher = smaller mutations)
            prob: Mutation probability per gene (default: 1/dim)

        Returns:
            Mutated individual
        """
        if prob is None:
            prob = 1.0 / self.dim

        mutant = individual.copy()
        lb, ub = self.bounds

        for i in range(self.dim):
            if np.random.rand() < prob:
                delta_max = ub - lb
                if delta_max > 0:
                    delta1 = (mutant[i] - lb) / delta_max
                    delta2 = (ub - mutant[i]) / delta_max

                    u = np.random.rand()

                    if u < 0.5:
                        xy = 1.0 - delta1
                        val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta_m + 1.0))
                        deltaq = val ** (1.0 / (eta_m + 1.0)) - 1.0
                    else:
                        xy = 1.0 - delta2
                        val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta_m + 1.0))
                        deltaq = 1.0 - val ** (1.0 / (eta_m + 1.0))

                    mutant[i] = mutant[i] + deltaq * delta_max

        return np.clip(mutant, lb, ub)

    def _ga_hybrid_phase(self, iteration: int, crossover_prob: float = 0.85,
                         mutation_prob: float = None, elite_ratio: float = 0.15,
                         sbx_eta: float = 20.0, pm_eta: float = 20.0):
        """
        GA Hybrid Phase - Applies GA operators to enhance exploration.

        Args:
            iteration: Current iteration
            crossover_prob: Probability of crossover
            mutation_prob: Probability of mutation per gene
            elite_ratio: Ratio of elite individuals to preserve
            sbx_eta: SBX distribution index (higher = children closer to parents)
            pm_eta: Polynomial mutation distribution index (higher = smaller mutations)
        """
        N = self.ccca.N
        sorted_indices = np.argsort(self.ccca.fitness)

        # Elite preservation
        n_elite = max(2, int(N * elite_ratio))
        elite_indices = sorted_indices[:n_elite]
        elite_pop = self.ccca.population[elite_indices].copy()
        elite_fit = self.ccca.fitness[elite_indices].copy()

        # Tournament selection for mating pool
        mating_pool = []
        for _ in range(N - n_elite):
            candidates = np.random.choice(N, 3, replace=False)
            winner = candidates[np.argmin(self.ccca.fitness[candidates])]
            mating_pool.append(winner)

        # Generate offspring through crossover and mutation
        offspring = []
        offspring_fitness = []

        for i in range(0, len(mating_pool) - 1, 2):
            p1_idx = mating_pool[i]
            p2_idx = mating_pool[i + 1] if i + 1 < len(mating_pool) else mating_pool[0]

            parent1 = self.ccca.population[p1_idx]
            parent2 = self.ccca.population[p2_idx]

            if np.random.rand() < crossover_prob:
                child1, child2 = self._sbx_crossover(parent1, parent2, eta_c=sbx_eta)
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            child1 = self._polynomial_mutation(child1, eta_m=pm_eta, prob=mutation_prob)
            child2 = self._polynomial_mutation(child2, eta_m=pm_eta, prob=mutation_prob)

            # Use counted evaluation for fair FEs budget
            if self.fe_counter >= self.max_fes:
                break
            fit1 = self._counted_evaluate(child1)
            offspring.append(child1)
            offspring_fitness.append(fit1)

            if self.fe_counter >= self.max_fes:
                break
            fit2 = self._counted_evaluate(child2)
            offspring.append(child2)
            offspring_fitness.append(fit2)

        # Combine elite and offspring
        if offspring:
            offspring = np.array(offspring[:N - n_elite])
            offspring_fitness = np.array(offspring_fitness[:N - n_elite])

            worst_indices = sorted_indices[n_elite:]
            for i, idx in enumerate(worst_indices):
                if i < len(offspring):
                    if offspring_fitness[i] < self.ccca.fitness[idx]:
                        self.ccca.population[idx] = offspring[i]
                        self.ccca.fitness[idx] = offspring_fitness[i]

        # Restore elite
        for i, idx in enumerate(elite_indices):
            if elite_fit[i] < self.ccca.fitness[idx]:
                self.ccca.population[idx] = elite_pop[i]
                self.ccca.fitness[idx] = elite_fit[i]
