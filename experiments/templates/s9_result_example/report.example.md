# S9 experiment report — `smoke`

> End-to-end sanity run of every code path

- generated: 2026-09-16T01:17:54.245050+00:00
- runs per (arm, problem): 1
- budget: 2000 FEs, max_iter=20, N=100
- base seed: 42
- arms: Full, Rule-Based, reset-KG, shared-KG, RLDDE, PGDE
- problems (2): cec2020:F1, cec2020:F4

## Average Friedman rank (1 = best)

| Arm | Avg. rank |
|-----|-----------|
| Full | 1.00 |
| reset-KG | 2.00 |
| shared-KG | 3.00 |
| Rule-Based | 4.00 |
| PGDE | 5.00 |
| RLDDE | 6.00 |

## Mean f(x) − f* per arm and problem

| Problem | Full | PGDE | RLDDE | Rule-Based | reset-KG | shared-KG |
|---|---|---|---|---|---|---|
| cec2020:F1 | 1.7724e+10 | 4.8377e+10 | 5.7251e+10 | 2.0959e+10 | 1.7724e+10 | 1.7724e+10 |
| cec2020:F4 | 2.2171e+04 | 1.9701e+05 | 9.2019e+05 | 2.8168e+04 | 2.2171e+04 | 2.2171e+04 |

## Global test

- Friedman: not computed (needs >= 3 arms and >= 3 problems)
- Nemenyi critical difference (alpha=0.05): 7.539

## Pairwise vs reference

| Comparison | n pairs | Δmean | p | p(Holm) | Cohen's d |
|-----------|---------|-------|---|---------|-----------|
| reset-KG vs Full | 2 | — | insufficient paired problems (<5) for Wilcoxon | — | — |
| reset-KG vs PGDE | 2 | — | insufficient paired problems (<5) for Wilcoxon | — | — |
| reset-KG vs RLDDE | 2 | — | insufficient paired problems (<5) for Wilcoxon | — | — |
| reset-KG vs Rule-Based | 2 | — | insufficient paired problems (<5) for Wilcoxon | — | — |
| reset-KG vs shared-KG | 2 | — | insufficient paired problems (<5) for Wilcoxon | — | — |

## W/T/L vs reference (per-problem mean)

| Arm | W | T | L |
|-----|---|---|---|
| Full | 0 | 2 | 0 |
| PGDE | 0 | 0 | 2 |
| RLDDE | 0 | 0 | 2 |
| Rule-Based | 0 | 0 | 2 |
| shared-KG | 0 | 2 | 0 |

## Verdict against the pre-registered hypotheses

- ⚠️ Only 1 run(s) per arm: this looks like a smoke/budget-limited configuration. Significance statements below are indicative only.
