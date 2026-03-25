# Bayesian Survival Analysis with PyMC

Exploration notebook and API prototype for GSoC 2026: Survival Models project.

## Notebook
Hierarchical Weibull AFT model with `pm.Censored`, three-way model comparison
(Weibull vs Exponential vs LogNormal), and numerical stability demonstration
for `logccdf`.

## Prototype
Draft API for a formula-based survival module, similar to CausalPy.

## My PyMC contributions
- [pymc#8166](https://github.com/pymc-devs/pymc/pull/8166) — Stable `logccdf` for LogNormal - MERGED
- [pytensor#1945](https://github.com/pymc-devs/pytensor/pull/1945) — Fix `Pow.impl` for negative floats - MERGED
- [pymc#8181](https://github.com/pymc-devs/pymc/pull/8181) — `logccdf` test coverage for Censored distributions - OPEN
