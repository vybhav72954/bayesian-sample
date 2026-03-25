"""
pymc_survival: High-level Bayesian survival analysis with PyMC
==============================================================

Prototype API for the GSoC 2026 Survival Models project.
Provides a declarative, formula-based interface for fitting
Bayesian survival models -- analogous to CausalPy for causal inference.

Handles the pm.Censored + logccdf plumbing internally so the user
can focus on the scientific question.
"""

from __future__ import annotations

import subprocess, sys

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from matplotlib.lines import Line2D


# ============================================================================
# Formula parser -- minimal, handles "time ~ x1 + x2 + (1 | group)"
# ============================================================================

@dataclass
class ParsedFormula:
    """Result of parsing a survival formula."""
    response: str
    fixed_effects: list[str] = field(default_factory=list)
    random_intercepts: list[str] = field(default_factory=list)


def parse_formula(formula: str) -> ParsedFormula:
    lhs, rhs = [s.strip() for s in formula.split("~")]
    random_pattern = r"\(\s*1\s*\|\s*(\w+)\s*\)"
    random_intercepts = re.findall(random_pattern, rhs)
    rhs_fixed = re.sub(random_pattern, "", rhs)
    fixed_effects = [t.strip() for t in rhs_fixed.split("+") if t.strip()]
    return ParsedFormula(
        response=lhs,
        fixed_effects=fixed_effects,
        random_intercepts=random_intercepts,
    )


# ============================================================================
# Base survival model
# ============================================================================

class SurvivalModel(ABC):
    """
    Base class for Bayesian parametric survival models.

    Follows the CausalPy pattern: formula-based specification,
    .fit() / .summary() / .plot_survival() interface.
    """

    _model_name: str = "SurvivalModel"
    _default_sampler: str = "numpyro"  # subclasses can override

    def __init__(
        self,
        formula: str,
        data: pd.DataFrame,
        event_col: str = "event",
        censoring: Literal["right", "left", "interval"] = "right",
        priors: dict | None = None,
        sample_kwargs: dict | None = None,
    ):
        self.formula = formula
        self.data = data.copy()
        self.event_col = event_col
        self.censoring = censoring
        self.priors = priors or {}
        self.sample_kwargs = sample_kwargs or {}
        self.parsed_ = parse_formula(formula)
        self.model_ = None
        self.trace_ = None
        self._is_fitted = False
        self._build_model()

    @abstractmethod
    def _make_dist(self, beta, model):
        ...

    @abstractmethod
    def _survival_function(self, t, posterior, covars=None):
        ...

    def _build_model(self):
        p = self.parsed_
        df = self.data
        y_obs = df[p.response].values.astype(float)
        event = df[self.event_col].values.astype(int)

        if self.censoring == "right":
            upper = np.where(event == 1, np.inf, y_obs)
            lower = None
        elif self.censoring == "left":
            lower = np.where(event == 1, -np.inf, y_obs)
            upper = None
        else:
            raise NotImplementedError(
                f"Censoring type '{self.censoring}' not yet implemented."
            )

        coords = {}
        for group_var in p.random_intercepts:
            levels = np.sort(df[group_var].unique())
            coords[group_var] = levels

        with pm.Model(coords=coords) as model:
            mu = pm.Normal(
                "intercept",
                mu=self.priors.get("intercept_mu", 2.0),
                sigma=self.priors.get("intercept_sigma", 1.0),
            )

            linear = mu
            for covariate in p.fixed_effects:
                x_data = pm.Data(covariate, df[covariate].values.astype(float))
                beta_prior = pm.Normal(
                    f"beta_{covariate}",
                    mu=self.priors.get(f"{covariate}_mu", 0.0),
                    sigma=self.priors.get(f"{covariate}_sigma", 0.5),
                )
                linear = linear + beta_prior * x_data

            self._group_maps = {}
            for group_var in p.random_intercepts:
                levels = coords[group_var]
                level_to_idx = {lv: i for i, lv in enumerate(levels)}
                idx = np.array([level_to_idx[v] for v in df[group_var].values])
                self._group_maps[group_var] = idx

                sigma_group = pm.HalfNormal(
                    f"sigma_{group_var}",
                    sigma=self.priors.get(f"sigma_{group_var}", 0.5),
                )
                u_group = pm.Normal(
                    f"u_{group_var}",
                    mu=0.0,
                    sigma=sigma_group,
                    dims=group_var,
                )
                group_idx = pm.Data(f"{group_var}_idx", idx)
                linear = linear + u_group[group_idx]

            beta_scale = pm.math.exp(linear)
            base_dist = self._make_dist(beta_scale, model)

            if self.censoring == "right":
                upper_data = pm.Data("_upper", upper)
                pm.Censored(
                    "y_obs", base_dist,
                    lower=None, upper=upper_data,
                    observed=y_obs,
                )
            elif self.censoring == "left":
                lower_data = pm.Data("_lower", lower)
                pm.Censored(
                    "y_obs", base_dist,
                    lower=lower_data, upper=None,
                    observed=y_obs,
                )

        self.model_ = model

    def fit(
        self,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: int = 42,
        target_accept: float = 0.95,
        **kwargs,
    ) -> "SurvivalModel":
        merged_kwargs = {
            "draws": draws,
            "tune": tune,
            "chains": chains,
            "nuts_sampler": self._default_sampler,
            "target_accept": target_accept,
            "random_seed": random_seed,
            "return_inferencedata": True,
            "idata_kwargs": {"log_likelihood": True},
            **self.sample_kwargs,
            **kwargs,
        }

        with self.model_:
            self.trace_ = pm.sample(**merged_kwargs)

        self._is_fitted = True
        return self

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call .fit() first.")

    @property
    def idata(self) -> az.InferenceData:
        self._check_fitted()
        return self.trace_

    def summary(self, hdi_prob: float = 0.94) -> pd.DataFrame:
        self._check_fitted()
        return az.summary(self.trace_, hdi_prob=hdi_prob)

    def plot_trace(self, var_names=None, **kwargs):
        self._check_fitted()
        if var_names is None:
            var_names = [
                v for v in self.trace_.posterior.data_vars
                if not v.startswith("u_")
            ]
        az.plot_trace(self.trace_, var_names=var_names, compact=True, **kwargs)
        plt.tight_layout()
        return plt.gcf()

    def plot_survival(
        self,
        groups=None,
        t_max=None,
        n_points=200,
        hdi_prob=0.94,
        ax=None,
    ):
        self._check_fitted()
        posterior = {
            k: self.trace_.posterior[k].values.flatten()
            for k in self.trace_.posterior.data_vars
        }

        if t_max is None:
            t_max = self.data[self.parsed_.response].max() * 1.1
        t_grid = np.linspace(0.01, t_max, n_points)

        if groups is None:
            groups = {"Average": {}}

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        colors = plt.cm.tab10(np.linspace(0, 0.5, len(groups)))
        lo_pct = (1 - hdi_prob) / 2 * 100
        hi_pct = (1 + hdi_prob) / 2 * 100

        for (label, covars), color in zip(groups.items(), colors):
            surv = self._survival_function(t_grid, posterior, covars)
            s_mean = surv.mean(axis=0)
            s_lo = np.percentile(surv, lo_pct, axis=0)
            s_hi = np.percentile(surv, hi_pct, axis=0)
            ax.plot(t_grid, s_mean, color=color, lw=2, label=label)
            ax.fill_between(t_grid, s_lo, s_hi, color=color, alpha=0.12)

        ax.set_xlabel("Time")
        ax.set_ylabel("S(t)")
        ax.set_title(f"{self._model_name}: Posterior Survival Curves")
        ax.set_ylim(0, 1.02)
        ax.legend()
        plt.tight_layout()
        return ax

    def loo(self) -> az.ELPDData:
        self._check_fitted()
        return az.loo(self.trace_)

    @staticmethod
    def compare(models: dict[str, "SurvivalModel"], ic="loo") -> pd.DataFrame:
        traces = {}
        for name, m in models.items():
            m._check_fitted()
            traces[name] = m.trace_
        return az.compare(traces, ic=ic)


# ============================================================================
# Concrete model classes
# ============================================================================

class WeibullAFT(SurvivalModel):
    """Weibull AFT: S(t) = exp(-(t/beta)^alpha)"""

    _model_name = "Weibull AFT"
    _default_sampler = "numpyro"

    def _make_dist(self, beta, model):
        alpha = pm.HalfNormal(
            "alpha", sigma=self.priors.get("alpha_sigma", 2.0),
        )
        return pm.Weibull.dist(alpha=alpha, beta=beta)

    def _survival_function(self, t, posterior, covars=None):
        alpha = posterior["alpha"]
        log_b = posterior["intercept"].copy()
        for cov, val in (covars or {}).items():
            log_b = log_b + posterior[f"beta_{cov}"] * val
        beta = np.exp(log_b)
        return np.exp(-(t[None, :] / beta[:, None]) ** alpha[:, None])


class ExponentialAFT(SurvivalModel):
    """Exponential AFT: Weibull with alpha=1 (constant hazard)"""

    _model_name = "Exponential AFT"
    _default_sampler = "numpyro"

    def _make_dist(self, beta, model):
        return pm.Weibull.dist(alpha=1.0, beta=beta)

    def _survival_function(self, t, posterior, covars=None):
        log_b = posterior["intercept"].copy()
        for cov, val in (covars or {}).items():
            log_b = log_b + posterior[f"beta_{cov}"] * val
        beta = np.exp(log_b)
        return np.exp(-(t[None, :] / beta[:, None]))


class LogNormalAFT(SurvivalModel):
    """
    LogNormal AFT model.

    Uses LogNormal distribution whose logccdf was contributed
    in PyMC PR #8166. The stable implementation via log_erfc is
    critical for censored observations deep in the tail.

    Note: numpyro cannot jaxify erfcx, so this model falls back
    to the default PyMC sampler (requires g++ on the system).
    On Colab this works out of the box.
    """

    _model_name = "LogNormal AFT"
    _default_sampler = "pymc"

    def _make_dist(self, beta, model):
        sigma = pm.HalfNormal(
            "sigma_dist", sigma=self.priors.get("sigma_dist_sigma", 1.0),
        )
        return pm.LogNormal.dist(mu=pm.math.log(beta), sigma=sigma)

    def _survival_function(self, t, posterior, covars=None):
        from scipy.stats import norm
        log_b = posterior["intercept"].copy()
        for cov, val in (covars or {}).items():
            log_b = log_b + posterior[f"beta_{cov}"] * val
        sigma = posterior["sigma_dist"]
        z = (np.log(t[None, :]) - log_b[:, None]) / sigma[:, None]
        return norm.sf(z)


# ============================================================================
# Demo -- runs when executed directly or via %run on Colab
# ============================================================================

if __name__ == "__main__":

    print("=" * 60)
    print("pymc_survival prototype demo")
    print(f"PyMC: {pm.__version__}  |  ArviZ: {az.__version__}")
    print("=" * 60)

    # --- simulate trial data ---
    rng = np.random.default_rng(42)
    N = 200
    n_sites = 5
    CENSOR = 24.0

    site_effects = rng.normal(0, 0.2, n_sites)
    treatment = rng.choice([0, 1], N)
    site_id = rng.choice(n_sites, N)
    dqi = rng.normal(0, 1, N)

    log_beta = 2.5 + 0.35 * treatment + 0.15 * dqi + site_effects[site_id]
    true_times = rng.weibull(1.5, N) * np.exp(log_beta)
    obs_time = np.minimum(true_times, CENSOR)
    event = (true_times <= CENSOR).astype(int)

    df = pd.DataFrame({
        "time": np.round(obs_time, 3),
        "treatment": treatment,
        "dqi_score": np.round(dqi, 3),
        "site_id": site_id,
        "event": event,
    })

    print(f"\nData: {len(df)} patients, {event.sum()} events, "
          f"{(1-event).sum()} censored ({(1-event).mean():.0%})")
    print(f"\n{df.head(10)}\n")

    formula = "time ~ treatment + dqi_score + (1 | site_id)"
    print(f"Formula: {formula}\n")

    # --- Weibull ---
    print("Fitting Weibull AFT...")
    m_weibull = WeibullAFT(
        formula=formula, data=df, event_col="event",
    ).fit(draws=1000, tune=2000, target_accept=0.95)

    print("\n--- Weibull AFT Summary ---")
    print(m_weibull.summary())

    # --- Exponential ---
    print("\nFitting Exponential AFT...")
    m_exp = ExponentialAFT(
        formula=formula, data=df, event_col="event",
    ).fit(draws=1000, tune=2000, target_accept=0.95)

    print("\n--- Exponential AFT Summary ---")
    print(m_exp.summary())

    # --- Model comparison ---
    print("\n--- Model Comparison (LOO-CV) ---")
    comp = SurvivalModel.compare({
        "Weibull AFT": m_weibull,
        "Exponential AFT": m_exp,
    })
    print(comp)

    # --- Survival curves ---
    ax = m_weibull.plot_survival(
        groups={
            "Control": {"treatment": 0},
            "Treatment": {"treatment": 1},
        },
        t_max=CENSOR,
    )
    plt.savefig("prototype_survival_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
