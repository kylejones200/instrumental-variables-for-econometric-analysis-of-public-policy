"""Core functions for instrumental variables (2SLS) analysis of public policy."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from linearmodels.iv.results import IVResults
from statsmodels.regression.linear_model import RegressionResultsWrapper


def generate_synthetic_data(
    n_samples: int = 2000,
    instrument_strength: float = 0.6,
    confound_strength: float = 0.5,
    treatment_effect: float = 0.4,
    seed: int | None = None,
) -> pd.DataFrame:
    """Simulate media coverage, public sentiment, controls, and policy support.

    Sentiment is endogenous: it depends on media coverage (the instrument)
    and on an unobserved confounder that also affects policy support
    directly, biasing a naive OLS regression of policy support on sentiment.
    Media coverage affects policy support only through sentiment, so it is
    a valid instrument.
    """
    rng = np.random.default_rng(seed)
    media_coverage = rng.normal(0, 1, n_samples)
    control = rng.normal(0, 1, n_samples)
    confounder = rng.normal(0, 1, n_samples)

    sentiment = (
        instrument_strength * media_coverage
        + confound_strength * confounder
        + 0.3 * control
        + rng.normal(0, 1, n_samples)
    )
    policy_support = (
        treatment_effect * sentiment
        + confound_strength * confounder
        + 0.2 * control
        + rng.normal(0, 1, n_samples)
    )
    return pd.DataFrame(
        {
            "media_coverage": media_coverage,
            "control": control,
            "sentiment": sentiment,
            "policy_support": policy_support,
        }
    )


def fit_ols(df: pd.DataFrame) -> RegressionResultsWrapper:
    """Naive OLS: policy_support ~ sentiment + control. Biased by confounding."""
    X = sm.add_constant(df[["sentiment", "control"]])
    y = df["policy_support"]
    return sm.OLS(y, X).fit()


def fit_first_stage(df: pd.DataFrame) -> RegressionResultsWrapper:
    """First-stage regression: sentiment ~ media_coverage + control."""
    X = sm.add_constant(df[["media_coverage", "control"]])
    y = df["sentiment"]
    return sm.OLS(y, X).fit()


def fit_iv_2sls(df: pd.DataFrame) -> IVResults:
    """Two-stage least squares: policy_support ~ [sentiment] ~ media_coverage + control."""
    dependent = df["policy_support"]
    exog = sm.add_constant(df[["control"]])
    endog = df[["sentiment"]]
    instruments = df[["media_coverage"]]
    return IV2SLS(dependent, exog, endog, instruments).fit()


def plot_correlation_heatmap(
    df: pd.DataFrame, output_path: Path, figsize: tuple[int, int] = (6, 5), plot: bool = False
) -> None:
    """Plot a correlation matrix heatmap for the simulated variables."""
    if not plot:
        return
    import matplotlib.pyplot as plt

    corr = df.corr()
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black")
    ax.set_title("Correlation Matrix")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
