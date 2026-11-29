"""Run settings for the public sentiment and policy adoption case study.

The article loads ``policy_sentiment_data.csv``, which was not published, so the data come from a
seeded simulation with the article's columns and a known causal effect. Sentiment, media coverage,
the control and the confounder are unitless indices; adoption probabilities are in probability
points (0 to 1).
"""

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/iv_public_policy/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
FIGURES_DIR = REPO_ROOT / "figures"  # figures written by the CLI
CORRELATION_FIGURE = "correlation_matrix.png"  # file name used in the article's EDA block


@dataclass(frozen=True)
class SimulationConfig:
    """Data-generating process for the case study.

    Media coverage, the control, the unobserved confounder and the sentiment shock are drawn
    uniformly on ``[-draw_half_width, draw_half_width]``. Sentiment is a linear index of them.
    Adoption is a Bernoulli draw whose probability is linear in sentiment, the confounder and the
    control, so the linear probability model the article estimates is correctly specified and
    ``true_sentiment_effect`` is the parameter 2SLS should recover. The confounder raises both
    sentiment and adoption, which biases OLS upward; media coverage moves adoption only through
    sentiment, which makes it a valid instrument.

    Attributes:
        seed: Seed for ``numpy.random.default_rng``.
        n_obs: Number of simulated policy observations.
        draw_half_width: Half-width of every uniform draw, in index units.
        media_sentiment_effect: Sentiment change per unit of media coverage (instrument strength).
        confounder_sentiment_effect: Sentiment change per unit of the unobserved confounder.
        control_sentiment_effect: Sentiment change per unit of the control.
        sentiment_noise_scale: Multiplier on the idiosyncratic sentiment shock.
        base_adoption_probability: Adoption probability when every index is zero.
        true_sentiment_effect: Causal change in adoption probability per unit of sentiment.
        confounder_adoption_effect: Adoption probability change per unit of the confounder.
        control_adoption_effect: Adoption probability change per unit of the control.
    """

    seed: int = 42
    n_obs: int = 5000
    draw_half_width: float = 1.0
    media_sentiment_effect: float = 0.6
    confounder_sentiment_effect: float = 0.5
    control_sentiment_effect: float = 0.3
    sentiment_noise_scale: float = 0.5
    base_adoption_probability: float = 0.5
    true_sentiment_effect: float = 0.15
    confounder_adoption_effect: float = 0.1
    control_adoption_effect: float = 0.05


@dataclass(frozen=True)
class EstimationConfig:
    """Estimation and diagnostic settings.

    Attributes:
        cov_type: ``linearmodels`` covariance estimator for 2SLS; ``robust`` because the linear
            probability model is heteroskedastic by construction.
        strong_instrument_f: First-stage F-statistic above which the article calls the
            instrument strongly relevant.
        significance_level: Test size used to read p-values.
    """

    cov_type: str = "robust"
    strong_instrument_f: float = 10.0
    significance_level: float = 0.05


@dataclass(frozen=True)
class AnalysisConfig:
    """All settings for one end-to-end run.

    Attributes:
        simulation: Data-generating process.
        estimation: Estimation and diagnostic settings.
    """

    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    estimation: EstimationConfig = field(default_factory=EstimationConfig)
