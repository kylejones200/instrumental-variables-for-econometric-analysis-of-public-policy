"""Simulated policy dataset with the columns the article describes."""

import numpy as np
import pandas as pd

from iv_public_policy.config import SimulationConfig

# Column names from the article's "Data Description" section.
POLICY_ADOPTION = "policy_adoption"  # 1 if the policy was adopted, else 0
SENTIMENT = "sentiment"  # public sentiment index (endogenous regressor)
MEDIA_COVERAGE = "media_coverage"  # media coverage volume index (instrument)
CONTROL_VARIABLES = "control_variables"  # observed control, e.g. economic conditions
COLUMNS = [POLICY_ADOPTION, SENTIMENT, MEDIA_COVERAGE, CONTROL_VARIABLES]


def draw_uniform(rng: np.random.Generator, half_width: float, size: int) -> np.ndarray:
    """Draw ``size`` values uniformly on ``[-half_width, half_width]``.

    Args:
        rng: Random generator.
        half_width: Half-width of the interval, in index units.
        size: Number of draws.

    Returns:
        The draws.
    """
    return rng.uniform(-half_width, half_width, size)


def compute_adoption_probability(
    sentiment: np.ndarray,
    confounder: np.ndarray,
    control: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Compute the true adoption probability of each observation.

    Args:
        sentiment: Public sentiment index.
        confounder: Unobserved confounder index.
        control: Observed control index.
        config: Simulation settings.

    Returns:
        Adoption probabilities.

    Raises:
        ValueError: If a probability falls outside ``[0, 1]``, which means the settings do not
            define a valid linear probability model.
    """
    probability = (
        config.base_adoption_probability
        + config.true_sentiment_effect * sentiment
        + config.confounder_adoption_effect * confounder
        + config.control_adoption_effect * control
    )
    if probability.min() < 0 or probability.max() > 1:
        raise ValueError(
            "Simulation settings give adoption probabilities outside [0, 1] "
            f"(min {probability.min():.3f}, max {probability.max():.3f})."
        )
    return probability


def simulate_policy_data(config: SimulationConfig) -> pd.DataFrame:
    """Simulate the case-study dataset.

    Args:
        config: Simulation settings.

    Returns:
        DataFrame with the columns in ``COLUMNS``; the confounder is not included because the
        analyst does not observe it.
    """
    rng = np.random.default_rng(config.seed)
    n, width = config.n_obs, config.draw_half_width
    media = draw_uniform(rng, width, n)
    control = draw_uniform(rng, width, n)
    confounder = draw_uniform(rng, width, n)
    shock = draw_uniform(rng, width, n)
    sentiment = (
        config.media_sentiment_effect * media
        + config.confounder_sentiment_effect * confounder
        + config.control_sentiment_effect * control
        + config.sentiment_noise_scale * shock
    )
    probability = compute_adoption_probability(sentiment, confounder, control, config)
    adoption = (rng.uniform(size=n) < probability).astype(int)
    return pd.DataFrame(
        {
            POLICY_ADOPTION: adoption,
            SENTIMENT: sentiment,
            MEDIA_COVERAGE: media,
            CONTROL_VARIABLES: control,
        }
    )
