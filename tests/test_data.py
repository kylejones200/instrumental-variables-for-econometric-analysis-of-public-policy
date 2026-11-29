"""Tests for the simulated case-study data."""

from dataclasses import replace

import numpy as np
import pytest

from iv_public_policy.config import SimulationConfig
from iv_public_policy.data import (
    COLUMNS,
    POLICY_ADOPTION,
    compute_adoption_probability,
    simulate_policy_data,
)


def test_simulation_has_article_columns_and_size():
    df = simulate_policy_data(SimulationConfig(n_obs=200))
    assert list(df.columns) == COLUMNS
    assert len(df) == 200


def test_simulation_is_reproducible_for_a_seed():
    cfg = SimulationConfig(n_obs=100)
    assert simulate_policy_data(cfg).equals(simulate_policy_data(cfg))
    assert not simulate_policy_data(cfg).equals(simulate_policy_data(replace(cfg, seed=7)))


def test_adoption_is_binary():
    df = simulate_policy_data(SimulationConfig(n_obs=500))
    assert set(df[POLICY_ADOPTION].unique()) <= {0, 1}


def test_probability_outside_unit_interval_raises():
    cfg = SimulationConfig(true_sentiment_effect=1.0)
    ones = np.ones(3)
    with pytest.raises(ValueError, match="outside"):
        compute_adoption_probability(ones, ones, ones, cfg)
