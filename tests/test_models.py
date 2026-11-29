"""Tests for the first stage, OLS, 2SLS and diagnostics."""

import numpy as np
import pytest
import statsmodels.api as sm

from iv_public_policy.config import SimulationConfig
from iv_public_policy.data import (
    CONTROL_VARIABLES,
    MEDIA_COVERAGE,
    POLICY_ADOPTION,
    SENTIMENT,
    simulate_policy_data,
)
from iv_public_policy.models import (
    compute_instrument_partial_f,
    count_overidentifying_restrictions,
    fit_first_stage,
    fit_iv_2sls,
    fit_ols,
    run_endogeneity_test,
)

LARGE = SimulationConfig(n_obs=100_000, seed=3)  # large sample: estimators near probability limits


@pytest.fixture(scope="module")
def large_df():
    return simulate_policy_data(LARGE)


def test_2sls_recovers_true_effect_and_ols_is_biased_up(large_df):
    iv = fit_iv_2sls(large_df, cov_type="robust")
    ols = fit_ols(large_df)
    assert iv.params[SENTIMENT] == pytest.approx(LARGE.true_sentiment_effect, abs=0.02)
    # The confounder raises both sentiment and adoption, so OLS overstates the effect.
    assert ols.params[SENTIMENT] > LARGE.true_sentiment_effect + 0.03


def test_2sls_equals_manual_two_step(large_df):
    first = fit_first_stage(large_df)
    second_X = sm.add_constant(large_df[[CONTROL_VARIABLES]]).assign(
        **{SENTIMENT: first.fittedvalues}
    )
    manual = sm.OLS(large_df[POLICY_ADOPTION], second_X).fit()
    iv = fit_iv_2sls(large_df, cov_type="robust")
    assert iv.params[SENTIMENT] == pytest.approx(manual.params[SENTIMENT], rel=1e-9)


def test_partial_f_is_squared_t_of_instrument_when_unadjusted():
    df = simulate_policy_data(SimulationConfig(n_obs=1000))
    first = fit_first_stage(df)
    iv = fit_iv_2sls(df, cov_type="unadjusted")
    # linearmodels' unadjusted covariance divides by n, statsmodels' by n - k: rescale.
    small_sample = first.nobs / first.df_resid
    expected = first.tvalues[MEDIA_COVERAGE] ** 2 * small_sample
    assert compute_instrument_partial_f(iv) == pytest.approx(expected, rel=1e-9)


def test_first_stage_f_is_regression_f():
    df = simulate_policy_data(SimulationConfig(n_obs=500))
    first = fit_first_stage(df)
    assert first.fvalue == pytest.approx(
        (first.ess / first.df_model) / (first.ssr / first.df_resid)
    )


def test_wu_hausman_rejects_with_confounding(large_df):
    result = run_endogeneity_test(fit_iv_2sls(large_df, cov_type="robust"))
    assert result.df == 1
    assert result.p_value < 0.05
    assert np.isfinite(result.statistic)


def test_exactly_identified_has_no_overidentifying_restrictions():
    assert count_overidentifying_restrictions() == 0
