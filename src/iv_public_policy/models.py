"""First stage, OLS and 2SLS estimators and the instrument diagnostics from the article."""

from dataclasses import dataclass

import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from linearmodels.iv.results import IVResults
from statsmodels.regression.linear_model import RegressionResultsWrapper

from iv_public_policy.data import CONTROL_VARIABLES, MEDIA_COVERAGE, POLICY_ADOPTION, SENTIMENT

ENDOGENOUS = [SENTIMENT]  # regressors correlated with the error term
INSTRUMENTS = [MEDIA_COVERAGE]  # excluded instruments
EXOGENOUS = [CONTROL_VARIABLES]  # included exogenous regressors (a constant is added)


@dataclass(frozen=True)
class HypothesisTest:
    """A test statistic with its p-value and degrees of freedom.

    Attributes:
        statistic: Value of the test statistic.
        p_value: Probability of a statistic at least this large under the null.
        df: Degrees of freedom of the reference distribution.
    """

    statistic: float
    p_value: float
    df: int


def fit_first_stage(df: pd.DataFrame) -> RegressionResultsWrapper:
    """Regress sentiment on the instrument and the control, as in the article's first stage.

    Args:
        df: Case-study data.

    Returns:
        Fitted statsmodels OLS results; ``fvalue`` is the article's first-stage F-statistic.
    """
    X = sm.add_constant(df[INSTRUMENTS + EXOGENOUS])
    return sm.OLS(df[SENTIMENT], X).fit()


def fit_ols(df: pd.DataFrame) -> RegressionResultsWrapper:
    """Regress adoption on sentiment and the control by OLS, ignoring endogeneity.

    Args:
        df: Case-study data.

    Returns:
        Fitted statsmodels OLS results.
    """
    X = sm.add_constant(df[ENDOGENOUS + EXOGENOUS])
    return sm.OLS(df[POLICY_ADOPTION], X).fit()


def fit_iv_2sls(df: pd.DataFrame, cov_type: str) -> IVResults:
    """Estimate the effect of sentiment on adoption by two-stage least squares.

    Sentiment is instrumented by media coverage; the control and a constant are exogenous.

    Args:
        df: Case-study data.
        cov_type: ``linearmodels`` covariance estimator, e.g. ``robust``.

    Returns:
        Fitted ``linearmodels`` IV results.
    """
    exog = sm.add_constant(df[EXOGENOUS])
    model = IV2SLS(df[POLICY_ADOPTION], exog, df[ENDOGENOUS], df[INSTRUMENTS])
    return model.fit(cov_type=cov_type)


def compute_instrument_partial_f(iv_result: IVResults) -> float:
    """Return the first-stage partial F-statistic of the excluded instrument(s).

    Unlike the regression F in ``fit_first_stage``, it tests only the instruments, holding the
    exogenous regressors in the model.

    Args:
        iv_result: Fitted 2SLS results.

    Returns:
        Partial F-statistic for the first endogenous regressor.
    """
    diagnostics = iv_result.first_stage.diagnostics
    return float(diagnostics.loc[ENDOGENOUS[0], "f.stat"])


def run_endogeneity_test(iv_result: IVResults) -> HypothesisTest:
    """Run the Wu-Hausman test that sentiment is exogenous (OLS and 2SLS agree).

    Args:
        iv_result: Fitted 2SLS results.

    Returns:
        Test statistic, p-value and degrees of freedom.
    """
    wu = iv_result.wu_hausman()
    return HypothesisTest(statistic=float(wu.stat), p_value=float(wu.pval), df=int(wu.df))


def count_overidentifying_restrictions() -> int:
    """Count instruments in excess of endogenous regressors.

    An overidentification test (Sargan, Hansen J) needs at least one; with one instrument for
    one endogenous regressor the model is exactly identified and there is nothing to test.

    Returns:
        Number of overidentifying restrictions.
    """
    return len(INSTRUMENTS) - len(ENDOGENOUS)
