"""Command line entry point: run the article's case study and log its key numbers."""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from iv_public_policy.config import (
    CORRELATION_FIGURE,
    FIGURES_DIR,
    OUTPUT_LOG,
    REPO_ROOT,
    AnalysisConfig,
)
from iv_public_policy.data import MEDIA_COVERAGE, POLICY_ADOPTION, SENTIMENT, simulate_policy_data
from iv_public_policy.models import (
    compute_instrument_partial_f,
    count_overidentifying_restrictions,
    fit_first_stage,
    fit_iv_2sls,
    fit_ols,
    run_endogeneity_test,
)
from iv_public_policy.plotting import plot_correlation_matrix

CORRELATION_COLUMNS = [SENTIMENT, MEDIA_COVERAGE, POLICY_ADOPTION]  # as in the article's EDA
HEAD_ROWS = 5  # rows shown by DataFrame.head(), as in the article
TABLE_DECIMALS = 4  # decimals for the data preview and correlation table
ESTIMATE_DECIMALS = 3  # decimals for coefficients and standard errors
STAT_DECIMALS = 2  # decimals for test statistics
P_VALUE_DECIMALS = 4  # decimals for p-values
LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line options; every default is the configured value.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.

    Returns:
        Parsed options.
    """
    defaults = AnalysisConfig()
    parser = argparse.ArgumentParser(prog="iv_public_policy", description=__doc__)
    parser.add_argument("--seed", type=int, default=defaults.simulation.seed)
    parser.add_argument("--n-obs", type=int, default=defaults.simulation.n_obs)
    parser.add_argument(
        "--true-effect",
        type=float,
        default=defaults.simulation.true_sentiment_effect,
        help="Simulated causal change in adoption probability per unit of sentiment.",
    )
    parser.add_argument(
        "--media-effect",
        type=float,
        default=defaults.simulation.media_sentiment_effect,
        help="Sentiment change per unit of media coverage (instrument strength).",
    )
    parser.add_argument(
        "--cov-type",
        default=defaults.estimation.cov_type,
        help="linearmodels covariance estimator for 2SLS.",
    )
    parser.add_argument(
        "--figures-dir", type=Path, default=FIGURES_DIR, help="Directory for the figure."
    )
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"File that receives a copy of every reported line (default: {OUTPUT_LOG.name}).",
    )
    parser.add_argument(
        "--summaries",
        action="store_true",
        help="Also log the full first-stage and 2SLS summary tables (they include a timestamp).",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    """Turn parsed options into an ``AnalysisConfig``.

    Args:
        args: Output of ``parse_args``.

    Returns:
        Configuration with command line overrides applied.
    """
    defaults = AnalysisConfig()
    simulation = replace(
        defaults.simulation,
        seed=args.seed,
        n_obs=args.n_obs,
        true_sentiment_effect=args.true_effect,
        media_sentiment_effect=args.media_effect,
    )
    estimation = replace(defaults.estimation, cov_type=args.cov_type)
    return AnalysisConfig(simulation=simulation, estimation=estimation)


def describe_path(path: Path) -> str:
    """Show ``path`` relative to the repository root when it lies inside it.

    Args:
        path: Any path.

    Returns:
        Repository-relative path, or the path as given when it is outside the repository.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return str(path)


def log_table(title: str, table: pd.DataFrame) -> None:
    """Log a titled table with a fixed number of decimals.

    Args:
        title: Line logged above the table.
        table: Table to log.
    """
    logger.info("%s", title)
    logger.info("%s", table.to_string(float_format=lambda x: f"{x:.{TABLE_DECIMALS}f}"))
    logger.info("")


def run_analysis(
    config: AnalysisConfig, figures_dir: Path, show_summaries: bool = False
) -> dict[str, float]:
    """Simulate the data, fit first stage, OLS and 2SLS, and log the results.

    Args:
        config: Simulation and estimation settings.
        figures_dir: Directory for the correlation figure.
        show_summaries: Log the full first-stage and 2SLS summary tables as the article does.

    Returns:
        Key numbers keyed by name.
    """
    sim, est = config.simulation, config.estimation
    df = simulate_policy_data(sim)
    # First line of every report: the article's CSV is not recoverable, so say plainly that
    # these numbers come from simulated data with a known effect.
    logger.info(
        "SIMULATED data: seed %d, n = %d, true effect of sentiment on adoption probability %.*f "
        "(the article's policy_sentiment_data.csv is not available)",
        sim.seed,
        sim.n_obs,
        ESTIMATE_DECIMALS,
        sim.true_sentiment_effect,
    )
    logger.info("")
    log_table(f"Data: {len(df)} simulated policies (first {HEAD_ROWS} rows)", df.head(HEAD_ROWS))

    correlation = df[CORRELATION_COLUMNS].corr()
    log_table("Correlation matrix", correlation)
    figure = plot_correlation_matrix(correlation, figures_dir / CORRELATION_FIGURE)

    first_stage = fit_first_stage(df)
    ols = fit_ols(df)
    iv = fit_iv_2sls(df, cov_type=est.cov_type)
    if show_summaries:
        logger.info("%s", first_stage.summary())
        logger.info("%s", iv.summary)
        logger.info("")

    numbers = {
        "first_stage_media_coef": float(first_stage.params[MEDIA_COVERAGE]),
        "first_stage_f": float(first_stage.fvalue),
        "instrument_partial_f": compute_instrument_partial_f(iv),
        "true_effect": sim.true_sentiment_effect,
        "ols_effect": float(ols.params[SENTIMENT]),
        "ols_se": float(ols.bse[SENTIMENT]),
        "iv_effect": float(iv.params[SENTIMENT]),
        "iv_se": float(iv.std_errors[SENTIMENT]),
    }
    endogeneity = run_endogeneity_test(iv)
    numbers["wu_hausman_stat"] = endogeneity.statistic
    numbers["wu_hausman_p"] = endogeneity.p_value

    e, s, p = ESTIMATE_DECIMALS, STAT_DECIMALS, P_VALUE_DECIMALS
    strength = "strong" if numbers["first_stage_f"] > est.strong_instrument_f else "weak"
    logger.info("First stage: sentiment on media_coverage and control_variables")
    logger.info("  media_coverage coefficient: %.*f", e, numbers["first_stage_media_coef"])
    logger.info(
        "  First Stage F-Statistic: %.*f (%s instrument; threshold %.0f)",
        s,
        numbers["first_stage_f"],
        strength,
        est.strong_instrument_f,
    )
    logger.info("  Partial F-statistic of media_coverage: %.*f", s, numbers["instrument_partial_f"])
    logger.info("")
    logger.info("Effect of sentiment on adoption probability")
    logger.info("  True effect: %.*f", e, numbers["true_effect"])
    logger.info("  OLS:  %.*f (SE %.*f)", e, numbers["ols_effect"], e, numbers["ols_se"])
    logger.info(
        "  2SLS: %.*f (SE %.*f, %s)", e, numbers["iv_effect"], e, numbers["iv_se"], est.cov_type
    )
    logger.info("")
    verdict = "rejected" if endogeneity.p_value < est.significance_level else "not rejected"
    logger.info(
        "Wu-Hausman test of exogenous sentiment: statistic %.*f, p-value %.*f (%s at %.2f)",
        s,
        endogeneity.statistic,
        p,
        endogeneity.p_value,
        verdict,
        est.significance_level,
    )
    restrictions = count_overidentifying_restrictions()
    logger.info(
        "Overidentification test: %d overidentifying restrictions "
        "(one instrument for one endogenous regressor), so no test applies",
        restrictions,
    )
    logger.info("")
    logger.info("Figure: %s", describe_path(figure))
    return numbers


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def main(argv: Sequence[str] | None = None) -> None:
    """Run the case study from the command line.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.
    """
    args = parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run_analysis(build_config(args), args.figures_dir, show_summaries=args.summaries)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
