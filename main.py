#!/usr/bin/env python3
"""
Instrumental Variables for Econometric Analysis of Public Policy

Main entry point: simulates the public-sentiment / policy-adoption case
study and compares OLS and 2SLS estimates of the effect of sentiment on
policy support.
"""

import argparse
import logging
from pathlib import Path

import yaml

from src.core import (
    fit_first_stage,
    fit_iv_2sls,
    fit_ols,
    generate_synthetic_data,
    plot_correlation_heatmap,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_config(config_path: Path | None = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Instrumental Variables for Econometric Analysis of Public Policy"
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config file")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Output directory"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(config["output"]["figures_dir"])
    )
    output_dir.mkdir(exist_ok=True)

    df = generate_synthetic_data(
        n_samples=config["data"]["n_samples"],
        instrument_strength=config["data"]["instrument_strength"],
        confound_strength=config["data"]["confound_strength"],
        treatment_effect=config["data"]["treatment_effect"],
        seed=config["data"]["seed"],
    )

    first_stage = fit_first_stage(df)
    logging.info(f"First-stage F-statistic (instrument relevance): {first_stage.fvalue:.2f}")

    ols_result = fit_ols(df)
    iv_result = fit_iv_2sls(df)

    logging.info(f"True treatment effect:   {config['data']['treatment_effect']:.3f}")
    logging.info(f"OLS estimate (biased):    {ols_result.params['sentiment']:.3f}")
    logging.info(f"2SLS estimate:            {iv_result.params['sentiment']:.3f}")

    plot_correlation_heatmap(
        df,
        output_dir / "correlation_matrix.png",
        figsize=tuple(config["output"]["figsize"]),
    )

    logging.info(f"\nAnalysis complete. Figures saved to {output_dir}")


if __name__ == "__main__":
    main()
