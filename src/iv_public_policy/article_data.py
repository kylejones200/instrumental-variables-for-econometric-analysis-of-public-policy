"""Write the data file the article's code reads: ``policy_sentiment_data.csv`` (SIMULATED).

The post calls ``pd.read_csv('policy_sentiment_data.csv')`` from the working directory. The
original file was not published, so this writes the package's seeded simulation under that
name, with the article's columns. Run it from the repo root:

    uv run python -m iv_public_policy.article_data
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from iv_public_policy.config import SimulationConfig
from iv_public_policy.data import COLUMNS, simulate_policy_data

ARTICLE_FILE_NAME = "policy_sentiment_data.csv"  # the name the post's read_csv call uses
LOG_FORMAT = "%(message)s"

logger = logging.getLogger(__name__)


def write_article_data(dest_dir: Path, config: SimulationConfig | None = None) -> Path:
    """Simulate the policy dataset and write it under the article's file name.

    The CSV holds the same rows that ``python -m iv_public_policy`` analyses for the same
    settings, so the post's code and the package report on one dataset.

    Args:
        dest_dir: Directory the article's code runs from (the repo root).
        config: Simulation settings; defaults to ``SimulationConfig()`` (seed 42, 5,000 rows).

    Returns:
        Path of the written CSV.
    """
    frame = simulate_policy_data(config or SimulationConfig())
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / ARTICLE_FILE_NAME
    partial = path.with_suffix(".csv.partial")
    frame.to_csv(partial, index=False, lineterminator="\n")
    partial.replace(path)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Write ``policy_sentiment_data.csv`` into ``--dest-dir`` (default: current directory).

    Args:
        argv: Command line arguments (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(
        prog="python -m iv_public_policy.article_data",
        description=f"Write {ARTICLE_FILE_NAME} (SIMULATED), the file the article's code reads.",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=Path("."),
        help="directory to write into; run the article's code from here (default: .)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    config = SimulationConfig()
    path = write_article_data(args.dest_dir, config)
    logger.info(
        "Wrote %s: SIMULATED data (seed %d, %d rows, columns %s); "
        "the article's original file is not available",
        path,
        config.seed,
        config.n_obs,
        ", ".join(COLUMNS),
    )


if __name__ == "__main__":
    main()
