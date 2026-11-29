"""Tests for the article data command: the SIMULATED CSV the post's code reads."""

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from iv_public_policy import article_data
from iv_public_policy.config import SimulationConfig
from iv_public_policy.data import COLUMNS, simulate_policy_data

REPO_ROOT = Path(__file__).resolve().parents[1]
FENCE_PATTERN = re.compile(r"```[^\n]*\n(.*?)```", re.S)
SMALL = SimulationConfig(n_obs=400)


def read_article_fences(*needles: str) -> list[str]:
    fences = FENCE_PATTERN.findall((REPO_ROOT / "article.md").read_text(encoding="utf-8"))
    return [next(fence for fence in fences if needle in fence) for needle in needles]


def test_written_csv_matches_the_simulation(tmp_path: Path) -> None:
    path = article_data.write_article_data(tmp_path, SMALL)
    assert path == tmp_path / "policy_sentiment_data.csv"
    frame = pd.read_csv(path)
    assert list(frame.columns) == COLUMNS
    pd.testing.assert_frame_equal(frame, simulate_policy_data(SMALL))


def test_main_logs_simulated(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.INFO)
    article_data.main(["--dest-dir", str(tmp_path)])
    assert "SIMULATED" in caplog.text
    assert (tmp_path / "policy_sentiment_data.csv").exists()


def test_article_first_stage_runs_on_written_file(tmp_path: Path, monkeypatch) -> None:
    article_data.write_article_data(tmp_path, SMALL)
    monkeypatch.chdir(tmp_path)
    # The post's import block also loads seaborn and linearmodels; the first-stage
    # blocks need only these.
    namespace: dict = {"pd": pd, "np": np, "sm": sm}
    for fence in read_article_fences(
        "pd.read_csv('policy_sentiment_data.csv')",
        "X_first_stage = sm.add_constant",
        "first_stage_model = sm.OLS",
        "f_statistic = first_stage_model.fvalue",
    ):
        exec(fence, namespace)
    assert len(namespace["data"]) == SMALL.n_obs
    assert namespace["f_statistic"] > 10  # the article's strong-instrument rule of thumb
