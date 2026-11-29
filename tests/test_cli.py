"""Tests for the command line entry point."""

import logging

from iv_public_policy.cli import build_config, describe_path, main, parse_args
from iv_public_policy.config import REPO_ROOT


def run_cli(tmp_path, *extra):
    output_log = tmp_path / "output.log"
    main(["--output-log", str(output_log), "--figures-dir", str(tmp_path / "figs"), *extra])
    return output_log


def test_cli_logs_key_numbers_and_writes_figure(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    run_cli(tmp_path, "--n-obs", "800")
    out = caplog.text
    assert "First Stage F-Statistic:" in out
    assert "True effect: 0.150" in out
    assert "2SLS:" in out
    assert "Wu-Hausman" in out
    assert (tmp_path / "figs" / "correlation_matrix.png").stat().st_size > 0


def test_cli_output_log_matches_reported_lines(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    output_log = run_cli(tmp_path, "--n-obs", "800")
    text = output_log.read_text(encoding="utf-8")
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)


def test_cli_output_log_is_reproducible(tmp_path):
    first = run_cli(tmp_path, "--n-obs", "800").read_text(encoding="utf-8")
    second = run_cli(tmp_path, "--n-obs", "800").read_text(encoding="utf-8")
    assert first == second


def test_cli_overrides_reach_config():
    cfg = build_config(
        parse_args(["--seed", "5", "--n-obs", "50", "--true-effect", "0.1", "--cov-type", "kernel"])
    )
    assert cfg.simulation.seed == 5
    assert cfg.simulation.n_obs == 50
    assert cfg.simulation.true_sentiment_effect == 0.1
    assert cfg.estimation.cov_type == "kernel"


def test_describe_path_is_repo_relative(tmp_path):
    assert describe_path(REPO_ROOT / "figures" / "x.png") == "figures/x.png"
    assert describe_path(tmp_path / "x.png") == str(tmp_path / "x.png")


def test_cli_output_log_starts_with_simulated_notice(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    first_line = run_cli(tmp_path, "--n-obs", "800").read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("SIMULATED data: seed 42, n = 800, true effect")
