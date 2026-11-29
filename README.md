# Instrumental Variables for Econometric Analysis of Public Policy

Companion code for the Medium article
[Instrumental Variables for Econometric Analysis of Public Policy](https://medium.com/@kyle-t-jones/instrumental-variables-for-econometric-analysis-of-public-policy-729956225201)
(published 2026-07-01). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

Public sentiment drives policy adoption, and policy adoption feeds back into sentiment, so an OLS
regression of adoption on sentiment is biased. The article uses media coverage as an instrument
for sentiment and walks through:

- exploratory correlations between sentiment, media coverage and adoption;
- the first-stage regression of sentiment on media coverage and controls, and its F-statistic
  (above 10 means a strong instrument);
- two-stage least squares (2SLS) for the effect of sentiment on adoption;
- instrument validation: relevance via the first stage, and specification tests.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m iv_public_policy             # key numbers, figures/correlation_matrix.png
uv run python -m iv_public_policy --summaries # also log the full first-stage and 2SLS tables
uv run pytest -q
```

### Run the article's code as published

The post reads `policy_sentiment_data.csv` from the working directory. Write it at the repo root
(**SIMULATED**: the package's seeded generator, seed 42, 5,000 rows, the article's columns; the
same rows the CLI analyses; the file is git-ignored):

```bash
uv run python -m iv_public_policy.article_data
```

Then paste the post's blocks into `uv run python` from the repo root; the line
`data = pd.read_csv('policy_sentiment_data.csv')` reads that file.

Options: `--seed`, `--n-obs`, `--true-effect`, `--media-effect`, `--cov-type`, `--figures-dir`,
`--output-log`. All simulation and estimation settings live in `src/iv_public_policy/config.py`.

## Data

**The data is SIMULATED.** The article reads `policy_sentiment_data.csv`, which was not
published with it and is not recoverable: it is not in
[kylejones200/datasets](https://github.com/kylejones200/datasets) and no other copy of the
original file has been found. Every number below comes from simulated data, and the first line of
[`output.log`](output.log) says so (seed, number of rows, true effect). The package
simulates a dataset with the article's columns (`policy_adoption`, `sentiment`, `media_coverage`,
`control_variables`) from a seeded generator (`data.simulate_policy_data`, seed 42, 5,000 rows):

- an unobserved confounder raises both sentiment and adoption, so sentiment is endogenous;
- media coverage shifts sentiment and reaches adoption only through sentiment, so it is a valid
  instrument;
- adoption is a 0/1 draw whose probability is linear in sentiment, so the linear probability model
  is correctly specified and the true effect (0.15 per unit of sentiment) is known.

## Results

`uv run python -m iv_public_policy` reports (full output in [`output.log`](output.log)):

| Quantity | Value |
|---|---|
| First-stage F-statistic (article's `first_stage_model.fvalue`) | 2314.85, strong instrument |
| Partial F-statistic of `media_coverage` | 3762.81 |
| True effect of sentiment on adoption probability | 0.150 |
| OLS estimate | 0.222 (SE 0.013) |
| 2SLS estimate | 0.175 (SE 0.019, robust) |
| Wu-Hausman test of exogenous sentiment | 10.34, p = 0.0013 |

OLS overstates the effect because of the confounder; 2SLS is centred on the true effect (0.175 is
1.3 standard errors from 0.150 in this sample, and `tests/test_models.py` checks that with 100,000
rows it lands within 0.02). The Wu-Hausman test rejects exogeneity of sentiment, which is why IV
is needed. With one instrument for one endogenous regressor the model is exactly identified, so no
overidentification test (Sargan or Hansen J) is available; it needs at least two instruments.

![Correlation matrix](figures/correlation_matrix.png)

## Article section to code

| Article section | Code |
|---|---|
| Data Description | `data.simulate_policy_data`, column constants in `data.py` |
| Exploratory Data Analysis | `cli.run_analysis` (correlations), `plotting.plot_correlation_matrix` |
| First-Stage Regression | `models.fit_first_stage` |
| Two-Stage Least Squares (2SLS) | `models.fit_iv_2sls`, compared with `models.fit_ols` |
| Validating the Instrument | `models.compute_instrument_partial_f`, `models.run_endogeneity_test`, `models.count_overidentifying_restrictions` |
| All sections | `config.AnalysisConfig`, `cli.main` (`python -m iv_public_policy`) |

## Layout

```
article.md               the post as published
src/iv_public_policy/    config.py, data.py, models.py, plotting.py, cli.py, article.mplstyle
tests/                   data, models (2SLS vs manual two-step, large-sample recovery), CLI
figures/                 correlation_matrix.png, written by the CLI
output.log               report lines from the last CLI run
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT, see [LICENSE](LICENSE).
