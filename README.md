# Prosperity Lag Detector

A small Python research tool for **exploratory lead-lag analysis** on IMC Prosperity price data.

The project tests whether historical returns of one asset are associated with later returns of another asset. It is designed to make the statistical search process explicit and reproducible rather than presenting the strongest in-sample correlation as a trading signal.

The current methodology uses:

1. within-day log returns,
2. a chronological discovery/holdout split,
3. positive-lag Pearson correlations in the discovery period,
4. Benjamini-Hochberg false-discovery-rate correction across all tested directed pair-lag hypotheses,
5. one discovery-selected lag per directed pair,
6. out-of-sample testing at that fixed lag,
7. a second Benjamini-Hochberg correction across the holdout confirmation tests,
8. sign-consistency between discovery and holdout.

A relationship is called **confirmed** only when it passes both corrected stages and retains the same correlation sign.

This is still exploratory statistical analysis. A confirmed correlation is not evidence of profitability, causality, or a deployable prediction rule.

## Why the Repository Was Refactored

The original implementation searched many lags and asset pairs, selected the strongest observed correlation, and then reported the unadjusted p-value of that selected result.

That procedure creates a multiple-testing problem: the more pairs and lags are searched, the easier it is to find apparently significant results by chance.

The current implementation makes the search space and correction scope explicit and separates discovery from out-of-sample confirmation.

## Features

- Prosperity semicolon-delimited price CSV parsing
- Input schema and numeric validation
- Duplicate `(day, timestamp, product)` rejection
- Strictly positive mid-price validation
- Within-day log returns
- No artificial return across day boundaries
- Pairwise alignment for products with missing observations
- Minimum aligned-sample requirements
- Explicit `max_lag < n` validation
- Chronological discovery/holdout split
- Benjamini-Hochberg FDR correction across discovery pair-lag tests
- Fixed-lag out-of-sample confirmation
- Second FDR correction across holdout candidate tests
- Sign-stability requirement
- One-leader, auto-leader, and full directed-matrix modes
- CSV result artifacts
- JSON run metadata
- Summary visualization
- Directed graph containing only out-of-sample confirmed edges
- Pytest coverage threshold
- Ruff formatting/linting
- Dependency audit in CI
- Dependabot

## Requirements

- Python 3.12 or 3.13

Create an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

## Input Format

The analyzer expects standard Prosperity price files containing at least:

```text
day;timestamp;product;mid_price
0;0;ASSET_A;100.0
0;0;ASSET_B;200.0
0;100;ASSET_A;100.4
0;100;ASSET_B;200.1
```

Additional columns are allowed and ignored.

Raw CSV data is gitignored by default.

## Quick Start

Specific leader:

```bash
python prosperity_lag_analyzer.py \
  --files prices_round_5_day_2.csv prices_round_5_day_3.csv \
  --leader PEBBLES_XL \
  --max-lag 20 \
  --min-samples 150 \
  --out-dir output/lag_analysis
```

Full directed matrix:

```bash
python prosperity_lag_analyzer.py \
  --files prices_round_5_day_2.csv prices_round_5_day_3.csv \
  --full-matrix \
  --max-lag 15 \
  --min-samples 150 \
  --out-dir output/lag_analysis
```

Automatically choose three high-variance leader candidates using only discovery rows:

```bash
python prosperity_lag_analyzer.py \
  --files prices_round_5_day_2.csv prices_round_5_day_3.csv \
  --auto-leaders 3
```

Legacy underscore spellings such as `--full_matrix`, `--max_lag`, and `--out_dir` remain accepted.

## CLI Options

| Option | Default | Meaning |
|---|---:|---|
| `--files` | `prices_round_*.csv` | Input files |
| `--leader` | none | Analyze one specified leader |
| `--auto-leaders` | `0` | Choose N discovery-period high-variance leaders |
| `--full-matrix` | off | Analyze every ordered pair |
| `--max-lag` | `20` | Maximum positive lag tested |
| `--alpha` | `0.05` | FDR significance threshold |
| `--test-fraction` | `0.30` | Chronological holdout fraction |
| `--min-samples` | `150` | Minimum aligned observations per pair |
| `--top-n` | `20` | Maximum relationships shown in console/summary plot |
| `--out-dir` | `output/lag_analysis` | Output directory |

If no mode is specified, the analyzer chooses one high-variance leader from the discovery rows only.

## Outputs

Every successful run writes:

| File | Description |
|---|---|
| `discovery_hypotheses.csv` | Every eligible directed pair × positive lag tested in discovery |
| `pair_results.csv` | One discovery-selected lag per eligible directed pair plus holdout result |
| `confirmed_edges.csv` | Only relationships passing discovery FDR, holdout FDR, and sign stability |
| `skipped_pairs.csv` | Pairs excluded because of insufficient aligned data or split size |
| `run_metadata.json` | Input files, mode, configuration, asset list, hypothesis counts, result counts |
| `pair_summary.png` | Discovery vs holdout correlation at each displayed pair's selected lag |
| `confirmed_graph.png` | Directed graph of confirmed relationships, when at least one exists |

No confirmed relationship is also a valid result. In that case `confirmed_edges.csv` is empty and the CLI exits successfully.

## Methodology

### 1. Within-Day Log Returns

For each product:

```text
r_t = log(P_t / P_{t-1})
```

Returns are computed separately within each competition day. The first observation of a new day therefore does not use the final price from the previous day.

### 2. Chronological Split

The return matrix is divided chronologically:

```text
discovery | holdout
   70%    |  30%
```

The default can be changed with `--test-fraction`.

All asset pairs use the same global chronological cutoff.

### 3. Discovery Search

For every requested directed pair `(A, B)` and every positive lag:

```text
k = 1, ..., max_lag
```

the analyzer tests:

```text
corr(A[t], B[t + k])
```

using Pearson correlation.

### 4. Discovery Multiple-Testing Correction

All discovery p-values from the current study are corrected together with Benjamini-Hochberg.

For example, a full study with:

```text
20 assets
15 lags
```

contains:

```text
20 × 19 × 15 = 5,700
```

directed pair-lag hypotheses before data-availability filtering.

The reported discovery q-values therefore reflect the full tested search space, not only the most interesting-looking lag.

### 5. Lag Selection

For each directed pair, the lag with the largest absolute discovery correlation is selected.

The holdout period is not used for this selection.

### 6. Holdout Confirmation

Only pairs whose selected lag survives discovery FDR are tested in the holdout period.

The lag is fixed before holdout evaluation.

Holdout p-values are then corrected across all confirmation candidates using Benjamini-Hochberg.

### 7. Confirmation Rule

A relationship is marked `confirmed` only when:

- its discovery-selected lag survives discovery FDR,
- the same fixed lag survives holdout FDR,
- discovery and holdout correlations have the same sign.

## What “Confirmed” Does Not Mean

A confirmed relationship does **not** establish:

- causality,
- economic profitability,
- a trading edge,
- stable behavior in future market regimes,
- robustness to transaction costs,
- robustness to latency,
- independence from a common latent driver.

It only means the predefined statistical relationship survived this repository's two-stage procedure on the supplied historical data.

## Statistical Limitations

The analyzer uses ordinary Pearson-correlation p-values.

Financial time series can exhibit serial dependence, volatility clustering, non-stationarity, and other violations of simple independent-observation assumptions. Benjamini-Hochberg controls the multiplicity of the tested hypotheses under its assumptions, but it does not repair every possible model misspecification.

The holdout step reduces in-sample selection bias but does not replace a larger walk-forward or economic evaluation.

For that reason, the repository deliberately avoids claims such as “predictive signal”, “profitable stat-arb strategy”, or “proven leader”.

## Tests

Run:

```bash
MPLBACKEND=Agg python -m pytest
```

The suite covers:

- price-file parsing,
- schema failures,
- duplicate observations,
- invalid prices,
- day-boundary return handling,
- Benjamini-Hochberg adjustment,
- lag/sample validation,
- a synthetic known lead-lag relationship,
- out-of-sample confirmation,
- a relationship that exists only in discovery and fails holdout,
- discovery FDR scope,
- insufficient-sample handling,
- pair generation,
- discovery-only auto-leader selection,
- CLI error behavior,
- CLI end-to-end artifact generation.

`lag_analysis.py` is configured to require at least 85% statement coverage.

## Code Quality

```bash
python -m ruff format --check .
python -m ruff check .

python -m compileall \
  -q \
  lag_analysis.py \
  plots.py \
  prosperity_lag_analyzer.py

MPLBACKEND=Agg python -m pytest

python -m pip_audit -r requirements.txt
```

GitHub Actions executes these checks on Python 3.12 and 3.13.

## Project Structure

```text
prosperity-lag-detector/
├── .github/
│   ├── dependabot.yml
│   └── workflows/
│       └── ci.yml
├── tests/
│   ├── test_cli.py
│   └── test_lag_analysis.py
├── lag_analysis.py
├── plots.py
├── prosperity_lag_analyzer.py
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Known Limitations

- Pearson significance assumptions may be imperfect for financial time series.
- Only linear lagged correlation is tested.
- Only positive leader-to-follower lags are searched.
- Pairwise missing-data alignment can reduce usable sample counts.
- No block bootstrap or permutation null is implemented.
- No walk-forward multi-window stability analysis is implemented.
- No transaction-cost or execution model exists.
- No trading strategy or live order execution is implemented.
- Auto-leader selection uses variance as a simple discovery-period heuristic.
- Results depend on the supplied historical sample and chosen configuration.

## Future Research

If this analysis is later integrated into a broader quant-research repository, stronger extensions could include:

- rolling walk-forward validation,
- block-bootstrap or block-permutation inference,
- explicit effect-size stability criteria,
- transaction-cost-aware signal evaluation,
- common-factor controls,
- regime analysis.

These are intentionally outside the Sprint-0 cleanup scope.

## License

MIT License. See [`LICENSE`](LICENSE).