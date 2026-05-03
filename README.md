# VECM-Based Statistical Arbitrage Engine

## Overview

This project implements a multi-asset statistical arbitrage strategy based on cointegration and mean reversion.

The system identifies groups of related assets that move together over time and trades temporary deviations from their equilibrium. The focus is on building a **robust, research-driven trading system** that operates under realistic constraints such as transaction costs, market impact, and signal reliability.

---

## Strategy Intuition

Related assets tend to maintain long-term relationships. When these relationships temporarily break, the spread often reverts.

This strategy:

* Models equilibrium relationships using VECM
* Detects deviations using spread and z-score
* Trades only when deviations are statistically significant
* Closes positions when the spread normalizes

---

## Robustness Features

The system is designed to avoid common statistical arbitrage failure modes:

* Cointegration filtering (Johansen test)
* Stricter entry/exit thresholds
* Half-life filtering (tradable signals only)
* Cost-aware execution (reject low edge trades)
* Reduced turnover via cooldown and holding constraints

---

## Data

The pipeline supports both:

* Synthetic data (for reproducibility and debugging)
* Real market data via yfinance (for evaluation)

Data processing includes:

* Timestamp alignment across assets
* Missing value handling (forward fill for small gaps)
* Log price transformation
* Computation of returns, volatility, and average daily volume (ADV)

---

## Methodology

### 1. Cointegration Detection

* Johansen test identifies valid long-term relationships
* Trading is disabled when no cointegration is detected

### 2. VECM Modeling

* Estimates equilibrium relationship (beta)
* Captures speed of adjustment (alpha)

### 3. Signal Construction

* Spread is computed using cointegration weights
* Z-score identifies extreme deviations

**Trading Rules:**

* Enter when |z-score| > 2.5
* Exit when |z-score| < 0.5

### 4. Filtering

Trades are skipped if:

* Cointegration is weak
* Half-life is outside tradable range
* Expected profit does not exceed costs

### 5. Execution & Costs

Includes:

* Bid-ask spread
* Slippage
* Market impact (square-root model)
* Short borrow cost

### 6. Backtesting

* Walk-forward validation
* No look-ahead bias
* Rolling model estimation

---

## Results

After improvements, the strategy shows:

* Positive cumulative returns
* Controlled drawdowns (~1-2%)
* Near market-neutral exposure
* Reduced turnover
* Improved risk-adjusted performance

---

## Key Insights

* Trading less improves performance significantly
* Most losses come from weak or invalid relationships
* Transaction costs are critical in stat-arb strategies
* Signal quality matters more than frequency

---

## Limitations

* Cointegration relationships can break in stressed markets
* Performance depends on asset selection
* Execution model is simplified
* yfinance data is not point-in-time (survivorship bias possible)

---

## Project Structure

```text
VECM/
|-- vecm_stat_arb/
|   |-- data/          # data ingestion and preprocessing
|   |-- research/      # cointegration tests and VECM modeling
|   |-- signals/       # spread, z-score, and trade logic
|   |-- execution/     # cost and market impact modeling
|   |-- risk/          # constraints, neutrality, filters
|   |-- backtest/      # walk-forward simulation
|   |-- reporting/     # plots and tear sheets
|   |-- config/        # strategy and data configs
|   `-- utils/         # helpers and logging
|-- notebooks/         # research notebook
|-- reports/           # outputs (plots, metrics, CSVs)
|-- data/              # cached datasets
|-- scripts/           # runnable scripts
|-- tests/             # basic tests
`-- diagrams/          # architecture diagrams
```

---

## How to Run

### Quick run (fast, minimal)

```bash
python scripts/run_research.py --quick
```

### Quick run with experiments (grid search)

```bash
python scripts/run_research.py --quick --run-experiments
```

### Run with real market data

```bash
python scripts/run_research.py --use-yfinance --run-experiments
```

Outputs (plots, metrics, and tear sheets) are saved in the `/reports` directory.

---

## Future Work

* Point-in-time universe construction
* Live intraday data integration
* Borrow-aware portfolio optimization
* Venue-level execution simulation
* Extended out-of-sample testing

---

## Summary

This project demonstrates how a statistical arbitrage strategy evolves into a more robust system through:

* better signal filtering
* realistic cost modeling
* disciplined trading

The emphasis is on **robustness, reasoning, and real-world constraints**, rather than overfitting performance.

---

## Disclaimer

This project is for research and educational purposes only. Trading involves substantial risk.
