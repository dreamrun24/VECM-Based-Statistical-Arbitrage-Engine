from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vecm_stat_arb.backtest import BacktestEngine
from vecm_stat_arb.config import BacktestConfig, CostConfig, DataConfig, ResearchConfig, RiskConfig
from vecm_stat_arb.data import AsyncMarketDataIngestor
from vecm_stat_arb.reporting import TearSheetBuilder
from vecm_stat_arb.research.experiments import run_experiment_grid
from vecm_stat_arb.utils.logging import configure_logging
from scripts.write_diagnostics import main as write_diagnostics


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run VECM statistical arbitrage research pipeline.")
    parser.add_argument("--use-yfinance", action="store_true", help="Download daily ETF data via yfinance.")
    parser.add_argument("--run-experiments", action="store_true", help="Run experiment/ablation/sensitivity grid.")
    parser.add_argument("--quick", action="store_true", help="Use a shorter synthetic sample for smoke tests.")
    args = parser.parse_args()

    configure_logging()
    data_cfg = DataConfig(use_yfinance=args.use_yfinance)
    if args.quick:
        data_cfg = replace(data_cfg, start="2018-01-01", end="2022-12-31")

    market = await AsyncMarketDataIngestor(data_cfg).load()
    research = ResearchConfig()
    backtest = BacktestConfig()
    costs = CostConfig()
    risk = RiskConfig()

    engine = BacktestEngine(research, backtest, costs, risk)
    result = engine.run(market)
    paths = TearSheetBuilder(Path("reports/figures")).build_all(result)

    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    result.equity.to_csv(reports / "equity_curve.csv")
    result.costs.to_csv(reports / "costs.csv")
    result.weights.to_csv(reports / "weights.csv")
    result.events.to_csv(reports / "events.csv", index=False)
    result.capacity.to_csv(reports / "capacity.csv", index=False)

    metrics = result.metrics.__dict__
    with (reports / "metrics.md").open("w", encoding="utf-8") as fh:
        fh.write("# Backtest Metrics\n\n")
        for key, value in metrics.items():
            fh.write(f"- **{key}**: {value:.6f}\n" if isinstance(value, float) else f"- **{key}**: {value}\n")

    if args.run_experiments:
        logging.info("Running experiment grid; this can take a few minutes.")
        experiments = run_experiment_grid(market, research, backtest, costs, risk)
        experiments.to_csv(reports / "experiments.csv", index=False)

    write_diagnostics()
    logging.info("Completed pipeline. Generated %d figures under %s", len(paths), Path("reports/figures"))
    logging.info("Metrics: %s", metrics)


if __name__ == "__main__":
    asyncio.run(main())
