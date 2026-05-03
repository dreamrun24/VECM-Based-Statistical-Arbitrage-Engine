from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd

from vecm_stat_arb.backtest import BacktestEngine
from vecm_stat_arb.config import BacktestConfig, CostConfig, DataConfig, ResearchConfig, RiskConfig
from vecm_stat_arb.data import AsyncMarketDataIngestor
from vecm_stat_arb.risk import RiskManager


def test_walk_forward_smoke():
    data_cfg = DataConfig(
        start="2019-01-01",
        end="2021-12-31",
        data_dir=Path("data/test_smoke"),
        symbols=("A", "B", "C", "D", "E", "F"),
    )
    market = asyncio.run(AsyncMarketDataIngestor(data_cfg).load())
    research = ResearchConfig(train_window=252, rebalance_frequency=21, basket_size=4)
    result = BacktestEngine(research, BacktestConfig(), CostConfig(), RiskConfig()).run(market)
    assert result.equity.notna().all()
    assert result.weights.shape[1] == 4
    assert "impact" in result.costs.columns
    assert result.weights.sum(axis=1).abs().max() < 1e-6


def test_spread_side_mapping_is_not_inverted():
    beta = pd.Series({"A": 0.30, "B": -0.20, "C": -0.10})
    returns = pd.DataFrame(0.0, index=range(10), columns=beta.index)
    manager = RiskManager(RiskConfig())
    buy_spread = manager.target_weights(beta, side=1, returns_window=returns, current_drawdown=0.0).weights
    short_spread = manager.target_weights(beta, side=-1, returns_window=returns, current_drawdown=0.0).weights
    assert buy_spread["A"] > 0
    assert short_spread["A"] < 0
