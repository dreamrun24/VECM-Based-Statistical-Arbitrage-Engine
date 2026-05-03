from __future__ import annotations

from dataclasses import replace

import pandas as pd

from vecm_stat_arb.backtest import BacktestEngine
from vecm_stat_arb.config import BacktestConfig, CostConfig, ResearchConfig, RiskConfig
from vecm_stat_arb.data import MarketData


def run_experiment_grid(
    data: MarketData,
    research: ResearchConfig,
    backtest: BacktestConfig,
    costs: CostConfig,
    risk: RiskConfig,
) -> pd.DataFrame:
    """Run the required methodology grid and ablations."""
    rows: list[dict[str, object]] = []
    cases: list[tuple[str, ResearchConfig, BacktestConfig, CostConfig]] = []

    for basket_size in range(3, min(8, len(data.prices.columns)) + 1):
        cases.append((f"basket_{basket_size}", replace(research, basket_size=basket_size), backtest, costs))
    for freq in (5, 21, 63):
        cases.append((f"rebalance_{freq}d", replace(research, rebalance_frequency=freq), backtest, costs))
    cases.extend(
        [
            ("no_cost_model", research, replace(backtest, include_costs=False), costs),
            ("static_vecm", research, replace(backtest, static_model=True), costs),
            ("no_risk_constraints", research, replace(backtest, enforce_risk=False), costs),
        ]
    )
    for entry_z in (1.5, 2.0, 2.5):
        cases.append((f"entry_z_{entry_z}", research, replace(backtest, entry_z=entry_z), costs))
    for window in (252, 504, 756):
        if len(data.prices) > window + 100:
            cases.append((f"window_{window}", replace(research, train_window=window), backtest, costs))
    for bid_ask in (1.0, 2.0, 5.0):
        cases.append((f"cost_{bid_ask}bps", research, backtest, replace(costs, bid_ask_bps=bid_ask)))

    seen = set()
    for name, r_cfg, b_cfg, c_cfg in cases:
        key = (name, r_cfg, b_cfg, c_cfg)
        if key in seen:
            continue
        seen.add(key)
        engine = BacktestEngine(r_cfg, b_cfg, c_cfg, risk)
        result = engine.run(data)
        m = result.metrics
        rows.append(
            {
                "experiment": name,
                "basket_size": r_cfg.basket_size,
                "rebalance_frequency": r_cfg.rebalance_frequency,
                "train_window": r_cfg.train_window,
                "include_costs": b_cfg.include_costs,
                "rolling_vecm": not b_cfg.static_model,
                "risk_constraints": b_cfg.enforce_risk,
                "entry_z": b_cfg.entry_z,
                "bid_ask_bps": c_cfg.bid_ask_bps,
                "sharpe": m.sharpe,
                "sortino": m.sortino,
                "max_drawdown": m.max_drawdown,
                "calmar": m.calmar,
                "turnover": m.turnover,
                "trade_count": m.trade_count,
                "total_return": m.total_return,
            }
        )
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False)
