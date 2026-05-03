from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vecm_stat_arb.config import CostConfig


@dataclass(frozen=True)
class ExecutionReport:
    spread_cost: float
    slippage_cost: float
    fee_cost: float
    impact_cost: float
    borrow_cost: float

    @property
    def total(self) -> float:
        return self.spread_cost + self.slippage_cost + self.fee_cost + self.impact_cost + self.borrow_cost


class ExecutionCostModel:
    """Realistic daily execution simulator with spread, slippage, fees, impact, and borrow."""

    def __init__(self, config: CostConfig) -> None:
        self.config = config

    def estimate(
        self,
        trades_dollars: pd.Series,
        end_weights: pd.Series,
        adv_dollars: pd.Series,
        daily_vol: pd.Series,
        capital: float,
        include_costs: bool = True,
    ) -> ExecutionReport:
        if not include_costs or trades_dollars.abs().sum() == 0:
            return ExecutionReport(0.0, 0.0, 0.0, 0.0, 0.0)

        traded = trades_dollars.abs()
        spread = traded.sum() * (self.config.bid_ask_bps / 10_000.0) * 0.5
        slippage = traded.sum() * (self.config.slippage_bps / 10_000.0)
        fees = traded.sum() * (self.config.taker_fee_bps / 10_000.0)

        adv = adv_dollars.reindex(trades_dollars.index).replace(0.0, np.nan)
        sigma = daily_vol.reindex(trades_dollars.index).fillna(daily_vol.median()).clip(lower=1e-6)
        participation = (traded / adv).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)
        impact_bps = self.config.impact_coefficient * sigma * np.sqrt(participation)
        impact = float((traded * impact_bps).sum())

        shorts = end_weights[end_weights < 0].abs().sum() * capital
        borrow = shorts * self.config.borrow_rate_annual / self.config.trading_days
        return ExecutionReport(float(spread), float(slippage), float(fees), impact, float(borrow))

