from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vecm_stat_arb.config import RiskConfig
from vecm_stat_arb.risk.optimizer import PortfolioOptimizer

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskReport:
    weights: pd.Series
    gross: float
    net: float
    long_exposure: float
    short_exposure: float
    liquidate: bool
    reason: str | None = None


class RiskManager:
    def __init__(self, config: RiskConfig) -> None:
        self.config = config
        self.optimizer = PortfolioOptimizer(config)

    def target_weights(
        self,
        raw_beta: pd.Series,
        side: int,
        returns_window: pd.DataFrame,
        current_drawdown: float,
        enforce: bool = True,
        unavailable: set[str] | None = None,
    ) -> RiskReport:
        unavailable = unavailable or set()
        symbols = [s for s in raw_beta.index if s not in unavailable]
        weights = pd.Series(0.0, index=raw_beta.index)

        if current_drawdown <= -self.config.max_drawdown_stop:
            return self._report(weights, True, "max_drawdown_stop")
        if side == 0:
            return self._report(weights, False, None)

        beta = raw_beta.loc[symbols].copy()
        if len(beta) < 2:
            return self._report(weights, True, "insufficient_assets")

        beta = beta - beta.mean()
        if beta.abs().sum() == 0:
            return self._report(weights, True, "invalid_beta")

        # side=+1 buys the cointegration spread; side=-1 shorts it.
        target = side * beta / beta.abs().sum()
        if enforce:
            target = self._enforce_constraints(target, returns_window[symbols])

        weights.loc[target.index] = target
        return self._report(weights, False, None)

    def _enforce_constraints(self, weights: pd.Series, returns_window: pd.DataFrame) -> pd.Series:
        w = self.optimizer.project(weights)

        vol = self._portfolio_vol(w, returns_window)
        target_daily = self.config.target_vol_annual / np.sqrt(252)
        if np.isfinite(vol) and vol > target_daily and vol > 0:
            w *= target_daily / vol
        return w

    @staticmethod
    def _portfolio_vol(weights: pd.Series, returns_window: pd.DataFrame) -> float:
        if len(returns_window) < 5:
            return float("nan")
        cov = returns_window.cov().reindex(index=weights.index, columns=weights.index).fillna(0.0)
        return float(np.sqrt(max(weights.to_numpy() @ cov.to_numpy() @ weights.to_numpy(), 0.0)))

    def _report(self, weights: pd.Series, liquidate: bool, reason: str | None) -> RiskReport:
        return RiskReport(
            weights=weights,
            gross=float(weights.abs().sum()),
            net=float(weights.sum()),
            long_exposure=float(weights.clip(lower=0).sum()),
            short_exposure=float(weights.clip(upper=0).sum()),
            liquidate=liquidate,
            reason=reason,
        )
