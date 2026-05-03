from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vecm_stat_arb.config import ResearchConfig
from vecm_stat_arb.research.cointegration import CointegrationResult, JohansenTester
from vecm_stat_arb.utils.math import estimate_half_life, safe_zscore

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelState:
    asof: pd.Timestamp
    symbols: tuple[str, ...]
    beta: pd.Series
    alpha: pd.Series
    rank: int
    spread_mean: float
    spread_std: float
    half_life: float
    passed: bool


class VECMResearchModel:
    """Fits Johansen/VECM models and emits equilibrium spread state."""

    def __init__(self, config: ResearchConfig) -> None:
        self.config = config
        self.tester = JohansenTester(config)

    def fit(self, prices: pd.DataFrame, asof: pd.Timestamp | None = None) -> ModelState:
        clean = prices.dropna()
        if len(clean) < max(80, self.config.zscore_window):
            raise ValueError("Insufficient observations for VECM estimation.")
        coint = self.tester.fit(clean)
        spread = self.compute_spread(clean, coint.beta)
        alpha = self._fit_alpha(clean, coint)
        return ModelState(
            asof=asof or clean.index[-1],
            symbols=tuple(clean.columns),
            beta=coint.beta,
            alpha=alpha,
            rank=coint.rank,
            spread_mean=float(spread.tail(self.config.zscore_window).mean()),
            spread_std=float(spread.tail(self.config.zscore_window).std(ddof=0)),
            half_life=estimate_half_life(spread.tail(self.config.half_life_lookback)),
            passed=coint.passed,
        )

    @staticmethod
    def compute_spread(prices: pd.DataFrame, beta: pd.Series) -> pd.Series:
        aligned = np.log(prices[beta.index])
        return aligned @ beta

    def compute_features(self, prices: pd.DataFrame, state: ModelState) -> pd.DataFrame:
        spread = self.compute_spread(prices, state.beta)
        return pd.DataFrame(
            {
                "spread": spread,
                "zscore": safe_zscore(spread, self.config.zscore_window),
                "half_life": spread.rolling(
                    self.config.half_life_lookback,
                    min_periods=max(30, self.config.half_life_lookback // 3),
                ).apply(estimate_half_life, raw=False),
            }
        )

    def _fit_alpha(self, prices: pd.DataFrame, coint: CointegrationResult) -> pd.Series:
        logp = np.log(prices[coint.beta.index])
        ect = (logp.shift(1) @ coint.beta).dropna()
        dlogp = logp.diff().dropna().reindex(ect.index)
        alpha_values: dict[str, float] = {}
        x = np.column_stack([np.ones(len(ect)), ect.to_numpy()])
        for col in dlogp.columns:
            try:
                alpha_values[col] = float(np.linalg.lstsq(x, dlogp[col].to_numpy(), rcond=None)[0][1])
            except np.linalg.LinAlgError:
                alpha_values[col] = np.nan
        return pd.Series(alpha_values, name="alpha")

