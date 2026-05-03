from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vecm_stat_arb.utils.math import max_drawdown


@dataclass(frozen=True)
class PerformanceMetrics:
    total_return: float
    annual_return: float
    annual_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    turnover: float
    trade_count: int


def compute_metrics(equity: pd.Series, returns: pd.Series, turnover: pd.Series) -> PerformanceMetrics:
    clean = returns.dropna()
    years = max(len(clean) / 252, 1e-9)
    total = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    annual_return = float((1.0 + total) ** (1.0 / years) - 1.0)
    annual_vol = float(clean.std(ddof=0) * np.sqrt(252))
    sharpe = float((clean.mean() * 252) / annual_vol) if annual_vol > 0 else float("nan")
    downside = clean[clean < 0].std(ddof=0) * np.sqrt(252)
    sortino = float((clean.mean() * 252) / downside) if downside > 0 else float("nan")
    mdd, _ = max_drawdown(equity)
    calmar = float(annual_return / abs(mdd)) if mdd < 0 else float("nan")
    return PerformanceMetrics(
        total_return=total,
        annual_return=annual_return,
        annual_vol=annual_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=mdd,
        calmar=calmar,
        turnover=float(turnover.sum()),
        trade_count=int((turnover > 0).sum()),
    )

