from __future__ import annotations

import numpy as np
import pandas as pd


def safe_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=max(10, window // 3)).mean()
    std = series.rolling(window, min_periods=max(10, window // 3)).std(ddof=0)
    return ((series - mean) / std.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Series]:
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    return float(drawdown.min()), drawdown


def annualized_vol(returns: pd.Series, periods: int = 252) -> float:
    return float(returns.std(ddof=0) * np.sqrt(periods))


def estimate_half_life(spread: pd.Series) -> float:
    """Estimate OU half-life via delta spread regression."""
    x = spread.dropna()
    if len(x) < 20:
        return float("nan")
    lagged = x.shift(1).dropna()
    delta = x.diff().dropna().reindex(lagged.index)
    design = np.column_stack([np.ones(len(lagged)), lagged.to_numpy()])
    try:
        beta = np.linalg.lstsq(design, delta.to_numpy(), rcond=None)[0][1]
    except np.linalg.LinAlgError:
        return float("nan")
    if beta >= 0:
        return float("inf")
    return float(-np.log(2.0) / beta)


def normalize_beta(beta: np.ndarray) -> np.ndarray:
    beta = np.asarray(beta, dtype=float)
    denom = np.sum(np.abs(beta))
    if denom <= 0 or not np.isfinite(denom):
        raise ValueError("Cannot normalize invalid beta vector.")
    beta = beta / denom
    return beta - beta.mean()

