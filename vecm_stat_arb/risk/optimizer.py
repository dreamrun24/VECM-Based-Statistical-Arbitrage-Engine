from __future__ import annotations

import logging

import pandas as pd

from vecm_stat_arb.config import RiskConfig

LOGGER = logging.getLogger(__name__)


class PortfolioOptimizer:
    """Project desired weights into a neutral, capped, gross-limited feasible set."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    def project(self, target: pd.Series) -> pd.Series:
        try:
            import cvxpy as cp

            w = cp.Variable(len(target))
            desired = target.to_numpy()
            objective = cp.Minimize(cp.sum_squares(w - desired))
            constraints = [
                cp.sum(w) == 0.0,
                cp.abs(w) <= self.config.max_asset_weight,
                cp.norm1(w) <= self.config.max_gross_leverage,
            ]
            problem = cp.Problem(objective, constraints)
            problem.solve(solver=cp.CLARABEL, verbose=False)
            if w.value is None:
                raise ValueError(f"cvxpy failed with status {problem.status}")
            return pd.Series(w.value, index=target.index)
        except Exception as exc:
            LOGGER.warning("cvxpy projection failed; using deterministic fallback: %s", exc)
            projected = target.clip(-self.config.max_asset_weight, self.config.max_asset_weight)
            projected = projected - projected.mean()
            gross = projected.abs().sum()
            if gross > self.config.max_gross_leverage:
                projected *= self.config.max_gross_leverage / gross
            return projected

