from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vecm_stat_arb.config import ResearchConfig
from vecm_stat_arb.utils.math import normalize_beta

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CointegrationResult:
    rank: int
    beta: pd.Series
    eigenvalues: np.ndarray
    trace_statistics: np.ndarray
    critical_values: np.ndarray
    condition_number: float
    passed: bool


class JohansenTester:
    def __init__(self, config: ResearchConfig) -> None:
        self.config = config

    def fit(self, prices: pd.DataFrame) -> CointegrationResult:
        log_prices = np.log(prices.dropna())
        condition_number = float(np.linalg.cond(log_prices.cov().to_numpy()))
        if condition_number > self.config.max_condition_number:
            LOGGER.warning("Ill-conditioned basket covariance: %.2e", condition_number)

        try:
            from statsmodels.tsa.vector_ar.vecm import coint_johansen

            result = coint_johansen(
                log_prices,
                det_order=self.config.johansen_det_order,
                k_ar_diff=self.config.johansen_k_ar_diff,
            )
            trace = result.lr1
            crit = result.cvt
            crit_col = self.config.johansen_critical_value
            rank = int(np.sum(trace > crit[:, crit_col]))
            beta = normalize_beta(result.evec[:, 0])
            eigen = result.eig
            statistically_significant = bool(trace[0] > crit[0, crit_col])
        except Exception as exc:
            LOGGER.warning("Johansen unavailable/failed; using PCA diagnostic proxy only: %s", exc)
            cov = log_prices.diff().dropna().cov().to_numpy()
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)
            beta = normalize_beta(vecs[:, order[0]])
            rank = 0
            eigen = vals[order]
            trace = np.array([np.nan])
            crit = np.full((1, 3), np.nan)
            statistically_significant = False

        passed = (
            rank >= self.config.min_rank
            and statistically_significant
            and condition_number <= self.config.max_condition_number
        )
        return CointegrationResult(
            rank=rank,
            beta=pd.Series(beta, index=prices.columns, name="beta"),
            eigenvalues=np.asarray(eigen),
            trace_statistics=np.asarray(trace),
            critical_values=np.asarray(crit),
            condition_number=condition_number,
            passed=passed,
        )
