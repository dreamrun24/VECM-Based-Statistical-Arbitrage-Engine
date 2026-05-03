from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vecm_stat_arb.config import DataConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MarketData:
    prices: pd.DataFrame
    volumes: pd.DataFrame
    frequency: str = "1d"

    @property
    def log_prices(self) -> pd.DataFrame:
        return np.log(self.prices)

    @property
    def returns(self) -> pd.DataFrame:
        return self.prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    @property
    def log_returns(self) -> pd.DataFrame:
        return self.log_prices.diff().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    @property
    def rolling_volatility(self) -> pd.DataFrame:
        return self.returns.rolling(21, min_periods=5).std(ddof=0)

    @property
    def adv(self) -> pd.DataFrame:
        return (self.prices * self.volumes).rolling(21, min_periods=5).mean().ffill()


class AsyncMarketDataIngestor:
    """Async-friendly ingestion layer with deterministic synthetic fallback."""

    def __init__(self, config: DataConfig) -> None:
        self.config = config
        self.config.data_dir.mkdir(parents=True, exist_ok=True)

    async def load(self) -> MarketData:
        price_path = self.config.data_dir / self.config.price_file
        volume_path = self.config.data_dir / self.config.volume_file
        if price_path.exists() and volume_path.exists():
            LOGGER.info("Loading cached market data from %s", self.config.data_dir)
            return MarketData(
                prices=self._clean(pd.read_csv(price_path, index_col=0, parse_dates=True)),
                volumes=self._clean(pd.read_csv(volume_path, index_col=0, parse_dates=True)),
                frequency=self.config.frequency,
            )

        if self.config.use_yfinance:
            try:
                data = await self._download_yfinance()
                self._persist(data)
                return data
            except Exception as exc:  # pragma: no cover - network dependent
                LOGGER.warning("yfinance download failed; falling back to synthetic data: %s", exc)

        data = await asyncio.to_thread(self._generate_synthetic_market)
        self._persist(data)
        return data

    async def _download_yfinance(self) -> MarketData:  # pragma: no cover - optional network path
        import yfinance as yf

        def _download() -> MarketData:
            raw = yf.download(
                list(self.config.symbols),
                start=self.config.start,
                end=self.config.end,
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            prices = raw["Close"].copy()
            volumes = raw["Volume"].copy()
            return MarketData(
                prices=self._clean(prices),
                volumes=self._clean(volumes),
                frequency=self.config.frequency,
            )

        return await asyncio.to_thread(_download)

    def _generate_synthetic_market(self) -> MarketData:
        """Create an 8-asset market with embedded cointegration and realistic noise."""
        rng = np.random.default_rng(7)
        dates = self._common_index()
        n = len(dates)
        symbols = list(self.config.symbols)
        k = len(symbols)

        common = rng.normal(0.00025, 0.009, size=n).cumsum()
        sector = rng.normal(0.0, 0.006, size=(n, 2)).cumsum(axis=0)
        stationary = np.zeros((n, k))
        for j in range(k):
            eps = rng.normal(0, 0.012 + 0.001 * j, n)
            phi = 0.88 - 0.03 * (j % 3)
            for t in range(1, n):
                stationary[t, j] = phi * stationary[t - 1, j] + eps[t]

        loadings = rng.normal(0.9, 0.12, k)
        sector_load = np.column_stack(
            [np.linspace(0.2, 0.8, k), np.linspace(0.8, 0.2, k)]
        )
        log_prices = (
            4.5
            + np.outer(common, loadings)
            + sector @ sector_load.T * 0.35
            + stationary
            + rng.normal(0, 0.002, (n, k))
        )
        prices = pd.DataFrame(np.exp(log_prices), index=dates, columns=symbols)
        volumes = pd.DataFrame(
            rng.lognormal(mean=14.0, sigma=0.45, size=(n, k)),
            index=dates,
            columns=symbols,
        )

        # Inject asynchronous/missing observations, then repair through the same path as live data.
        mask = rng.uniform(size=prices.shape) < 0.003
        prices = prices.mask(mask)
        return MarketData(
            prices=self._clean(prices),
            volumes=self._clean(volumes),
            frequency=self.config.frequency,
        )

    def _clean(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        frame = frame.reindex(self._common_index(frame.index.min(), frame.index.max()))
        frame = frame.apply(pd.to_numeric, errors="coerce")
        frame = self._remove_outliers(frame)
        if self.config.missing_policy == "drop":
            return frame.dropna(how="any")
        if self.config.missing_policy != "ffill":
            raise ValueError("missing_policy must be 'ffill' or 'drop'.")
        return frame.ffill().bfill()

    def _common_index(
        self,
        start: pd.Timestamp | str | None = None,
        end: pd.Timestamp | str | None = None,
    ) -> pd.DatetimeIndex:
        start = start or self.config.start
        end = end or self.config.end
        if self.config.frequency in {"1d", "daily"}:
            return pd.bdate_range(start, end)
        return pd.date_range(start, end, freq=self.config.frequency)

    def _remove_outliers(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Winsorize extreme one-period returns and reconstruct prices."""
        if self.config.outlier_zscore <= 0 or len(frame) < 20:
            return frame
        returns = frame.pct_change(fill_method=None)
        med = returns.rolling(63, min_periods=10).median()
        mad = (returns - med).abs().rolling(63, min_periods=10).median()
        robust_z = 0.6745 * (returns - med) / mad.replace(0.0, np.nan)
        clipped = returns.mask(robust_z.abs() > self.config.outlier_zscore)
        cleaned = frame.iloc[[0]].combine_first(frame.shift(1) * (1.0 + clipped))
        return cleaned.combine_first(frame)

    def _persist(self, data: MarketData) -> None:
        data.prices.to_csv(self.config.data_dir / self.config.price_file)
        data.volumes.to_csv(self.config.data_dir / self.config.volume_file)
        LOGGER.info("Persisted market data to %s", self.config.data_dir)
