from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from vecm_stat_arb.data.ingestion import MarketData


@dataclass(frozen=True)
class IntradayAdapterConfig:
    source: str
    symbols: tuple[str, ...]
    start: str
    end: str
    frequency: str = "5min"


class IntradayMarketDataAdapter:
    """Interface for Binance, Bybit, Polygon, or Alpaca bar adapters."""

    supported_sources = {"binance", "bybit", "polygon", "alpaca"}

    def __init__(self, config: IntradayAdapterConfig) -> None:
        if config.source not in self.supported_sources:
            raise ValueError(f"Unsupported intraday source: {config.source}")
        self.config = config

    async def load(self) -> MarketData:
        raise NotImplementedError(
            "Intraday adapters require exchange credentials/rate-limit handling. "
            "Implement this interface with normalized OHLCV bars and return MarketData."
        )


def normalize_ohlcv_bars(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    frequency: str,
    missing_policy: str = "ffill",
) -> MarketData:
    """Normalize provider bars to the same MarketData contract used by daily data."""
    common_index = close.index.union(volume.index).sort_values()
    prices = close.reindex(common_index)
    volumes = volume.reindex(common_index)
    if missing_policy == "drop":
        joined = pd.concat({"prices": prices, "volumes": volumes}, axis=1).dropna()
        prices = joined["prices"]
        volumes = joined["volumes"]
    elif missing_policy == "ffill":
        prices = prices.ffill().bfill()
        volumes = volumes.ffill().bfill()
    else:
        raise ValueError("missing_policy must be 'ffill' or 'drop'.")
    return MarketData(prices=prices, volumes=volumes, frequency=frequency)
