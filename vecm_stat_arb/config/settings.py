from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    symbols: tuple[str, ...] = ("XLE", "XLF", "XLK", "XLV", "XLI", "XLY", "XLP", "XLU")
    start: str = "2015-01-01"
    end: str = "2025-12-31"
    frequency: str = "1d"
    source: str = "synthetic"
    data_dir: Path = Path("data")
    price_file: str = "prices.csv"
    volume_file: str = "volumes.csv"
    use_yfinance: bool = False
    missing_policy: str = "ffill"
    outlier_zscore: float = 8.0
    rolling_vol_window: int = 21


@dataclass(frozen=True)
class ResearchConfig:
    basket_size: int = 6
    train_window: int = 252
    rebalance_frequency: int = 21
    johansen_det_order: int = 0
    johansen_k_ar_diff: int = 1
    min_rank: int = 1
    johansen_critical_value: int = 1
    max_condition_number: float = 1e8
    zscore_window: int = 63
    half_life_lookback: int = 126
    min_half_life: float = 1.0
    max_half_life: float = 10.0


@dataclass(frozen=True)
class CostConfig:
    bid_ask_bps: float = 2.0
    slippage_bps: float = 1.0
    maker_fee_bps: float = 0.2
    taker_fee_bps: float = 0.8
    borrow_rate_annual: float = 0.03
    impact_coefficient: float = 1.0
    trading_days: int = 252


@dataclass(frozen=True)
class RiskConfig:
    target_vol_annual: float = 0.06
    max_asset_weight: float = 0.10
    max_gross_leverage: float = 0.8
    max_drawdown_stop: float = 0.20
    volatility_lookback: int = 63
    neutrality_tolerance: float = 1e-6
    regime_vol_quantile: float = 0.90


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000_000.0
    entry_z: float = 2.5
    exit_z: float = 0.5
    cooldown_days: int = 10
    min_holding_days: int = 5
    stop_loss_pct: float = 0.02
    min_profit_cost_ratio: float = 3.0
    allow_short: bool = True
    static_model: bool = False
    include_costs: bool = True
    enforce_risk: bool = True


@dataclass(frozen=True)
class Settings:
    data: DataConfig = field(default_factory=DataConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
