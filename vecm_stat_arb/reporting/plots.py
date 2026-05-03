from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from vecm_stat_arb.backtest import BacktestResult
from vecm_stat_arb.utils.math import max_drawdown


class TearSheetBuilder:
    def __init__(self, output_dir: Path = Path("reports/figures")) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid", context="talk")

    def build_all(self, result: BacktestResult) -> list[Path]:
        paths = [
            self.equity_drawdown(result),
            self.spread_zscore(result),
            self.rolling_risk(result),
            self.turnover_trade_frequency(result),
            self.exposures(result),
            self.pnl_attribution(result),
            self.breakdowns(result),
            self.capacity(result),
            self.half_life_distribution(result),
            self.residual_diagnostics(result),
        ]
        return paths

    def equity_drawdown(self, result: BacktestResult) -> Path:
        _, dd = max_drawdown(result.equity)
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        result.equity.plot(ax=axes[0], color="#0f766e", title="Equity Curve")
        dd.plot(ax=axes[1], color="#b91c1c", title="Drawdown")
        axes[0].set_ylabel("Portfolio Value")
        axes[1].set_ylabel("Drawdown")
        return self._save(fig, "equity_drawdown.png")

    def spread_zscore(self, result: BacktestResult) -> Path:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        result.features["spread"].plot(ax=axes[0], color="#334155", title="Cointegration Spread")
        result.features["zscore"].plot(ax=axes[1], color="#2563eb", title="Spread Z-score")
        axes[1].axhline(2.0, color="#dc2626", linestyle="--")
        axes[1].axhline(-2.0, color="#dc2626", linestyle="--")
        axes[1].axhline(0.0, color="#111827", linewidth=0.8)
        return self._save(fig, "spread_zscore.png")

    def rolling_risk(self, result: BacktestResult) -> Path:
        rolling_sharpe = result.returns.rolling(126).mean() / result.returns.rolling(126).std() * (252**0.5)
        rolling_vol = result.returns.rolling(63).std() * (252**0.5)
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        rolling_sharpe.plot(ax=axes[0], color="#7c3aed", title="Rolling Sharpe Ratio")
        rolling_vol.plot(ax=axes[1], color="#ea580c", title="Rolling Volatility")
        return self._save(fig, "rolling_risk.png")

    def turnover_trade_frequency(self, result: BacktestResult) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        result.turnover.plot(ax=axes[0], color="#0891b2", title="Turnover Over Time")
        sns.histplot(result.turnover[result.turnover > 0], bins=30, ax=axes[1], color="#0891b2")
        axes[1].set_title("Trade Frequency / Turnover Histogram")
        return self._save(fig, "turnover_trade_frequency.png")

    def exposures(self, result: BacktestResult) -> Path:
        fig, ax = plt.subplots(figsize=(12, 6))
        result.exposure[["net", "long", "short"]].plot(ax=ax, title="Net and Long/Short Exposure")
        ax.set_ylabel("Weight")
        return self._save(fig, "exposures.png")

    def pnl_attribution(self, result: BacktestResult) -> Path:
        fig, ax = plt.subplots(figsize=(12, 6))
        pd.DataFrame(
            {
                "gross_pnl": result.gross_pnl.cumsum(),
                "net_pnl": result.net_pnl.cumsum(),
                "costs": result.costs.sum(axis=1).cumsum(),
            }
        ).plot(ax=ax, title="PnL Attribution: Gross vs Net After Costs")
        ax.set_ylabel("USD")
        return self._save(fig, "pnl_attribution.png")

    def breakdowns(self, result: BacktestResult) -> Path:
        fig, ax = plt.subplots(figsize=(12, 6))
        result.equity.plot(ax=ax, color="#0f766e", title="Cointegration Breakdown / Liquidation Markers")
        if not result.events.empty:
            for _, row in result.events.iterrows():
                date = pd.Timestamp(row["date"])
                if date in result.equity.index:
                    ax.scatter(date, result.equity.loc[date], marker="v", color="#dc2626", s=80)
        return self._save(fig, "breakdown_markers.png")

    def capacity(self, result: BacktestResult) -> Path:
        fig, ax1 = plt.subplots(figsize=(12, 6))
        ax2 = ax1.twinx()
        result.capacity.plot(x="aum", y="annual_pnl", ax=ax1, marker="o", color="#2563eb", legend=False)
        result.capacity.plot(x="aum", y="avg_participation", ax=ax2, marker="s", color="#dc2626", legend=False)
        ax1.set_xscale("log")
        ax1.set_title("Capacity Analysis: PnL vs AUM / Impact Scaling")
        ax1.set_ylabel("Annual PnL")
        ax2.set_ylabel("Average ADV Participation")
        return self._save(fig, "capacity.png")

    def half_life_distribution(self, result: BacktestResult) -> Path:
        fig, ax = plt.subplots(figsize=(10, 6))
        values = result.features["half_life"].replace([float("inf"), -float("inf")], pd.NA).dropna()
        sns.histplot(values, bins=30, ax=ax, color="#16a34a")
        ax.set_title("Half-life Distribution of Mean Reversion")
        ax.set_xlabel("Business days")
        return self._save(fig, "half_life_distribution.png")

    def residual_diagnostics(self, result: BacktestResult) -> Path:
        residual = result.features["spread"].dropna()
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(residual, bins=40, kde=True, ax=axes[0], color="#475569")
        pd.plotting.autocorrelation_plot(residual, ax=axes[1])
        axes[0].set_title("Spread Residual Histogram")
        axes[1].set_title("Residual Autocorrelation")
        return self._save(fig, "residual_diagnostics.png")

    def _save(self, fig: plt.Figure, name: str) -> Path:
        path = self.output_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return path

