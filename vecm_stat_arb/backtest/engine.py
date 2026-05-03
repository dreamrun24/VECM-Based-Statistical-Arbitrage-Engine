from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vecm_stat_arb.config import BacktestConfig, CostConfig, ResearchConfig, RiskConfig
from vecm_stat_arb.data import MarketData
from vecm_stat_arb.execution import ExecutionCostModel
from vecm_stat_arb.research import VECMResearchModel
from vecm_stat_arb.risk import RiskManager
from vecm_stat_arb.signals import SignalEngine
from vecm_stat_arb.utils.math import estimate_half_life, max_drawdown, safe_zscore

from .metrics import PerformanceMetrics, compute_metrics

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    gross_pnl: pd.Series
    net_pnl: pd.Series
    costs: pd.DataFrame
    weights: pd.DataFrame
    features: pd.DataFrame
    turnover: pd.Series
    exposure: pd.DataFrame
    model_log: pd.DataFrame
    events: pd.DataFrame
    metrics: PerformanceMetrics
    capacity: pd.DataFrame


class BacktestEngine:
    """Strict daily walk-forward engine: fit on the past, trade next observation."""

    def __init__(
        self,
        research_config: ResearchConfig,
        backtest_config: BacktestConfig,
        cost_config: CostConfig,
        risk_config: RiskConfig,
    ) -> None:
        self.research_config = research_config
        self.backtest_config = backtest_config
        self.model = VECMResearchModel(research_config)
        self.signal_engine = SignalEngine(backtest_config)
        self.execution = ExecutionCostModel(cost_config)
        self.risk = RiskManager(risk_config)
        self.risk_config = risk_config

    def run(self, data: MarketData) -> BacktestResult:
        prices = data.prices[list(data.prices.columns[: self.research_config.basket_size])].copy()
        returns = prices.pct_change(fill_method=None).fillna(0.0)
        dates = prices.index
        weights = pd.DataFrame(0.0, index=dates, columns=prices.columns)
        costs = pd.DataFrame(0.0, index=dates, columns=["spread", "slippage", "fees", "impact", "borrow"])
        features = pd.DataFrame(index=dates, columns=["spread", "zscore", "half_life"], dtype=float)
        gross_pnl = pd.Series(0.0, index=dates)
        net_pnl = pd.Series(0.0, index=dates)
        turnover = pd.Series(0.0, index=dates)
        events: list[dict[str, object]] = []
        model_rows: list[dict[str, object]] = []

        capital = self.backtest_config.initial_capital
        equity = pd.Series(capital, index=dates)
        current_weights = pd.Series(0.0, index=prices.columns)
        state = None
        active_side = 0
        entry_date: pd.Timestamp | None = None
        entry_capital = capital

        start = self.research_config.train_window
        if len(dates) <= start + 2:
            raise ValueError("Not enough data for the configured walk-forward windows.")

        for i in range(start, len(dates)):
            today = dates[i]
            yesterday = dates[i - 1]
            train = prices.iloc[i - self.research_config.train_window : i]

            refit = (
                state is None
                or not self.backtest_config.static_model
                and (i - start) % self.research_config.rebalance_frequency == 0
            )
            if refit:
                state = self.model.fit(train, asof=yesterday)
                model_rows.append(
                    {
                        "date": today,
                        "rank": state.rank,
                        "half_life": state.half_life,
                        "passed": state.passed,
                        "condition": float(train.cov().pipe(lambda x: x.values).diagonal().mean()),
                    }
                )
                if not state.passed:
                    events.append({"date": today, "event": "cointegration_breakdown", "action": "liquidate"})

            spread_series = self.model.compute_spread(prices.iloc[: i + 1], state.beta)
            zscores = safe_zscore(spread_series, self.research_config.zscore_window)
            z = float(zscores.iloc[-2]) if len(zscores) > 1 else 0.0
            spread_std = float(
                spread_series.iloc[:i].tail(self.research_config.zscore_window).std(ddof=0)
            )
            half_life = estimate_half_life(
                spread_series.iloc[:i].tail(self.research_config.half_life_lookback)
            )
            features.loc[today, "spread"] = float(spread_series.iloc[-1])
            features.loc[today, "zscore"] = float(zscores.iloc[-1])
            features.loc[today, "half_life"] = half_life

            _, drawdown = max_drawdown(equity.iloc[:i])
            current_drawdown = float(drawdown.iloc[-1])
            side = 0
            if state.passed:
                side = self.signal_engine.desired_side(today, z)
            else:
                self.signal_engine.reset()

            if side != 0 and not self._valid_half_life(half_life):
                side = 0
                self.signal_engine.reset()
                events.append({"date": today, "event": "half_life_filter", "action": "skip"})

            basket_vol = returns.iloc[max(0, i - self.risk_config.volatility_lookback) : i].mean(axis=1).std()
            vol_history = (
                returns.iloc[:i]
                .mean(axis=1)
                .rolling(self.risk_config.volatility_lookback)
                .std()
                .dropna()
            )
            if len(vol_history) > self.risk_config.volatility_lookback:
                vol_limit = vol_history.quantile(self.risk_config.regime_vol_quantile)
                if basket_vol > vol_limit:
                    side = 0
                    self.signal_engine.reset()
                    events.append({"date": today, "event": "high_volatility_regime", "action": "de_risk"})

            holding_days = 0 if entry_date is None else len(pd.bdate_range(entry_date, today)) - 1
            trade_return = capital / entry_capital - 1.0 if active_side != 0 else 0.0
            stop_loss = active_side != 0 and trade_return <= -self.backtest_config.stop_loss_pct
            if stop_loss:
                side = 0
                self.signal_engine.reset()
                events.append({"date": today, "event": "trade_stop_loss", "action": "liquidate"})
            elif active_side != 0 and side == 0 and holding_days < self.backtest_config.min_holding_days:
                side = active_side
                events.append({"date": today, "event": "min_holding_period", "action": "hold"})

            risk_report = self.risk.target_weights(
                state.beta,
                side,
                returns.iloc[max(0, i - self.risk_config.volatility_lookback) : i],
                current_drawdown,
                enforce=self.backtest_config.enforce_risk,
            )
            target_weights = risk_report.weights
            if risk_report.liquidate or not state.passed:
                target_weights = pd.Series(0.0, index=prices.columns)
                self.signal_engine.reset()
                events.append(
                    {"date": today, "event": risk_report.reason or "cointegration_breakdown", "action": "liquidate"}
                )

            opening_trade = active_side == 0 and side != 0
            if opening_trade:
                vol = returns.iloc[max(0, i - 63) : i].std(ddof=0)
                pre_trade_dollars = (target_weights - current_weights) * capital
                pre_trade_cost = self.execution.estimate(
                    pre_trade_dollars,
                    target_weights,
                    data.adv.loc[today, prices.columns],
                    vol,
                    capital,
                    include_costs=self.backtest_config.include_costs,
                ).total
                expected_profit = self._expected_profit(
                    zscore=z,
                    spread_std=spread_std,
                    gross_exposure=target_weights.abs().sum(),
                    capital=capital,
                )
                if expected_profit < self.backtest_config.min_profit_cost_ratio * pre_trade_cost:
                    target_weights = pd.Series(0.0, index=prices.columns)
                    side = 0
                    self.signal_engine.reset()
                    events.append(
                        {
                            "date": today,
                            "event": "cost_aware_rejection",
                            "action": "skip",
                            "expected_profit": expected_profit,
                            "expected_cost": pre_trade_cost,
                        }
                    )

            daily_ret = returns.loc[today]
            gross = float((current_weights * daily_ret).sum() * capital)
            trades = (target_weights - current_weights) * capital
            vol = returns.iloc[max(0, i - 63) : i].std(ddof=0)
            report = self.execution.estimate(
                trades,
                target_weights,
                data.adv.loc[today, prices.columns],
                vol,
                capital,
                include_costs=self.backtest_config.include_costs,
            )
            net = gross - report.total
            capital += net

            weights.loc[today] = target_weights
            current_weights = target_weights
            if active_side == 0 and side != 0:
                entry_date = today
                entry_capital = capital
            elif active_side != 0 and side == 0:
                entry_date = None
                entry_capital = capital
            active_side = side
            gross_pnl.loc[today] = gross
            net_pnl.loc[today] = net
            equity.loc[today] = capital
            turnover.loc[today] = float(trades.abs().sum() / max(capital, 1.0))
            costs.loc[today] = [report.spread_cost, report.slippage_cost, report.fee_cost, report.impact_cost, report.borrow_cost]

        equity = equity.ffill()
        strat_returns = equity.pct_change(fill_method=None).fillna(0.0)
        exposure = pd.DataFrame(
            {
                "net": weights.sum(axis=1),
                "long": weights.clip(lower=0).sum(axis=1),
                "short": weights.clip(upper=0).sum(axis=1),
                "gross": weights.abs().sum(axis=1),
            }
        )
        capacity = self._capacity_analysis(data, weights, returns, prices.columns)
        return BacktestResult(
            equity=equity,
            returns=strat_returns,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            costs=costs,
            weights=weights,
            features=features,
            turnover=turnover,
            exposure=exposure,
            model_log=pd.DataFrame(model_rows).set_index("date") if model_rows else pd.DataFrame(),
            events=pd.DataFrame(events),
            metrics=compute_metrics(equity, strat_returns, turnover),
            capacity=capacity,
        )

    def _capacity_analysis(
        self,
        data: MarketData,
        weights: pd.DataFrame,
        returns: pd.DataFrame,
        columns: pd.Index,
    ) -> pd.DataFrame:
        rows = []
        for aum in [1e6, 5e6, 10e6, 25e6, 50e6, 100e6, 250e6]:
            trade_dollars = weights.diff().abs().fillna(0.0) * aum
            adv = data.adv[columns].replace(0.0, pd.NA)
            participation = (trade_dollars / adv).clip(lower=0).fillna(0.0)
            impact_drag = (returns[columns].rolling(63).std() * participation.pow(0.5) * trade_dollars).sum(axis=1)
            gross = (weights.shift(1).fillna(0.0) * returns[columns]).sum(axis=1) * aum
            net = gross - impact_drag
            rows.append({"aum": aum, "annual_pnl": float(net.mean() * 252), "avg_participation": float(participation.mean().mean())})
        return pd.DataFrame(rows)

    def _valid_half_life(self, half_life: float) -> bool:
        return bool(
            np.isfinite(half_life)
            and self.research_config.min_half_life <= half_life <= self.research_config.max_half_life
        )

    def _expected_profit(
        self,
        zscore: float,
        spread_std: float,
        gross_exposure: float,
        capital: float,
    ) -> float:
        if not np.isfinite(zscore) or not np.isfinite(spread_std) or spread_std <= 0:
            return 0.0
        convergence_z = max(abs(zscore) - self.backtest_config.exit_z, 0.0)
        return float(convergence_z * spread_std * gross_exposure * capital)
