from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vecm_stat_arb.config import BacktestConfig


@dataclass
class SignalState:
    active_side: int = 0
    cooldown_until: pd.Timestamp | None = None


class SignalEngine:
    """Stateful mean-reversion signal generator with exit and cooldown logic."""

    def __init__(self, config: BacktestConfig) -> None:
        self.config = config
        self.state = SignalState()

    def reset(self) -> None:
        self.state = SignalState()

    def desired_side(self, date: pd.Timestamp, zscore: float) -> int:
        if not np.isfinite(zscore):
            return self.state.active_side
        if self.state.cooldown_until is not None and date <= self.state.cooldown_until:
            return 0

        side = self.state.active_side
        if side == 0:
            if zscore >= self.config.entry_z:
                side = -1
            elif zscore <= -self.config.entry_z:
                side = 1
        elif abs(zscore) <= self.config.exit_z:
            side = 0
            self.state.cooldown_until = date + pd.offsets.BDay(self.config.cooldown_days)

        self.state.active_side = side
        return side

