"""Hypothesis A - XAUUSD H1 trend-aligned Donchian breakout with expanding volatility.

Rules at H1 bar ``t`` close (Bid/Ask mid; textbook specification, nothing fitted):

* Session: the execution bar ``t+1`` opens in ``[07:00, 18:00)`` UTC (no rollover hours).
* Trend: ``EMA(20) > EMA(50)`` of mid-close for longs, ``EMA(20) < EMA(50)`` for shorts.
* Breakout: mid-close strictly above the prior 20-bar high ``high.shift(1).rolling(20).max()``
  (long) or strictly below the prior 20-bar low (short).
* Volatility expansion: ``ATR(14) > ATR(14).rolling(20).mean()``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategy.base import H1_DELTA, CausalStrategy, atr, ema, in_utc_window, mid_bars

__all__ = ["GoldDonchianBreakout", "GoldDonchianParams"]


@dataclass(frozen=True, slots=True)
class GoldDonchianParams:
    channel: int = 20
    ema_fast: int = 20
    ema_slow: int = 50
    atr_period: int = 14
    atr_mean_window: int = 20
    session: tuple[tuple[int, int], tuple[int, int]] = ((7, 0), (18, 0))


class GoldDonchianBreakout(CausalStrategy):
    symbol = "XAUUSD"
    name = "gold_donchian_breakout"

    def __init__(self, params: GoldDonchianParams | None = None) -> None:
        self.params = GoldDonchianParams() if params is None else params

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        m = mid_bars(bars)
        idx = pd.DatetimeIndex(m.index)
        o, h, lo, c = m["open"], m["high"], m["low"], m["close"]
        atr14 = atr(m, p.atr_period)
        atr_mean = atr14.rolling(p.atr_mean_window, min_periods=p.atr_mean_window).mean()
        fast = ema(c, p.ema_fast)
        slow = ema(c, p.ema_slow)
        prior_high = h.shift(1).rolling(p.channel, min_periods=p.channel).max()
        prior_low = lo.shift(1).rolling(p.channel, min_periods=p.channel).min()

        entry_time = pd.DatetimeIndex(idx + H1_DELTA)
        in_session = in_utc_window(entry_time, *p.session)
        valid = (
            atr14.notna() & atr_mean.notna() & fast.notna() & slow.notna() & prior_high.notna()
            & prior_low.notna()
        ).to_numpy()
        expanding = (atr14 > atr_mean).to_numpy()
        long = ((fast > slow) & (c > prior_high)).to_numpy()
        short = ((fast < slow) & (c < prior_low)).to_numpy()
        gate = valid & in_session & expanding
        signal = np.where(gate & long, 1, np.where(gate & short, -1, 0)).astype(np.int8)

        channel_w = prior_high - prior_low
        out = pd.DataFrame(index=m.index)
        out["signal"] = signal
        out["atr_14"] = atr14
        out["feat_breakout_up_atr"] = (c - prior_high) / atr14
        out["feat_breakout_dn_atr"] = (prior_low - c) / atr14
        out["feat_channel_width_atr"] = channel_w / atr14
        out["feat_ema_gap_atr"] = (fast - slow) / atr14
        out["feat_ema_fast_slope_atr"] = (fast - fast.shift(1)) / atr14
        out["feat_atr_expansion"] = atr14 / atr_mean
        out["feat_body_frac"] = (c - o) / (h - lo).where(h - lo > 0.0)
        out["feat_range_atr"] = (h - lo) / atr14
        out["feat_close_pos_channel"] = (c - prior_low) / channel_w.where(channel_w > 0.0)
        out["feat_spread_atr"] = bars["spread"].astype(float) / atr14
        out["feat_hour_utc"] = entry_time.hour.to_numpy(dtype=float)
        out["feat_dow"] = entry_time.day_of_week.to_numpy(dtype=float)
        return out
