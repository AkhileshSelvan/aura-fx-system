"""Hypothesis B - XAUUSD H1 trend-pullback continuation (EMA20 touch inside an ADX trend).

Rules at H1 bar ``t`` close (Bid/Ask mid; textbook specification, nothing fitted):

* Session: the execution bar ``t+1`` opens in ``[07:00, 18:00)`` UTC.
* Trend: ``EMA(20) > EMA(50)`` and ``ADX(14) >= 20`` (up) / ``EMA(20) < EMA(50)`` and
  ``ADX(14) >= 20`` (down).
* Long: ``low_t <= EMA20_t`` (dip into the fast mean) while ``low_t > EMA50_t`` (the slow mean
  holds), and the bar closes bullish (``close > open``) back above ``EMA20``.
* Short (mirror): ``high_t >= EMA20_t`` while ``high_t < EMA50_t``, bearish close below EMA20.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategy.base import H1_DELTA, CausalStrategy, adx, atr, ema, in_utc_window, mid_bars

__all__ = ["GoldTrendPullback", "GoldTrendPullbackParams"]


@dataclass(frozen=True, slots=True)
class GoldTrendPullbackParams:
    ema_fast: int = 20
    ema_slow: int = 50
    adx_period: int = 14
    min_adx: float = 20.0
    atr_period: int = 14
    session: tuple[tuple[int, int], tuple[int, int]] = ((7, 0), (18, 0))


class GoldTrendPullback(CausalStrategy):
    symbol = "XAUUSD"
    name = "gold_trend_pullback"

    def __init__(self, params: GoldTrendPullbackParams | None = None) -> None:
        self.params = GoldTrendPullbackParams() if params is None else params

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        m = mid_bars(bars)
        idx = pd.DatetimeIndex(m.index)
        o, h, lo, c = m["open"], m["high"], m["low"], m["close"]
        atr14 = atr(m, p.atr_period)
        adx14 = adx(m, p.adx_period)
        fast = ema(c, p.ema_fast)
        slow = ema(c, p.ema_slow)

        entry_time = pd.DatetimeIndex(idx + H1_DELTA)
        in_session = in_utc_window(entry_time, *p.session)
        valid = (atr14.notna() & adx14.notna() & fast.notna() & slow.notna()).to_numpy()
        trending = (adx14 >= p.min_adx).to_numpy()
        long = (
            (fast > slow) & (lo <= fast) & (lo > slow) & (c > o) & (c > fast)
        ).to_numpy()
        short = (
            (fast < slow) & (h >= fast) & (h < slow) & (c < o) & (c < fast)
        ).to_numpy()
        gate = valid & in_session & trending
        signal = np.where(gate & long, 1, np.where(gate & short, -1, 0)).astype(np.int8)

        rng = h - lo
        out = pd.DataFrame(index=m.index)
        out["signal"] = signal
        out["atr_14"] = atr14
        out["feat_adx14"] = adx14
        out["feat_ema_gap_atr"] = (fast - slow) / atr14
        out["feat_ema_fast_slope_atr"] = (fast - fast.shift(1)) / atr14
        out["feat_dip_below_fast_atr"] = (fast - lo) / atr14
        out["feat_poke_above_fast_atr"] = (h - fast) / atr14
        out["feat_close_vs_fast_atr"] = (c - fast) / atr14
        out["feat_low_vs_slow_atr"] = (lo - slow) / atr14
        out["feat_body_frac"] = (c - o) / rng.where(rng > 0.0)
        out["feat_range_atr"] = rng / atr14
        out["feat_spread_atr"] = bars["spread"].astype(float) / atr14
        out["feat_hour_utc"] = entry_time.hour.to_numpy(dtype=float)
        out["feat_dow"] = entry_time.day_of_week.to_numpy(dtype=float)
        return out
