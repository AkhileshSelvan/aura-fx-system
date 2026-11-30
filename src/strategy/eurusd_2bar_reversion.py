"""Hypothesis C - EURUSD H1 two-bar confirmed mean reversion in a non-trending regime.

Rules at H1 bar ``t`` close (Bid/Ask mid; textbook specification, nothing fitted):

* Session: the execution bar ``t+1`` opens in ``[06:00, 18:00)`` UTC.
* Regime: non-trending, ``ADX(14)_t < 25``.
* Extreme on bar ``t-1``: ``z = (close - SMA20) / std20`` (20-bar rolling mean / population
  std) with ``z_{t-1} <= -2.0`` and ``RSI(14)_{t-1} < 32`` (long), or ``z_{t-1} >= +2.0`` and
  ``RSI(14)_{t-1} > 68`` (short).
* Confirmation on bar ``t``: long needs ``close_t > open_t`` and ``close_t > close_{t-1}``;
  short needs ``close_t < open_t`` and ``close_t < close_{t-1}``.

This removes the Stage 2 one-bar contradiction (an extreme close and its own reversal candle):
the stretch and the reversal are now two separate, consecutive closed bars.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategy.base import H1_DELTA, CausalStrategy, adx, atr, in_utc_window, mid_bars, rsi

__all__ = ["Eurusd2BarParams", "Eurusd2BarReversion"]


@dataclass(frozen=True, slots=True)
class Eurusd2BarParams:
    window: int = 20
    z_entry: float = 2.0
    rsi_period: int = 14
    rsi_low: float = 32.0
    rsi_high: float = 68.0
    adx_period: int = 14
    max_adx: float = 25.0
    atr_period: int = 14
    session: tuple[tuple[int, int], tuple[int, int]] = ((6, 0), (18, 0))


class Eurusd2BarReversion(CausalStrategy):
    symbol = "EURUSD"
    name = "eurusd_2bar_reversion"

    def __init__(self, params: Eurusd2BarParams | None = None) -> None:
        self.params = Eurusd2BarParams() if params is None else params

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        m = mid_bars(bars)
        idx = pd.DatetimeIndex(m.index)
        o, h, lo, c = m["open"], m["high"], m["low"], m["close"]
        atr14 = atr(m, p.atr_period)
        adx14 = adx(m, p.adx_period)
        mean = c.rolling(p.window, min_periods=p.window).mean()
        std = c.rolling(p.window, min_periods=p.window).std(ddof=0)
        z = (c - mean) / std.where(std > 0.0)
        rsi14 = rsi(c, p.rsi_period)
        z_prev, rsi_prev, c_prev = z.shift(1), rsi14.shift(1), c.shift(1)

        entry_time = pd.DatetimeIndex(idx + H1_DELTA)
        in_session = in_utc_window(entry_time, *p.session)
        valid = (
            z_prev.notna() & rsi_prev.notna() & adx14.notna() & atr14.notna() & c_prev.notna()
        ).to_numpy()
        ranging = (adx14 < p.max_adx).to_numpy()
        long = (
            (z_prev <= -p.z_entry) & (rsi_prev < p.rsi_low) & (c > o) & (c > c_prev)
        ).to_numpy()
        short = (
            (z_prev >= p.z_entry) & (rsi_prev > p.rsi_high) & (c < o) & (c < c_prev)
        ).to_numpy()
        gate = valid & in_session & ranging
        signal = np.where(gate & long, 1, np.where(gate & short, -1, 0)).astype(np.int8)

        rng = h - lo
        out = pd.DataFrame(index=m.index)
        out["signal"] = signal
        out["atr_14"] = atr14
        out["feat_z_prev"] = z_prev
        out["feat_z"] = z
        out["feat_rsi_prev"] = rsi_prev
        out["feat_rsi14"] = rsi14
        out["feat_adx14"] = adx14
        out["feat_confirm_move_atr"] = (c - c_prev) / atr14
        out["feat_body_frac"] = (c - o) / rng.where(rng > 0.0)
        out["feat_dist_mean_atr"] = (c - mean) / atr14
        out["feat_band_width_atr"] = 4.0 * std / atr14
        out["feat_range_atr"] = rng / atr14
        out["feat_spread_atr"] = bars["spread"].astype(float) / atr14
        out["feat_hour_utc"] = entry_time.hour.to_numpy(dtype=float)
        out["feat_dow"] = entry_time.day_of_week.to_numpy(dtype=float)
        return out
