"""EURUSD intraday mean reversion: 2-sigma stretch + RSI extreme + rejection candle.

Rules at bar ``t`` close (all on Bid/Ask mid; parameters fixed a priori, not fitted):

* Session: the execution bar ``t+1`` must open in ``[06:00, 19:00)`` UTC and never in the
  ``[21:00, 23:00)`` UTC rollover window.
* Stretch: ``z = (close - EMA20) / rolling_std20(close)``; long needs ``z <= -2.0``, short
  ``z >= +2.0``.
* Momentum extreme: RSI(14) ``< 30`` (long) / ``> 70`` (short).
* Rejection candle back toward the mean: long needs a bullish body (``close > open``) closing in
  the upper half of its range; short mirrored.
* Breakout-day filter: skip when the last *completed* H1 ADX(14) ``> 30``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategy.base import (
    BAR_DELTA,
    CausalStrategy,
    adx,
    align_htf,
    atr,
    ema,
    in_utc_window,
    mid_bars,
    resample_htf,
    rsi,
)

__all__ = ["EurusdMRParams", "EurusdMeanReversion"]


@dataclass(frozen=True, slots=True)
class EurusdMRParams:
    ema_span: int = 20
    std_window: int = 20
    z_entry: float = 2.0
    rsi_period: int = 14
    rsi_low: float = 30.0
    rsi_high: float = 70.0
    atr_period: int = 14
    htf_rule: str = "1h"
    adx_period: int = 14
    max_htf_adx: float = 30.0
    session: tuple[tuple[int, int], tuple[int, int]] = ((6, 0), (19, 0))
    rollover: tuple[tuple[int, int], tuple[int, int]] = ((21, 0), (23, 0))


class EurusdMeanReversion(CausalStrategy):
    symbol = "EURUSD"
    name = "eurusd_mean_reversion"

    def __init__(self, params: EurusdMRParams | None = None) -> None:
        self.params = EurusdMRParams() if params is None else params

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        m = mid_bars(bars)
        idx = pd.DatetimeIndex(m.index)
        o, h, lo, c = m["open"], m["high"], m["low"], m["close"]
        atr14 = atr(m, p.atr_period)
        anchor = ema(c, p.ema_span)
        std = c.rolling(p.std_window, min_periods=p.std_window).std(ddof=0)
        z = (c - anchor) / std.where(std > 0.0)
        rsi14 = rsi(c, p.rsi_period)
        rng = h - lo
        close_pos = (c - lo) / rng.where(rng > 0.0)  # 0 = closed at low, 1 = at high

        htf = resample_htf(m, p.htf_rule)
        htf_adx = align_htf(adx(htf, p.adx_period), p.htf_rule, idx)

        entry_time = pd.DatetimeIndex(idx + BAR_DELTA)
        in_session = in_utc_window(entry_time, *p.session) & ~in_utc_window(
            entry_time, *p.rollover
        )
        valid = (z.notna() & rsi14.notna() & atr14.notna() & htf_adx.notna()).to_numpy()
        calm = (htf_adx <= p.max_htf_adx).to_numpy()

        long = (
            (z <= -p.z_entry) & (rsi14 < p.rsi_low) & (c > o) & (close_pos >= 0.5)
        ).to_numpy()
        short = (
            (z >= p.z_entry) & (rsi14 > p.rsi_high) & (c < o) & (close_pos <= 0.5)
        ).to_numpy()
        gate = valid & in_session & calm
        signal = np.where(gate & long, 1, np.where(gate & short, -1, 0)).astype(np.int8)

        out = pd.DataFrame(index=m.index)
        out["signal"] = signal
        out["atr_14"] = atr14
        out["feat_z"] = z
        out["feat_rsi14"] = rsi14
        out["feat_htf_adx"] = htf_adx
        out["feat_close_pos"] = close_pos
        out["feat_range_atr"] = rng / atr14
        out["feat_dist_anchor_atr"] = (c - anchor) / atr14
        out["feat_spread_atr"] = bars["spread"].astype(float) / atr14
        out["feat_hour_utc"] = entry_time.hour.to_numpy(dtype=float)
        out["feat_dow"] = entry_time.day_of_week.to_numpy(dtype=float)
        return out
