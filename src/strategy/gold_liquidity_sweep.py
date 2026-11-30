"""XAUUSD London/NY liquidity sweep + rejection (fade the stop-run, not the runaway spike).

Rules at bar ``t`` close (all on Bid/Ask mid; parameters fixed a priori, not fitted):

* Session: the execution bar ``t+1`` must open in ``[07:00, 19:30)`` UTC and never in the
  ``[21:00, 23:00)`` UTC rollover window.
* Range: prior swing high/low = rolling max/min of the previous ``16`` bars (4H), **shifted by
  one bar** so bar ``t`` is compared only against bars ``t-16 .. t-1``.
* Sweep + rejection (short; long mirrored):
  ``high_t >= prior_high + 0.15 * ATR``, ``close_t < prior_high`` (closed back inside) and
  upper wick ``high_t - max(open_t, close_t) >= 0.40 * (high_t - low_t)``.
* Runaway / exhaustion filter: skip if the bar range ``> 3.0 * ATR`` (vertical spike), or if the
  completed-H1 EMA(50) moved more than ``1.0`` H1-ATR over the last 4 completed H1 bars *in the
  direction of the sweep* (do not fade a trending breakout).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategy.base import (
    BAR_DELTA,
    CausalStrategy,
    align_htf,
    atr,
    ema,
    in_utc_window,
    mid_bars,
    resample_htf,
)

__all__ = ["GoldLiquiditySweep", "GoldSweepParams"]


@dataclass(frozen=True, slots=True)
class GoldSweepParams:
    lookback_bars: int = 16
    atr_period: int = 14
    sweep_atr_frac: float = 0.15
    min_rejection_wick_frac: float = 0.40
    max_bar_range_atr: float = 3.0
    htf_rule: str = "1h"
    htf_ema_span: int = 50
    htf_slope_bars: int = 4
    max_htf_slope_atr: float = 1.0
    session: tuple[tuple[int, int], tuple[int, int]] = ((7, 0), (19, 30))
    rollover: tuple[tuple[int, int], tuple[int, int]] = ((21, 0), (23, 0))


class GoldLiquiditySweep(CausalStrategy):
    symbol = "XAUUSD"
    name = "gold_liquidity_sweep"

    def __init__(self, params: GoldSweepParams | None = None) -> None:
        self.params = GoldSweepParams() if params is None else params

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        m = mid_bars(bars)
        idx = pd.DatetimeIndex(m.index)
        o, h, lo, c = m["open"], m["high"], m["low"], m["close"]
        atr14 = atr(m, p.atr_period)

        prior_high = h.rolling(p.lookback_bars, min_periods=p.lookback_bars).max().shift(1)
        prior_low = lo.rolling(p.lookback_bars, min_periods=p.lookback_bars).min().shift(1)
        rng = h - lo
        safe_rng = rng.where(rng > 0.0)
        upper_wick = (h - np.maximum(o, c)) / safe_rng
        lower_wick = (np.minimum(o, c) - lo) / safe_rng
        sweep_up_atr = (h - prior_high) / atr14  # how far above the prior high (in ATR)
        sweep_dn_atr = (prior_low - lo) / atr14

        htf = resample_htf(m, p.htf_rule)
        htf_ema = ema(htf["close"], p.htf_ema_span)
        htf_atr = atr(htf, p.atr_period)
        htf_slope = (htf_ema - htf_ema.shift(p.htf_slope_bars)) / htf_atr
        slope = align_htf(htf_slope, p.htf_rule, idx)

        entry_time = pd.DatetimeIndex(idx + BAR_DELTA)
        in_session = in_utc_window(entry_time, *p.session) & ~in_utc_window(
            entry_time, *p.rollover
        )
        not_spike = (rng <= p.max_bar_range_atr * atr14).to_numpy()
        valid = (atr14.notna() & prior_high.notna() & slope.notna() & safe_rng.notna()).to_numpy()

        short = (
            (sweep_up_atr >= p.sweep_atr_frac)
            & (c < prior_high)
            & (upper_wick >= p.min_rejection_wick_frac)
            & (slope <= p.max_htf_slope_atr)  # not fading a strong H1 up-trend
        ).to_numpy()
        long = (
            (sweep_dn_atr >= p.sweep_atr_frac)
            & (c > prior_low)
            & (lower_wick >= p.min_rejection_wick_frac)
            & (slope >= -p.max_htf_slope_atr)
        ).to_numpy()
        gate = valid & in_session & not_spike
        signal = np.where(gate & short, -1, np.where(gate & long, 1, 0)).astype(np.int8)

        out = pd.DataFrame(index=m.index)
        out["signal"] = signal
        out["atr_14"] = atr14
        out["feat_sweep_up_atr"] = sweep_up_atr
        out["feat_sweep_dn_atr"] = sweep_dn_atr
        out["feat_upper_wick_frac"] = upper_wick
        out["feat_lower_wick_frac"] = lower_wick
        out["feat_range_atr"] = rng / atr14
        out["feat_htf_slope_atr"] = slope
        out["feat_dist_prior_high_atr"] = (prior_high - c) / atr14
        out["feat_dist_prior_low_atr"] = (c - prior_low) / atr14
        out["feat_spread_atr"] = bars["spread"].astype(float) / atr14
        out["feat_hour_utc"] = entry_time.hour.to_numpy(dtype=float)
        out["feat_dow"] = entry_time.day_of_week.to_numpy(dtype=float)
        return out
