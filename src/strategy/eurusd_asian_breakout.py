"""Hypothesis D - EURUSD H1 compressed Asian-range London breakout.

Rules (Bid/Ask mid; textbook specification, nothing fitted):

* Asian range per UTC day: the H1 bars opening ``00:00 .. 05:00`` (i.e. ``00:00-05:59``) give
  ``asian_high`` / ``asian_low`` / ``asian_range``. The range is only exposed to bars opening at
  or after ``06:00`` of that day (after the last Asian bar has closed), and only when the session
  is complete (all 6 Asian H1 bars present) - a data-quality guard, not a tuned parameter.
* Compression: ``0.5 * ATR(14) <= asian_range <= 2.5 * ATR(14)``, ATR taken at the close of the
  last Asian bar (05:00 bar), so the gate is fixed before London opens.
* Entry window ``07:00-11:00`` UTC: the signal bar *closes* in ``[07:00, 11:00]`` (opens
  ``06:00 .. 10:00``) and the fill is at the next bar's open, ``07:00 .. 11:00``.
* Signal: the first H1 bar of the day in the window whose mid-close is strictly above
  ``asian_high`` (long) or strictly below ``asian_low`` (short). Max **one** breakout attempt
  per day: once a qualifying close occurs, later bars that day never signal (even if the firewall
  rejects the first attempt).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategy.base import H1_DELTA, CausalStrategy, atr, mid_bars

__all__ = ["EurusdAsianBreakout", "EurusdAsianParams"]

_ASIAN_BARS: int = 6  # H1 bars opening 00:00 .. 05:00


@dataclass(frozen=True, slots=True)
class EurusdAsianParams:
    atr_period: int = 14
    min_range_atr: float = 0.5
    max_range_atr: float = 2.5
    asian_end_hour: int = 6  # Asian session = bars opening [00:00, 06:00)
    signal_open_hours: tuple[int, int] = (6, 10)  # signal bar opens 06:00..10:00 (inclusive)


class EurusdAsianBreakout(CausalStrategy):
    symbol = "EURUSD"
    name = "eurusd_asian_breakout"

    def __init__(self, params: EurusdAsianParams | None = None) -> None:
        self.params = EurusdAsianParams() if params is None else params

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        m = mid_bars(bars)
        idx = pd.DatetimeIndex(m.index)
        o, h, lo, c = m["open"], m["high"], m["low"], m["close"]
        atr14 = atr(m, p.atr_period)
        day = idx.normalize()
        hour = idx.hour.to_numpy()

        asian = hour < p.asian_end_hour
        grp = pd.DataFrame(
            {"high": h[asian].to_numpy(), "low": lo[asian].to_numpy(),
             "atr": atr14[asian].to_numpy()},
            index=day[asian],
        ).groupby(level=0)
        stats = pd.DataFrame(
            {"high": grp["high"].max(), "low": grp["low"].min(), "atr": grp["atr"].last(),
             "n": grp["high"].count()}
        )
        stats = stats[stats["n"] == _ASIAN_BARS]
        after = ~asian  # only bars opening at/after 06:00 may see that day's range
        a_high = pd.Series(stats["high"].reindex(day).to_numpy(), index=idx).where(after)
        a_low = pd.Series(stats["low"].reindex(day).to_numpy(), index=idx).where(after)
        a_atr = pd.Series(stats["atr"].reindex(day).to_numpy(), index=idx).where(after)
        a_range = a_high - a_low
        range_atr = a_range / a_atr

        lo_h, hi_h = p.signal_open_hours
        window = (hour >= lo_h) & (hour <= hi_h)
        valid = (a_high.notna() & a_low.notna() & a_atr.notna() & atr14.notna()).to_numpy()
        compressed = ((range_atr >= p.min_range_atr) & (range_atr <= p.max_range_atr)).to_numpy()
        up = (c > a_high).to_numpy()
        down = (c < a_low).to_numpy()
        candidate = window & valid & compressed & (up | down)
        attempts = pd.Series(candidate.astype(np.int64), index=idx).groupby(day).cumsum()
        first = candidate & (attempts.to_numpy() == 1)
        signal = np.where(first & up, 1, np.where(first & down, -1, 0)).astype(np.int8)

        entry_time = pd.DatetimeIndex(idx + H1_DELTA)
        rng = h - lo
        out = pd.DataFrame(index=m.index)
        out["signal"] = signal
        out["atr_14"] = atr14
        out["feat_asian_range_atr"] = range_atr
        out["feat_breakout_up_atr"] = (c - a_high) / atr14
        out["feat_breakout_dn_atr"] = (a_low - c) / atr14
        out["feat_open_vs_asian_mid_atr"] = (o - (a_high + a_low) / 2.0) / atr14
        out["feat_body_frac"] = (c - o) / rng.where(rng > 0.0)
        out["feat_range_atr"] = rng / atr14
        out["feat_atr_vs_asian_atr"] = atr14 / a_atr
        out["feat_spread_atr"] = bars["spread"].astype(float) / atr14
        out["feat_hour_utc"] = entry_time.hour.to_numpy(dtype=float)
        out["feat_dow"] = entry_time.day_of_week.to_numpy(dtype=float)
        return out
