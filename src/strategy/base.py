"""Strictly causal strategy interface and indicator helpers.

Contract
--------
* Input: validated M15 bars (index = bar **open** time, UTC) with Bid and Ask OHLC.
* Every value a strategy emits for bar ``t`` is computed from bars ``<= t`` only. It is known at
  bar ``t``'s *close* and may only be acted on at bar ``t+1``'s *open* (``ask_open`` for a
  long, ``bid_open`` for a short) — the backtest engine enforces that execution lag.
* Indicators use the Bid/Ask **mid**, so a symmetric spread change (stress test) never changes
  a signal; spread only affects execution.
* Only trailing operations are allowed: ``ewm(adjust=False)``, trailing ``rolling``, and
  ``shift(k >= 1)``. Higher-timeframe bars are aligned with :func:`align_htf`, which exposes an
  H1/H4 bar only once its *last* M15 bar has closed.

Output frame (one row per input bar, same index): ``signal`` (int8 in {-1, 0, +1}),
``atr_14`` (float, price units) and ``feat_*`` float columns (structured metadata for Stage 3).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

__all__ = [
    "BAR_DELTA",
    "H1_DELTA",
    "CausalStrategy",
    "SignalCandidate",
    "adx",
    "align_htf",
    "atr",
    "ema",
    "in_utc_window",
    "iter_candidates",
    "mid_bars",
    "resample_htf",
    "rsi",
]

BAR_DELTA: Final[pd.Timedelta] = pd.Timedelta(minutes=15)
#: H1 bar period (Stage 2.1 strategies run on resampled, left-labelled H1 bars).
H1_DELTA: Final[pd.Timedelta] = pd.Timedelta(hours=1)
_FLOAT = np.float64


@dataclass(frozen=True, slots=True)
class SignalCandidate:
    """A raw candidate emitted at bar ``t``'s close; executed at bar ``t+1``'s open."""

    bar_time: pd.Timestamp  # open time of the signal bar t
    direction: int  # +1 long, -1 short
    atr_14: float
    features: Mapping[str, float]


class CausalStrategy(ABC):
    """A deterministic, causal rule set for one symbol."""

    #: Symbol the rules were designed for (must be in the firewall's registry).
    symbol: str
    name: str

    @abstractmethod
    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Return ``signal``, ``atr_14`` and ``feat_*`` columns, indexed like ``bars``."""


def iter_candidates(frame: pd.DataFrame) -> Iterator[SignalCandidate]:
    """Yield every non-zero signal row of a :meth:`CausalStrategy.compute` frame."""
    feat_cols = [c for c in frame.columns if c.startswith("feat_")]
    hits = frame[frame["signal"] != 0]
    for ts, row in hits.iterrows():
        yield SignalCandidate(
            bar_time=pd.Timestamp(str(ts)),
            direction=int(row["signal"]),
            atr_14=float(row["atr_14"]),
            features={c: float(row[c]) for c in feat_cols},
        )


# --------------------------------------------------------------------------------------------
# Causal indicator helpers
# --------------------------------------------------------------------------------------------
def mid_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Mid OHLC: ``(bid + ask) / 2`` per field."""
    out = pd.DataFrame(index=bars.index)
    for p in ("open", "high", "low", "close"):
        out[p] = (bars[f"bid_{p}"].astype(_FLOAT) + bars[f"ask_{p}"].astype(_FLOAT)) / 2.0
    return out


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _wilder(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def true_range(ohlc: pd.DataFrame) -> pd.Series:
    prev_close = ohlc["close"].shift(1)
    tr = pd.concat(
        [
            ohlc["high"] - ohlc["low"],
            (ohlc["high"] - prev_close).abs(),
            (ohlc["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ATR (causal: uses the current bar and earlier bars only)."""
    return _wilder(true_range(ohlc), period)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    diff = close.diff()
    gain = _wilder(diff.clip(lower=0.0), period)
    loss = _wilder((-diff).clip(lower=0.0), period)
    rs = gain / loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # No losses in the window => RSI 100; no gains => 0 (handled by rs = 0).
    return out.where(loss != 0.0, 100.0).where(gain.notna())


def adx(ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ADX."""
    up = ohlc["high"].diff()
    down = -ohlc["low"].diff()
    plus_dm = up.where((up > down) & (up > 0.0), 0.0)
    minus_dm = down.where((down > up) & (down > 0.0), 0.0)
    atr_ = atr(ohlc, period)
    plus_di = 100.0 * _wilder(plus_dm, period) / atr_
    minus_di = 100.0 * _wilder(minus_dm, period) / atr_
    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    return _wilder(dx.fillna(0.0), period)


def resample_htf(ohlc: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Aggregate M15 OHLC to a higher timeframe, labelled by the HTF bar's *open* time."""
    agg = ohlc.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    return agg.dropna(how="any")


def align_htf(htf_values: pd.Series, rule: str, m15_index: pd.DatetimeIndex) -> pd.Series:
    """Map HTF values onto M15 bars **without look-ahead**.

    An HTF bar opening at ``H`` is complete at ``H + rule``. M15 bar ``t`` (open ``T``) closes at
    ``T + 15m``, so it may only see HTF bars with ``H + rule <= T + 15m``.
    """
    period = pd.Timedelta(rule)
    htf_index = pd.DatetimeIndex(htf_values.index)
    avail = pd.DataFrame(
        {
            "avail_at": htf_index.shift(1, freq=period),
            "value": htf_values.to_numpy(dtype=_FLOAT),
        }
    ).sort_values("avail_at")
    left = pd.DataFrame({"close_at": m15_index + BAR_DELTA, "pos": np.arange(len(m15_index))})
    merged = pd.merge_asof(
        left.sort_values("close_at"),
        avail,
        left_on="close_at",
        right_on="avail_at",
        direction="backward",
    ).sort_values("pos")
    return pd.Series(merged["value"].to_numpy(dtype=_FLOAT), index=m15_index)


def in_utc_window(index: pd.DatetimeIndex, start_hm: tuple[int, int], end_hm: tuple[int, int]) -> (
    np.ndarray
):
    """Boolean mask of timestamps whose UTC clock time is in ``[start, end)``."""
    minutes = index.hour * 60 + index.minute
    lo = start_hm[0] * 60 + start_hm[1]
    hi = end_hm[0] * 60 + end_hm[1]
    return np.asarray((minutes >= lo) & (minutes < hi), dtype=bool)
