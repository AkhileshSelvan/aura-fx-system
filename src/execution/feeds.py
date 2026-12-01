"""Closed-H1-bar feeds for the paper daemon (all network access is confined to DukascopyFeed)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.data.dukascopy_loader import INSTRUMENTS, download_symbol, load_symbol, validate_bars
from src.ml.model_store import complete_hours_h1, load_h1_until
from src.strategy.base import H1_DELTA

__all__ = ["DukascopyFeed", "LocalParquetFeed", "complete_h1"]


def complete_h1(m15: pd.DataFrame, end_exclusive: pd.Timestamp) -> pd.DataFrame:
    """Resample live M15 -> H1, keeping ONLY fully closed, fully covered hours.

    A bar labelled ``t`` is kept iff ``t + 1h <= end_exclusive`` AND its M15 bars sit at exactly
    the four quarter-hours ``{:00, :15, :30, :45}`` (4-of-4, the shared
    :func:`~src.ml.model_store.complete_hours_h1` rule also used for training and shadow
    labels). Any incomplete hour (a lagging feed, a missing ``:00`` open or a missing ``:15`` /
    ``:30`` bar) is dropped, so a partial quote can never become a fill price or advance
    ``last_processed_bar_utc``. Such hours are rare (~0.14 % of XAUUSD hours).
    """
    end = pd.Timestamp(end_exclusive)
    m15 = m15[m15.index < end]
    if m15.empty:
        return m15
    h1 = complete_hours_h1(m15)
    return h1[h1.index <= end - H1_DELTA]


class LocalParquetFeed:
    """Cached ``data/raw/{symbol}_M15.parquet`` (offline replay / tests).

    Uses the exact training-time loader (:func:`load_h1_until`, complete hours only), so offline
    runs see the same bars as training, shadow tracking and the live feed.
    """

    def __init__(self, raw_dir: Path) -> None:
        self.raw_dir = raw_dir

    def fetch_h1(self, symbol: str, end_exclusive: pd.Timestamp) -> pd.DataFrame:
        h1 = load_h1_until(symbol, end_exclusive, self.raw_dir)
        return h1[h1.index <= pd.Timestamp(end_exclusive) - H1_DELTA]


class DukascopyFeed:
    """Historical cache + a freshly re-downloaded recent window (current & previous month)."""

    def __init__(self, raw_dir: Path, live_dir: Path) -> None:
        self.raw_dir = raw_dir
        self.live_dir = live_dir
        self._cache: dict[tuple[str, pd.Timestamp], pd.DataFrame] = {}

    def fetch_h1(self, symbol: str, end_exclusive: pd.Timestamp) -> pd.DataFrame:
        end = pd.Timestamp(end_exclusive).tz_convert("UTC")
        key = (symbol, end)
        if key not in self._cache:
            first = (end - pd.DateOffset(months=1)).replace(day=1).normalize()
            start = datetime(first.year, first.month, 1, tzinfo=UTC)
            recent, _ = download_symbol(
                symbol, start, end.to_pydatetime(), raw_dir=self.live_dir, force=True
            )
            hist = load_symbol(symbol, self.raw_dir)
            merged = pd.concat([hist[hist.index < recent.index.min()], recent]) if len(
                recent) else hist
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            clean, _ = validate_bars(merged, INSTRUMENTS[symbol])
            self._cache[key] = complete_h1(clean, end)
        return self._cache[key]
