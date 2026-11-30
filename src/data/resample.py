"""Zero-leakage Bid/Ask resampler: validated M15 bars -> higher-timeframe (default H1) bars.

* Bars are **left-labelled** and **left-closed** in UTC (``closed="left", label="left"``): the
  H1 bar labelled ``HH:00`` aggregates the M15 bars opening ``HH:00 .. HH:45`` and is only known
  at ``HH:00 + 1h`` (its close). Strategies therefore act on it at the next H1 bar's open.
* Each side keeps its own OHLC (``open`` first, ``high`` max, ``low`` min, ``close`` last), so
  ``ask >= bid`` and ``low <= open, close <= high`` carry over exactly from the M15 input;
  ``volume`` is summed and ``spread = ask_close - bid_close``.
* Empty periods (weekends, holidays, data gaps) are dropped - never forward-filled.
* :func:`load_bars_before` reads the cached M15 Parquet with a row filter
  ``timestamp < end_exclusive`` pushed into the reader, so sealed (out-of-sample) rows are never
  materialised in memory. No network access happens here. The cutoff may not pass 2025-01-01
  (the sealed Vault) unless the caller explicitly opts in with ``allow_vault_through_utc``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

__all__ = [
    "H1_RULE",
    "OHLC_AGG",
    "VAULT_START",
    "load_bars_before",
    "resample_bid_ask",
    "validate_resampled",
]

H1_RULE: Final[str] = "1h"
#: Start of the sealed out-of-sample Vault. Loads reaching past it require an explicit opt-in.
VAULT_START: Final[pd.Timestamp] = pd.Timestamp("2025-01-01 00:00:00+00:00")
_OHLC: Final[tuple[str, ...]] = ("open", "high", "low", "close")
OHLC_AGG: Final[dict[str, str]] = {
    **{f"{side}_{p}": fn for side in ("bid", "ask")
       for p, fn in zip(_OHLC, ("first", "max", "min", "last"), strict=True)},
    "volume": "sum",
}
_OUT_COLUMNS: Final[tuple[str, ...]] = (*OHLC_AGG, "spread")


def load_bars_before(
    symbol: str,
    end_exclusive: pd.Timestamp,
    raw_dir: Path = Path("data/raw"),
    *,
    allow_vault_through_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Read ``{symbol}_M15.parquet`` keeping only rows with ``timestamp < end_exclusive``.

    The predicate is pushed down to the Parquet reader, and re-checked afterwards.

    Vault lock: by default ``end_exclusive`` may not exceed :data:`VAULT_START`
    (2025-01-01 UTC), so no sealed row can be read. Only the one-shot Vault exam opts in, by
    passing ``allow_vault_through_utc`` (an exclusive UTC bound that ``end_exclusive`` must not
    exceed).
    """
    cutoff = pd.Timestamp(end_exclusive)
    if cutoff.tzinfo is None:
        raise ValueError("end_exclusive must be timezone-aware (UTC)")
    limit = VAULT_START
    if allow_vault_through_utc is not None:
        opt_in = pd.Timestamp(allow_vault_through_utc)
        if opt_in.tzinfo is None:
            raise ValueError("allow_vault_through_utc must be timezone-aware (UTC)")
        limit = max(limit, opt_in)
    if cutoff > limit:
        raise PermissionError(
            f"VAULT LOCKED: end_exclusive {cutoff} > {limit}; reading 2025+ data requires an "
            "explicit allow_vault_through_utc opt-in (Vault exam only)"
        )
    frame = pd.read_parquet(
        raw_dir / f"{symbol}_M15.parquet",
        filters=[("timestamp", "<", cutoff.tz_convert("UTC").to_pydatetime())],
    )
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("cached frame has no DatetimeIndex")
    frame = frame[frame.index < cutoff]
    if len(frame) and not frame.index.max() < cutoff:
        raise AssertionError("row filter leaked rows at or after the cutoff")
    return frame


def resample_bid_ask(bars: pd.DataFrame, rule: str = H1_RULE) -> pd.DataFrame:
    """Aggregate Bid/Ask OHLC bars to ``rule`` (left-closed, left-labelled, UTC); drop empties."""
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("bars must have a timezone-aware DatetimeIndex")
    if not (bars.index.is_monotonic_increasing and bars.index.is_unique):
        raise ValueError("input bars must be strictly increasing in time")
    missing = [c for c in OHLC_AGG if c not in bars.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    src = bars[list(OHLC_AGG)].astype(np.float64)
    src.index = pd.DatetimeIndex(bars.index).tz_convert("UTC")
    counts = src["bid_close"].resample(rule, closed="left", label="left").count()
    out = src.resample(rule, closed="left", label="left").agg(OHLC_AGG)
    out = out[counts.reindex(out.index).to_numpy() > 0].dropna(how="any")
    out["spread"] = out["ask_close"] - out["bid_close"]
    out.index.name = "timestamp"
    validate_resampled(out)
    return out[list(_OUT_COLUMNS)]


def validate_resampled(frame: pd.DataFrame) -> None:
    """Raise ``ValueError`` unless the frame is a clean, monotonic, uncrossed Bid/Ask OHLC set."""
    idx = frame.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or str(idx.tz) != "UTC":
        raise ValueError("index must be a UTC DatetimeIndex")
    if not (idx.is_monotonic_increasing and idx.is_unique):
        raise ValueError("index must be strictly increasing")
    values = frame[list(_OUT_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("non-finite values in resampled bars")
    for side in ("bid", "ask"):
        o, h, lo, c = (frame[f"{side}_{p}"].to_numpy(dtype=np.float64) for p in _OHLC)
        if (lo <= 0).any():
            raise ValueError(f"non-positive {side} prices")
        if not ((lo <= np.minimum(o, c)) & (h >= np.maximum(o, c)) & (lo <= h)).all():
            raise ValueError(f"invalid {side} OHLC ordering")
    for p in _OHLC:
        if (frame[f"ask_{p}"].to_numpy() < frame[f"bid_{p}"].to_numpy()).any():
            raise ValueError(f"crossed quote: ask_{p} < bid_{p}")
