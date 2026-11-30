"""Historical Dukascopy M15 Bid + Ask pipeline with a strict validator.

* Downloads BOTH ``OfferSide.BID`` and ``OfferSide.ASK`` candles in resumable **monthly** chunks
  (``data/raw/chunks/{symbol}/{side}_{YYYYMM}.parquet``) with polite pacing and exponential
  backoff, so a rate limit or a dropped connection never restarts the whole download.
* Merges the two sides into one UTC-indexed frame
  ``bid_open, bid_high, bid_low, bid_close, ask_open, ask_high, ask_low, ask_close, volume,
  spread`` and caches it at ``data/raw/{symbol}_M15.parquet`` (``data/`` is git-ignored).
* :func:`validate_bars` enforces: monotonic unique UTC timestamps, no NaN, no empty / weekend
  bars, self-consistent OHLC per side, and ``ask >= bid`` on every price (crossed quotes are
  clamped by raising the Ask to the Bid, i.e. towards a *wider*, more conservative spread).
  Every repair is counted in a :class:`ValidationReport`.

Timestamps are bar **open** times (Dukascopy convention); a bar's data is only known at
``timestamp + 15 min``. Network access lives only here, never in ``src/risk``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

__all__ = [
    "BAR_COLUMNS",
    "DEFAULT_END",
    "DEFAULT_START",
    "INSTRUMENTS",
    "InstrumentSpec",
    "ValidationReport",
    "download_symbol",
    "load_symbol",
    "merge_bid_ask",
    "month_chunks",
    "validate_bars",
]

logger = logging.getLogger(__name__)

BAR_MINUTES: Final[int] = 15
BAR_COLUMNS: Final[tuple[str, ...]] = (
    "bid_open",
    "bid_high",
    "bid_low",
    "bid_close",
    "ask_open",
    "ask_high",
    "ask_low",
    "ask_close",
    "volume",
    "spread",
)
_OHLC: Final[tuple[str, ...]] = ("open", "high", "low", "close")
DEFAULT_START: Final[datetime] = datetime(2021, 12, 1, tzinfo=UTC)
#: Exclusive end: includes every bar opening on 2026-11-29 (UTC).
DEFAULT_END: Final[datetime] = datetime(2026, 11, 30, tzinfo=UTC)
DEFAULT_RAW_DIR: Final[Path] = Path("data/raw")


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    symbol: str
    dukascopy_code: str
    price_decimals: int
    pip_size: float
    contract_size: float  # units per 1.0 standard lot (quote currency is USD for both)

    @property
    def pip_value_per_lot(self) -> float:
        """USD value of a one-pip move for 1.0 lot (USD-quoted instruments)."""
        return self.contract_size * self.pip_size


INSTRUMENTS: Final[dict[str, InstrumentSpec]] = {
    "XAUUSD": InstrumentSpec(
        "XAUUSD", "XAU-USD", price_decimals=3, pip_size=0.1, contract_size=100.0
    ),
    "EURUSD": InstrumentSpec(
        "EURUSD", "EUR-USD", price_decimals=5, pip_size=0.0001, contract_size=100_000.0
    ),
}

#: ``(dukascopy_code, side "BID"/"ASK", start, end) -> raw OHLCV frame`` (index = UTC open time).
Fetcher = Callable[[str, str, datetime, datetime], pd.DataFrame]


@dataclass(frozen=True, slots=True)
class ValidationReport:
    symbol: str
    rows_in: int
    rows_out: int
    unmatched_side_dropped: int
    non_monotonic_fixed: int
    duplicates_dropped: int
    nan_dropped: int
    weekend_dropped: int
    empty_flat_dropped: int
    ohlc_repaired: int
    crossed_bars_clamped: int
    first_bar: str
    last_bar: str
    median_spread: float
    p95_spread: float
    median_spread_pips: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


# --------------------------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------------------------
def month_chunks(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """Split ``[start, end)`` into calendar-month chunks (UTC)."""
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start/end must be timezone-aware")
    chunks: list[tuple[datetime, datetime]] = []
    cur = start.astimezone(UTC)
    stop = end.astimezone(UTC)
    while cur < stop:
        nxt = datetime(cur.year + (cur.month == 12), cur.month % 12 + 1, 1, tzinfo=UTC)
        chunks.append((cur, min(nxt, stop)))
        cur = nxt
    return chunks


def _dukascopy_fetch(code: str, side: str, start: datetime, end: datetime) -> pd.DataFrame:
    import dukascopy_python as duka  # type: ignore[import-untyped]

    offer = duka.OfferSide.BID if side == "BID" else duka.OfferSide.ASK
    candles = duka.fetch_candles(code, BAR_MINUTES, duka.TimeUnit.MINUTE, offer, start, end)
    rows = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in candles]
    frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.set_index("timestamp")


def _fetch_with_backoff(
    fetcher: Fetcher,
    code: str,
    side: str,
    start: datetime,
    end: datetime,
    *,
    max_retries: int,
    base_delay_s: float,
    sleep: Callable[[float], None],
) -> pd.DataFrame:
    attempt = 0
    while True:
        try:
            return fetcher(code, side, start, end)
        except Exception as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            delay = min(base_delay_s * 2 ** (attempt - 1), 120.0)
            logger.warning(
                "%s %s %s: %s (retry %d/%d in %.0fs)",
                code, side, start.date(), exc, attempt, max_retries, delay,
            )
            sleep(delay)


def download_symbol(
    symbol: str,
    start: datetime = DEFAULT_START,
    end: datetime = DEFAULT_END,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    fetcher: Fetcher | None = None,
    pause_s: float = 0.5,
    max_retries: int = 6,
    base_delay_s: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    force: bool = False,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Download (resumably), merge, validate and cache ``{symbol}_M15.parquet``."""
    spec = INSTRUMENTS[symbol]
    fetch = _dukascopy_fetch if fetcher is None else fetcher
    chunk_dir = raw_dir / "chunks" / symbol
    chunk_dir.mkdir(parents=True, exist_ok=True)
    sides: dict[str, list[pd.DataFrame]] = {"BID": [], "ASK": []}
    for c_start, c_end in month_chunks(start, end):
        for side in ("BID", "ASK"):
            path = chunk_dir / f"{side}_{c_start:%Y%m}.parquet"
            if path.exists() and not force:  # resumable: finished chunks are reused
                sides[side].append(pd.read_parquet(path))
                continue
            frame = _fetch_with_backoff(
                fetch, spec.dukascopy_code, side, c_start, c_end,
                max_retries=max_retries, base_delay_s=base_delay_s, sleep=sleep,
            )
            # The feed's end bound is inclusive: keep the chunk strictly half-open.
            frame = frame[(frame.index >= c_start) & (frame.index < c_end)]
            frame.to_parquet(path)
            sides[side].append(frame)
            logger.info("%s %s %s: %d bars", symbol, side, f"{c_start:%Y-%m}", len(frame))
            sleep(pause_s)
    bid = pd.concat(sides["BID"]) if sides["BID"] else _empty_side()
    ask = pd.concat(sides["ASK"]) if sides["ASK"] else _empty_side()
    merged, dups = merge_bid_ask(bid, ask)
    clean, report = validate_bars(merged, spec, unmatched=_unmatched(bid, ask), duplicates=dups)
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(raw_dir / f"{symbol}_M15.parquet")
    return clean, report


def load_symbol(symbol: str, raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load a cached, validated ``{symbol}_M15.parquet``."""
    frame = pd.read_parquet(raw_dir / f"{symbol}_M15.parquet")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("cached frame has no DatetimeIndex")
    return frame


def _empty_side() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz=UTC, name="timestamp")
    return pd.DataFrame({c: pd.Series(dtype=float) for c in (*_OHLC, "volume")}, index=idx)


def _unmatched(bid: pd.DataFrame, ask: pd.DataFrame) -> int:
    b = set(bid.index.unique())
    a = set(ask.index.unique())
    return len(b ^ a)


def merge_bid_ask(bid: pd.DataFrame, ask: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Inner-join BID and ASK candles on their UTC open time. ``volume`` = Bid-side volume.

    Returns the merged frame and the number of duplicate timestamps removed (last one wins).
    """
    dup = bid.index[bid.index.duplicated()].union(ask.index[ask.index.duplicated()])
    b = bid[~bid.index.duplicated(keep="last")]
    a = ask[~ask.index.duplicated(keep="last")]
    merged = b[list(_OHLC)].add_prefix("bid_")
    merged["volume"] = b["volume"]
    merged = merged.join(a[list(_OHLC)].add_prefix("ask_"), how="inner")
    cols = [c for c in BAR_COLUMNS if c != "spread"]
    return merged[cols], len(dup)


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------
def validate_bars(
    frame: pd.DataFrame, spec: InstrumentSpec, *, unmatched: int = 0, duplicates: int = 0
) -> tuple[pd.DataFrame, ValidationReport]:
    """Return a cleaned copy of ``frame`` and a report of every repair made."""
    df = frame.copy()
    rows_in = len(df)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("bars must have a DatetimeIndex")
    idx = df.index
    df.index = idx.tz_localize(UTC) if idx.tz is None else idx.tz_convert(UTC)
    df.index.name = "timestamp"

    non_monotonic = 0 if df.index.is_monotonic_increasing else int(
        (np.diff(df.index.asi8) < 0).sum()
    )
    df = df.sort_index(kind="stable")
    dup_mask = df.index.duplicated(keep="last")
    duplicates += int(dup_mask.sum())
    df = df[~dup_mask]

    price_cols = [f"{s}_{p}" for s in ("bid", "ask") for p in _OHLC]
    df[price_cols] = df[price_cols].astype(float)
    nan_mask = df[[*price_cols, "volume"]].isna().any(axis=1) | (df[price_cols] <= 0).any(axis=1)
    nan_dropped = int(nan_mask.sum())
    df = df[~nan_mask]

    # FX/metals are closed Saturday; Dukascopy may still emit flat filler bars.
    weekend_mask = pd.DatetimeIndex(df.index).day_of_week == 5
    weekend_dropped = int(weekend_mask.sum())
    df = df[~weekend_mask]

    flat = np.ones(len(df), dtype=bool)
    for side in ("bid", "ask"):
        o, h = df[f"{side}_open"], df[f"{side}_high"]
        lo, c = df[f"{side}_low"], df[f"{side}_close"]
        flat &= ((o == h) & (h == lo) & (lo == c)).to_numpy()
    empty_mask = flat & (df["volume"] <= 0).to_numpy()
    empty_dropped = int(empty_mask.sum())
    df = df[~empty_mask]

    df[price_cols] = df[price_cols].round(spec.price_decimals)

    # Crossed quotes: raise Ask to Bid (never lower the Bid) => spread >= 0, conservative.
    crossed = np.zeros(len(df), dtype=bool)
    for p in _OHLC:
        bad = (df[f"ask_{p}"] < df[f"bid_{p}"]).to_numpy()
        crossed |= bad
        df[f"ask_{p}"] = np.maximum(df[f"ask_{p}"].to_numpy(), df[f"bid_{p}"].to_numpy())

    repaired = np.zeros(len(df), dtype=bool)
    for side in ("bid", "ask"):
        cols = [f"{side}_{p}" for p in _OHLC]
        hi_arr = df[cols].max(axis=1).to_numpy()
        lo_arr = df[cols].min(axis=1).to_numpy()
        repaired |= (df[f"{side}_high"].to_numpy() != hi_arr) | (
            df[f"{side}_low"].to_numpy() != lo_arr
        )
        df[f"{side}_high"] = hi_arr
        df[f"{side}_low"] = lo_arr

    df["spread"] = (df["ask_close"] - df["bid_close"]).round(spec.price_decimals)
    df = df[list(BAR_COLUMNS)]

    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise AssertionError("validator post-condition failed: index not strictly increasing")
    for p in _OHLC:
        if (df[f"ask_{p}"] < df[f"bid_{p}"]).any():
            raise AssertionError("validator post-condition failed: crossed quote remains")

    spreads = df["spread"].to_numpy(dtype=float)
    has = len(spreads) > 0
    report = ValidationReport(
        symbol=spec.symbol,
        rows_in=rows_in + unmatched,
        rows_out=len(df),
        unmatched_side_dropped=unmatched,
        non_monotonic_fixed=non_monotonic,
        duplicates_dropped=duplicates,
        nan_dropped=nan_dropped,
        weekend_dropped=weekend_dropped,
        empty_flat_dropped=empty_dropped,
        ohlc_repaired=int(repaired.sum()),
        crossed_bars_clamped=int(crossed.sum()),
        first_bar=str(df.index[0]) if has else "",
        last_bar=str(df.index[-1]) if has else "",
        median_spread=float(np.median(spreads)) if has else float("nan"),
        p95_spread=float(np.percentile(spreads, 95)) if has else float("nan"),
        median_spread_pips=float(np.median(spreads) / spec.pip_size) if has else float("nan"),
    )
    return df, report


def iter_reports(reports: Iterable[ValidationReport]) -> list[dict[str, object]]:
    return [r.as_dict() for r in reports]
