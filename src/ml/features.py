"""Stage 3: strictly causal multi-timeframe + cross-asset feature engine (no network, no fitting).

Every feature for H1 bar ``t`` (index = bar **open** time, UTC) is computable at bar ``t``'s
close from bars with timestamp ``<= t`` of the traded symbol **and** of its partner symbol. The
trade is executed at bar ``t+1``'s open by the backtest engine. Nothing here is fitted: all
windows are fixed textbook lengths, so there is nothing that could absorb test-fold information.

The 15 features (direction-signed features are oriented so that ``> 0`` favours the trade):

==========================  ===============================================================
``direction``               +1 long / -1 short (the strategy's own signal)
``ctx_<strategy feat>``     strategy context: ``feat_adx14`` (gold pullback trend strength) or
                            ``feat_asian_range_atr`` (EURUSD Asian-range compression ratio)
``htf_ema200_dist_atr``     ``(close - EMA200) / ATR14 * direction`` (H4/D1-equivalent trend)
``htf_ema200_slope24_atr``  ``(EMA200_t - EMA200_{t-24}) / ATR14 * direction``
``htf_range_pos120``        position of ``close`` in the trailing 120-bar (~5-day) High-Low
                            range, oriented by direction (1 = at the favourable extreme)
``vol_atr_ratio_14_100``    ``ATR14 / ATR100`` (volatility expansion vs. regime)
``vol_atr14_pctrank120``    trailing 120-bar percentile rank of ``ATR14``
``vol_realized24``          std. dev. of the last 24 H1 log returns
``xusd_partner_ret24``      partner pair's 24-bar log return * direction (USD momentum proxy)
``xusd_partner_ret120``     partner pair's 120-bar log return * direction
``micro_spread_atr``        quoted ``spread`` at bar ``t`` close / ATR14
``time_hour_sin/cos``       cyclical UTC hour of the execution bar ``t+1``
``time_dow_sin/cos``        cyclical UTC day-of-week of the execution bar ``t+1``
==========================  ===============================================================

The partner (``EURUSD`` for ``XAUUSD`` and vice versa) has ``usd_beta = -1`` like the traded
symbol, so ``partner_return * direction > 0`` means USD momentum supports the trade. Partner
bars are aligned with a backward as-of join on bar labels: bar ``t`` may only see partner bars
labelled ``<= t`` (both close at ``t + 1h``), and a partner value older than
``PARTNER_MAX_STALENESS`` is treated as missing (NaN) instead of being carried forward forever.

THE VAULT RULE: :func:`load_in_sample_h1` reads M15 Parquet with a pushed-down row filter
``timestamp < 2025-01-01 00:00 UTC``; :func:`assert_vault` re-checks every frame, feature
matrix and fold.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src.data.resample import load_bars_before, resample_bid_ask
from src.strategy.base import H1_DELTA, atr, ema, mid_bars

__all__ = [
    "BASE_FEATURES",
    "PARTNER",
    "PARTNER_MAX_STALENESS",
    "STRATEGY_CONTEXT",
    "VAULT_CUTOFF",
    "assert_vault",
    "build_features",
    "causality_violations",
    "feature_names",
    "load_in_sample_h1",
]

VAULT_CUTOFF: Final[pd.Timestamp] = pd.Timestamp("2025-01-01 00:00:00+00:00")
PARTNER: Final[dict[str, str]] = {"XAUUSD": "EURUSD", "EURUSD": "XAUUSD"}
#: Strategy ``feat_*`` column used as the strategy-context feature (one per strategy).
STRATEGY_CONTEXT: Final[dict[str, str]] = {
    "gold_trend_pullback": "feat_adx14",
    "eurusd_asian_breakout": "feat_asian_range_atr",
}
PARTNER_MAX_STALENESS: Final[pd.Timedelta] = pd.Timedelta(hours=6)
BASE_FEATURES: Final[tuple[str, ...]] = (
    "direction",
    "htf_ema200_dist_atr",
    "htf_ema200_slope24_atr",
    "htf_range_pos120",
    "vol_atr_ratio_14_100",
    "vol_atr14_pctrank120",
    "vol_realized24",
    "xusd_partner_ret24",
    "xusd_partner_ret120",
    "micro_spread_atr",
    "time_hour_sin",
    "time_hour_cos",
    "time_dow_sin",
    "time_dow_cos",
)
_TIME_COLUMNS: Final[tuple[str, ...]] = ("signal_time", "entry_time", "exit_time")


# --------------------------------------------------------------------------------------------
# Vault
# --------------------------------------------------------------------------------------------
def assert_vault(obj: pd.DataFrame | pd.Series, what: str) -> None:
    """Hard-fail if any index value or trade timestamp column is at/after the vault cutoff."""
    stamps: list[pd.DatetimeIndex] = []
    if isinstance(obj.index, pd.DatetimeIndex):
        stamps.append(obj.index)
    if isinstance(obj, pd.DataFrame):
        for col in _TIME_COLUMNS:
            if col in obj.columns:
                stamps.append(pd.DatetimeIndex(obj[col].dropna()))
    for idx in stamps:
        if len(idx) and not idx.max() < VAULT_CUTOFF:
            raise AssertionError(f"VAULT BREACH in {what}: {idx.max()} >= {VAULT_CUTOFF}")


def load_in_sample_h1(symbol: str, raw_dir: Path) -> pd.DataFrame:
    """H1 Bid/Ask bars strictly before the vault (row filter pushed into the Parquet reader)."""
    m15 = load_bars_before(symbol, VAULT_CUTOFF, raw_dir=raw_dir)
    assert_vault(m15, f"{symbol} M15")
    h1 = resample_bid_ask(m15)
    h1 = h1[h1.index < VAULT_CUTOFF]
    assert_vault(h1, f"{symbol} H1")
    return h1


# --------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------
def feature_names(strategy_name: str) -> tuple[str, ...]:
    """The 15 model inputs for ``strategy_name`` (direction first, then context)."""
    ctx = STRATEGY_CONTEXT[strategy_name].removeprefix("feat_")
    return (BASE_FEATURES[0], f"ctx_{ctx}", *BASE_FEATURES[1:])


def _partner_log_returns(partner: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Partner 24/120-bar log returns aligned to ``index`` using partner bars labelled ``<= t``."""
    close = mid_bars(partner)["close"]
    log_c = pd.Series(np.log(close.to_numpy(dtype=np.float64)), index=close.index)
    rets = pd.DataFrame(
        {
            "ret24": log_c - log_c.shift(24),
            "ret120": log_c - log_c.shift(120),
            "src_time": pd.DatetimeIndex(close.index),
        },
        index=pd.DatetimeIndex(close.index),
    )
    left = pd.DataFrame({"t": index})
    merged = pd.merge_asof(
        left,
        rets.reset_index(drop=True),
        left_on="t",
        right_on="src_time",
        direction="backward",
    )
    stale = (merged["t"] - merged["src_time"]) > PARTNER_MAX_STALENESS
    out = merged[["ret24", "ret120"]].mask(stale | merged["src_time"].isna())
    out.index = index
    return out


def build_features(
    bars: pd.DataFrame,
    partner_bars: pd.DataFrame,
    strategy_frame: pd.DataFrame,
    strategy_name: str,
) -> pd.DataFrame:
    """Feature matrix for every bar of ``bars`` (rows used downstream: signal bars only).

    ``strategy_frame`` is ``strategy.compute(bars)`` (``signal``, ``atr_14``, ``feat_*``). On
    non-signal bars ``direction`` is 0, so direction-signed features are 0 there.
    """
    if not strategy_frame.index.equals(bars.index):
        raise ValueError("strategy frame must be aligned with the bars")
    idx = pd.DatetimeIndex(bars.index)
    m = mid_bars(bars)
    c = m["close"]
    atr14 = atr(m, 14)
    atr100 = atr(m, 100)
    ema200 = ema(c, 200)
    d = strategy_frame["signal"].astype(np.float64)

    hi120 = m["high"].rolling(120, min_periods=120).max()
    lo120 = m["low"].rolling(120, min_periods=120).min()
    width = (hi120 - lo120).where(lambda w: w > 0.0)
    pos = (c - lo120) / width
    oriented_pos = pos.where(d >= 0.0, 1.0 - pos)

    log_c = pd.Series(np.log(c.to_numpy(dtype=np.float64)), index=idx)
    partner = _partner_log_returns(partner_bars, idx)

    entry = pd.DatetimeIndex(idx + H1_DELTA)
    hour = entry.hour.to_numpy(dtype=np.float64)
    dow = entry.day_of_week.to_numpy(dtype=np.float64)
    ctx_col = STRATEGY_CONTEXT[strategy_name]

    out = pd.DataFrame(index=idx)
    out["direction"] = d
    out[f"ctx_{ctx_col.removeprefix('feat_')}"] = strategy_frame[ctx_col].astype(np.float64)
    out["htf_ema200_dist_atr"] = (c - ema200) / atr14 * d
    out["htf_ema200_slope24_atr"] = (ema200 - ema200.shift(24)) / atr14 * d
    out["htf_range_pos120"] = oriented_pos
    out["vol_atr_ratio_14_100"] = atr14 / atr100
    out["vol_atr14_pctrank120"] = atr14.rolling(120, min_periods=120).rank(pct=True)
    out["vol_realized24"] = log_c.diff().rolling(24, min_periods=24).std(ddof=1)
    out["xusd_partner_ret24"] = partner["ret24"] * d
    out["xusd_partner_ret120"] = partner["ret120"] * d
    out["micro_spread_atr"] = bars["spread"].astype(np.float64) / atr14
    out["time_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["time_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["time_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["time_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out = out.replace([np.inf, -np.inf], np.nan)
    expected = feature_names(strategy_name)
    if tuple(out.columns) != expected:
        raise AssertionError(f"feature columns {tuple(out.columns)} != {expected}")
    return out


# --------------------------------------------------------------------------------------------
# Causality verification
# --------------------------------------------------------------------------------------------
FeatureFn = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


def _perturb_after(bars: pd.DataFrame, t: pd.Timestamp, seed: int) -> pd.DataFrame:
    """Return a copy whose bars labelled ``> t`` are replaced by a random (still valid) path."""
    out = bars.copy()
    future = out.index > t
    n = int(future.sum())
    if n == 0:
        return out
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.5, 1.5, size=n)
    shock = rng.normal(0.0, 0.02, size=n)
    for side in ("bid", "ask"):
        for p in ("open", "high", "low", "close"):
            col = f"{side}_{p}"
            out.loc[future, col] = out.loc[future, col].to_numpy() * scale * np.exp(shock)
    fut = out.loc[future].copy()  # every repair below touches the mutated (future) rows only
    for side in ("bid", "ask"):  # keep each side's OHLC self-consistent
        o, cl = fut[f"{side}_open"].to_numpy(), fut[f"{side}_close"].to_numpy()
        fut[f"{side}_high"] = np.maximum(fut[f"{side}_high"].to_numpy(), np.maximum(o, cl))
        fut[f"{side}_low"] = np.minimum(fut[f"{side}_low"].to_numpy(), np.minimum(o, cl))
    widen = rng.uniform(1.0, 3.0, size=n)
    for p in ("open", "high", "low", "close"):
        bid = fut[f"bid_{p}"].to_numpy()
        ask = fut[f"ask_{p}"].to_numpy()
        fut[f"ask_{p}"] = bid + np.maximum(ask - bid, 0.0) * widen + 1e-6
    ao, ac = fut["ask_open"].to_numpy(), fut["ask_close"].to_numpy()
    fut["ask_high"] = np.maximum(fut["ask_high"].to_numpy(), np.maximum(ao, ac))
    fut["ask_low"] = np.minimum(fut["ask_low"].to_numpy(), np.minimum(ao, ac))
    fut["spread"] = fut["ask_close"] - fut["bid_close"]
    out.loc[future] = fut
    return out


def causality_violations(
    feature_fn: FeatureFn,
    bars: pd.DataFrame,
    partner_bars: pd.DataFrame,
    cut_times: Iterable[pd.Timestamp],
    seed: int = 7,
) -> list[str]:
    """Mutate BOTH symbols' bars ``> t`` and report any feature that changed at ``<= t``.

    ``feature_fn(bars, partner_bars)`` must return a frame indexed like ``bars``. An empty
    list means the features at every ``<= t`` row are byte-identical for every cut ``t``.
    """
    base = feature_fn(bars, partner_bars)
    problems: list[str] = []
    for k, t in enumerate(cut_times):
        ts = pd.Timestamp(t)
        mutated = feature_fn(
            _perturb_after(bars, ts, seed + 2 * k),
            _perturb_after(partner_bars, ts, seed + 2 * k + 1),
        )
        past = base.index <= ts
        a = base.loc[past]
        b = mutated.loc[past]
        if not a.index.equals(b.index) or list(a.columns) != list(b.columns):
            problems.append(f"{ts}: shape/index changed")
            continue
        for col in a.columns:
            # Canonicalise NaN payloads only; every finite value must match bit-for-bit.
            x = a[col].to_numpy(dtype=np.float64)
            y = b[col].to_numpy(dtype=np.float64)
            x = np.where(np.isnan(x), np.nan, x)
            y = np.where(np.isnan(y), np.nan, y)
            if x.tobytes() != y.tobytes():
                first = int(np.argmax(~((x == y) | (np.isnan(x) & np.isnan(y)))))
                problems.append(f"{ts}: '{col}' differs at {a.index[first]}")
    return problems
