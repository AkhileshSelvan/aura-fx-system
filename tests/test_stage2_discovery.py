"""Stage 2.1: H1 resampler, causal H1 hypotheses and full-position exit modes (no network)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import (
    PARTIAL_MODE_NONE,
    BacktestConfig,
    BacktestResult,
    ExitMode,
    run_backtest,
)
from src.data.resample import load_bars_before, resample_bid_ask, validate_resampled
from src.strategy.base import CausalStrategy
from src.strategy.eurusd_2bar_reversion import Eurusd2BarReversion
from src.strategy.eurusd_asian_breakout import EurusdAsianBreakout
from src.strategy.gold_donchian_breakout import GoldDonchianBreakout
from src.strategy.gold_trend_pullback import GoldTrendPullback

T0 = pd.Timestamp("2024-01-08 08:00", tz="UTC")  # Monday
SPREAD = 0.3
ATR = 4.0  # => SL distance 6.0 (1.5 ATR)
VERTICAL = 1440  # 24 H1 bars


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def _m15(rows: Sequence[tuple[str, float, float, float, float]], spread: float) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(r[0], tz="UTC") for r in rows], name="timestamp")
    arr = np.asarray([r[1:] for r in rows], dtype=float)
    df = pd.DataFrame(index=idx)
    for k, p in enumerate(("open", "high", "low", "close")):
        df[f"bid_{p}"] = arr[:, k]
        df[f"ask_{p}"] = arr[:, k] + spread
    df["volume"] = np.arange(1.0, len(rows) + 1.0)
    df["spread"] = spread
    return df


def _h1_from_bid(rows: Sequence[tuple[float, float, float, float]],
                 start: pd.Timestamp = T0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(rows), freq="1h", name="timestamp")
    arr = np.asarray(rows, dtype=float)
    assert (arr[:, 2] <= arr[:, [0, 3]].min(axis=1)).all()
    assert (arr[:, 1] >= arr[:, [0, 3]].max(axis=1)).all()
    df = pd.DataFrame(index=idx)
    for k, p in enumerate(("open", "high", "low", "close")):
        df[f"bid_{p}"] = np.round(arr[:, k], 3)
        df[f"ask_{p}"] = np.round(arr[:, k] + SPREAD, 3)
    df["volume"] = 1.0
    df["spread"] = np.round(df["ask_close"] - df["bid_close"], 3)
    return df


def _flat(n: int, px: float = 2000.0) -> list[tuple[float, float, float, float]]:
    return [(px, px, px, px)] * n


class _Scripted(CausalStrategy):
    name = "scripted"

    def __init__(self, signals: Mapping[int, int]) -> None:
        self.symbol = "XAUUSD"
        self._signals = dict(signals)

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        sig = np.zeros(len(bars), dtype=np.int8)
        for pos, d in self._signals.items():
            sig[pos] = d
        out = pd.DataFrame(index=bars.index)
        out["signal"] = sig
        out["atr_14"] = ATR
        return out


def _run_h1(bars: pd.DataFrame, signals: Mapping[int, int], mode: ExitMode) -> BacktestResult:
    cfg = BacktestConfig(
        symbol="XAUUSD", exit_mode=mode, bar_minutes=60, vertical_exit_minutes=VERTICAL,
        tp_r_multiple=2.5, extended_vertical_minutes=2 * VERTICAL,
    )
    return run_backtest(bars, _Scripted(signals), cfg)


def _h1_random_walk(n: int, seed: int, px: float, step: float, spread: float,
                    decimals: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-03-04", periods=n, freq="1h", tz="UTC", name="timestamp")
    sub = rng.standard_t(3, size=(n, 4)) * step
    path = px + np.cumsum(sub.reshape(-1)).reshape(n, 4)
    o = np.concatenate([[px], path[:-1, -1]])
    c = path[:, -1]
    h = np.maximum(np.maximum(o, c), path.max(axis=1))
    lo = np.minimum(np.minimum(o, c), path.min(axis=1))
    df = pd.DataFrame(index=idx)
    for name, v in (("open", o), ("high", h), ("low", lo), ("close", c)):
        df[f"bid_{name}"] = np.round(v - spread / 2, decimals)
        df[f"ask_{name}"] = np.round(v + spread / 2, decimals)
    df["volume"] = 1.0
    df["spread"] = np.round(df["ask_close"] - df["bid_close"], decimals)
    return df


GOLD_WALK = _h1_random_walk(4000, 21, 2000.0, 1.2, 0.3, 3)
EUR_WALK = _h1_random_walk(4000, 22, 1.08, 0.0005, 0.00008, 5)


# --------------------------------------------------------------------------------------------
# 1. Resampler
# --------------------------------------------------------------------------------------------
def test_resampler_is_left_labelled_and_preserves_bid_ask_ohlc() -> None:
    m15 = _m15(
        [
            ("2024-01-08 08:00", 10.0, 12.0, 9.0, 11.0),
            ("2024-01-08 08:15", 11.0, 15.0, 10.5, 14.0),
            ("2024-01-08 08:30", 14.0, 14.5, 8.0, 9.0),
            ("2024-01-08 08:45", 9.0, 10.0, 8.5, 9.5),
            # 09:00 hour entirely missing -> no bar (never forward-filled)
            ("2024-01-08 10:15", 20.0, 21.0, 19.0, 20.5),  # partial hour: first bar is :15
            ("2024-01-08 10:45", 20.5, 22.0, 20.0, 21.0),
        ],
        spread=0.25,
    )
    h1 = resample_bid_ask(m15)
    assert list(h1.index) == [pd.Timestamp("2024-01-08 08:00", tz="UTC"),
                              pd.Timestamp("2024-01-08 10:00", tz="UTC")]
    first = h1.iloc[0]
    assert (first["bid_open"], first["bid_high"], first["bid_low"], first["bid_close"]) == (
        10.0, 15.0, 8.0, 9.5)
    assert (first["ask_open"], first["ask_high"], first["ask_low"], first["ask_close"]) == (
        10.25, 15.25, 8.25, 9.75)
    assert first["volume"] == 1.0 + 2.0 + 3.0 + 4.0
    assert first["spread"] == pytest.approx(0.25)
    second = h1.iloc[1]
    assert (second["bid_open"], second["bid_high"], second["bid_low"], second["bid_close"]) == (
        20.0, 22.0, 19.0, 21.0)
    assert second["volume"] == 11.0
    assert str(pd.DatetimeIndex(h1.index).tz) == "UTC"


def test_resampler_rejects_non_monotonic_input_and_validator_rejects_crossed_quotes() -> None:
    m15 = _m15([("2024-01-08 08:15", 1.0, 1.0, 1.0, 1.0),
                ("2024-01-08 08:00", 1.0, 1.0, 1.0, 1.0)], spread=0.1)
    with pytest.raises(ValueError, match="strictly increasing"):
        resample_bid_ask(m15)
    good = resample_bid_ask(m15.sort_index())
    crossed = good.copy()
    crossed["ask_low"] = crossed["bid_low"] - 0.5
    crossed["ask_open"] = crossed["ask_low"]
    crossed["ask_close"] = crossed["ask_low"]
    with pytest.raises(ValueError, match="crossed"):
        validate_resampled(crossed)


def test_real_shaped_walk_resamples_to_valid_h1() -> None:
    m15 = _h1_random_walk(800, 3, 2000.0, 0.5, 0.3, 3)
    m15.index = pd.date_range("2024-03-04", periods=800, freq="15min", tz="UTC",
                              name="timestamp")
    h1 = resample_bid_ask(m15)
    assert len(h1) == 200
    np.testing.assert_array_equal(h1["bid_high"].to_numpy(),
                                  m15["bid_high"].to_numpy().reshape(-1, 4).max(axis=1))
    np.testing.assert_array_equal(h1["ask_low"].to_numpy(),
                                  m15["ask_low"].to_numpy().reshape(-1, 4).min(axis=1))
    np.testing.assert_array_equal(h1["bid_open"].to_numpy(), m15["bid_open"].to_numpy()[::4])
    np.testing.assert_array_equal(h1["ask_close"].to_numpy(), m15["ask_close"].to_numpy()[3::4])


def test_load_bars_before_never_returns_sealed_rows(tmp_path: Path) -> None:
    m15 = _m15([("2024-12-31 23:30", 1.0, 1.0, 1.0, 1.0),
                ("2024-12-31 23:45", 1.0, 1.0, 1.0, 1.0),
                ("2025-01-01 00:00", 9.0, 9.0, 9.0, 9.0),
                ("2026-03-02 10:00", 9.0, 9.0, 9.0, 9.0)], spread=0.1)
    m15.to_parquet(tmp_path / "XAUUSD_M15.parquet")
    cutoff = pd.Timestamp("2025-01-01", tz="UTC")
    loaded = load_bars_before("XAUUSD", cutoff, raw_dir=tmp_path)
    assert len(loaded) == 2
    assert loaded.index.max() < cutoff
    with pytest.raises(ValueError, match="timezone-aware"):
        load_bars_before("XAUUSD", pd.Timestamp("2025-01-01"), raw_dir=tmp_path)


# --------------------------------------------------------------------------------------------
# 2. Anti-leakage: all four H1 hypotheses
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("strategy", "bars"),
    [
        (GoldDonchianBreakout(), GOLD_WALK),
        (GoldTrendPullback(), GOLD_WALK),
        (Eurusd2BarReversion(), EUR_WALK),
        (EurusdAsianBreakout(), EUR_WALK),
    ],
    ids=["gold_donchian", "gold_pullback", "eurusd_2bar", "eurusd_asian"],
)
@pytest.mark.parametrize("cut", [300, 1500, 2777, 3998])
def test_h1_future_mutation_never_changes_past_signals_or_features(
    strategy: CausalStrategy, bars: pd.DataFrame, cut: int
) -> None:
    base = strategy.compute(bars)
    assert int((base["signal"] != 0).sum()) > 0, "synthetic data must exercise the signal path"
    assert any(c.startswith("feat_") for c in base.columns)
    mutated = bars.copy()
    rng = np.random.default_rng(cut)
    future = mutated.index[cut + 1 :]
    shock = rng.uniform(0.5, 5000.0, size=len(future))
    for p in ("open", "high", "low", "close"):
        scale = 1.0 if p != "low" else 0.01
        mutated.loc[future, f"bid_{p}"] = shock * scale
        mutated.loc[future, f"ask_{p}"] = shock * scale + 7.0
    mutated.loc[future, "spread"] = 7.0
    after = strategy.compute(mutated)
    pd.testing.assert_frame_equal(base.iloc[: cut + 1], after.iloc[: cut + 1], check_exact=True)


def test_asian_breakout_max_one_attempt_per_day_and_only_in_window() -> None:
    frame = EurusdAsianBreakout().compute(EUR_WALK)
    hits = frame[frame["signal"] != 0]
    assert len(hits) > 0
    idx = pd.DatetimeIndex(hits.index)
    assert idx.normalize().is_unique  # max one attempt per UTC day
    assert ((idx.hour >= 6) & (idx.hour <= 10)).all()


def test_signals_ignore_spread_changes() -> None:
    wide = EUR_WALK.copy()
    for p in ("open", "high", "low", "close"):
        wide[f"bid_{p}"] -= 0.0001
        wide[f"ask_{p}"] += 0.0001
    for strat in (Eurusd2BarReversion(), EurusdAsianBreakout()):
        a, b = strat.compute(EUR_WALK), strat.compute(wide)
        np.testing.assert_array_equal(a["signal"].to_numpy(), b["signal"].to_numpy())


# --------------------------------------------------------------------------------------------
# 3. Full-position exit modes (H1 bars, bar_minutes=60)
# --------------------------------------------------------------------------------------------
# Long at bar 1 ask open 2000.3; SL 1994.3 (6.0); +1R 2006.3; 2.5R TP 2015.3; 0.16 lots.
LOTS = Decimal("0.16")
COMMISSION = Decimal("7") * LOTS


def _pnl(exit_px: str) -> Decimal:
    return (Decimal(exit_px) - Decimal("2000.3")) / Decimal("0.1") * Decimal(10) * LOTS - COMMISSION


def test_full_fixed_holds_all_lots_through_plus_1r_to_tp() -> None:
    rows = [*_flat(2), (2001.0, 2006.5, 2001.0, 2003.0), (2003.0, 2016.0, 2002.0, 2015.0)]
    res = _run_h1(_h1_from_bid(rows), {0: 1}, ExitMode.FULL_FIXED)
    (t,) = res.trades
    assert t.lots == LOTS and t.partial_lots == 0 and t.partial_mode == PARTIAL_MODE_NONE
    assert not t.partial_done and t.phase == 1
    assert t.tp == Decimal("2015.3") and t.exit_reason == "TP"
    assert t.sl_history == [(t.entry_time, Decimal("1994.3"))]  # stop never moved
    assert t.realized == _pnl("2015.3")  # 100 % of the lots at TP: 240.00 - 1.12
    assert t.realized == Decimal("238.880")


def test_full_fixed_gives_back_plus_1r_to_full_stop_loss() -> None:
    rows = [*_flat(2), (2001.0, 2006.5, 2001.0, 2003.0), (2003.0, 2003.0, 1990.0, 1991.0)]
    res = _run_h1(_h1_from_bid(rows), {0: 1}, ExitMode.FULL_FIXED)
    (t,) = res.trades
    assert t.exit_reason == "SL" and t.exit_price == Decimal("1994.3")
    assert t.realized == _pnl("1994.3") == -(LOTS * Decimal(607))  # SL loss + commission
    assert t.r_multiple == pytest.approx(-1.0)


def test_full_fixed_vertical_barrier_is_24_h1_bars() -> None:
    rows = _flat(2) + [(2002.0, 2003.0, 2001.0, 2002.0)] * 30
    res = _run_h1(_h1_from_bid(rows), {0: 1}, ExitMode.FULL_FIXED)
    (t,) = res.trades
    assert t.exit_reason == "TIME"
    assert t.exit_time is not None
    assert t.exit_time - t.entry_time == pd.Timedelta(minutes=VERTICAL)
    assert t.realized == _pnl("2002.0")


def test_full_trailing_breakeven_then_chandelier_without_partial() -> None:
    rows = [
        *_flat(2),
        (2001.0, 2006.4, 2001.0, 2004.0),  # +1R touched: stop -> 2000.6, NO partial close
        (2004.0, 2010.5, 2003.0, 2010.0),  # closes at +1.62R -> phase 3, trail 2010 - 8 = 2002
        (2010.0, 2014.5, 2009.0, 2014.0),  # trail ratchets to 2006
        (2014.0, 2014.0, 2005.0, 2005.0),  # trail hit
    ]
    res = _run_h1(_h1_from_bid(rows), {0: 1}, ExitMode.FULL_TRAILING)
    (t,) = res.trades
    assert t.partial_lots == 0 and t.partial_mode == PARTIAL_MODE_NONE
    assert t.partial_done and t.remaining == 0 and t.phase == 3
    assert [sl for _, sl in t.sl_history] == [
        Decimal("1994.3"), Decimal("2000.6"), Decimal("2002.000"), Decimal("2006.000")]
    assert t.tp == Decimal("2036.300")  # 6R safety cap
    assert t.exit_reason == "TRAIL_STOP" and t.exit_price == Decimal("2006.000")
    assert t.realized == _pnl("2006.0")  # full 0.16 lots: 91.20 - 1.12


def test_full_trailing_breakeven_stop_keeps_full_size() -> None:
    rows = [*_flat(2), (2001.0, 2006.4, 2001.0, 2004.0), (2004.0, 2004.0, 1999.0, 1999.5)]
    res = _run_h1(_h1_from_bid(rows), {0: 1}, ExitMode.FULL_TRAILING)
    (t,) = res.trades
    assert t.exit_reason == "BE_STOP" and t.exit_price == Decimal("2000.6")
    assert t.realized == _pnl("2000.6") == Decimal("4.80") - COMMISSION


def test_full_trailing_extends_time_barrier_once_locked() -> None:
    rows = _flat(2) + [(2001.0, 2006.4, 2001.0, 2004.0)] + [(2004.0, 2005.0, 2003.0, 2004.0)] * 60
    res = _run_h1(_h1_from_bid(rows), {0: 1}, ExitMode.FULL_TRAILING)
    (t,) = res.trades
    assert t.extended and t.exit_reason == "TIME"
    assert t.exit_time is not None
    assert t.exit_time - t.entry_time == pd.Timedelta(minutes=2 * VERTICAL)


def test_split_modes_unchanged_on_h1_and_h1_gap_blocks_entry() -> None:
    rows = [*_flat(2), (2001.0, 2006.5, 2001.0, 2003.0), (2003.0, 2016.0, 2002.0, 2015.0)]
    res = _run_h1(_h1_from_bid(rows), {0: 1}, ExitMode.FIXED_TRIPLE_BARRIER)
    (t,) = res.trades
    assert t.partial_lots == Decimal("0.08") and t.partial_done and t.exit_reason == "TP"
    bars = _h1_from_bid(_flat(6))
    gapped = bars.drop(bars.index[1])  # 1h gap between the signal bar and the next bar
    res = _run_h1(gapped, {0: 1}, ExitMode.FULL_FIXED)
    assert res.trades == [] and res.rejections["NO_CONTIGUOUS_NEXT_BAR"] == 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"vertical_exit_minutes": 1441}, "vertical_exit_minutes"),
        ({"tp_r_multiple": 1.0}, "tp_r_multiple"),
        ({"bar_minutes": 0}, "bar_minutes"),
    ],
)
def test_backtest_config_cannot_loosen_firewall_limits(
    kwargs: dict[str, float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        BacktestConfig(
            symbol="XAUUSD", exit_mode=ExitMode.FULL_FIXED, **kwargs  # type: ignore[arg-type]
        )
