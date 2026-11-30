"""Stage 2: data validator, causal strategies and the Bid/Ask backtest engine (no network)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import (
    BacktestConfig,
    BacktestResult,
    ExitMode,
    apply_spread_multiplier,
    run_backtest,
)
from src.backtest.metrics import compute_metrics, profit_factor, yearly_metrics
from src.data.dukascopy_loader import INSTRUMENTS, merge_bid_ask, month_chunks, validate_bars
from src.risk.firewall import AccountMode
from src.strategy.base import BAR_DELTA, CausalStrategy, align_htf, iter_candidates
from src.strategy.eurusd_mean_reversion import EurusdMeanReversion
from src.strategy.gold_liquidity_sweep import GoldLiquiditySweep

GOLD = INSTRUMENTS["XAUUSD"]
T0 = pd.Timestamp("2024-01-08 08:00", tz="UTC")  # a Monday, inside both sessions
SPREAD = 0.3
ATR = 4.0  # => SL distance 6.0 (1.5 ATR), spread/SL = 0.05


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def _bars_from_bid(
    rows: Sequence[tuple[float, float, float, float]],
    spread: float = SPREAD,
    start: pd.Timestamp = T0,
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(rows), freq="15min", name="timestamp")
    arr = np.asarray(rows, dtype=float)
    assert (arr[:, 2] <= arr[:, [0, 3]].min(axis=1)).all(), "test bar has low > open/close"
    assert (arr[:, 1] >= arr[:, [0, 3]].max(axis=1)).all(), "test bar has high < open/close"
    df = pd.DataFrame(index=idx)
    for k, p in enumerate(("open", "high", "low", "close")):
        df[f"bid_{p}"] = np.round(arr[:, k], 3)
        df[f"ask_{p}"] = np.round(arr[:, k] + spread, 3)
    df["volume"] = 1.0
    df["spread"] = np.round(df["ask_close"] - df["bid_close"], 3)
    return df


def _flat(n: int, px: float = 2000.0) -> list[tuple[float, float, float, float]]:
    return [(px, px, px, px)] * n


class ScriptedStrategy(CausalStrategy):
    """Emits pre-set signals with a constant ATR (isolates the execution engine)."""

    name = "scripted"

    def __init__(self, symbol: str, signals: Mapping[int, int], atr: float = ATR) -> None:
        self.symbol = symbol
        self._signals = dict(signals)
        self._atr = atr

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        sig = np.zeros(len(bars), dtype=np.int8)
        for pos, d in self._signals.items():
            sig[pos] = d
        out = pd.DataFrame(index=bars.index)
        out["signal"] = sig
        out["atr_14"] = self._atr
        out["feat_dummy"] = np.arange(len(bars), dtype=float)
        return out


def _run(
    bars: pd.DataFrame,
    signals: Mapping[int, int],
    mode: ExitMode = ExitMode.FIXED_TRIPLE_BARRIER,
    spread_multiplier: float = 1.0,
) -> BacktestResult:
    cfg = BacktestConfig(symbol="XAUUSD", exit_mode=mode, spread_multiplier=spread_multiplier)
    return run_backtest(bars, ScriptedStrategy("XAUUSD", signals), cfg)


def _random_walk_bars(n: int, seed: int, start: str, px: float, step: float, spread: float,
                      decimals: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC", name="timestamp")
    # Heavy-tailed shocks so sweeps / 2-sigma stretches actually occur.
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


# --------------------------------------------------------------------------------------------
# 1. Anti-leakage
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("strategy", "bars"),
    [
        (GoldLiquiditySweep(), _random_walk_bars(3000, 11, "2024-03-04", 2000.0, 0.6, 0.3, 3)),
        (EurusdMeanReversion(), _random_walk_bars(3000, 12, "2024-03-04", 1.08, 0.00025, 0.00008,
                                                  5)),
    ],
    ids=["gold_sweep", "eurusd_mr"],
)
@pytest.mark.parametrize("cut", [400, 1234, 2001, 2998])
def test_future_mutation_never_changes_past_signals_or_features(
    strategy: CausalStrategy, bars: pd.DataFrame, cut: int
) -> None:
    base = strategy.compute(bars)
    assert int((base["signal"] != 0).sum()) > 0, "synthetic data must exercise the signal path"
    mutated = bars.copy()
    rng = np.random.default_rng(cut)
    future = mutated.index[cut + 1 :]
    shock = rng.uniform(50.0, 5000.0, size=len(future))
    for p in ("open", "high", "low", "close"):
        mutated.loc[future, f"bid_{p}"] = shock * (1.0 if p != "low" else 0.01)
        mutated.loc[future, f"ask_{p}"] = shock * (1.0 if p != "low" else 0.01) + 7.0
    mutated.loc[future, "spread"] = 7.0
    after = strategy.compute(mutated)
    pd.testing.assert_frame_equal(base.iloc[: cut + 1], after.iloc[: cut + 1], check_exact=True)


def test_engine_trades_closed_before_cut_are_unaffected_by_future_bars() -> None:
    bars = _random_walk_bars(3000, 11, "2024-03-04", 2000.0, 0.6, 0.3, 3)
    strat = GoldLiquiditySweep()
    cfg = BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FIXED_TRIPLE_BARRIER)
    cut = 2000
    res_a = run_backtest(bars, strat, cfg)
    mutated = bars.copy()
    future = mutated.index[cut + 1 :]
    for p in ("open", "high", "low", "close"):
        mutated.loc[future, f"bid_{p}"] = 9999.0
        mutated.loc[future, f"ask_{p}"] = 9999.5
    res_b = run_backtest(mutated, strat, cfg)
    cut_ts = bars.index[cut]
    closed_a = [t.record() for t in res_a.trades if t.exit_time and t.exit_time <= cut_ts]
    closed_b = [t.record() for t in res_b.trades if t.exit_time and t.exit_time <= cut_ts]
    assert closed_a, "expected trades before the cut"
    assert closed_a == closed_b


def test_htf_bar_is_visible_only_after_its_last_m15_bar_closes() -> None:
    m15 = pd.date_range("2024-01-08 10:00", periods=8, freq="15min", tz="UTC")
    h1 = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(
        [pd.Timestamp("2024-01-08 09:00", tz="UTC"), pd.Timestamp("2024-01-08 10:00", tz="UTC")]
    ))
    aligned = align_htf(h1, "1h", pd.DatetimeIndex(m15))
    # 10:00..10:30 bars close by 10:45 -> only the 09:00 H1 bar is complete.
    assert aligned.iloc[:3].tolist() == [1.0, 1.0, 1.0]
    # The 10:45 bar closes at 11:00 -> the 10:00 H1 bar is now complete.
    assert aligned.iloc[3:].tolist() == [2.0] * 5


def test_iter_candidates_round_trip() -> None:
    bars = _random_walk_bars(3000, 11, "2024-03-04", 2000.0, 0.6, 0.3, 3)
    frame = GoldLiquiditySweep().compute(bars)
    cands = list(iter_candidates(frame))
    assert len(cands) == int((frame["signal"] != 0).sum())
    assert all(c.direction in (1, -1) and c.atr_14 > 0 for c in cands)
    assert all("feat_sweep_up_atr" in c.features for c in cands)


def test_gold_session_and_rollover_gate() -> None:
    bars = _random_walk_bars(6000, 5, "2024-03-04", 2000.0, 0.6, 0.3, 3)
    frame = GoldLiquiditySweep().compute(bars)
    entry = pd.DatetimeIndex(frame.index[frame["signal"] != 0] + BAR_DELTA)
    minutes = entry.hour * 60 + entry.minute
    assert len(entry) > 0
    assert ((minutes >= 7 * 60) & (minutes < 19 * 60 + 30)).all()


# --------------------------------------------------------------------------------------------
# 2. Execution realism and the worst-case tie-breaker
# --------------------------------------------------------------------------------------------
def test_entry_is_next_bar_ask_open_and_bar_touching_sl_and_tp_is_an_sl_loss() -> None:
    rows = _flat(12)
    rows[11] = (2000.0, 2000.2, 1999.9, 2000.0)  # entry bar: quiet
    rows.append((2000.0, 2030.0, 1980.0, 2000.0))  # touches TP (2012.3) AND SL (1994.3)
    rows += _flat(5)
    res = _run(_bars_from_bid(rows), {10: 1})
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.entry_time == T0 + 11 * BAR_DELTA
    assert t.entry_price == Decimal("2000.3")  # ask_open of bar t+1
    assert t.initial_sl == Decimal("1994.3") and t.tp == Decimal("2012.3")
    assert t.exit_reason == "SL"
    assert t.exit_price == Decimal("1994.3")
    assert not t.partial_done
    assert t.realized < 0
    assert t.r_multiple == pytest.approx(-1.0, abs=0.02)
    assert t.r_multiple >= -1.0  # realised loss never exceeds the all-in risk budget


def test_short_exits_on_ask_and_tie_breaker_is_symmetric() -> None:
    rows = _flat(12)
    rows.append((2000.0, 2030.0, 1970.0, 2000.0))
    rows += _flat(3)
    res = _run(_bars_from_bid(rows), {10: -1})
    t = res.trades[0]
    assert t.entry_price == Decimal("2000.0")  # bid_open for a short
    assert t.initial_sl == Decimal("2006.0")
    assert t.exit_reason == "SL" and t.exit_price == Decimal("2006.0")


def test_gapped_stop_fills_at_the_worse_open() -> None:
    rows = _flat(12)
    rows.append((1990.0, 1991.0, 1985.0, 1990.0))  # opens through the 1994.3 stop
    rows += _flat(3, 1990.0)
    t = _run(_bars_from_bid(rows), {10: 1}).trades[0]
    assert t.exit_reason == "SL" and t.exit_price == Decimal("1990.0")


def test_clean_partial_then_tp_and_time_barrier() -> None:
    rows = _flat(12)
    rows.append((2001.0, 2007.0, 2001.0, 2006.5))  # +1R partial, BE lock (2000.6) not touched
    rows.append((2006.5, 2013.0, 2005.0, 2012.5))  # TP 2012.3
    rows += _flat(3, 2012.0)
    t = _run(_bars_from_bid(rows), {10: 1}).trades[0]
    assert t.partial_done and t.partial_mode == "SPLIT_50"
    assert t.partial_lots == t.lots / 2
    assert t.exit_reason == "TP" and t.realized > 0

    rows = _flat(12) + _flat(30, 2001.0)  # drifts, never reaches a barrier
    t = _run(_bars_from_bid(rows), {10: 1}).trades[0]
    assert t.exit_reason == "TIME"
    assert t.exit_time == t.entry_time + pd.Timedelta(minutes=240)


def test_no_entry_across_a_data_gap() -> None:
    bars = _bars_from_bid(_flat(20))
    bars = bars.drop(bars.index[11])  # bar t+1 missing
    res = _run(bars, {10: 1})
    assert res.trades == []
    assert res.rejections["NO_CONTIGUOUS_NEXT_BAR"] == 1


# --------------------------------------------------------------------------------------------
# 3. 3-phase trailing stop
# --------------------------------------------------------------------------------------------
def test_trailing_three_phases_ratchet_forward_only() -> None:
    rows = _flat(12)
    rows += [
        (2000.0, 2005.0, 1999.0, 2004.0),  # 12: < +1R -> SL stays 1994.3 (phase 1)
        (2004.0, 2007.0, 2003.0, 2006.5),  # 13: +1R hit -> partial, SL -> BE 2000.6 (phase 2)
        (2006.5, 2011.0, 2006.0, 2010.0),  # 14: close +1.62R -> phase 3, SL 2010-8 = 2002.0
        (2010.0, 2014.0, 2009.0, 2013.5),  # 15: SL -> 2005.5
        (2013.5, 2013.6, 2008.0, 2009.0),  # 16: pullback; best close unchanged -> SL 2005.5
        (2009.0, 2016.0, 2008.5, 2015.0),  # 17: SL -> 2007.0
        (2015.0, 2015.0, 2006.0, 2006.5),  # 18: stop at 2007.0
    ]
    rows += _flat(3, 2006.0)
    bars = _bars_from_bid(rows)
    res = _run(bars, {10: 1}, mode=ExitMode.TRAILING_3PHASE)
    t = res.trades[0]
    hist = [(ts, float(sl)) for ts, sl in t.sl_history]
    assert [sl for _, sl in hist] == [1994.3, 2000.6, 2002.0, 2005.5, 2007.0]
    times = {sl: ts for ts, sl in hist}
    assert times[1994.3] == bars.index[11]
    assert times[2000.6] == bars.index[13]
    assert times[2002.0] == bars.index[14]
    assert times[2005.5] == bars.index[15]
    assert times[2007.0] == bars.index[17]
    sls = [sl for _, sl in hist]
    assert all(b >= a for a, b in itertools.pairwise(sls))  # never widens
    assert t.exit_reason == "TRAIL_STOP"
    assert t.exit_price == Decimal("2007.0")
    assert t.exit_time == bars.index[18]
    assert t.tp == Decimal("2036.3")  # 6R safety cap
    assert t.realized > 0


def test_fixed_mode_never_trails() -> None:
    rows = _flat(12)
    rows += [
        (2003.0, 2007.0, 2003.0, 2006.5),
        (2006.5, 2011.0, 2006.0, 2010.0),
        (2010.0, 2011.0, 2009.0, 2010.0),
        *_flat(20, 2010.0),
    ]
    t = _run(_bars_from_bid(rows), {10: 1}).trades[0]
    assert [float(s) for _, s in t.sl_history] == [1994.3, 2000.6]
    assert t.exit_reason == "TIME"


def test_partial_and_breakeven_in_same_bar_assumes_worse_order() -> None:
    rows = _flat(12)
    rows.append((2000.0, 2007.0, 1999.0, 2000.0))  # hits +1R and comes back through BE
    rows += _flat(3)
    t = _run(_bars_from_bid(rows), {10: 1}, mode=ExitMode.TRAILING_3PHASE).trades[0]
    assert t.partial_done and t.exit_reason == "BE_STOP"
    assert t.exit_price == Decimal("2000.6")


def test_trailing_extends_time_barrier_only_once_locked() -> None:
    rows = _flat(12)
    rows.append((2001.0, 2007.0, 2001.0, 2006.5))  # phase 2
    rows += _flat(40, 2006.0)  # stalls between BE and 1.5R
    t = _run(_bars_from_bid(rows), {10: 1}, mode=ExitMode.TRAILING_3PHASE).trades[0]
    assert t.exit_reason == "TIME"
    assert t.exit_time == t.entry_time + pd.Timedelta(minutes=480)


# --------------------------------------------------------------------------------------------
# 4. Spread stress
# --------------------------------------------------------------------------------------------
def test_spread_multiplier_widens_quotes_and_lowers_pnl() -> None:
    rows = _flat(12) + _flat(30, 2003.0)  # drifts up, exits at market on the time barrier
    bars = _bars_from_bid(rows)
    stressed = apply_spread_multiplier(bars, 1.5, 3)
    assert np.allclose(stressed["ask_open"] - stressed["bid_open"], 0.45)
    mid = (bars["ask_open"] + bars["bid_open"]) / 2
    assert np.allclose((stressed["ask_open"] + stressed["bid_open"]) / 2, mid)
    normal = _run(bars, {10: 1}).trades[0]
    wide = _run(bars, {10: 1}, spread_multiplier=1.5).trades[0]
    assert normal.exit_reason == wide.exit_reason == "TIME"
    assert wide.entry_price == Decimal("2000.375") > normal.entry_price  # pays more at the Ask
    assert wide.exit_price is not None and normal.exit_price is not None
    assert wide.exit_price < normal.exit_price  # receives less at the Bid
    assert wide.realized < normal.realized

    # A take-profit touched on the normal Bid is missed once the Bid sits 0.075 lower.
    rows = [*_flat(12), (2001.0, 2012.3, 2001.0, 2005.0), *_flat(30, 2003.0)]
    bars = _bars_from_bid(rows)
    assert _run(bars, {10: 1}).trades[0].exit_reason == "TP"
    assert _run(bars, {10: 1}, spread_multiplier=1.5).trades[0].exit_reason == "TIME"


def test_stressed_spread_trips_firewall_spread_guard() -> None:
    bars = _bars_from_bid(_flat(20), spread=0.6)  # 0.6 / 6.0 = 0.10 <= 0.12
    ok = _run(bars, {10: 1})
    assert ok.rejections["APPROVED"] == 1
    stressed = _run(bars, {10: 1}, spread_multiplier=1.5)  # 0.9 / 6.0 = 0.15 > 0.12
    assert stressed.trades == []
    assert stressed.rejections["SPREAD_TOO_WIDE"] == 1


def test_spread_multiplier_below_one_is_rejected() -> None:
    with pytest.raises(ValueError):
        BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FIXED_TRIPLE_BARRIER,
                       spread_multiplier=0.5)


# --------------------------------------------------------------------------------------------
# 5. Account state wiring (kill-switches reach the firewall)
# --------------------------------------------------------------------------------------------
def test_consecutive_loss_pause_spans_days_and_is_served_until_next_utc_day() -> None:
    block = [*_flat(3), (2000.0, 2000.0, 1990.0, 2000.0)]  # signal @1, entry @2, stop @3
    days = [
        (pd.Timestamp("2024-01-08 10:00", tz="UTC"), 2),  # Mon: losses 1, 2
        (pd.Timestamp("2024-01-09 10:00", tz="UTC"), 2),  # Tue: loss 3, then paused
        (pd.Timestamp("2024-01-10 10:00", tz="UTC"), 1),  # Wed: pause served -> trades again
    ]
    frames = [_bars_from_bid(block * k, start=start) for start, k in days]
    bars = pd.concat(frames)
    signals = {pos: 1 for pos in range(1, len(bars), 4)}
    res = _run(bars, signals)
    assert res.rejections["CONSECUTIVE_LOSS_PAUSE"] == 1
    assert len(res.trades) == 4
    assert res.trades[3].entry_time.day == 10
    assert res.rejections["DAILY_LOSS_LIMIT"] == 0


def test_drawdown_halt_is_terminal_live_and_restarts_only_in_paper_diagnostic() -> None:
    rows = [*_flat(12), (1900.0, 1900.0, 1900.0, 1900.0), *_flat(40, 1900.0)]  # gap -16 %
    bars = _bars_from_bid(rows)
    signals = {10: 1, 15: 1, 20: 1}
    live = _run(bars, signals)
    assert len(live.trades) == 1 and live.trades[0].exit_reason == "SL"
    assert live.trades[0].exit_price == Decimal("1900.0")  # gapped stop fills at the open
    assert live.demotions == 1 and live.rejections["DRAWDOWN_HALT"] == 2

    cfg = BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FIXED_TRIPLE_BARRIER,
                         paper_restart_on_demotion=True)
    paper = run_backtest(bars, ScriptedStrategy("XAUUSD", signals), cfg)
    # The breach latches at the exit and, being flat, the paper book restarts immediately.
    assert paper.demotions == 1 and paper.demotion_times == [bars.index[12]]
    assert paper.rejections["DRAWDOWN_HALT"] == 0
    assert len(paper.trades) == 2 and paper.trades[1].lots == Decimal("0.16")
    stitched = cfg.initial_equity + sum(float(t.realized) for t in paper.trades)
    assert float(paper.equity.iloc[-1]) == pytest.approx(stitched)
    m = compute_metrics(paper)
    assert m.max_dd_pct > 8.0
    # Stitched paper runs are measured against fixed capital (never a negative-equity base).
    assert m.total_return_pct == pytest.approx((stitched - 10_000.0) / 10_000.0 * 100.0)


def test_metrics_and_yearly_breakdown() -> None:
    rows = _flat(12)
    rows.append((2001.0, 2020.0, 2001.0, 2015.0))
    rows += _flat(3, 2015.0)
    res = _run(_bars_from_bid(rows), {10: 1})
    m = compute_metrics(res)
    assert m.trades == 1 and m.win_rate == 100.0 and m.total_return_pct > 0
    assert m.max_dd_pct >= 0.0 and m.demotions == 0
    yearly = yearly_metrics(res, range(2023, 2026))
    assert set(yearly) == {2024} and yearly[2024].trades == 1


# --------------------------------------------------------------------------------------------
# 6. Data validator
# --------------------------------------------------------------------------------------------
def _side(idx: pd.DatetimeIndex, px: np.ndarray, vol: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame(
        {"open": px, "high": px + 0.5, "low": px - 0.5, "close": px, "volume": vol}, index=idx
    )


def test_validator_cleans_and_counts_every_repair() -> None:
    idx = pd.DatetimeIndex(
        [
            "2024-01-05 20:00", "2024-01-05 20:15", "2024-01-05 20:15",  # duplicate
            "2024-01-06 10:00",  # Saturday
            "2024-01-08 00:00", "2024-01-08 00:15", "2024-01-07 23:45",  # out of order
        ],
        tz="UTC",
        name="timestamp",
    )
    px = np.array([2000.0, 2001.0, 2001.0, 2002.0, 2003.0, 2004.0, 2005.0])
    bid = _side(idx, px)
    ask = _side(idx, px + 0.3)
    ask.loc[idx[4], "close"] = 2002.5  # crossed close (bid 2003.0)
    bid.iloc[5] = [2004.0, 2004.0, 2004.0, 2004.0, 0.0]  # empty flat bar on both sides
    ask.iloc[5] = [2004.3, 2004.3, 2004.3, 2004.3, 0.0]
    merged, dups = merge_bid_ask(bid, ask)
    clean, rep = validate_bars(merged, GOLD, duplicates=dups)
    assert clean.index.is_monotonic_increasing and not clean.index.has_duplicates
    assert (pd.DatetimeIndex(clean.index).day_of_week != 5).all()
    assert rep.duplicates_dropped == 1 and rep.weekend_dropped == 1
    assert rep.empty_flat_dropped == 1 and rep.crossed_bars_clamped == 1
    assert rep.non_monotonic_fixed == 1
    for p in ("open", "high", "low", "close"):
        assert (clean[f"ask_{p}"] >= clean[f"bid_{p}"]).all()
    assert (clean["bid_high"] >= clean[["bid_open", "bid_close"]].max(axis=1)).all()
    assert (clean["ask_low"] <= clean[["ask_open", "ask_close"]].min(axis=1)).all()
    assert list(clean.columns) == [
        "bid_open", "bid_high", "bid_low", "bid_close",
        "ask_open", "ask_high", "ask_low", "ask_close", "volume", "spread",
    ]
    assert (clean["spread"] == (clean["ask_close"] - clean["bid_close"]).round(3)).all()


def test_month_chunks_are_half_open_and_cover_the_range() -> None:
    chunks = month_chunks(datetime(2021, 12, 1, tzinfo=UTC), datetime(2026, 11, 30, tzinfo=UTC))
    assert len(chunks) == 60
    assert chunks[0][0] == datetime(2021, 12, 1, tzinfo=UTC)
    assert chunks[-1][1] == datetime(2026, 11, 30, tzinfo=UTC)
    assert all(a[1] == b[0] for a, b in itertools.pairwise(chunks))


# --------------------------------------------------------------------------------------------
# 7. Adversarial-audit regressions
# --------------------------------------------------------------------------------------------
def test_audit1_gap_open_through_partial_and_tp_books_partial_then_tp() -> None:
    rows = [*_flat(12), (2013.0, 2014.0, 2012.5, 2013.0), *_flat(3, 2013.0)]
    t = _run(_bars_from_bid(rows), {10: 1}).trades[0]
    assert t.partial_done and t.exit_reason == "TP"
    assert t.exit_price == Decimal("2012.3")  # conservative limit fill, not the 2013 open
    # 0.08 @ +1R (+48) + 0.08 @ +2R (+96) - 1.12 commission; never 100 % at TP.
    assert t.realized == Decimal("142.88")


def test_audit1_gap_open_through_partial_then_fall_hits_breakeven_not_initial_sl() -> None:
    rows = [*_flat(12), (2007.0, 2007.0, 1990.0, 1992.0), *_flat(3, 1992.0)]
    t = _run(_bars_from_bid(rows), {10: 1}).trades[0]
    assert t.partial_done and t.exit_reason == "BE_STOP"
    assert t.exit_price == Decimal("2000.6")
    assert t.realized == Decimal("49.28")  # partial kept: 48 + 2.4 - 1.12


def test_audit1_crossed_tp_at_open_beats_vertical_deadline() -> None:
    rows = [*_flat(12), *_flat(15, 2003.0), (2020.0, 2021.0, 2019.0, 2020.0), *_flat(3, 2020.0)]
    bars = _bars_from_bid(rows)
    t = _run(bars, {10: 1}).trades[0]
    assert bars.index[27] == t.deadline  # this bar opens exactly at the 240-min barrier
    assert t.exit_time == bars.index[27]
    assert t.partial_done and t.exit_reason == "TP" and t.exit_price == Decimal("2012.3")


def _latch_scenario() -> tuple[pd.DataFrame, dict[int, int]]:
    mon = _bars_from_bid(
        [*_flat(12), (1951.0, 1951.0, 1951.0, 1951.0), *_flat(3, 1951.0)],
        start=pd.Timestamp("2024-01-08 10:00", tz="UTC"),
    )  # gap loss to -7.90 %: below the 8 % halt
    tue = _bars_from_bid(
        [
            *_flat(3),
            (2000.0, 2000.0, 1996.0, 1996.0),  # 3: MTM close -> drawdown 8.03 % (latch)
            (1996.0, 2003.0, 1996.0, 2003.0),  # 4: recovering
            (2003.0, 2013.0, 2003.0, 2012.0),  # 5: partial + TP -> equity back to -7.6 %
            *_flat(6, 2012.0),
        ],
        start=pd.Timestamp("2024-01-09 10:00", tz="UTC"),
    )
    n = len(mon)
    return pd.concat([mon, tue]), {10: 1, n + 1: 1, n + 8: 1}


def test_audit2_drawdown_latch_is_permanent_even_after_recovery() -> None:
    bars, signals = _latch_scenario()
    res = _run(bars, signals)
    assert len(res.trades) == 2
    assert res.trades[0].realized == Decimal("-789.92")
    second = res.trades[1]
    assert second.lots == Decimal("0.03") and second.exit_reason == "TP"
    final = float(res.equity.iloc[-1])
    assert (10_000.0 - final) / 10_000.0 * 100 < 8.0  # recovered above -8 % ...
    assert res.demotions == 1 and res.demotion_times == [bars.index[16 + 3]]
    assert res.rejections["HALT_LATCHED"] == 1  # ... yet the firewall approval is refused


def test_audit2_paper_reset_is_pending_until_the_open_position_closes() -> None:
    bars, signals = _latch_scenario()
    cfg = BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FIXED_TRIPLE_BARRIER,
                         paper_restart_on_demotion=True)
    res = run_backtest(bars, ScriptedStrategy("XAUUSD", signals), cfg)
    assert res.demotions == 1 and len(res.trades) == 3
    assert res.trades[2].lots == Decimal("0.16")  # full size on the re-based $10k paper book
    assert res.trades[2].risk_pct == pytest.approx(0.9712, abs=1e-4)


def test_audit3_spread_stress_uses_synchronised_quotes_and_widens_outward() -> None:
    idx = pd.date_range(T0, periods=2, freq="15min", name="timestamp")
    raw = pd.DataFrame(
        {
            "bid_open": [2000.0, 2001.0], "bid_high": [2010.0, 2001.2],
            "bid_low": [1999.0, 2000.9], "bid_close": [2001.0, 2001.0],
            # High/Low extrema are asynchronous: Ask-Bid there is only 0.1.
            "ask_open": [2000.3, 2001.3], "ask_high": [2010.1, 2001.3],
            "ask_low": [1999.1, 2001.0], "ask_close": [2001.5, 2001.3],
            "volume": [1.0, 1.0], "spread": [0.5, 0.3],
        },
        index=idx,
    )
    out = apply_spread_multiplier(raw, 1.5, 3)
    # open: +0.075 each side; close: +0.125 each side; high/low: max(0.075, 0.125) = 0.125.
    assert out.loc[idx[0], "bid_open"] == 1999.925 and out.loc[idx[0], "ask_open"] == 2000.375
    assert out.loc[idx[0], "bid_close"] == 2000.875 and out.loc[idx[0], "ask_close"] == 2001.625
    assert out.loc[idx[0], "bid_high"] == 2009.875 and out.loc[idx[0], "ask_high"] == 2010.225
    assert out.loc[idx[0], "bid_low"] == 1998.875 and out.loc[idx[0], "ask_low"] == 1999.225
    for p in ("open", "high", "low", "close"):
        assert (out[f"bid_{p}"] <= raw[f"bid_{p}"]).all()
        assert (out[f"ask_{p}"] >= raw[f"ask_{p}"]).all()
    for side in ("bid", "ask"):
        assert (out[f"{side}_low"] <= out[[f"{side}_open", f"{side}_close"]].min(axis=1)).all()
        assert (out[f"{side}_high"] >= out[[f"{side}_open", f"{side}_close"]].max(axis=1)).all()


def test_audit4_units_and_cent_account_scaling_is_consistent() -> None:
    rows = [*_flat(12), (2000.0, 2000.0, 1990.0, 1990.0), *_flat(3, 1990.0)]
    bars = _bars_from_bid(rows)
    units_cfg = BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FIXED_TRIPLE_BARRIER,
                               account_mode=AccountMode.UNITS)
    t = run_backtest(bars, ScriptedStrategy("XAUUSD", {10: 1}), units_cfg).trades[0]
    # $100 budget / (6.0 USD/oz SL loss + 7/100 commission per oz) = 16.47 -> 16 oz.
    assert t.lots == Decimal("16")
    assert t.risk_amount == Decimal("97.12")
    assert t.realized == Decimal("-97.12") and t.r_multiple == -1.0

    cent_cfg = BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FIXED_TRIPLE_BARRIER,
                              account_mode=AccountMode.CENT, initial_equity=1_000_000.0)
    c = run_backtest(bars, ScriptedStrategy("XAUUSD", {10: 1}), cent_cfg).trades[0]
    assert c.lots == Decimal("16.47")  # 1 cent-lot = 1 oz, valued in USC
    assert c.realized == -c.risk_amount and c.r_multiple == -1.0


def test_audit5_overnight_gap_counts_toward_daily_loss_with_missing_midnight_bar() -> None:
    mon = _bars_from_bid(_flat(16), start=pd.Timestamp("2024-01-08 20:00", tz="UTC"))
    tue = _bars_from_bid(  # 00:00 bar missing; opens with a gap through the stop
        [(1983.0, 1983.0, 1983.0, 1983.0), *_flat(10, 1983.0)],
        start=pd.Timestamp("2024-01-09 00:15", tz="UTC"),
    )
    bars = pd.concat([mon, tue])
    res = _run(bars, {8: 1, 18: 1})
    assert len(res.trades) == 1
    assert res.trades[0].realized == Decimal("-277.92")  # -2.78 % realised at Tuesday's open
    assert res.rejections["DAILY_LOSS_LIMIT"] == 1


def test_audit6_mfe_ignores_favourable_extreme_on_the_stop_out_bar() -> None:
    rows = [*_flat(12), (2000.0, 2030.0, 1980.0, 2000.0), *_flat(3)]
    t = _run(_bars_from_bid(rows), {10: 1}).trades[0]
    assert t.exit_reason == "SL"
    assert t.max_favorable_r == 0.0  # the 2030 high is never credited (stop hit first)


def test_audit7_profit_factor_all_flat_is_zero() -> None:
    assert profit_factor(np.array([0.0])) == 0.0
    assert profit_factor(np.array([0.0, 0.0])) == 0.0
    assert profit_factor(np.array([5.0, 0.0])) == float("inf")
    assert profit_factor(np.array([5.0, -2.0])) == 2.5
