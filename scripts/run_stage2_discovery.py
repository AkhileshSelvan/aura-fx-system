"""Stage 2.1: strict in-sample (2022-2024) H1 structural-edge discovery matrix.

    .venv/bin/python scripts/run_stage2_discovery.py

THE VAULT RULE: 2025-2026 is sealed. Cached M15 Parquet is read with a pushed-down row filter
``timestamp < 2025-01-01 00:00 UTC`` (sealed rows are never materialised), and hard assertions
re-check that no M15 or H1 bar at/after the cutoff exists anywhere in the pipeline.

* M15 Bid/Ask -> H1 (``src/data/resample.py``; left-closed, left-labelled UTC, empties dropped).
* December 2021 serves only as indicator warm-up; trading/reporting covers 2022-01-01 ..
  2024-12-31.
* Four hypotheses, each with its single textbook specification (no parameter search):
  A gold_donchian_breakout, B gold_trend_pullback (XAUUSD); C eurusd_2bar_reversion,
  D eurusd_asian_breakout (EURUSD).
* $10,000 STANDARD ECN, $7/lot round-turn, meta_prob 0.80 (1.0x confidence scale, zero AI),
  ``vertical_exit_minutes=1440`` (24 H1 bars), ``tp_r_multiple=2.5``; trailing modes extend the
  time barrier once (2x = 2880 min) after the stop is locked at breakeven or better.
* Exit modes FULL_FIXED, FULL_TRAILING, FIXED_TRIPLE_BARRIER x spread 1.0x / 1.5x x views
  LIVE-GATED (8 % halt terminal) and PAPER-CONTINUATION (restart at $10k after each demotion,
  non-compounded).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Final

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.backtest.engine import BacktestConfig, BacktestResult, ExitMode, run_backtest  # noqa: E402
from src.backtest.metrics import Metrics, compute_metrics, yearly_metrics  # noqa: E402
from src.data.resample import load_bars_before, resample_bid_ask  # noqa: E402
from src.strategy.base import CausalStrategy  # noqa: E402
from src.strategy.eurusd_2bar_reversion import Eurusd2BarReversion  # noqa: E402
from src.strategy.eurusd_asian_breakout import EurusdAsianBreakout  # noqa: E402
from src.strategy.gold_donchian_breakout import GoldDonchianBreakout  # noqa: E402
from src.strategy.gold_trend_pullback import GoldTrendPullback  # noqa: E402

VAULT_CUTOFF: Final[pd.Timestamp] = pd.Timestamp("2025-01-01 00:00:00+00:00")
IS_START: Final[pd.Timestamp] = pd.Timestamp("2022-01-01 00:00:00+00:00")
YEARS: Final[range] = range(2022, 2025)
STRATEGIES: Final[tuple[CausalStrategy, ...]] = (
    GoldDonchianBreakout(),
    GoldTrendPullback(),
    Eurusd2BarReversion(),
    EurusdAsianBreakout(),
)
MODES: Final[tuple[ExitMode, ...]] = (
    ExitMode.FULL_FIXED,
    ExitMode.FULL_TRAILING,
    ExitMode.FIXED_TRIPLE_BARRIER,
)
SPREADS: Final[tuple[float, ...]] = (1.0, 1.5)
VERTICAL_MINUTES: Final[int] = 1440
TP_R: Final[float] = 2.5
RAW_DIR: Final[Path] = ROOT / "data" / "raw"
OUT_DIR: Final[Path] = ROOT / "data" / "backtests" / "stage2_1"


def _assert_vault(df: pd.DataFrame, what: str) -> None:
    assert df.index.max() < pd.Timestamp("2025-01-01", tz="UTC"), f"VAULT BREACH in {what}"


def load_in_sample_h1(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(m15, h1)`` strictly before the vault cutoff (hard-asserted twice)."""
    m15 = load_bars_before(symbol, VAULT_CUTOFF, raw_dir=RAW_DIR)
    _assert_vault(m15, f"{symbol} M15")
    h1 = resample_bid_ask(m15)
    h1 = h1[h1.index < VAULT_CUTOFF]
    _assert_vault(h1, f"{symbol} H1")
    return m15, h1


def _f(x: float, fmt: str) -> str:
    if math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return "inf"
    return format(x, fmt)


HEADER: Final[str] = (
    f"{'Strategy':<24} {'Exit':<21} {'Spread':>6} {'Trades':>6} {'Win%':>6} {'PF':>5} "
    f"{'AvgR':>7} {'Return%':>8} {'MaxDD%':>7} {'Sharpe':>6} {'Demotions':>9}"
)


def _row(strategy: str, exit_: str, spread: str, m: Metrics) -> str:
    return (
        f"{strategy:<24} {exit_:<21} {spread:>6} {m.trades:>6} {_f(m.win_rate, '.1f'):>6} "
        f"{_f(m.profit_factor, '.2f'):>5} {_f(m.avg_r, '+.3f'):>7} "
        f"{_f(m.total_return_pct, '+.2f'):>8} {_f(m.max_dd_pct, '.2f'):>7} "
        f"{_f(m.sharpe, '+.2f'):>6} {m.demotions:>9}"
    )


def main() -> int:
    print("=== VAULT: data strictly < 2025-01-01 00:00 UTC (2025-2026 sealed, never loaded) ===")
    data: dict[str, pd.DataFrame] = {}
    for symbol in ("XAUUSD", "EURUSD"):
        m15, h1 = load_in_sample_h1(symbol)
        data[symbol] = h1
        is_rows = int((h1.index >= IS_START).sum())
        print(
            f"  {symbol}: M15 {len(m15):,} rows {m15.index.min()} -> {m15.index.max()} | "
            f"H1 {len(h1):,} rows {h1.index.min()} -> {h1.index.max()} | "
            f"in-sample H1 (2022-2024) {is_rows:,} rows | max H1 < 2025-01-01: "
            f"{h1.index.max() < VAULT_CUTOFF}"
        )

    runs: list[tuple[CausalStrategy, BacktestResult]] = []
    for strategy in STRATEGIES:
        h1 = data[strategy.symbol]
        frame = strategy.compute(h1)  # Dec-2021 bars warm the indicators only
        bars = h1[h1.index >= IS_START]
        frame = frame.loc[bars.index]
        _assert_vault(bars, strategy.name)
        _assert_vault(frame, f"{strategy.name} frame")
        for mode in MODES:
            for mult in SPREADS:
                for restart in (False, True):
                    cfg = BacktestConfig(
                        symbol=strategy.symbol,
                        exit_mode=mode,
                        spread_multiplier=mult,
                        initial_equity=10_000.0,
                        commission_per_lot=7.0,
                        paper_restart_on_demotion=restart,
                        bar_minutes=60,
                        vertical_exit_minutes=VERTICAL_MINUTES,
                        tp_r_multiple=TP_R,
                        extended_vertical_minutes=2 * VERTICAL_MINUTES,
                    )
                    res = run_backtest(bars, strategy, cfg, strategy_frame=frame)
                    _assert_vault(res.equity.to_frame(), f"{strategy.name} equity")
                    view = "paper_continuation" if restart else "live_gated"
                    out = OUT_DIR / view
                    out.mkdir(parents=True, exist_ok=True)
                    res.trade_frame().to_parquet(
                        out / f"{strategy.name}_{mode.value}_{mult:g}x.parquet"
                    )
                    runs.append((strategy, res))

    title = ("In-sample 2022-2024 H1 discovery matrix ($10,000 STANDARD ECN, $7/lot RT, "
             "1% base risk, TP 2.5R, 24h vertical)")
    paper_metrics: dict[tuple[str, ExitMode, float], Metrics] = {}
    for view_name, restart in (
        ("A. LIVE-GATED (8% DRAWDOWN_HALT is terminal)", False),
        ("B. PAPER-CONTINUATION (restart at $10k after each demotion; % of fixed $10k)", True),
    ):
        print(f"\n=== {title} ===\n--- {view_name} ---")
        print(HEADER)
        print("-" * len(HEADER))
        for strategy, res in runs:
            c = res.config
            if c.paper_restart_on_demotion is not restart:
                continue
            m = compute_metrics(res)
            if restart:
                paper_metrics[(strategy.name, c.exit_mode, c.spread_multiplier)] = m
            halted = (
                f"  (halted {res.demotion_times[0]:%Y-%m-%d})"
                if res.demotion_times and not restart
                else ""
            )
            print(_row(strategy.name, c.exit_mode.value, f"{c.spread_multiplier:g}x", m) + halted)

    print("\nFirewall outcomes (paper-continuation, 1.0x spread):")
    for strategy, res in runs:
        c = res.config
        if c.paper_restart_on_demotion and c.spread_multiplier == 1.0:
            outcomes = ", ".join(f"{k}={v}" for k, v in sorted(res.rejections.items()))
            print(f"  {strategy.name} {c.exit_mode.value}: {res.candidates} candidates | "
                  f"{outcomes}")

    selected: list[tuple[str, ExitMode, float]] = []
    for strategy in STRATEGIES:
        mine = {k: v for k, v in paper_metrics.items() if k[0] == strategy.name}
        passing = [k for k, v in mine.items() if v.trades > 0 and v.profit_factor >= 1.0]
        if passing:
            selected.extend(passing)
        else:
            ranked = sorted(
                mine,
                key=lambda k: -mine[k].profit_factor if not math.isnan(mine[k].profit_factor)
                else math.inf,
            )
            selected.extend(ranked[:2])

    print("\n=== Year-by-year (PAPER-CONTINUATION; configs with PF >= 1.00, else top 2 per "
          "strategy; trades by exit year; Return%/MaxDD% vs fixed $10,000) ===")
    for strategy, res in runs:
        c = res.config
        key = (strategy.name, c.exit_mode, c.spread_multiplier)
        if not c.paper_restart_on_demotion or key not in selected:
            continue
        pf = paper_metrics[key].profit_factor
        tag = "PF>=1.00" if pf >= 1.0 else "top-2 (no config >= 1.00)"
        print(f"\n{strategy.name} {c.exit_mode.value} {c.spread_multiplier:g}x  [{tag}]")
        print(HEADER)
        for year, m in yearly_metrics(res, YEARS).items():
            print(_row(f"  {year}", "", "", m))
    print(f"\nTrade logs written to {OUT_DIR.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
