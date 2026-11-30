"""Stage 2 baseline: real 5-year Dukascopy M15 Bid/Ask backtest matrix (zero AI).

    .venv/bin/python scripts/run_stage2_baseline.py

* Downloads (resumable, cached under ``data/raw``) and validates XAUUSD + EURUSD M15 Bid/Ask.
* Runs a $10,000 STANDARD ECN account ($7/lot round-turn) per pair through the RiskFirewall
  with ``meta_prob = 0.80`` for ``FIXED_TRIPLE_BARRIER`` vs ``TRAILING_3PHASE`` at 1.0x and
  1.5x spreads. Each pair is an independent account (no cross-pair netting).
* Two account semantics are reported:
  A. LIVE-GATED: the firewall's 8 % DRAWDOWN_HALT is terminal (the account never trades again).
  B. PAPER-CONTINUATION (research diagnostic): after each demotion the book restarts at $10,000
     in Paper Mode, all firewall rules unchanged; P&L is stitched non-compounded. Used for the
     year-by-year edge breakdown, since a halted live account has no later trades.
* Exports every trade log to ``data/backtests/*.parquet`` and prints the comparison tables.

Strategy parameters are fixed a priori in ``src/strategy``; nothing here is tuned to results.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest.engine import (  # noqa: E402
    BacktestConfig,
    BacktestResult,
    ExitMode,
    run_backtest,
)
from src.backtest.metrics import Metrics, compute_metrics, yearly_metrics  # noqa: E402
from src.data.dukascopy_loader import (  # noqa: E402
    DEFAULT_END,
    DEFAULT_START,
    ValidationReport,
    download_symbol,
)
from src.strategy.base import CausalStrategy  # noqa: E402
from src.strategy.eurusd_mean_reversion import EurusdMeanReversion  # noqa: E402
from src.strategy.gold_liquidity_sweep import GoldLiquiditySweep  # noqa: E402

STRATEGIES: dict[str, CausalStrategy] = {
    "XAUUSD": GoldLiquiditySweep(),
    "EURUSD": EurusdMeanReversion(),
}
MODES = (ExitMode.FIXED_TRIPLE_BARRIER, ExitMode.TRAILING_3PHASE)
SPREADS = (1.0, 1.5)
YEARS = range(2022, 2027)
OUT_DIR = ROOT / "data" / "backtests"
RAW_DIR = ROOT / "data" / "raw"


def _f(x: float, fmt: str) -> str:
    if math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return "inf"
    return format(x, fmt)


def _row(label: str, m: Metrics) -> str:
    return (
        f"{label:<38} {m.trades:>6} {_f(m.win_rate, '.1f'):>7} {_f(m.profit_factor, '.2f'):>6} "
        f"{_f(m.avg_r, '+.3f'):>7} {_f(m.total_return_pct, '+.2f'):>9} "
        f"{_f(m.max_dd_pct, '.2f'):>7} {_f(m.sharpe, '+.2f'):>7} {m.demotions:>9}"
    )


HEADER = (
    f"{'Config':<38} {'Trades':>6} {'Win%':>7} {'PF':>6} {'AvgR':>7} {'Return%':>9} "
    f"{'MaxDD%':>7} {'Sharpe':>7} {'Demotions':>9}"
)


def _print_validation(rep: ValidationReport) -> None:
    print(
        f"  {rep.symbol}: rows {rep.rows_out:,} (raw {rep.rows_in:,}) | "
        f"{rep.first_bar} -> {rep.last_bar}\n"
        f"    median spread {rep.median_spread:g} ({rep.median_spread_pips:.2f} pips), "
        f"p95 {rep.p95_spread:g} | crossed clamped {rep.crossed_bars_clamped} | "
        f"OHLC repaired {rep.ohlc_repaired} | duplicates {rep.duplicates_dropped} | "
        f"non-monotonic {rep.non_monotonic_fixed} | weekend {rep.weekend_dropped} | "
        f"empty/flat {rep.empty_flat_dropped} | NaN/<=0 {rep.nan_dropped} | "
        f"unmatched bid/ask {rep.unmatched_side_dropped}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(STRATEGIES))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("dukascopy").setLevel(logging.WARNING)

    print(f"=== Data validation (Dukascopy M15 Bid+Ask, {DEFAULT_START:%Y-%m-%d} .. "
          f"{DEFAULT_END:%Y-%m-%d} excl.) ===")
    results: dict[str, list[BacktestResult]] = {}
    paper: dict[str, list[BacktestResult]] = {}
    for symbol in args.symbols:
        bars, report = download_symbol(symbol, DEFAULT_START, DEFAULT_END, raw_dir=RAW_DIR)
        _print_validation(report)
        strategy = STRATEGIES[symbol]
        frame = strategy.compute(bars)
        results[symbol] = []
        paper[symbol] = []
        for mode in MODES:
            for mult in SPREADS:
                for restart, bucket in ((False, results), (True, paper)):
                    cfg = BacktestConfig(
                        symbol=symbol,
                        exit_mode=mode,
                        spread_multiplier=mult,
                        paper_restart_on_demotion=restart,
                    )
                    res = run_backtest(bars, strategy, cfg, strategy_frame=frame)
                    res.export(OUT_DIR / ("paper_continuation" if restart else "live_gated"))
                    bucket[symbol].append(res)

    title = "5-year baseline ($10,000 STANDARD ECN, $7/lot RT, meta_prob=0.80, 1% base risk)"
    for name, table in (
        ("A. LIVE-GATED (8% DRAWDOWN_HALT is terminal)", results),
        ("B. PAPER-CONTINUATION (restart at $10k after each demotion; % of fixed $10k)", paper),
    ):
        print(f"\n=== {title} ===\n--- {name} ---")
        print(HEADER)
        print("-" * len(HEADER))
        for symbol, runs in table.items():
            for res in runs:
                c = res.config
                label = f"{symbol} {c.exit_mode.value} {c.spread_multiplier:g}x"
                halted = (
                    f"  (halted {res.demotion_times[0]:%Y-%m-%d})"
                    if res.demotion_times and not c.paper_restart_on_demotion
                    else ""
                )
                print(_row(label, compute_metrics(res)) + halted)
    print("\nCandidates / firewall outcomes (paper-continuation runs):")
    for symbol, runs in paper.items():
        for res in runs:
            c = res.config
            outcomes = ", ".join(f"{k}={v}" for k, v in sorted(res.rejections.items()))
            print(f"  {symbol} {c.exit_mode.value} {c.spread_multiplier:g}x: "
                  f"{res.candidates} candidates | {outcomes}")
            reasons: dict[str, int] = {}
            for t in res.trades:
                reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
            print(f"      exits: {', '.join(f'{k}={v}' for k, v in sorted(reasons.items()))}")

    print("\n=== Year-by-year, PAPER-CONTINUATION (trades by exit year; Return% / MaxDD% = "
          "P&L vs. fixed $10,000 capital) ===")
    for symbol, runs in paper.items():
        for res in runs:
            c = res.config
            print(f"\n{symbol} {c.exit_mode.value} {c.spread_multiplier:g}x")
            print(HEADER)
            for year, m in yearly_metrics(res, YEARS).items():
                print(_row(f"  {year}", m))
    print(f"\nTrade logs written to {OUT_DIR.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
