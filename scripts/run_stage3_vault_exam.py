"""Stage 3 ONE-SHOT Vault exam: frozen gold_pullback + FULL_FIXED + LGBM_REG + RiskFirewall.

    .venv/bin/python scripts/run_stage3_vault_exam.py            # the exam (2025-01-01..2026-11-29)
    .venv/bin/python scripts/run_stage3_vault_exam.py --dry-run  # same pipeline on seen 2024 data

Integrity:

* Nothing is tuned here. The strategy (``GoldTrendPullback``), features, labels, splitter,
  ``LGBM_REG`` hyper-parameters, forward-only monotone Platt calibrator, payoff mapping, backtest
  engine and ``RiskFirewall`` are imported unchanged from the frozen Stage 3.1 commit.
* Only this script opts in to Vault data: ``load_bars_before(..., allow_vault_through_utc=...)``
  with an exclusive bound of 2026-11-30 00:00 UTC (bars through 2026-11-29).
* The frozen modules' ``assert_vault`` guards hard-fail on any 2025+ timestamp. For this exam
  only, they are swapped (inside a context manager, restored afterwards) for an exam fence that
  hard-fails on anything at/after the exam end - the guard logic is the same, only the bound moves.
* Expanding purged walk-forward: 8 quarterly folds 2025Q1..2026Q4 (last one ends 2026-11-29),
  training on every isolated label from 2022-01-01 with ``exit_time < test_start - 24h``.
* ``--dry-run`` runs the identical code on 2024Q1..2024Q4 with the Vault still locked (no opt-in)
  so the mechanics can be validated without seeing a single Vault number.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import src.ml.evaluator as evaluator_mod  # noqa: E402
import src.ml.meta_labeler as meta_mod  # noqa: E402
from src.backtest.engine import BacktestConfig, BacktestResult, ExitMode, run_backtest  # noqa: E402
from src.backtest.metrics import Metrics, compute_metrics, yearly_metrics  # noqa: E402
from src.data.resample import VAULT_START, load_bars_before, resample_bid_ask  # noqa: E402
from src.ml.evaluator import gated_frame, replay, threshold_diagnostics  # noqa: E402
from src.ml.features import PARTNER, build_features, feature_names  # noqa: E402
from src.ml.meta_labeler import (  # noqa: E402
    ModelKind,
    attach_features,
    calibration_report,
    label_candidates,
    run_folds,
    walk_forward_folds,
)
from src.ml.monte_carlo import MonteCarloResult, run_monte_carlo  # noqa: E402
from src.risk.firewall import AccountMode, RiskFirewall  # noqa: E402
from src.strategy.gold_trend_pullback import GoldTrendPullback  # noqa: E402

TRAIN_START: Final[pd.Timestamp] = pd.Timestamp("2022-01-01 00:00:00+00:00")
EMBARGO: Final[pd.Timedelta] = pd.Timedelta(hours=24)
SPREADS: Final[tuple[float, ...]] = (1.0, 1.5)
THRESHOLDS: Final[tuple[float, ...]] = (0.05, 0.10, 0.15, 0.24)
KIND: Final[ModelKind] = ModelKind.LGBM_REG
RAW_DIR: Final[Path] = ROOT / "data" / "raw"


@dataclass(frozen=True, slots=True)
class ExamWindow:
    label: str
    start: pd.Timestamp  # first OOS test fold start
    end: pd.Timestamp  # exclusive data / test end
    opt_in: bool
    out_dir: Path
    expected_folds: int
    years: range


EXAM: Final[ExamWindow] = ExamWindow(
    label="VAULT 2025-01-01 .. 2026-11-29",
    start=VAULT_START,
    end=pd.Timestamp("2026-11-30 00:00:00+00:00"),
    opt_in=True,
    out_dir=ROOT / "data" / "backtests" / "vault_2025_2026",
    expected_folds=8,
    years=range(2025, 2027),
)
DRY: Final[ExamWindow] = ExamWindow(
    label="DRY RUN (seen data) 2024-01-01 .. 2024-12-31",
    start=pd.Timestamp("2024-01-01 00:00:00+00:00"),
    end=VAULT_START,
    opt_in=False,
    out_dir=ROOT / "data" / "backtests" / "vault_dryrun_2024",
    expected_folds=4,
    years=range(2024, 2025),
)


# --------------------------------------------------------------------------------------------
# Exam fence (replaces the frozen modules' 2025 vault guard for this run only)
# --------------------------------------------------------------------------------------------
def _fence(end: pd.Timestamp) -> Callable[[pd.DataFrame | pd.Series, str], None]:
    cols = ("signal_time", "entry_time", "exit_time")

    def check(obj: pd.DataFrame | pd.Series, what: str) -> None:
        stamps: list[pd.DatetimeIndex] = []
        if isinstance(obj.index, pd.DatetimeIndex):
            stamps.append(obj.index)
        if isinstance(obj, pd.DataFrame):
            stamps += [pd.DatetimeIndex(obj[c].dropna()) for c in cols if c in obj.columns]
        for idx in stamps:
            if len(idx) and not idx.max() < end:
                raise AssertionError(f"EXAM FENCE BREACH in {what}: {idx.max()} >= {end}")

    return check


@contextmanager
def exam_fence(end: pd.Timestamp) -> Iterator[None]:
    modules = (meta_mod, evaluator_mod)
    saved = [getattr(mod, "assert_vault") for mod in modules]  # noqa: B009
    check = _fence(end)
    for mod in modules:
        setattr(mod, "assert_vault", check)  # noqa: B010
    try:
        yield
    finally:
        for mod, original in zip(modules, saved, strict=True):
            setattr(mod, "assert_vault", original)  # noqa: B010


# --------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------
def _f(x: float, fmt: str) -> str:
    if math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return "inf"
    return format(x, fmt)


REPLAY_HEAD: Final[str] = (
    f"{'Variant':<16} {'Spread':>6} {'Trades':>6} {'Win%':>6} {'PF':>5} {'AvgR':>7} "
    f"{'Return%':>8} {'MaxDD%':>7} {'Sharpe':>6} {'Halted':>10}"
)


def _row(variant: str, spread: str, m: Metrics, halted: str) -> str:
    return (
        f"{variant:<16} {spread:>6} {m.trades:>6} {_f(m.win_rate, '.1f'):>6} "
        f"{_f(m.profit_factor, '.2f'):>5} {_f(m.avg_r, '+.3f'):>7} "
        f"{_f(m.total_return_pct, '+.2f'):>8} {_f(m.max_dd_pct, '.2f'):>7} "
        f"{_f(m.sharpe, '+.2f'):>6} {halted:>10}"
    )


def _mc_row(label: str, mc: MonteCarloResult) -> str:
    return (
        f"{label:<40} {mc.n_trades:>6} {mc.p_profitable:>7.1f} {mc.p_halt:>7.1f} "
        f"{mc.median_return_pct:>+9.2f} {mc.p05_return_pct:>+9.2f} "
        f"{mc.median_max_dd_pct:>8.2f} {mc.p95_max_dd_pct:>8.2f}"
    )


def _halted(res: BacktestResult) -> str:
    return f"{res.demotion_times[0]:%Y-%m-%d}" if res.demotion_times else "-"


# --------------------------------------------------------------------------------------------
# Exam
# --------------------------------------------------------------------------------------------
def load_h1(symbol: str, win: ExamWindow) -> pd.DataFrame:
    m15 = load_bars_before(
        symbol, win.end, raw_dir=RAW_DIR, allow_vault_through_utc=win.end if win.opt_in else None
    )
    h1 = resample_bid_ask(m15)
    h1 = h1[h1.index < win.end]
    assert h1.index.max() < win.end, f"{symbol}: rows past the exam end"
    return h1


def run(win: ExamWindow) -> int:
    win.out_dir.mkdir(parents=True, exist_ok=True)
    strat = GoldTrendPullback()
    print(f"=== {win.label} | frozen gold_pullback (XAUUSD H1) + FULL_FIXED TP 2.5R / 24h + "
          f"{KIND.value} + RiskFirewall ===")
    h1 = {s: load_h1(s, win) for s in ("XAUUSD", "EURUSD")}
    for s, df in h1.items():
        oos = int(((df.index >= win.start) & (df.index < win.end)).sum())
        print(f"  {s} H1: {len(df):,} bars {df.index.min()} -> {df.index.max()} | "
              f"exam-window bars {oos:,}")

    with exam_fence(win.end):
        bars, partner = h1[strat.symbol], h1[PARTNER[strat.symbol]]
        frame = strat.compute(bars)
        feats = build_features(bars, partner, frame, strat.name)
        cands = attach_features(label_candidates(bars, strat, frame, start=TRAIN_START), feats)
        cols = feature_names(strat.name)
        folds = walk_forward_folds(cands, train_start=TRAIN_START, first_test=win.start,
                                   end=win.end)
        if len(folds) != win.expected_folds:
            raise AssertionError(f"expected {win.expected_folds} folds, got {len(folds)}")
        for fold in folds:  # zero label / exit overlap on every fold
            tr = cands.iloc[fold.train_idx]
            te = cands.iloc[fold.test_idx]
            limit = fold.test_start - EMBARGO
            assert tr["labeled"].all()
            assert (tr["exit_time"] < limit).all() and (tr["entry_time"] < limit).all(), fold.name
            assert (te["entry_time"] >= fold.test_start).all(), fold.name
            assert (te["entry_time"] < fold.test_end).all(), fold.name
            assert not set(fold.train_idx) & set(fold.test_idx), fold.name
        print("  folds: " + ", ".join(
            f"{f.name}[{f.test_start:%Y-%m-%d}..{f.test_end:%Y-%m-%d}) train={len(f.train_idx)} "
            f"purged={f.purged} test={len(f.test_idx)}" for f in folds))
        print("  purge audit: every fold train exit_time & entry_time < test_start - 24h "
              "(zero overlap) - OK")
        preds, _ = run_folds(cands, folds, cols, KIND, walk_forward=True)
        assert (preds["entry_time"] >= win.start).all()
        preds.to_parquet(win.out_dir / f"gold_pullback_{KIND.value}_oos_predictions.parquet")

        # ---- calibration + threshold diagnostic -------------------------------------------
        c = calibration_report(preds)
        print(f"\n=== OOS Calibration & Separation ({win.label}) ===")
        print(f"{'Model':<10} {'N':>4} {'BaseWin%':>8} {'ROC-AUC':>7} {'AUCraw':>6} "
              f"{'Brier':>7} {'Naive':>7} {'dBrier':>8} {'Bot3 Win%':>9} {'Bot3 AvgR':>9} "
              f"{'Top3 Win%':>9} {'Top3 AvgR':>9}")
        print(f"{KIND.value:<10} {c.n:>4} {c.base_rate * 100:>8.1f} {c.auc:>7.3f} "
              f"{c.auc_raw:>6.3f} {c.brier:>7.4f} {c.brier_naive:>7.4f} "
              f"{c.brier - c.brier_naive:>+8.4f} {c.bottom_win_rate:>9.1f} "
              f"{c.bottom_avg_r:>+9.3f} {c.top_win_rate:>9.1f} {c.top_avg_r:>+9.3f}")
        print(f"\n{'pred_er >=':<10} {'meta_eq':>7} {'Pass':>9} {'Win%':>6} {'AvgR':>7} "
              f"{'SumR':>7} {'PF(R)':>6}   (isolated OOS outcomes; live gate = 0.62)")
        lab = preds[preds["labeled"]]
        r_all = lab["net_r"].to_numpy(dtype=float)
        print(f"{'No filter':<10} {'-':>7} {len(r_all):>4}/{len(r_all):<4} "
              f"{(r_all > 0).mean() * 100:>6.1f} {r_all.mean():>+7.3f} {r_all.sum():>+7.1f}")
        for row in threshold_diagnostics(preds, THRESHOLDS):
            print(f"{row.threshold_er:>+10.2f} {row.meta_prob_equiv:>7.3f} "
                  f"{row.passed:>4}/{row.labeled:<4} {_f(row.win_rate, '.1f'):>6} "
                  f"{_f(row.avg_r, '+.3f'):>7} {row.sum_r:>+7.1f} "
                  f"{_f(row.profit_factor_r, '.2f'):>6}")

        # ---- live-gated replay -------------------------------------------------------------
        meta = pd.Series(preds["meta_prob_eq"].to_numpy(),
                         index=pd.DatetimeIndex(preds["signal_time"]))
        live: dict[tuple[str, float], BacktestResult] = {}
        paper: dict[tuple[str, float], tuple[BacktestResult, pd.DataFrame]] = {}
        frames: dict[str, pd.DataFrame] = {}
        for name, gate in (("Raw Unfiltered", None), (f"Frozen {KIND.value}", meta)):
            gf, missing = gated_frame(frame, gate, start=win.start, end=win.end)
            if missing:
                raise AssertionError(f"{name}: {missing} exam signals lack a prediction")
            frames[name] = gf
            for mult in SPREADS:
                live[(name, mult)] = replay(bars, strat, gf, spread_multiplier=mult,
                                            paper_restart=False)
                paper[(name, mult)] = (replay(bars, strat, gf, spread_multiplier=mult,
                                              paper_restart=True), gf)
        model_name = f"Frozen {KIND.value}"

    print(f"\n=== Live-Gated Replay ({win.label}; $10,000 STANDARD ECN, $7/lot, 8% halt "
          "terminal) ===")
    print(REPLAY_HEAD)
    print("-" * len(REPLAY_HEAD))
    metrics: dict[tuple[str, float], Metrics] = {}
    for (name, mult), res in live.items():
        metrics[(name, mult)] = compute_metrics(res)
        print(_row(name, f"{mult:g}x", metrics[(name, mult)], _halted(res)))
    for (name, mult), res in live.items():
        if mult == 1.0:
            print(f"  firewall {name} 1.0x: candidates={res.candidates} "
                  + " ".join(f"{k}={v}" for k, v in sorted(res.rejections.items())))
    print("\nYear-by-year (live-gated; trades bucketed by exit year; return vs prior year-end):")
    print(f"{'Year':<6} " + REPLAY_HEAD)
    for (name, mult), res in live.items():
        for year, ym in yearly_metrics(res, win.years).items():
            print(f"{year:<6} " + _row(name, f"{mult:g}x", ym, "-"))

    # ---- Monte Carlo ----------------------------------------------------------------------
    print("\n=== MAE-Aware 5,000-Run Block-Bootstrap Monte Carlo (block = 3, seed 42; "
          "paper-continuation exam trade sequence) ===")
    head = (f"{'Variant / spread / stress':<40} {'Trades':>6} {'P(Prof)':>7} {'P(Halt)':>7} "
            f"{'MedRet%':>9} {'P05Ret%':>9} {'MedDD%':>8} {'P95DD%':>8}")
    print(head)
    print("-" * len(head))
    fw = RiskFirewall()
    for (name, mult), (res, gf) in paper.items():
        tf = res.trade_frame()
        if tf.empty:
            print(f"{name + f' / {mult:g}x':<40} {0:>6}   (no trades)")
            continue
        r = tf["r_multiple"].to_numpy(dtype=float)
        if "meta_prob" in gf.columns:
            mp = gf["meta_prob"].reindex(pd.DatetimeIndex(tf["signal_time"]))
            scale = np.array([float(fw.confidence_scale(float(x))) for x in mp])
        else:
            scale = np.ones(len(r))
        for label, shift in (("Base 0.0R", 0.0), ("Degraded -0.15R", -0.15)):
            mc = run_monte_carlo(r, mae_r=tf["mae_r"].to_numpy(dtype=float), risk_scale=scale,
                                 stress_shift_r=shift, n_sims=5000, block_size=3, seed=42)
            print(_mc_row(f"{name} / {mult:g}x / {label}", mc))

    # ---- pre-registered scorecard ---------------------------------------------------------
    raw1, mod1, mod15 = (metrics[("Raw Unfiltered", 1.0)], metrics[(model_name, 1.0)],
                         metrics[(model_name, 1.5)])

    def ret_dd(m: Metrics) -> float:
        if m.max_dd_pct > 0:
            return m.total_return_pct / m.max_dd_pct
        return math.inf if m.total_return_pct > 0 else 0.0

    g1 = mod1.profit_factor >= 1.30 and mod15.profit_factor >= 1.15
    g2 = mod1.trades > 0 and (mod1.avg_r > raw1.avg_r or ret_dd(mod1) > ret_dd(raw1))
    g3 = all(
        not live[(model_name, mult)].demotion_times and metrics[(model_name, mult)].max_dd_pct < 8.0
        for mult in SPREADS
    )
    g4 = mod1.trades >= 15
    print(f"\n=== Pre-Registered 4-Gate Scorecard (Frozen {KIND.value}, $10,000 STANDARD ECN) ===")
    gates = [
        (f"Gate 1: PF >= 1.30 @1.0x AND PF >= 1.15 @1.5x  "
         f"[{_f(mod1.profit_factor, '.2f')} / {_f(mod15.profit_factor, '.2f')}]", g1),
        (f"Gate 2: beats Raw on AvgR and/or Return/MaxDD @1.0x  [AvgR "
         f"{_f(mod1.avg_r, '+.3f')} vs {_f(raw1.avg_r, '+.3f')}; Ret/DD {_f(ret_dd(mod1), '.2f')}"
         f" vs {_f(ret_dd(raw1), '.2f')}]", g2),
        (f"Gate 3: zero 8% halts, MaxDD < 8.0% @1.0x & 1.5x  "
         f"[{mod1.max_dd_pct:.2f}% / {mod15.max_dd_pct:.2f}%]", g3),
        (f"Gate 4: >= 15 executed trades  [{mod1.trades}]", g4),
    ]
    for text, ok in gates:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    print(f"  OVERALL: {'PASS' if all(ok for _, ok in gates) else 'FAIL'} "
          f"({sum(ok for _, ok in gates)}/4 gates)")

    # ---- small-capital compounding (informational) ----------------------------------------
    print("\n=== Small-Capital Compounding Check (informational; same frozen exam signals, 1.0x, "
          "live-gated) ===")
    head = (f"{'Account':<34} {'Trades':>6} {'Return%':>8} {'Final Balance':>22} {'MaxDD%':>7} "
            f"{'Halted':>10}")
    print(head)
    print("-" * len(head))
    gf = frames[model_name]
    window = bars.loc[gf.index]
    for label, mode, equity, unit in (
        ("$100 Cent (CENT, 10,000 USC)", AccountMode.CENT, 10_000.0, "USC"),
        ("$1,000 Standard (STANDARD)", AccountMode.STANDARD, 1_000.0, "USD"),
        ("$10,000 Standard (reference)", AccountMode.STANDARD, 10_000.0, "USD"),
    ):
        cfg = BacktestConfig(
            symbol=strat.symbol, exit_mode=ExitMode.FULL_FIXED, spread_multiplier=1.0,
            initial_equity=equity, commission_per_lot=7.0, account_mode=mode,
            paper_restart_on_demotion=False, bar_minutes=60, vertical_exit_minutes=1440,
            tp_r_multiple=2.5,
        )
        res = run_backtest(window, strat, cfg, strategy_frame=gf)
        m = compute_metrics(res)
        final = float(res.equity.iloc[-1])
        usd = final / 100.0 if unit == "USC" else final
        bal = f"{final:,.2f} {unit}" + (f" (${usd:,.2f})" if unit == "USC" else "")
        print(f"{label:<34} {m.trades:>6} {m.total_return_pct:>+8.2f} {bal:>22} "
              f"{m.max_dd_pct:>7.2f} {_halted(res):>10}")
        rej = {k: v for k, v in res.rejections.items() if k not in ("APPROVED",)}
        if rej:
            print("    firewall: " + " ".join(f"{k}={v}" for k, v in sorted(rej.items())))
    print(f"\nOOS predictions written to {win.out_dir.relative_to(ROOT)}/")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the identical pipeline on seen 2024 data (Vault stays locked)")
    args = ap.parse_args()
    return run(DRY if args.dry_run else EXAM)


if __name__ == "__main__":
    raise SystemExit(main())
