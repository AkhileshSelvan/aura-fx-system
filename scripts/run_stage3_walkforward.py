"""Stage 3: causal features -> purged walk-forward meta-labeler -> firewall-gated OOS replay ->
5,000-run block-bootstrap Monte Carlo. In-sample / walk-forward data ONLY (2022-2024).

    .venv/bin/python scripts/run_stage3_walkforward.py

THE VAULT RULE: 2025-2026 is sealed. M15 Parquet is read with a pushed-down row filter
``timestamp < 2025-01-01 00:00 UTC``; ``assert_vault`` re-checks every frame, feature matrix,
candidate set, fold, replay and equity curve.

* Strategies (Stage 2.1 positive-AvgR winners, ``FULL_FIXED``, TP 2.5R, 24 h vertical, $10,000
  STANDARD ECN, $7/lot RT): ``gold_pullback`` (XAUUSD H1), ``eur_asian`` (EURUSD H1).
* Labels: every raw signal 2022-2024 simulated in isolation (unthrottled), ``y = net_pnl > 0``.
* Walk-forward: train from 2022-01-01 (expanding), 8 quarterly OOS folds 2023Q1..2024Q4, purge
  ``exit_time >= test_start - 24h``. Diagnostic purged 5-fold time-block CV over 2022-2024.
* OOS replay: 2023-01-01 .. 2024-12-31 through ``RiskFirewall`` (live-gated, 1.0x / 1.5x).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Final

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.backtest.engine import BacktestResult  # noqa: E402
from src.backtest.metrics import Metrics, compute_metrics  # noqa: E402
from src.ml.evaluator import gated_frame, replay, threshold_diagnostics  # noqa: E402
from src.ml.features import (  # noqa: E402
    PARTNER,
    VAULT_CUTOFF,
    assert_vault,
    build_features,
    causality_violations,
    feature_names,
    load_in_sample_h1,
)
from src.ml.meta_labeler import (  # noqa: E402
    CalibrationStats,
    FoldInfo,
    ModelKind,
    attach_features,
    calibration_report,
    label_candidates,
    purged_kfold,
    run_folds,
    walk_forward_folds,
)
from src.ml.monte_carlo import MonteCarloResult, run_monte_carlo  # noqa: E402
from src.risk.firewall import RiskFirewall  # noqa: E402
from src.strategy.base import CausalStrategy  # noqa: E402
from src.strategy.eurusd_asian_breakout import EurusdAsianBreakout  # noqa: E402
from src.strategy.gold_trend_pullback import GoldTrendPullback  # noqa: E402

IS_START: Final[pd.Timestamp] = pd.Timestamp("2022-01-01 00:00:00+00:00")
OOS_START: Final[pd.Timestamp] = pd.Timestamp("2023-01-01 00:00:00+00:00")
PAIRS: Final[tuple[tuple[str, CausalStrategy], ...]] = (
    ("gold_pullback", GoldTrendPullback()),
    ("eur_asian", EurusdAsianBreakout()),
)
SPREADS: Final[tuple[float, ...]] = (1.0, 1.5)
THRESHOLDS: Final[tuple[float, ...]] = (0.05, 0.10, 0.15, 0.24)
RAW_DIR: Final[Path] = ROOT / "data" / "raw"
OUT_DIR: Final[Path] = ROOT / "data" / "backtests" / "stage3"


def _f(x: float, fmt: str) -> str:
    if math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return "inf"
    return format(x, fmt)


def _mc_row(label: str, mc: MonteCarloResult) -> str:
    return (
        f"{label:<44} {mc.n_trades:>6} {mc.p_profitable:>7.1f} {mc.p_halt:>7.1f} "
        f"{mc.median_return_pct:>+9.2f} {mc.p05_return_pct:>+9.2f} "
        f"{mc.median_max_dd_pct:>8.2f} {mc.p95_max_dd_pct:>8.2f}"
    )


def _replay_row(pair: str, variant: str, spread: float, m: Metrics, res: BacktestResult) -> str:
    halted = f"{res.demotion_times[0]:%Y-%m-%d}" if res.demotion_times else "-"
    return (
        f"{pair:<14} {variant:<14} {spread:>5g}x {m.trades:>6} {_f(m.win_rate, '.1f'):>6} "
        f"{_f(m.profit_factor, '.2f'):>5} {_f(m.avg_r, '+.3f'):>7} "
        f"{_f(m.total_return_pct, '+.2f'):>8} {_f(m.max_dd_pct, '.2f'):>7} "
        f"{_f(m.sharpe, '+.2f'):>6} {halted:>10}"
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== VAULT: data strictly < 2025-01-01 00:00 UTC (2025-2026 sealed, never loaded) ===")
    h1 = {s: load_in_sample_h1(s, RAW_DIR) for s in ("XAUUSD", "EURUSD")}
    for s, df in h1.items():
        print(f"  {s} H1: {len(df):,} rows {df.index.min()} -> {df.index.max()}")

    calib: dict[tuple[str, ModelKind], CalibrationStats] = {}
    cv_auc: dict[tuple[str, ModelKind], float] = {}
    preds: dict[tuple[str, ModelKind], pd.DataFrame] = {}
    infos: dict[tuple[str, ModelKind], list[FoldInfo]] = {}
    frames: dict[str, pd.DataFrame] = {}
    cand_sets: dict[str, pd.DataFrame] = {}

    for pair, strat in PAIRS:
        bars, partner = h1[strat.symbol], h1[PARTNER[strat.symbol]]
        frame = strat.compute(bars)
        frames[pair] = frame
        feats = build_features(bars, partner, frame, strat.name)
        assert_vault(feats, f"{pair} features")

        def fn(b: pd.DataFrame, p: pd.DataFrame, s: CausalStrategy = strat) -> pd.DataFrame:
            return build_features(b, p, s.compute(b), s.name)

        cuts = [pd.Timestamp(t, tz="UTC") for t in ("2022-06-15 09:00", "2023-09-20 13:00",
                                                       "2024-11-05 08:00")]
        problems = causality_violations(fn, bars, partner, cuts)
        if problems:
            raise AssertionError(f"{pair}: causality violated: {problems[:5]}")

        cands = label_candidates(bars, strat, frame, start=IS_START)
        cands = attach_features(cands, feats)
        cand_sets[pair] = cands
        cols = feature_names(strat.name)
        print(
            f"  {pair}: {len(cands)} raw candidates 2022-2024, {int(cands['labeled'].sum())} "
            f"labelled (isolated, unthrottled), "
            f"win rate {cands.loc[cands['labeled'], 'y'].mean():.3f}, "
            f"mean net R {cands['net_r'].mean():+.3f} | {len(cols)} features | causality OK "
            f"({len(cuts)} cuts, both symbols mutated)"
        )
        wf = walk_forward_folds(cands, train_start=IS_START, first_test=OOS_START, end=VAULT_CUTOFF)
        cv = purged_kfold(cands, n_splits=5, start=IS_START, end=VAULT_CUTOFF)
        for fold in wf:  # purge audit on the actual folds
            tr = cands.iloc[fold.train_idx]
            limit = fold.test_start - pd.Timedelta(hours=24)
            assert (pd.DatetimeIndex(tr["exit_time"]) < limit).all(), fold.name
            assert (pd.DatetimeIndex(tr["entry_time"]) < limit).all(), fold.name
            assert_vault(tr, f"{pair} {fold.name} train")
            assert_vault(cands.iloc[fold.test_idx], f"{pair} {fold.name} test")
        for kind in ModelKind:
            p, fi = run_folds(cands, wf, cols, kind, walk_forward=True)
            assert (pd.DatetimeIndex(p["entry_time"]) >= OOS_START).all()
            preds[(pair, kind)] = p
            infos[(pair, kind)] = fi
            calib[(pair, kind)] = calibration_report(p)
            p.to_parquet(OUT_DIR / f"{pair}_{kind.value}_wf_oos.parquet")
            oof, _ = run_folds(cands, cv, cols, kind, walk_forward=False)
            lab = oof[oof["labeled"]]
            cv_auc[(pair, kind)] = float(roc_auc_score(lab["y"], lab["p_win"]))

    print("\n=== OOS Calibration & Signal Separation (2023-2024 walk-forward, 8 quarterly folds; "
          "isolated candidate labels) ===")
    head = (f"{'Pair':<14} {'Model':<10} {'N':>4} {'ROC-AUC':>7} {'AUCraw':>6} {'Brier':>7} "
            f"{'Naive':>7} {'dBrier':>8} {'Bot3 Win%':>9} {'Bot3 AvgR':>9} {'Top3 Win%':>9} "
            f"{'Top3 AvgR':>9} {'5F-CV AUC':>9}")
    print(head)
    print("-" * len(head))
    for pair, _ in PAIRS:
        for kind in ModelKind:
            c = calib[(pair, kind)]
            print(
                f"{pair:<14} {kind.value:<10} {c.n:>4} {c.auc:>7.3f} {c.auc_raw:>6.3f} "
                f"{c.brier:>7.4f} {c.brier_naive:>7.4f} {c.brier - c.brier_naive:>+8.4f} "
                f"{c.bottom_win_rate:>9.1f} {c.bottom_avg_r:>+9.3f} {c.top_win_rate:>9.1f} "
                f"{c.top_avg_r:>+9.3f} {cv_auc[(pair, kind)]:>9.3f}"
            )

    print("\n=== Firewall-Gated OOS Replay 2023-01-01 .. 2024-12-31 (LIVE-GATED: 8% halt terminal; "
          "$10,000 STANDARD ECN, $7/lot, FULL_FIXED TP 2.5R, 24h vertical) ===")
    head = (f"{'Pair':<14} {'Variant':<14} {'Spread':>6} {'Trades':>6} {'Win%':>6} {'PF':>5} "
            f"{'AvgR':>7} {'Return%':>8} {'MaxDD%':>7} {'Sharpe':>6} {'Halted':>10}")
    print(head)
    print("-" * len(head))
    paper: dict[tuple[str, str, float], tuple[BacktestResult, pd.DataFrame]] = {}
    gate_stats: list[str] = []
    for pair, strat in PAIRS:
        bars = h1[strat.symbol]
        variants: list[tuple[str, pd.Series | None]] = [("Raw Unfiltered", None)]
        for kind in (ModelKind.LOGREG_L2, ModelKind.LGBM_REG):
            p = preds[(pair, kind)]
            variants.append((kind.value, pd.Series(
                p["meta_prob_eq"].to_numpy(), index=pd.DatetimeIndex(p["signal_time"]))))
        for name, meta in variants:
            frame, missing = gated_frame(frames[pair], meta, start=OOS_START, end=VAULT_CUTOFF)
            if missing:
                raise AssertionError(f"{pair} {name}: {missing} OOS signals lack a prediction")
            for mult in SPREADS:
                res = replay(bars, strat, frame, spread_multiplier=mult, paper_restart=False)
                print(_replay_row(pair, name, mult, compute_metrics(res), res))
                paper[(pair, name, mult)] = (
                    replay(bars, strat, frame, spread_multiplier=mult, paper_restart=True),
                    frame,
                )
                if mult == 1.0:
                    rej = res.rejections
                    gate_stats.append(
                        f"  {pair:<14} {name:<14} candidates={res.candidates} "
                        f"approved={rej.get('APPROVED', 0)} "
                        f"below_floor={rej.get('META_PROB_BELOW_FLOOR', 0)} "
                        + " ".join(f"{k}={v}" for k, v in sorted(rej.items())
                                   if k not in ("APPROVED", "META_PROB_BELOW_FLOOR"))
                    )
    print("Firewall outcomes (1.0x, live-gated):")
    print("\n".join(gate_stats))

    print("\n=== Threshold Diagnostic (same OOS predictions; isolated candidate outcomes, no "
          "firewall/overlap rules; live gate stays at 0.62 = +0.24R) ===")
    head = (f"{'Pair':<14} {'Model':<10} {'pred_er>=':>9} {'meta_eq':>7} {'Pass':>9} "
            f"{'Win%':>6} {'AvgR':>7} {'SumR':>7} {'PF(R)':>6}")
    print(head)
    print("-" * len(head))
    for pair, _ in PAIRS:
        lab_all = cand_sets[pair]
        oos_all = lab_all[(lab_all["labeled"]) & (lab_all["entry_time"] >= OOS_START)]
        r_all = oos_all["net_r"].to_numpy(dtype=float)
        print(f"{pair:<14} {'(none)':<10} {'-':>9} {'-':>7} {len(r_all):>4}/{len(r_all):<4} "
              f"{(r_all > 0).mean() * 100:>6.1f} {r_all.mean():>+7.3f} {r_all.sum():>+7.1f} "
              f"{'':>6}")
        for kind in ModelKind:
            for row in threshold_diagnostics(preds[(pair, kind)], THRESHOLDS):
                print(
                    f"{pair:<14} {kind.value:<10} {row.threshold_er:>+9.2f} "
                    f"{row.meta_prob_equiv:>7.3f} {row.passed:>4}/{row.labeled:<4} "
                    f"{_f(row.win_rate, '.1f'):>6} {_f(row.avg_r, '+.3f'):>7} "
                    f"{row.sum_r:>+7.1f} {_f(row.profit_factor_r, '.2f'):>6}"
                )

    print("\n=== 5,000-Run MAE-Aware Block-Bootstrap Monte Carlo (block = 3 trades, seed 42, "
          "$10,000, 1% base risk x confidence scale x 3/5/8% DD tiers, 8% = halt) ===")
    print("Input: OOS 2023-2024 firewall-gated PAPER-CONTINUATION trade sequence (net R incl. "
          "commission + observed mae_r open-trade trough); best model per pair = higher pooled "
          "OOS ROC-AUC. Stress: Base 0.0R and Degraded -0.15R per trade.")
    head = (f"{'Pair / variant / spread / stress':<44} {'Trades':>6} {'P(Prof)':>7} {'P(Halt)':>7} "
            f"{'MedRet%':>9} {'P05Ret%':>9} {'MedDD%':>8} {'P95DD%':>8}")
    print(head)
    print("-" * len(head))
    fw = RiskFirewall()
    for pair, _ in PAIRS:
        best = max(ModelKind, key=lambda k: calib[(pair, k)].auc)
        for name in ("Raw Unfiltered", best.value):
            for mult in SPREADS:
                res, frame = paper[(pair, name, mult)]
                tf = res.trade_frame()
                if tf.empty:
                    print(f"{pair + ' / ' + name + f' / {mult:g}x':<44} {0:>6}   (no trades)")
                    continue
                r = tf["r_multiple"].to_numpy(dtype=float)
                if "meta_prob" in frame.columns:
                    meta = frame["meta_prob"].reindex(pd.DatetimeIndex(tf["signal_time"]))
                    scale = np.array([float(fw.confidence_scale(float(m))) for m in meta])
                else:
                    scale = np.ones(len(r))
                mae = tf["mae_r"].to_numpy(dtype=float)
                for label, shift in (("Base 0.0R", 0.0), ("Degraded -0.15R", -0.15)):
                    mc = run_monte_carlo(r, mae_r=mae, risk_scale=scale, stress_shift_r=shift,
                                         n_sims=5000, block_size=3, seed=42)
                    print(_mc_row(f"{pair} / {name} / {mult:g}x / {label}", mc))

    print("\n=== Top-5 LGBM_REG feature importances (mean gain share over the 8 WF folds) ===")
    for pair, _ in PAIRS:
        imp = pd.DataFrame([fi.importance for fi in infos[(pair, ModelKind.LGBM_REG)]]).mean()
        top = imp.sort_values(ascending=False).head(5)
        print(f"  {pair}: " + ", ".join(f"{k} {v * 100:.1f}%" for k, v in top.items()))
        fold_txt = ", ".join(
            f"{fi.fold}: n={fi.n_train} purged={fi.purged} W={fi.avg_win_r:.2f}R "
            f"L={fi.avg_loss_r:.2f}R platt_a={fi.platt.a:.2f}"
            for fi in infos[(pair, ModelKind.LGBM_REG)]
        )
        print(f"    folds: {fold_txt}")
    print(f"\nOOS predictions written to {OUT_DIR.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
