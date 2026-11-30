"""Stage 3: causal features, purged walk-forward meta-labeler, OOS gating, Monte Carlo.

Fast and deterministic: synthetic bars only - no cached Parquet is read, so no 2025-2026 row
can ever be touched here.
"""

from __future__ import annotations

import itertools
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import BacktestConfig, ExitMode, run_backtest
from src.data.resample import VAULT_START, load_bars_before
from src.ml.evaluator import gated_frame, threshold_diagnostics
from src.ml.features import (
    VAULT_CUTOFF,
    assert_vault,
    build_features,
    causality_violations,
    feature_names,
)
from src.ml.meta_labeler import (
    EMBARGO,
    ModelKind,
    PlattCalibrator,
    attach_features,
    expected_r,
    fit_predict_fold,
    forward_inner_splits,
    label_candidates,
    meta_prob_eq,
    payoff_stats,
    purged_kfold,
    walk_forward_folds,
)
from src.ml.monte_carlo import run_monte_carlo
from src.risk.firewall import RiskFirewall
from src.strategy.base import CausalStrategy
from src.strategy.eurusd_asian_breakout import EurusdAsianBreakout
from src.strategy.gold_trend_pullback import GoldTrendPullback

UTC = "UTC"


# --------------------------------------------------------------------------------------------
# Synthetic data
# --------------------------------------------------------------------------------------------
def _h1(start: str, n: int, price: float, vol: float, spread: float, decimals: int,
        seed: int) -> pd.DataFrame:
    """Random-walk H1 Bid/Ask bars on weekdays only (valid OHLC, ask = bid + spread)."""
    idx = pd.date_range(start, periods=int(n * 1.5), freq="1h", tz=UTC, name="timestamp")
    idx = idx[idx.day_of_week < 5][:n]
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    open_ = np.concatenate([[price], close[:-1]])
    wiggle = np.abs(rng.normal(0.0, vol, (n, 2))) * close[:, None]
    high = np.maximum(open_, close) + wiggle[:, 0]
    low = np.minimum(open_, close) - wiggle[:, 1]
    df = pd.DataFrame(index=idx)
    for p, v in (("open", open_), ("high", high), ("low", low), ("close", close)):
        df[f"bid_{p}"] = np.round(v, decimals)
        df[f"ask_{p}"] = np.round(v + spread, decimals)
    df["volume"] = 1.0
    df["spread"] = np.round(df["ask_close"] - df["bid_close"], decimals)
    return df


@pytest.fixture(scope="module")
def gold() -> pd.DataFrame:
    return _h1("2022-01-03", 900, 1800.0, 0.0025, 0.3, 3, seed=1)


@pytest.fixture(scope="module")
def eur() -> pd.DataFrame:
    return _h1("2022-01-03", 900, 1.10, 0.0012, 0.00008, 5, seed=2)


def _cands(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Labelled candidates from ``(entry, exit, net_r)`` rows plus one feature column."""
    entry = pd.to_datetime([r[0] for r in rows], utc=True, format="mixed")
    exit_ = pd.to_datetime([r[1] for r in rows], utc=True, format="mixed")
    r = np.array([x[2] for x in rows], dtype=float)
    return pd.DataFrame(
        {
            "signal_time": entry - pd.Timedelta(hours=1),
            "entry_time": entry,
            "exit_time": exit_,
            "direction": 1,
            "net_r": r,
            "net_pnl": r * 100.0,
            "y": (r > 0).astype(np.int64),
            "labeled": True,
            "outcome": "TEST",
            "f0": np.linspace(0.0, 1.0, len(rows)),
        }
    )


# --------------------------------------------------------------------------------------------
# 1. Feature causality (both symbols mutated)
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["gold", "eur"])
def test_features_are_causal_under_future_mutation_of_both_symbols(
    which: str, gold: pd.DataFrame, eur: pd.DataFrame
) -> None:
    strat: CausalStrategy = GoldTrendPullback() if which == "gold" else EurusdAsianBreakout()
    own, partner = (gold, eur) if which == "gold" else (eur, gold)

    def fn(b: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
        return build_features(b, p, strat.compute(b), strat.name)

    feats = fn(own, partner)
    assert tuple(feats.columns) == feature_names(strat.name)
    assert 12 <= len(feats.columns) <= 15
    late = feats.iloc[400:]
    ctx = feature_names(strat.name)[1]  # strategy context: NaN outside its own session logic
    assert late.drop(columns=["xusd_partner_ret24", "xusd_partner_ret120", ctx]).notna().all().all()
    sig = late[late["direction"] != 0]
    assert len(sig) > 0 and sig[ctx].notna().all()
    cuts = [own.index[k] for k in (250, 500, 777)]
    assert causality_violations(fn, own, partner, cuts) == []


def test_causality_checker_catches_a_leaky_feature(gold: pd.DataFrame, eur: pd.DataFrame) -> None:
    def leaky(b: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=b.index)
        out["centred_mean"] = b["bid_close"].rolling(5, center=True).mean()  # peeks 2 bars
        out["partner_next"] = p["bid_close"].shift(-1).reindex(b.index)  # peeks partner
        return out

    problems = causality_violations(leaky, gold, eur, [gold.index[300]])
    assert any("centred_mean" in s for s in problems)
    assert any("partner_next" in s for s in problems)


def test_partner_alignment_never_uses_partner_bars_after_t(
    gold: pd.DataFrame, eur: pd.DataFrame
) -> None:
    strat = GoldTrendPullback()
    frame = strat.compute(gold)
    frame = frame.assign(signal=np.int8(1))  # direction +1 everywhere => raw partner returns
    feats = build_features(gold, eur, frame, strat.name)
    mid = (eur["bid_close"] + eur["ask_close"]) / 2.0
    expected = pd.Series(np.log(mid / mid.shift(24)), index=eur.index).reindex(gold.index)
    common = feats.index.intersection(eur.index)[200:]
    np.testing.assert_allclose(
        feats.loc[common, "xusd_partner_ret24"], expected.loc[common], rtol=0, atol=1e-12
    )


def test_attach_features_rejects_direction_mismatch(gold: pd.DataFrame, eur: pd.DataFrame) -> None:
    strat = GoldTrendPullback()
    sig = np.zeros(len(gold), dtype=np.int8)
    sig[500] = 1
    frame = strat.compute(gold).assign(signal=sig)
    feats = build_features(gold, eur, frame, strat.name)
    cands = _cands([(str(gold.index[501]), str(gold.index[505]), 1.0)])
    cands["signal_time"] = [gold.index[500]]
    ok = attach_features(cands, feats)
    assert ok.loc[0, "direction"] == 1.0
    with pytest.raises(AssertionError, match="direction"):
        attach_features(cands.assign(direction=-1), feats)


# --------------------------------------------------------------------------------------------
# 2. Purge & embargo
# --------------------------------------------------------------------------------------------
def test_walk_forward_purge_leaves_zero_overlap_with_test_start_minus_24h() -> None:
    rows = []
    t = pd.Timestamp("2022-01-03 08:00", tz=UTC)
    rng = np.random.default_rng(3)
    while t < pd.Timestamp("2024-12-20", tz=UTC):
        hold = pd.Timedelta(hours=int(rng.integers(1, 30)))
        rows.append((str(t), str(t + hold), float(rng.normal())))
        t += pd.Timedelta(hours=int(rng.integers(5, 40)))
    # Boundary probes around 2023-04-01 (test start) - 24h = 2023-03-31 00:00.
    rows += [
        ("2023-03-30 10:00", "2023-03-30 23:59", 1.0),  # exits 1 min before the embargo: kept
        ("2023-03-30 10:00", "2023-03-31 00:00", 1.0),  # exits exactly at the limit: purged
        ("2023-03-31 05:00", "2023-03-31 09:00", 1.0),  # wholly inside the embargo: purged
        ("2023-03-31 20:00", "2023-04-01 03:00", 1.0),  # straddles test start: purged
    ]
    cands = _cands(sorted(rows))
    folds = walk_forward_folds(
        cands,
        train_start=pd.Timestamp("2022-01-01", tz=UTC),
        first_test=pd.Timestamp("2023-01-01", tz=UTC),
        end=VAULT_CUTOFF,
    )
    assert [f.name for f in folds] == [
        "2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4"
    ]
    for prev, nxt in itertools.pairwise(folds):
        assert prev.test_end == nxt.test_start  # 8 contiguous, non-overlapping OOS quarters
    for fold in folds:
        limit = fold.test_start - pd.Timedelta(hours=24)
        train = cands.iloc[fold.train_idx]
        test = cands.iloc[fold.test_idx]
        assert (train["exit_time"] < limit).all()
        assert (train["entry_time"] < limit).all()
        assert (test["entry_time"] >= fold.test_start).all()
        assert (test["entry_time"] < fold.test_end).all()
        assert not set(fold.train_idx) & set(fold.test_idx)
    q2 = next(f for f in folds if f.name == "2023Q2")
    kept = cands.iloc[q2.train_idx]
    assert (kept["exit_time"] == pd.Timestamp("2023-03-30 23:59", tz=UTC)).any()
    for bad in ("2023-03-31 00:00", "2023-03-31 09:00", "2023-04-01 03:00"):
        assert not (kept["exit_time"] == pd.Timestamp(bad, tz=UTC)).any()
    assert q2.purged >= 3


def test_purged_kfold_embargoes_both_boundaries() -> None:
    rows = []
    t = pd.Timestamp("2022-01-03 08:00", tz=UTC)
    while t < pd.Timestamp("2024-12-28", tz=UTC):
        rows.append((str(t), str(t + pd.Timedelta(hours=20)), 1.0 if t.day % 3 else -1.0))
        t += pd.Timedelta(hours=11)
    cands = _cands(rows)
    folds = purged_kfold(cands, n_splits=5, start=pd.Timestamp("2022-01-01", tz=UTC),
                         end=VAULT_CUTOFF)
    assert len(folds) == 5
    covered = np.concatenate([f.test_idx for f in folds])
    assert sorted(covered) == list(range(len(cands)))  # every row is OOF exactly once
    for f in folds:
        test = cands.iloc[f.test_idx]
        lo = f.test_start - EMBARGO
        hi = max(f.test_end, test["exit_time"].max()) + EMBARGO
        train = cands.iloc[f.train_idx]
        overlaps = (train["exit_time"] >= lo) & (train["entry_time"] < hi)
        assert not overlaps.any()
        assert f.purged > 0


# --------------------------------------------------------------------------------------------
# 3. In-fold stats and meta_prob_eq mapping
# --------------------------------------------------------------------------------------------
def test_meta_prob_eq_mapping_and_firewall_interplay() -> None:
    p = np.linspace(0.0, 1.0, 11)
    np.testing.assert_allclose(meta_prob_eq(expected_r(p, 1.0, 1.0)), p, rtol=0, atol=1e-15)
    assert float(meta_prob_eq(0.24)) == pytest.approx(0.62, abs=1e-15)
    assert float(meta_prob_eq(0.60)) == pytest.approx(0.80, abs=1e-15)
    assert float(meta_prob_eq(5.0)) == 1.0 and float(meta_prob_eq(-5.0)) == 0.0
    fw = RiskFirewall()
    assert fw.confidence_scale(float(meta_prob_eq(0.24))) == Decimal("0.6")
    assert fw.confidence_scale(float(meta_prob_eq(0.60))) == Decimal("1.0")
    assert fw.confidence_scale(float(meta_prob_eq(0.2399))) == Decimal(0)  # below the floor
    # 2.5R-style payoff: breakeven p is avg_loss / (avg_win + avg_loss).
    assert float(expected_r(1.0 / 3.5, 2.5, 1.0)) == pytest.approx(0.0, abs=1e-15)


def test_payoff_stats() -> None:
    r = np.array([2.4, -1.0, -1.1, 0.5, -0.2])
    y = (r > 0).astype(np.int64)
    win, loss = payoff_stats(r, y)
    assert win == pytest.approx(1.45) and loss == pytest.approx((1.0 + 1.1 + 0.2) / 3)


@pytest.mark.parametrize("kind", list(ModelKind))
def test_fold_stats_and_predictions_never_see_test_labels(kind: ModelKind) -> None:
    rng = np.random.default_rng(11)
    n = 240
    entry = pd.date_range("2022-01-03 08:00", periods=n, freq="31h", tz=UTC)
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + rng.normal(scale=1.0, size=n) > 0.3).astype(np.int64)
    r = np.where(y == 1, rng.uniform(0.2, 2.5, n), -rng.uniform(0.9, 1.1, n))
    cands = pd.DataFrame(
        {"signal_time": entry - pd.Timedelta(hours=1), "entry_time": entry,
         "exit_time": entry + pd.Timedelta(hours=10), "direction": 1, "net_r": r,
         "net_pnl": r, "y": y, "labeled": True, "outcome": "T",
         "a": x[:, 0], "b": x[:, 1], "c": x[:, 2]}
    )
    test_start = pd.Timestamp(entry[180])
    train = cands[cands["exit_time"] < test_start - EMBARGO]
    test = cands[cands["entry_time"] >= test_start]
    preds, info = fit_predict_fold(train, test, ["a", "b", "c"], kind, test_start=test_start)
    exp_win = float(train.loc[train["y"] == 1, "net_r"].mean())
    exp_loss = float(train.loc[train["y"] == 0, "net_r"].abs().mean())
    assert info.avg_win_r == pytest.approx(exp_win) and info.avg_loss_r == pytest.approx(exp_loss)
    assert info.base_rate == pytest.approx(float(train["y"].mean()))
    np.testing.assert_allclose(
        preds["pred_er"], preds["p_win"] * exp_win - (1 - preds["p_win"]) * exp_loss
    )
    np.testing.assert_allclose(preds["meta_prob_eq"], (1 + preds["pred_er"].clip(-1, 1)) / 2)

    # Poison every test-fold label / outcome: nothing fitted may change.
    poisoned = test.assign(y=1 - test["y"], net_r=test["net_r"] * 50.0 + 7.0,
                           net_pnl=-test["net_pnl"])
    preds2, info2 = fit_predict_fold(train, poisoned, ["a", "b", "c"], kind,
                                     test_start=test_start)
    pd.testing.assert_frame_equal(preds, preds2)
    assert (info.avg_win_r, info.avg_loss_r, info.platt) == (
        info2.avg_win_r, info2.avg_loss_r, info2.platt
    )
    # Deterministic (seed 42) refit.
    preds3, _ = fit_predict_fold(train, test, ["a", "b", "c"], kind, test_start=test_start)
    pd.testing.assert_frame_equal(preds, preds3)

    leaky = cands[cands["entry_time"] < test_start]  # includes the embargo window
    with pytest.raises(AssertionError, match="overlaps"):
        fit_predict_fold(leaky, test, ["a", "b", "c"], kind, test_start=test_start)


def _rolling_cands(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    t = pd.Timestamp("2022-01-03 08:00", tz=UTC)
    while t < pd.Timestamp("2024-12-20", tz=UTC):
        hold = pd.Timedelta(hours=int(rng.integers(1, 40)))
        rows.append((str(t), str(t + hold), float(rng.normal())))
        t += pd.Timedelta(hours=int(rng.integers(3, 30)))
    cands = _cands(rows)
    cands["f0"] = rng.normal(size=len(cands))
    return cands


def test_forward_inner_calibration_never_trains_on_future_blocks() -> None:
    cands = _rolling_cands(21)
    folds = walk_forward_folds(
        cands,
        train_start=pd.Timestamp("2022-01-01", tz=UTC),
        first_test=pd.Timestamp("2023-01-01", tz=UTC),
        end=VAULT_CUTOFF,
    )
    checked = 0
    for fold in folds:
        train = cands.iloc[fold.train_idx]
        splits = forward_inner_splits(
            pd.DatetimeIndex(train["entry_time"]), pd.DatetimeIndex(train["exit_time"]),
            n_blocks=4,
        )
        assert len(splits) == 3
        for val_start, tr_mask, val_mask in splits:
            inner_train, inner_val = train[tr_mask], train[val_mask]
            assert len(inner_train) > 0 and len(inner_val) > 0
            limit = inner_val["entry_time"].min() - EMBARGO
            assert inner_train["exit_time"].max() < limit
            assert inner_train["entry_time"].max() < limit
            assert (inner_val["entry_time"] >= val_start).all()
            checked += 1
    assert checked == 3 * len(folds)


def test_fit_predict_fold_uses_forward_only_inner_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.ml.meta_labeler as ml

    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    real = ml.forward_inner_splits

    def spy(entry: pd.DatetimeIndex, exit_: pd.DatetimeIndex, **kw: object) -> list[
        tuple[pd.Timestamp, np.ndarray, np.ndarray]
    ]:
        out = real(entry, exit_, **kw)  # type: ignore[arg-type]
        for _, tr, va in out:
            if tr.any() and va.any():
                seen.append((pd.Timestamp(exit_[tr].max()), pd.Timestamp(entry[va].min())))
        return out

    monkeypatch.setattr(ml, "forward_inner_splits", spy)
    cands = _rolling_cands(22)
    test_start = pd.Timestamp("2024-01-01", tz=UTC)
    train = cands[cands["exit_time"] < test_start - EMBARGO]
    test = cands[cands["entry_time"] >= test_start]
    for kind in ModelKind:
        fit_predict_fold(train, test, ["f0"], kind, test_start=test_start)
    assert len(seen) == 2 * 3
    assert all(last_exit < first_val - EMBARGO for last_exit, first_val in seen)


def test_platt_calibrator_is_monotone() -> None:
    rng = np.random.default_rng(5)
    raw = rng.uniform(0.05, 0.95, 400)
    y_good = (rng.uniform(size=400) < raw).astype(np.int64)
    good = PlattCalibrator.fit(raw, y_good)
    assert good.a > 0
    y_bad = (rng.uniform(size=400) < 1.0 - raw).astype(np.int64)  # anti-correlated scores
    bad = PlattCalibrator.fit(raw, y_bad)
    assert bad.a == 0.0
    np.testing.assert_allclose(bad(raw), y_bad.mean())  # shrinks to the base rate


# --------------------------------------------------------------------------------------------
# 4. Labels, engine hook, OOS gating
# --------------------------------------------------------------------------------------------
class _FixedSignals(CausalStrategy):
    symbol = "XAUUSD"
    name = "gold_trend_pullback"

    def __init__(self, signals: dict[int, int]) -> None:
        self.signals = signals

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=bars.index)
        sig = np.zeros(len(bars), dtype=np.int8)
        for k, d in self.signals.items():
            sig[k] = d
        out["signal"] = sig
        out["atr_14"] = 6.0
        out["feat_adx14"] = 25.0
        return out


def _cfg(**kw: object) -> BacktestConfig:
    base: dict[str, object] = dict(
        symbol="XAUUSD", exit_mode=ExitMode.FULL_FIXED, bar_minutes=60,
        vertical_exit_minutes=1440, tp_r_multiple=2.5,
    )
    base.update(kw)
    return BacktestConfig(**base)  # type: ignore[arg-type]


def test_label_candidates_are_isolated_and_exact(gold: pd.DataFrame) -> None:
    strat = _FixedSignals({300: 1, 301: -1, 302: 1, 600: -1})  # overlapping signals
    frame = strat.compute(gold)
    cands = label_candidates(gold, strat, frame, start=gold.index[0])
    assert len(cands) == 4 and cands["labeled"].all()  # overlap does not suppress labels
    assert (cands["y"] == (cands["net_pnl"] > 0).astype(int)).all()
    assert (cands["exit_time"] >= cands["entry_time"]).all()  # entry-bar stop-outs allowed
    assert (cands["entry_time"] == cands["signal_time"] + pd.Timedelta(hours=1)).all()
    # Each label equals a stand-alone engine run of that single signal.
    solo = _FixedSignals({600: -1})
    res = run_backtest(gold, solo, _cfg(), strategy_frame=solo.compute(gold))
    assert len(res.trades) == 1
    assert cands.iloc[3]["net_r"] == pytest.approx(res.trades[0].r_multiple, abs=1e-12)
    assert cands.iloc[3]["exit_time"] == res.trades[0].exit_time
    tf = res.trade_frame()
    assert (tf["mae_r"] <= 0.0).all()
    if str(tf["exit_reason"].iloc[0]) == "SL":
        assert float(tf["mae_r"].iloc[0]) <= -1.0 + 1e-12  # stop fill = open-trade trough


def test_engine_records_mae_trough(gold: pd.DataFrame) -> None:
    strat = _FixedSignals({k: (1 if k % 2 else -1) for k in range(100, 860, 40)})
    res = run_backtest(gold, strat, _cfg(), strategy_frame=strat.compute(gold))
    tf = res.trade_frame()
    assert len(tf) > 5 and (tf["mae_r"] <= 0.0).all()
    sl = tf[tf["exit_reason"] == "SL"]
    assert len(sl) and (sl["mae_r"] <= -1.0 + 1e-12).all()
    assert (tf["mae_r"] <= np.minimum(tf["r_multiple"], 0.0) + 0.05).all()


def test_engine_per_bar_meta_prob_is_gated_by_the_firewall(gold: pd.DataFrame) -> None:
    strat = _FixedSignals({300: 1, 400: 1, 500: 1, 700: 1})
    frame = strat.compute(gold)
    meta = np.full(len(frame), np.nan)
    meta[300], meta[400], meta[500] = 0.62, 0.6199, 0.80  # bar 700 has no prediction (NaN)
    frame["meta_prob"] = meta
    res = run_backtest(gold, strat, _cfg(), strategy_frame=frame)
    assert res.rejections["META_PROB_BELOW_FLOOR"] == 2  # 0.6199 and NaN (fails closed)
    assert res.rejections["APPROVED"] == 2
    by_signal = {t.signal_time: t for t in res.trades}
    # Lots floor to 0.01 (all-in $907/lot here), so realised risk sits just under each budget.
    assert 0.5 < by_signal[gold.index[300]].risk_pct <= 0.6  # 0.6x confidence scale
    assert 0.9 < by_signal[gold.index[500]].risk_pct <= 1.0  # 1.0x confidence scale
    assert "meta_prob" not in res.trade_frame().columns  # not a strategy feature

    gf, missing = gated_frame(strat.compute(gold), pd.Series({gold.index[300]: 0.7}),
                              start=gold.index[250], end=gold.index[650])
    assert missing == 2  # bars 400 and 500 have no prediction => NaN => rejected
    assert np.isnan(gf["meta_prob"].to_numpy()[gf["signal"].to_numpy() == 0]).all()


def test_threshold_diagnostics() -> None:
    pred = pd.DataFrame({"labeled": [True] * 4 + [False], "pred_er": [0.3, 0.12, 0.06, -0.2, 0.9],
                         "net_r": [2.5, -1.0, 2.4, -1.0, np.nan]})
    rows = threshold_diagnostics(pred, [0.05, 0.10, 0.24])
    assert [r.passed for r in rows] == [3, 2, 1]
    assert rows[2].meta_prob_equiv == pytest.approx(0.62)
    assert rows[0].avg_r == pytest.approx((2.5 - 1.0 + 2.4) / 3)


def test_vault_assertion() -> None:
    ok = pd.DataFrame({"exit_time": pd.to_datetime(["2024-12-31 23:00"], utc=True)},
                      index=pd.DatetimeIndex([pd.Timestamp("2024-12-31", tz=UTC)]))
    assert_vault(ok, "ok")
    with pytest.raises(AssertionError, match="VAULT BREACH"):
        assert_vault(ok.assign(exit_time=pd.to_datetime(["2025-01-01 00:00"], utc=True)), "x")
    with pytest.raises(AssertionError, match="VAULT BREACH"):
        assert_vault(pd.Series([1.0], index=pd.DatetimeIndex([VAULT_CUTOFF])), "y")


# --------------------------------------------------------------------------------------------
# 5. Monte Carlo
# --------------------------------------------------------------------------------------------
def test_monte_carlo_is_deterministic_and_seed_sensitive() -> None:
    r = np.array([2.5, -1.0, -1.0, 0.3, -1.0, 2.4, -1.0, -0.5] * 10)
    a = run_monte_carlo(r, n_sims=5000, block_size=3, seed=42)
    b = run_monte_carlo(r, n_sims=5000, block_size=3, seed=42)
    c = run_monte_carlo(r, n_sims=5000, block_size=3, seed=43)
    np.testing.assert_array_equal(a.final_equity, b.final_equity)
    np.testing.assert_array_equal(a.max_dd_pct, b.max_dd_pct)
    assert a.p_halt == b.p_halt and a.median_return_pct == b.median_return_pct
    assert not np.array_equal(a.final_equity, c.final_equity)
    assert a.n_sims == 5000 and a.n_trades == len(r)
    assert a.p05_return_pct <= a.median_return_pct
    assert a.median_max_dd_pct <= a.p95_max_dd_pct


def test_monte_carlo_halt_probability_and_throttle() -> None:
    losers = run_monte_carlo(np.full(40, -1.0), n_sims=200)
    assert losers.p_halt == 100.0 and losers.p_profitable == 0.0
    # 1% risk: 3 losses -> 2.97% DD (1x), 4th at 1x -> ~3.94% (0.5x after), ... never > ~8.x%.
    assert (losers.max_dd_pct < 8.3).all()
    winners = run_monte_carlo(np.full(40, 0.5), n_sims=200)
    assert winners.p_halt == 0.0 and winners.p_profitable == 100.0
    assert winners.median_max_dd_pct == 0.0
    half = run_monte_carlo(np.full(10, 1.0), risk_scale=np.full(10, 0.6), n_sims=10)
    assert half.median_return_pct == pytest.approx((1.006**10 - 1) * 100)
    with pytest.raises(ValueError):
        run_monte_carlo(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        run_monte_carlo(np.ones(3), risk_scale=np.full(3, 1.5))
    with pytest.raises(ValueError):
        run_monte_carlo(np.ones(3), mae_r=np.ones(2))


def test_monte_carlo_mae_trough_increases_max_dd() -> None:
    r = np.full(30, 1.0)
    flat = run_monte_carlo(r, n_sims=50)
    deep = run_monte_carlo(r, mae_r=np.full(30, -0.9), n_sims=50)
    assert flat.median_max_dd_pct == 0.0  # all winners, no open-trade trough
    assert deep.median_max_dd_pct == pytest.approx(0.9, rel=1e-9)  # 1% risk x 0.9R trough
    np.testing.assert_array_equal(flat.final_equity, deep.final_equity)  # exits unchanged
    pos = run_monte_carlo(r, mae_r=np.full(30, 0.9), n_sims=50)  # magnitude convention
    np.testing.assert_array_equal(pos.max_dd_pct, deep.max_dd_pct)


def test_monte_carlo_open_trough_can_halt_a_winning_trade() -> None:
    mc = run_monte_carlo(np.array([2.5]), mae_r=np.array([-8.5]), n_sims=20)
    assert mc.p_halt == 100.0  # 8.5% open drawdown latches the 8% halt ...
    assert mc.p_profitable == 100.0  # ... yet the trade still exits at +2.5R
    np.testing.assert_allclose(mc.final_equity, 10_000.0 * 1.025)
    np.testing.assert_allclose(mc.max_dd_pct, 8.5)
    # After the latch no further trade is taken.
    seq = run_monte_carlo(np.full(6, 2.5), mae_r=np.full(6, -8.5), n_sims=20)
    np.testing.assert_allclose(seq.final_equity, 10_000.0 * 1.025)
    assert run_monte_carlo(np.array([2.5]), mae_r=np.array([-7.9]), n_sims=5).p_halt == 0.0


def test_monte_carlo_degraded_edge_stress() -> None:
    r = np.array([0.1, 0.12, 0.1, 0.14] * 10)
    base = run_monte_carlo(r, n_sims=300)
    stressed = run_monte_carlo(r, stress_shift_r=-0.15, n_sims=300)
    assert base.p_profitable == 100.0 and stressed.p_profitable == 0.0
    assert stressed.median_max_dd_pct > base.median_max_dd_pct == 0.0
    again = run_monte_carlo(r, stress_shift_r=-0.15, n_sims=300)
    np.testing.assert_array_equal(stressed.final_equity, again.final_equity)


# --------------------------------------------------------------------------------------------
# 6. Vault lock on the loader
# --------------------------------------------------------------------------------------------
def test_loader_rejects_vault_reads_unless_explicitly_opted_in(tmp_path: Path) -> None:
    idx = pd.date_range("2024-12-31 22:00", "2025-01-01 02:00", freq="15min", tz=UTC,
                        name="timestamp")
    pd.DataFrame({"bid_open": np.arange(len(idx), dtype=float)}, index=idx).to_parquet(
        tmp_path / "XAUUSD_M15.parquet"
    )
    sealed = pd.Timestamp("2025-01-01 02:00", tz=UTC)
    for cutoff in (sealed, pd.Timestamp("2026-11-30", tz=UTC)):
        with pytest.raises(PermissionError, match="VAULT LOCKED"):
            load_bars_before("XAUUSD", cutoff, raw_dir=tmp_path)
    with pytest.raises(PermissionError):  # an opt-in below the requested cutoff is not enough
        load_bars_before("XAUUSD", sealed, raw_dir=tmp_path,
                         allow_vault_through_utc=pd.Timestamp("2025-01-01 01:00", tz=UTC))
    locked = load_bars_before("XAUUSD", VAULT_START, raw_dir=tmp_path)
    assert len(locked) == 8 and locked.index.max() < VAULT_START  # default stays < 2025
    opened = load_bars_before("XAUUSD", sealed, raw_dir=tmp_path, allow_vault_through_utc=sealed)
    assert len(opened) == len(idx) - 1 and opened.index.max() < sealed
