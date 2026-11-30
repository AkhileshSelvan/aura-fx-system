"""Stage 3: purged & embargoed walk-forward meta-labeler (outputs ``meta_prob`` only).

Pipeline (every fitted object lives strictly inside one training fold):

1. :func:`label_candidates` - every raw strategy signal is simulated **in isolation** through
   the certified :class:`~src.backtest.engine` (fresh $10,000 book, so no drawdown throttle,
   kill-switch, open-position overlap or demotion can distort the label). ``y = 1`` iff the
   trade's net P&L (commission included) is ``> 0``; ``(entry_time, exit_time, net_r)`` are
   stored exactly as the engine realised them. Signals the firewall refuses even on a clean
   book (e.g. spread guard) stay in the frame as *unlabelled* candidates: never trained on,
   still predicted (the OOS replay sends them back through the firewall).
2. :func:`walk_forward_folds` - expanding train window from 2022-01-01, 3-month OOS test folds
   from 2023-01-01 to 2024-12-31 (8 quarters). Purge: a training trade is dropped if
   ``exit_time >= test_start - 24h`` (full exit purge + 24 h embargo).
   :func:`purged_kfold` - 5 contiguous time blocks over 2022-2024 with purging and a 24 h
   embargo on both boundaries (diagnostic out-of-fold view only).
3. :func:`fit_predict_fold` - inside the purged train fold only: fit the model, score inner
   validation blocks forward-only (:func:`forward_inner_splits`: each block by a model trained
   on strictly earlier rows with ``exit_time < block_start - 24h``), fit a monotone Platt
   (sigmoid) calibrator on those scores, and compute
   ``avg_win_r`` / ``avg_loss_r``. The test fold contributes nothing but its feature rows.
4. Mapping to the firewall: ``pred_er = p_win * avg_win_r - (1 - p_win) * avg_loss_r`` and
   ``meta_prob_eq = (1 + clip(pred_er, -1, 1)) / 2`` - the 1:1-payoff-equivalent confidence. The
   firewall's own 0.62 floor therefore demands ``pred_er >= +0.24R``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest.engine import BacktestConfig, ExitMode, run_backtest
from src.ml.features import assert_vault
from src.strategy.base import H1_DELTA, CausalStrategy

__all__ = [
    "EMBARGO",
    "CalibrationStats",
    "Fold",
    "FoldInfo",
    "ModelKind",
    "PlattCalibrator",
    "attach_features",
    "calibration_report",
    "expected_r",
    "fit_predict_fold",
    "forward_inner_splits",
    "label_candidates",
    "make_model",
    "meta_prob_eq",
    "payoff_stats",
    "purged_block_splits",
    "purged_kfold",
    "run_folds",
    "walk_forward_folds",
]

SEED: Final[int] = 42
EMBARGO: Final[pd.Timedelta] = pd.Timedelta(hours=24)
INNER_SPLITS: Final[int] = 4
_EPS: Final[float] = 1e-6
FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------------------------
# 1. Labels
# --------------------------------------------------------------------------------------------
def label_candidates(
    bars: pd.DataFrame,
    strategy: CausalStrategy,
    strategy_frame: pd.DataFrame,
    *,
    start: pd.Timestamp,
    tp_r_multiple: float = 2.5,
    vertical_exit_minutes: int = 1440,
    commission_per_lot: float = 7.0,
    initial_equity: float = 10_000.0,
    bar_minutes: int = 60,
) -> pd.DataFrame:
    """One row per raw signal bar ``>= start``; labelled by an isolated ``FULL_FIXED`` run.

    Columns: ``signal_time, entry_time, exit_time, direction, net_r, net_pnl, y, labeled,
    outcome`` (``outcome`` = engine exit reason, or the firewall reject code if refused).
    """
    if not strategy_frame.index.equals(bars.index):
        raise ValueError("strategy frame must be aligned with the bars")
    cfg = BacktestConfig(
        symbol=strategy.symbol,
        exit_mode=ExitMode.FULL_FIXED,
        spread_multiplier=1.0,
        initial_equity=initial_equity,
        commission_per_lot=commission_per_lot,
        paper_restart_on_demotion=False,
        bar_minutes=bar_minutes,
        vertical_exit_minutes=vertical_exit_minutes,
        tp_r_multiple=tp_r_multiple,
    )
    index = pd.DatetimeIndex(bars.index)
    signal = strategy_frame["signal"].to_numpy(dtype=np.int64)
    horizon = pd.Timedelta(minutes=vertical_exit_minutes) + pd.Timedelta(minutes=bar_minutes)
    rows: list[dict[str, Any]] = []
    for i in (int(k) for k in np.flatnonzero(signal != 0)):
        ts = pd.Timestamp(index[i])
        if ts < start:
            continue
        stop = int(index.searchsorted(ts + horizon, side="left")) + 1
        sub_bars = bars.iloc[i : stop + 1]
        sub_frame = strategy_frame.iloc[i : stop + 1].copy()
        sub_signal = np.zeros(len(sub_frame), dtype=np.int8)
        sub_signal[0] = signal[i]
        sub_frame["signal"] = sub_signal
        res = run_backtest(sub_bars, strategy, cfg, strategy_frame=sub_frame)
        row: dict[str, Any] = {
            "signal_time": ts,
            "entry_time": ts + H1_DELTA,
            "exit_time": pd.NaT,
            "direction": int(signal[i]),
            "net_r": math.nan,
            "net_pnl": math.nan,
            "y": -1,
            "labeled": False,
            "outcome": "",
        }
        if res.trades:
            trade = res.trades[0]
            pnl = float(trade.realized)
            row.update(
                entry_time=trade.entry_time,
                exit_time=trade.exit_time,
                net_r=trade.r_multiple,
                net_pnl=pnl,
                y=int(pnl > 0.0),
                labeled=True,
                outcome=trade.exit_reason,
            )
        else:
            codes = [k for k, v in res.rejections.items() if v and k != "APPROVED"]
            row["outcome"] = codes[0] if codes else "NO_FILL"
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col in ("signal_time", "entry_time", "exit_time"):
        out[col] = pd.to_datetime(out[col], utc=True)
    out["y"] = out["y"].astype(np.int64)
    assert_vault(out, f"{strategy.name} candidates")
    return out


def attach_features(cands: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Join each candidate's signal-bar feature row (direction must agree exactly)."""
    rows = features.reindex(pd.DatetimeIndex(cands["signal_time"]))
    if rows.index.has_duplicates or len(rows) != len(cands):
        raise AssertionError("signal_time must map to exactly one feature row")
    if not np.array_equal(rows["direction"].to_numpy(), cands["direction"].to_numpy()):
        raise AssertionError("feature direction disagrees with the candidate direction")
    out = cands.copy()
    for col in features.columns:
        out[col] = rows[col].to_numpy(dtype=np.float64)
    assert_vault(out, "candidate feature matrix")
    return out


# --------------------------------------------------------------------------------------------
# 2. Splitters
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Fold:
    name: str
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # exclusive
    train_idx: npt.NDArray[np.int64]  # positional, labelled rows only, already purged
    test_idx: npt.NDArray[np.int64]  # positional, every candidate in the test window
    purged: int  # labelled pre-test rows removed by purge + embargo


def walk_forward_folds(
    cands: pd.DataFrame,
    *,
    train_start: pd.Timestamp,
    first_test: pd.Timestamp,
    end: pd.Timestamp,
    step_months: int = 3,
    embargo: pd.Timedelta = EMBARGO,
) -> list[Fold]:
    """Expanding-window folds; training rows need ``exit_time < test_start - embargo``."""
    entry = pd.DatetimeIndex(cands["entry_time"])
    exit_ = pd.DatetimeIndex(cands["exit_time"])
    labeled = cands["labeled"].to_numpy(dtype=bool)
    folds: list[Fold] = []
    start = first_test
    while start < end:
        stop = min(start + pd.DateOffset(months=step_months), end)
        before = labeled & np.asarray(entry >= train_start) & np.asarray(entry < start)
        keep = before & np.asarray(exit_ < start - embargo)
        test = np.asarray((entry >= start) & (entry < stop))
        folds.append(
            Fold(
                name=f"{start.year}Q{(start.month - 1) // 3 + 1}",
                test_start=start,
                test_end=pd.Timestamp(stop),
                train_idx=np.flatnonzero(keep).astype(np.int64),
                test_idx=np.flatnonzero(test).astype(np.int64),
                purged=int(before.sum() - keep.sum()),
            )
        )
        start = pd.Timestamp(stop)
    return folds


def purged_block_splits(
    entry: pd.DatetimeIndex,
    exit_: pd.DatetimeIndex,
    labeled: npt.NDArray[np.bool_],
    *,
    n_splits: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    embargo: pd.Timedelta = EMBARGO,
) -> list[tuple[pd.Timestamp, pd.Timestamp, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]]:
    """Contiguous time-block CV with purging + embargo on both test boundaries.

    Test block ``[a, b)`` by entry time. A labelled row trains only if its whole life ends before
    ``a - embargo`` or starts at/after ``max(b, last test exit) + embargo``.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    edges = pd.date_range(start, end, periods=n_splits + 1)
    e = pd.DatetimeIndex(entry).as_unit("ns").asi8
    x = pd.DatetimeIndex(exit_).as_unit("ns").asi8  # NaT (unlabelled) never trains anyway
    gap = int(embargo.value)
    out = []
    for k in range(n_splits):
        a, b = pd.Timestamp(edges[k]), pd.Timestamp(edges[k + 1])
        upper = (e <= b.value) if k == n_splits - 1 else (e < b.value)
        test = (e >= a.value) & upper
        test_exits = x[test & labeled]
        last = max(b.value, int(test_exits.max())) if len(test_exits) else b.value
        before_ok = x < a.value - gap
        after_ok = e >= last + gap
        train = labeled & ~test & (before_ok | after_ok)
        out.append((a, b, train, test))
    return out


def forward_inner_splits(
    entry: pd.DatetimeIndex,
    exit_: pd.DatetimeIndex,
    *,
    n_blocks: int,
    embargo: pd.Timedelta = EMBARGO,
) -> list[tuple[pd.Timestamp, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]]:
    """Strictly causal inner calibration splits (forward-only, never trains on the future).

    The rows are cut into ``n_blocks`` contiguous entry-time blocks. Blocks ``1 .. n-1`` are
    validation blocks ``[v, w)``; each one's training rows are exactly those with
    ``exit_time < v - embargo`` (hence also ``entry_time < v - embargo``). Block 0 is never
    scored. Returns ``(val_start, train_mask, val_mask)`` per validation block.
    """
    if n_blocks < 2:
        raise ValueError("n_blocks must be >= 2")
    e = pd.DatetimeIndex(entry).as_unit("ns").asi8
    x = pd.DatetimeIndex(exit_).as_unit("ns").asi8
    if len(e) == 0:
        return []
    edges = pd.date_range(
        pd.Timestamp(int(e.min()), tz="UTC"), pd.Timestamp(int(e.max()), tz="UTC"),
        periods=n_blocks + 1,
    )
    gap = int(embargo.value)
    out = []
    for k in range(1, n_blocks):
        v, w = pd.Timestamp(edges[k]), pd.Timestamp(edges[k + 1])
        upper = (e <= w.value) if k == n_blocks - 1 else (e < w.value)
        val = (e >= v.value) & upper
        train = (x < v.value - gap) & (e < v.value - gap)
        out.append((v, train, val))
    return out


def purged_kfold(
    cands: pd.DataFrame,
    *,
    n_splits: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    embargo: pd.Timedelta = EMBARGO,
) -> list[Fold]:
    labeled = cands["labeled"].to_numpy(dtype=bool)
    entry = pd.DatetimeIndex(cands["entry_time"])
    splits = purged_block_splits(
        entry,
        pd.DatetimeIndex(cands["exit_time"]),
        labeled,
        n_splits=n_splits,
        start=start,
        end=end,
        embargo=embargo,
    )
    folds = []
    for k, (a, b, train, test) in enumerate(splits):
        folds.append(
            Fold(
                name=f"CV{k + 1}",
                test_start=a,
                test_end=b,
                train_idx=np.flatnonzero(train).astype(np.int64),
                test_idx=np.flatnonzero(test).astype(np.int64),
                purged=int((labeled & ~test).sum() - train.sum()),
            )
        )
    return folds


# --------------------------------------------------------------------------------------------
# 3. Models, calibration, payoff mapping
# --------------------------------------------------------------------------------------------
class ModelKind(StrEnum):
    LGBM_REG = "LGBM_REG"
    LOGREG_L2 = "LOGREG_L2"


def make_model(kind: ModelKind) -> Any:
    """Fresh, heavily regularised, seeded estimator (fit inside one fold only)."""
    if kind is ModelKind.LGBM_REG:
        return LGBMClassifier(
            max_depth=3,
            num_leaves=6,
            min_child_samples=25,
            learning_rate=0.03,
            n_estimators=80,
            subsample=0.8,
            subsample_freq=1,  # LightGBM ignores ``subsample`` unless bagging is enabled
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=SEED,
            n_jobs=1,  # single thread => bit-for-bit reproducible
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),  # NaN warm-up gaps, fit in-fold
            ("scale", StandardScaler()),
            ("logreg", LogisticRegression(C=0.25, max_iter=1000, random_state=SEED)),
        ]
    )


def _fit_raw(kind: ModelKind, x: FloatArray, y: npt.NDArray[np.int64]) -> tuple[Any, float]:
    """Fit on ``(x, y)``; return ``(model or None, base_rate)``. One class => constant model."""
    base = float(y.mean()) if len(y) else 0.5
    if len(np.unique(y)) < 2:
        return None, base
    model = make_model(kind)
    model.fit(x, y)
    return model, base


def _predict_raw(model: Any, base: float, x: FloatArray) -> FloatArray:
    if model is None:
        return np.full(len(x), base, dtype=np.float64)
    return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)


def _logit(p: FloatArray) -> FloatArray:
    q = np.clip(p, _EPS, 1.0 - _EPS)
    return np.asarray(np.log(q / (1.0 - q)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class PlattCalibrator:
    """``p = sigmoid(a * logit(raw) + b)`` (identity when ``a = 1, b = 0``).

    Monotone by construction (``a >= 0``): calibration may rescale or flatten the model's
    ranking but never invert it. If the inner out-of-fold scores are anti-correlated with the
    labels, the calibrator shrinks to the training base rate (``a = 0``) - "no usable skill".
    """

    a: float = 1.0
    b: float = 0.0

    @classmethod
    def fit(cls, raw: FloatArray, y: npt.NDArray[np.int64]) -> PlattCalibrator:
        if len(y) < 10 or len(np.unique(y)) < 2:
            return cls()
        z = _logit(raw).reshape(-1, 1)
        lr = LogisticRegression(C=100.0, max_iter=1000)
        lr.fit(z, y)
        a = float(lr.coef_[0, 0])
        if a < 0.0:
            rate = float(np.clip(y.mean(), _EPS, 1.0 - _EPS))
            return cls(a=0.0, b=math.log(rate / (1.0 - rate)))
        return cls(a=a, b=float(lr.intercept_[0]))

    def __call__(self, raw: FloatArray) -> FloatArray:
        return np.asarray(1.0 / (1.0 + np.exp(-(self.a * _logit(raw) + self.b))), np.float64)


def payoff_stats(net_r: FloatArray, y: npt.NDArray[np.int64]) -> tuple[float, float]:
    """``(avg_win_r, avg_loss_r)`` = ``(mean(net_r[y==1]), mean(|net_r[y==0]|))`` (0 if empty)."""
    wins = net_r[y == 1]
    losses = net_r[y == 0]
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(np.abs(losses).mean()) if len(losses) else 0.0
    return avg_win, avg_loss


def expected_r(p_win: npt.ArrayLike, avg_win_r: float, avg_loss_r: float) -> FloatArray:
    p = np.asarray(p_win, dtype=np.float64)
    return np.asarray(p * avg_win_r - (1.0 - p) * avg_loss_r, dtype=np.float64)


def meta_prob_eq(pred_er: npt.ArrayLike) -> FloatArray:
    """1:1-payoff-equivalent firewall confidence: ``(1 + clip(pred_er, -1, 1)) / 2``."""
    er = np.asarray(pred_er, dtype=np.float64)
    return np.asarray((1.0 + np.clip(er, -1.0, 1.0)) / 2.0, dtype=np.float64)


@dataclass(slots=True)
class FoldInfo:
    fold: str
    model: ModelKind
    n_train: int
    n_test: int
    purged: int
    base_rate: float
    avg_win_r: float
    avg_loss_r: float
    platt: PlattCalibrator
    importance: dict[str, float] = field(default_factory=dict)


def fit_predict_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: Sequence[str],
    kind: ModelKind,
    *,
    fold_name: str = "",
    test_start: pd.Timestamp | None = None,
    embargo: pd.Timedelta = EMBARGO,
    purged: int = 0,
) -> tuple[pd.DataFrame, FoldInfo]:
    """Fit everything on ``train`` (purged, labelled) and predict ``test`` feature rows.

    Returns ``(predictions, info)``; ``predictions`` is indexed like ``test`` with ``p_raw,
    p_win, pred_er, meta_prob_eq``. If ``test_start`` is given, the purge is re-asserted.
    """
    if not train["labeled"].all():
        raise ValueError("training rows must all be labelled")
    if test_start is not None:
        cutoff = test_start - embargo
        if not (pd.DatetimeIndex(train["exit_time"]) < cutoff).all():
            raise AssertionError(f"{fold_name}: training exit overlaps test_start - embargo")
        if not (pd.DatetimeIndex(train["entry_time"]) < cutoff).all():
            raise AssertionError(f"{fold_name}: training entry overlaps test_start - embargo")
    assert_vault(train, f"{fold_name} train")
    assert_vault(test, f"{fold_name} test")
    cols = list(feature_cols)
    x_tr = train[cols].to_numpy(dtype=np.float64)
    y_tr = train["y"].to_numpy(dtype=np.int64)
    r_tr = train["net_r"].to_numpy(dtype=np.float64)
    x_te = test[cols].to_numpy(dtype=np.float64)

    # Forward-only inner calibration: each inner validation block is scored by a model fit
    # on strictly earlier, exit-purged rows of the outer training fold -> Platt.
    oof = np.full(len(train), np.nan)
    if len(train) >= 2 * INNER_SPLITS:
        inner = forward_inner_splits(
            pd.DatetimeIndex(train["entry_time"]),
            pd.DatetimeIndex(train["exit_time"]),
            n_blocks=INNER_SPLITS,
            embargo=embargo,
        )
        for _, tr_mask, te_mask in inner:
            if tr_mask.sum() == 0 or te_mask.sum() == 0:
                continue
            m, base = _fit_raw(kind, x_tr[tr_mask], y_tr[tr_mask])
            oof[te_mask] = _predict_raw(m, base, x_tr[te_mask])
    seen = ~np.isnan(oof)
    platt = PlattCalibrator.fit(oof[seen], y_tr[seen])

    model, base_rate = _fit_raw(kind, x_tr, y_tr)
    p_raw = _predict_raw(model, base_rate, x_te)
    p_win = platt(p_raw)
    avg_win, avg_loss = payoff_stats(r_tr, y_tr)
    er = expected_r(p_win, avg_win, avg_loss)
    preds = pd.DataFrame(
        {"p_raw": p_raw, "p_win": p_win, "pred_er": er, "meta_prob_eq": meta_prob_eq(er)},
        index=test.index,
    )
    importance: dict[str, float] = {}
    if model is not None and kind is ModelKind.LGBM_REG:
        gain = model.booster_.feature_importance(importance_type="gain")
        total = float(np.sum(gain))
        importance = {
            c: (float(g) / total if total > 0 else 0.0) for c, g in zip(cols, gain, strict=True)
        }
    info = FoldInfo(
        fold=fold_name,
        model=kind,
        n_train=len(train),
        n_test=len(test),
        purged=purged,
        base_rate=base_rate,
        avg_win_r=avg_win,
        avg_loss_r=avg_loss,
        platt=platt,
        importance=importance,
    )
    return preds, info


def run_folds(
    cands: pd.DataFrame,
    folds: Sequence[Fold],
    feature_cols: Sequence[str],
    kind: ModelKind,
    *,
    walk_forward: bool,
) -> tuple[pd.DataFrame, list[FoldInfo]]:
    """Predict every fold's test rows; returns stacked predictions joined to candidate rows."""
    parts: list[pd.DataFrame] = []
    infos: list[FoldInfo] = []
    for fold in folds:
        train = cands.iloc[fold.train_idx]
        test = cands.iloc[fold.test_idx]
        if test.empty:
            continue
        preds, info = fit_predict_fold(
            train,
            test,
            feature_cols,
            kind,
            fold_name=fold.name,
            test_start=fold.test_start if walk_forward else None,
            purged=fold.purged,
        )
        preds["fold"] = fold.name
        preds["base_rate_train"] = info.base_rate
        parts.append(preds)
        infos.append(info)
    out = pd.concat(parts) if parts else pd.DataFrame()
    if not out.index.is_unique:
        raise AssertionError("a candidate was predicted by more than one fold")
    joined = cands.loc[out.index].join(out)
    return joined, infos


# --------------------------------------------------------------------------------------------
# 4. Honest OOS calibration report
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CalibrationStats:
    n: int
    base_rate: float
    auc: float  # on calibrated p_win (pooled over folds)
    auc_raw: float  # on the uncalibrated model score (the model's own ranking)
    brier: float
    brier_naive: float  # predicting each fold's *training* base rate (leak-free)
    bottom_win_rate: float
    bottom_avg_r: float
    top_win_rate: float
    top_avg_r: float


def calibration_report(pred: pd.DataFrame) -> CalibrationStats:
    lab = pred[pred["labeled"]]
    y = lab["y"].to_numpy(dtype=np.int64)
    p = lab["p_win"].to_numpy(dtype=np.float64)
    r = lab["net_r"].to_numpy(dtype=np.float64)
    naive = lab["base_rate_train"].to_numpy(dtype=np.float64)
    if len(y) == 0:
        nan = math.nan
        return CalibrationStats(0, nan, nan, nan, nan, nan, nan, nan, nan, nan)
    two = len(np.unique(y)) == 2
    auc = float(roc_auc_score(y, p)) if two else math.nan
    auc_raw = float(roc_auc_score(y, lab["p_raw"].to_numpy(np.float64))) if two else math.nan
    order = pd.Series(p).rank(method="first").to_numpy()
    tert = np.minimum((order - 1) * 3 // len(p), 2).astype(int)
    bottom, top = tert == 0, tert == 2
    return CalibrationStats(
        n=len(y),
        base_rate=float(y.mean()),
        auc=auc,
        auc_raw=auc_raw,
        brier=float(brier_score_loss(y, p)),
        brier_naive=float(brier_score_loss(y, naive)),
        bottom_win_rate=float(y[bottom].mean() * 100.0),
        bottom_avg_r=float(r[bottom].mean()),
        top_win_rate=float(y[top].mean() * 100.0),
        top_avg_r=float(r[top].mean()),
    )
