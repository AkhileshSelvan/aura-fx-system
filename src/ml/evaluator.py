"""Stage 3: firewall-gated out-of-sample replay of walk-forward ``meta_prob_eq`` predictions.

The ML layer's only channel into risk is ``TradeSignal.meta_prob``. Here each signal bar's
strictly out-of-sample ``meta_prob_eq`` is attached to the strategy frame (``meta_prob`` column)
and the certified :class:`~src.backtest.engine` replays the OOS window through
:class:`~src.risk.firewall.RiskFirewall` unchanged: the firewall alone enforces the 0.62 floor
(``pred_er >= +0.24R``), the 0.6x..1.0x confidence scaling, drawdown throttling, kill-switches,
the spread guard and one-trade-per-symbol. A signal bar without a prediction carries NaN, which
the engine fails closed to ``meta_prob = 0.0`` (rejected).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestConfig, BacktestResult, ExitMode, run_backtest
from src.backtest.metrics import profit_factor
from src.ml.features import assert_vault
from src.ml.meta_labeler import meta_prob_eq
from src.strategy.base import CausalStrategy

__all__ = [
    "ThresholdRow",
    "gated_frame",
    "replay",
    "threshold_diagnostics",
]


def gated_frame(
    strategy_frame: pd.DataFrame,
    meta_by_signal_time: pd.Series | None,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.DataFrame, int]:
    """Slice ``[start, end)`` and attach per-bar ``meta_prob`` (``None`` = no column, Stage 2).

    Returns ``(frame, n_missing)`` where ``n_missing`` counts signal bars with no OOS
    prediction (they fail closed in the engine).
    """
    frame = strategy_frame[(strategy_frame.index >= start) & (strategy_frame.index < end)].copy()
    assert_vault(frame, "gated frame")
    if meta_by_signal_time is None:
        return frame, 0
    meta = meta_by_signal_time.reindex(frame.index)
    sig = frame["signal"].to_numpy() != 0
    frame["meta_prob"] = np.where(sig, meta.to_numpy(dtype=np.float64), np.nan)
    missing = int((sig & ~np.isfinite(frame["meta_prob"].to_numpy(dtype=np.float64))).sum())
    return frame, missing


def replay(
    bars: pd.DataFrame,
    strategy: CausalStrategy,
    frame: pd.DataFrame,
    *,
    spread_multiplier: float,
    paper_restart: bool,
    tp_r_multiple: float = 2.5,
    vertical_exit_minutes: int = 1440,
    initial_equity: float = 10_000.0,
    commission_per_lot: float = 7.0,
) -> BacktestResult:
    """``FULL_FIXED`` H1 replay of ``frame``'s window through the firewall-gated engine."""
    window = bars.loc[frame.index]
    assert_vault(window, f"{strategy.name} replay bars")
    cfg = BacktestConfig(
        symbol=strategy.symbol,
        exit_mode=ExitMode.FULL_FIXED,
        spread_multiplier=spread_multiplier,
        initial_equity=initial_equity,
        commission_per_lot=commission_per_lot,
        paper_restart_on_demotion=paper_restart,
        bar_minutes=60,
        vertical_exit_minutes=vertical_exit_minutes,
        tp_r_multiple=tp_r_multiple,
    )
    res = run_backtest(window, strategy, cfg, strategy_frame=frame)
    assert_vault(res.equity.to_frame(), f"{strategy.name} replay equity")
    return res


@dataclass(frozen=True, slots=True)
class ThresholdRow:
    threshold_er: float
    meta_prob_equiv: float
    passed: int
    labeled: int
    pass_pct: float
    win_rate: float
    avg_r: float
    sum_r: float
    profit_factor_r: float


def threshold_diagnostics(pred: pd.DataFrame, thresholds: Sequence[float]) -> list[ThresholdRow]:
    """Filter statistics on the isolated OOS candidate labels (no firewall, no overlap rules).

    Diagnostic only - the live gate is always the firewall's own 0.62 floor.
    """
    lab = pred[pred["labeled"]]
    rows: list[ThresholdRow] = []
    for thr in thresholds:
        sel = lab[lab["pred_er"] >= thr]
        r = sel["net_r"].to_numpy(dtype=np.float64)
        rows.append(
            ThresholdRow(
                threshold_er=thr,
                meta_prob_equiv=float(meta_prob_eq(thr)),
                passed=len(sel),
                labeled=len(lab),
                pass_pct=len(sel) / len(lab) * 100.0 if len(lab) else math.nan,
                win_rate=float((r > 0).mean() * 100.0) if len(r) else math.nan,
                avg_r=float(r.mean()) if len(r) else math.nan,
                sum_r=float(r.sum()),
                profit_factor_r=profit_factor(r) if len(r) else math.nan,
            )
        )
    return rows
