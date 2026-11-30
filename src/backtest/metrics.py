"""Performance statistics for :class:`~src.backtest.engine.BacktestResult` (reporting only).

Live-gated runs compound, so % metrics use the running equity. Paper-continuation runs are
stitched *non-compounded* (each restart resets to ``initial_equity``), so every % metric is
expressed against that fixed capital: return = P&L / capital, drawdown = peak-to-trough P&L /
capital, Sharpe from daily P&L / capital.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult

__all__ = ["Metrics", "compute_metrics", "profit_factor", "yearly_metrics"]


@dataclass(frozen=True, slots=True)
class Metrics:
    trades: int
    win_rate: float  # %
    profit_factor: float
    avg_r: float
    total_return_pct: float
    max_dd_pct: float
    sharpe: float  # annualised, from daily marked-to-market equity returns (sqrt(252))
    demotions: int


def _max_drawdown_pct(equity: pd.Series, capital: float | None) -> float:
    if equity.empty:
        return 0.0
    values = equity.to_numpy(dtype=float)
    peak = np.maximum.accumulate(values)
    if capital is not None:
        return float(np.max(peak - values) / capital * 100.0)
    return float(np.max((peak - values) / peak) * 100.0)


def _sharpe(equity: pd.Series, capital: float | None, prior: float | None = None) -> float:
    daily = equity.resample("1D").last().dropna()
    if prior is not None and len(daily):
        seed = pd.Series([prior], index=[daily.index[0] - pd.Timedelta(days=1)])
        daily = pd.concat([seed, daily])
    rets = (daily.diff() / capital if capital is not None else daily.pct_change()).dropna()
    if len(rets) < 2:
        return math.nan
    std = float(rets.std(ddof=1))
    if std == 0.0:
        return math.nan
    return float(rets.mean()) / std * math.sqrt(252.0)


def profit_factor(pnl: np.ndarray) -> float:
    """Gross profit / gross loss. ``inf`` only for profit with no loss; all-flat => ``0.0``."""
    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    if gross_loss > 0:
        return gross_profit / gross_loss
    return math.inf if gross_profit > 0 else 0.0


def _trade_stats(pnl: np.ndarray, r: np.ndarray) -> tuple[int, float, float, float]:
    n = len(pnl)
    if n == 0:
        return 0, math.nan, math.nan, math.nan
    return n, float((pnl > 0).mean() * 100.0), profit_factor(pnl), float(r.mean())


def _capital(result: BacktestResult) -> float | None:
    """Fixed capital basis for stitched paper-continuation runs, else ``None`` (compounding)."""
    cfg = result.config
    return cfg.initial_equity if cfg.paper_restart_on_demotion else None


def _return_pct(start: float, end: float, capital: float | None) -> float:
    base = start if capital is None else capital
    return (end - start) / base * 100.0


def compute_metrics(result: BacktestResult) -> Metrics:
    frame = result.trade_frame()
    pnl = frame["pnl"].to_numpy(dtype=float) if len(frame) else np.array([])
    r = frame["r_multiple"].to_numpy(dtype=float) if len(frame) else np.array([])
    n, wr, pf, avg_r = _trade_stats(pnl, r)
    start = result.config.initial_equity
    end = float(result.equity.iloc[-1]) if len(result.equity) else start
    capital = _capital(result)
    curve = pd.concat([pd.Series([start]), result.equity.reset_index(drop=True)])
    return Metrics(
        trades=n,
        win_rate=wr,
        profit_factor=pf,
        avg_r=avg_r,
        total_return_pct=_return_pct(start, end, capital),
        max_dd_pct=_max_drawdown_pct(curve, capital),
        sharpe=_sharpe(result.equity, capital, prior=start),
        demotions=result.demotions,
    )


def yearly_metrics(result: BacktestResult, years: range) -> dict[int, Metrics]:
    """Per calendar year (trades bucketed by exit year; return vs. prior year-end equity)."""
    frame = result.trade_frame()
    capital = _capital(result)
    out: dict[int, Metrics] = {}
    eq = result.equity
    eq_years = pd.DatetimeIndex(eq.index).year
    for year in years:
        in_year = eq[eq_years == year]
        if in_year.empty:
            continue
        before = eq[eq_years < year]
        start = float(before.iloc[-1]) if len(before) else result.config.initial_equity
        if len(frame):
            sel = frame[pd.DatetimeIndex(frame["exit_time"]).year == year]
            pnl = sel["pnl"].to_numpy(dtype=float)
            r = sel["r_multiple"].to_numpy(dtype=float)
        else:
            pnl = r = np.array([])
        n, wr, pf, avg_r = _trade_stats(pnl, r)
        demos = sum(1 for t in result.demotion_times if t.year == year)
        out[year] = Metrics(
            trades=n,
            win_rate=wr,
            profit_factor=pf,
            avg_r=avg_r,
            total_return_pct=_return_pct(start, float(in_year.iloc[-1]), capital),
            max_dd_pct=_max_drawdown_pct(
                pd.concat([pd.Series([start]), in_year.reset_index(drop=True)]), capital
            ),
            sharpe=_sharpe(in_year, capital, prior=start),
            demotions=demos,
        )
    return out
