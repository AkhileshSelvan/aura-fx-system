"""Stage 3: deterministic block-bootstrap Monte Carlo stress engine (reporting only).

Resamples a sequence of realised trade outcomes (``net_r``, commission included) in circular
blocks of consecutive trades (default 3) so losing streaks keep their clustering, then replays
each path on a fresh account with the firewall's sizing rules:

* risk per trade = ``base_risk_pct`` x per-trade confidence scale (optional, e.g. the firewall's
  0.6x..1.0x mapping of each trade's ``meta_prob``) x drawdown-tier multiplier, as a % of the
  *current* equity (so size shrinks after losses - never Martingale);
* drawdown tiers on equity vs. its high-water mark: ``< 3 %`` 1.0x, ``>= 3 %`` 0.5x, ``>= 5 %``
  0.25x, ``>= 8 %`` HALT (the path stops trading for good - live semantics).
* **Open-trade trough (MAE-aware):** each simulated trade first marks equity down to
  ``equity - risk_amount * trough_r`` with ``trough_r = max(|mae_r|, max(-net_r, 0))`` (the
  observed worst intrabar adverse excursion, never shallower than the realised loss). That
  trough updates MaxDD and the 8 % halt latch *before* the exit at ``net_r`` is booked; a
  latched path still lets the open trade run to its exit (as the engine does) but never trades
  again.
* **Degraded-edge stress:** ``stress_shift_r`` (e.g. ``-0.15``) is added to every resampled
  ``net_r`` (live slippage / alpha decay); the trough deepens with it via ``max(-net_r, 0)``.

The tiers default to the firewall's ``HARD_DRAWDOWN_TIERS`` and the RNG is
``numpy.random.default_rng(seed)``: identical inputs => identical results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.risk.firewall import HARD_DRAWDOWN_TIERS, HARD_MAX_BASE_RISK_PCT

__all__ = ["MonteCarloResult", "run_monte_carlo"]


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    n_sims: int
    n_trades: int
    p_profitable: float  # %
    p_halt: float  # % of paths that hit the 8 % DRAWDOWN_HALT
    median_return_pct: float
    p05_return_pct: float
    median_max_dd_pct: float
    p95_max_dd_pct: float
    final_equity: npt.NDArray[np.float64]
    max_dd_pct: npt.NDArray[np.float64]


def _tier_scale(dd_pct: npt.NDArray[np.float64], tiers: tuple[tuple[float, float], ...]) -> (
    npt.NDArray[np.float64]
):
    scale = np.ones_like(dd_pct)
    for threshold, mult in sorted(tiers):
        scale = np.where(dd_pct >= threshold, mult, scale)
    return scale


def run_monte_carlo(
    net_r: npt.ArrayLike,
    *,
    mae_r: npt.ArrayLike | None = None,
    risk_scale: npt.ArrayLike | None = None,
    stress_shift_r: float = 0.0,
    n_sims: int = 5000,
    block_size: int = 3,
    seed: int = 42,
    initial_equity: float = 10_000.0,
    base_risk_pct: float = HARD_MAX_BASE_RISK_PCT,
    tiers: tuple[tuple[float, float], ...] = HARD_DRAWDOWN_TIERS,
) -> MonteCarloResult:
    r = np.asarray(net_r, dtype=np.float64)
    n = len(r)
    if n == 0:
        raise ValueError("need at least one trade outcome")
    if not np.isfinite(r).all():
        raise ValueError("net_r must be finite")
    scale_in = np.ones(n) if risk_scale is None else np.asarray(risk_scale, dtype=np.float64)
    if scale_in.shape != r.shape or not ((scale_in >= 0) & (scale_in <= 1)).all():
        raise ValueError("risk_scale must match net_r and lie in [0, 1]")
    if not 0 < base_risk_pct <= HARD_MAX_BASE_RISK_PCT:
        raise ValueError("base_risk_pct must be in (0, 1.0]")
    mae = np.zeros(n) if mae_r is None else np.abs(np.asarray(mae_r, dtype=np.float64))
    if mae.shape != r.shape or not np.isfinite(mae).all():
        raise ValueError("mae_r must match net_r and be finite (<= 0 or magnitude >= 0)")
    if not np.isfinite(stress_shift_r):
        raise ValueError("stress_shift_r must be finite")
    if block_size < 1 or n_sims < 1:
        raise ValueError("block_size and n_sims must be >= 1")
    halt_dd = min(t for t, mult in tiers if mult == 0.0)

    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block_size)
    starts = rng.integers(0, n, size=(n_sims, n_blocks))
    offsets = np.arange(block_size)
    idx = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(n_sims, -1)[:, :n]
    path_r = r[idx] + stress_shift_r
    path_trough = np.maximum(mae[idx], np.maximum(-path_r, 0.0))
    path_scale = scale_in[idx]

    equity = np.full(n_sims, initial_equity, dtype=np.float64)
    peak = equity.copy()
    max_dd = np.zeros(n_sims, dtype=np.float64)
    halted = np.zeros(n_sims, dtype=bool)
    for k in range(n):
        dd = (peak - equity) / peak * 100.0
        risk_pct = base_risk_pct * path_scale[:, k] * _tier_scale(dd, tiers)
        risk_pct = np.where(halted, 0.0, risk_pct)
        risk_amount = equity * risk_pct / 100.0
        trough = equity - risk_amount * path_trough[:, k]  # open-trade trough before the exit
        dd_open = (peak - trough) / peak * 100.0
        max_dd = np.maximum(max_dd, dd_open)
        halted |= dd_open >= halt_dd
        equity = equity + risk_amount * path_r[:, k]
        peak = np.maximum(peak, equity)
        dd = (peak - equity) / peak * 100.0
        max_dd = np.maximum(max_dd, dd)
        halted |= dd >= halt_dd
    ret = (equity / initial_equity - 1.0) * 100.0
    return MonteCarloResult(
        n_sims=n_sims,
        n_trades=n,
        p_profitable=float((equity > initial_equity).mean() * 100.0),
        p_halt=float(halted.mean() * 100.0),
        median_return_pct=float(np.median(ret)),
        p05_return_pct=float(np.percentile(ret, 5)),
        median_max_dd_pct=float(np.median(max_dd)),
        p95_max_dd_pct=float(np.percentile(max_dd, 95)),
        final_equity=equity,
        max_dd_pct=max_dd,
    )
