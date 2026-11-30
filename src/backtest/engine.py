"""Zero-leakage, bar-by-bar Bid/Ask backtest engine gated by :class:`RiskFirewall`.

Execution model (no look-ahead, conservative fills):

* A strategy signal on bar ``t`` (known at ``t``'s close) is executed at bar ``t+1``'s **open**,
  and only if ``t+1`` is the very next 15-minute bar (no fills across weekend / data gaps).
* EVERY candidate goes through ``RiskFirewall.evaluate`` with ``TradeSignal.from_bid_ask`` built
  from bar ``t+1``'s ``bid_open``/``ask_open``; the ticket is honoured verbatim (lots, SL, TP,
  partial, vertical barrier). The firewall sees marked-to-market equity, a rolling peak, the
  UTC-midnight ``daily_start_equity`` and the live ``consecutive_losses`` counter.
* Longs fill at the Ask and exit on Bid prices; shorts fill at the Bid and exit on Ask prices.
* Each bar of an open position is processed in a fixed order: (a) OPEN through the resting
  stop -> close everything at the (worse) OPEN; (b) OPEN through the untaken +1R partial ->
  partial at its limit price and stop -> breakeven; (c) OPEN through the hard TP -> remainder at
  the TP limit; (d) vertical time barrier -> remainder at OPEN; (e) intrabar High/Low with the
  worst case first (stop, then partial, then TP). Limits never fill better than their price.
* Worst-case intrabar ordering: if one bar touches the stop AND the partial / take-profit, the
  stop is assumed to have hit first. When the +1R partial and the new breakeven stop are both
  inside one bar, the remainder is assumed stopped at breakeven. Max favourable excursion only
  credits prices known to have traded before the exit. Max adverse excursion (``mae_r``, R <= 0,
  commission excluded) records the open-trade trough known to precede the exit: each bar's
  adverse extreme, or the stop price itself on the bar the stop fills.
* Drawdown is re-evaluated at every bar close (marked-to-market) and every exit. The 8 % halt
  latches: live accounts never trade again; paper-continuation restarts once flat.
* ``daily_start_equity`` is the prior UTC day's closing mark, so overnight gaps count toward
  the daily loss kill-switch.
* Round-turn commission is charged on the full size at entry. Pip value and commission are
  scaled consistently to the account's lot unit (``STANDARD``, ``CENT``, ``UNITS``).

Exit engines:

* ``FIXED_TRIPLE_BARRIER``: ticket SL (1.5 ATR), +1R partial (``SPLIT_50``) or breakeven-only
  (``BREAKEVEN_ONLY``) then SL -> entry + spread buffer, ticket TP (2R), 240-min time barrier.
* ``TRAILING_3PHASE``: phase 1 = ticket SL; phase 2 (+1R) = same partial / breakeven lock;
  phase 3 (a bar *closes* beyond +1.5R) = Chandelier trail ``best_close -/+ 2.0 * ATR``,
  updated on each closed bar, ratcheting strictly forward and effective from the next bar.
  The hard TP is a 6R safety cap. Once the stop is locked at breakeven or better, the time
  barrier extends from 240 to 480 minutes. The *initial* stop and size are never changed.
* ``FULL_FIXED``: no partial close and no breakeven move - 100 % of the lots are held to the
  ticket's hard SL, hard TP or the vertical time barrier.
* ``FULL_TRAILING``: no partial close; at +1R the stop moves to entry + spread buffer, then the
  same closed-bar Chandelier trail as ``TRAILING_3PHASE`` (+1.5R activation, ``2.0 * ATR``,
  forward-only ratchet), the 6R TP safety cap and the once-only extended time barrier.

Per-bar ML confidence (Stage 3): if the strategy frame carries an optional ``meta_prob`` column,
each candidate's ``TradeSignal.meta_prob`` is read from its signal bar instead of the constant
``BacktestConfig.meta_prob``. A missing / non-finite value fails closed to ``0.0`` (below every
firewall floor => rejected). The firewall alone decides the floor, scaling and every guardrail.

Bar period: ``BacktestConfig.bar_minutes`` (15 = M15, 60 = H1) defines the "very next bar"
contiguity check. ``vertical_exit_minutes`` / ``tp_r_multiple`` optionally override the
firewall's ``RiskConfig`` - which still validates them against its own hard limits.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.data.dukascopy_loader import INSTRUMENTS, InstrumentSpec
from src.risk.firewall import (
    PARTIAL_MODE_SPLIT_50,
    USD_BETA_MAP,
    AccountMode,
    OpenPosition,
    PortfolioState,
    RejectCode,
    RiskConfig,
    RiskFirewall,
    TradeSignal,
)
from src.strategy.base import CausalStrategy

__all__ = [
    "PARTIAL_MODE_NONE",
    "BacktestConfig",
    "BacktestResult",
    "ExitMode",
    "Trade",
    "account_scaling",
    "apply_spread_multiplier",
    "run_backtest",
]

_PRICE_COLS: Final[tuple[str, ...]] = ("open", "high", "low", "close")
_ZERO: Final[Decimal] = Decimal(0)
#: Isolated arithmetic context (the caller's ambient decimal settings never leak in).
_DECIMAL_CTX: Final[Context] = Context(
    prec=28, rounding=ROUND_HALF_EVEN, traps=[InvalidOperation, DivisionByZero, Overflow]
)


class ExitMode(StrEnum):
    FIXED_TRIPLE_BARRIER = "FIXED_TRIPLE_BARRIER"
    TRAILING_3PHASE = "TRAILING_3PHASE"
    FULL_FIXED = "FULL_FIXED"
    FULL_TRAILING = "FULL_TRAILING"

    @property
    def books_partial(self) -> bool:
        """Closes 50 % at +1R (``SPLIT_50`` tickets)."""
        return self in (ExitMode.FIXED_TRIPLE_BARRIER, ExitMode.TRAILING_3PHASE)

    @property
    def locks_breakeven(self) -> bool:
        """Moves the stop to entry + spread buffer at +1R."""
        return self is not ExitMode.FULL_FIXED

    @property
    def trails(self) -> bool:
        """Chandelier trail past +1.5R, 6R TP cap, extended time barrier once locked."""
        return self in (ExitMode.TRAILING_3PHASE, ExitMode.FULL_TRAILING)


#: Partial mode recorded for exit modes that never partial-close.
PARTIAL_MODE_NONE: Final[str] = "NONE"


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    symbol: str
    exit_mode: ExitMode
    spread_multiplier: float = 1.0
    initial_equity: float = 10_000.0  # account currency (USD; USC for CENT accounts)
    commission_per_lot: float = 7.0  # ECN round-turn, USD per 1.0 *standard* lot
    meta_prob: float = 0.80  # Stage 2: fixed neutral value => 1.0x confidence scale, zero AI
    account_mode: AccountMode = AccountMode.STANDARD
    trail_activation_r: float = 1.5
    trail_atr_mult: float = 2.0
    trail_tp_cap_r: float = 6.0
    extended_vertical_minutes: int = 480
    #: Operational policy: once the 3-loss pause triggers it lasts until the next UTC day.
    reset_consecutive_losses_daily: bool = True
    #: ``False`` (live semantics): the 8 % DRAWDOWN_HALT is terminal - the account never trades
    #: again. ``True`` (research diagnostic): after each demotion, once flat, the book restarts
    #: in Paper Mode at ``initial_equity`` (every firewall rule unchanged) and the equity curve
    #: is stitched non-compounded, so the strategy's edge can still be measured year by year.
    paper_restart_on_demotion: bool = False
    #: Bar period in minutes (15 = M15, 60 = H1): entries need the very next bar of this size.
    bar_minutes: int = 15
    #: Optional firewall overrides (``None`` = RiskConfig default); validated by RiskConfig.
    vertical_exit_minutes: int | None = None
    tp_r_multiple: float | None = None

    def risk_config(self) -> RiskConfig:
        overrides: dict[str, Any] = {}
        if self.vertical_exit_minutes is not None:
            overrides["vertical_exit_minutes"] = self.vertical_exit_minutes
        if self.tp_r_multiple is not None:
            overrides["tp_r_multiple"] = self.tp_r_multiple
        return RiskConfig.for_account_mode(self.account_mode, **overrides)

    def __post_init__(self) -> None:
        if self.symbol not in INSTRUMENTS:
            raise ValueError(f"unknown symbol {self.symbol!r}")
        if not (math.isfinite(self.spread_multiplier) and self.spread_multiplier >= 1.0):
            raise ValueError("spread_multiplier must be finite and >= 1.0 (stress only widens)")
        if not self.initial_equity > 0:
            raise ValueError("initial_equity must be > 0")
        if self.trail_tp_cap_r <= self.trail_activation_r or self.trail_atr_mult <= 0:
            raise ValueError("invalid trailing parameters")
        if isinstance(self.bar_minutes, bool) or not (
            isinstance(self.bar_minutes, int) and 1 <= self.bar_minutes <= 1440
        ):
            raise ValueError("bar_minutes must be an int in [1, 1440]")
        self.risk_config()  # fail fast: RiskConfig rejects anything looser than its hard caps


@dataclass(slots=True)
class Trade:
    symbol: str
    direction: int
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_price: Decimal
    lots: Decimal
    initial_sl: Decimal
    tp: Decimal
    partial_price: Decimal
    partial_lots: Decimal
    partial_mode: str
    risk_amount: Decimal
    risk_pct: float
    sl_distance: Decimal
    spread_at_entry: Decimal
    spread_to_sl_ratio: float
    deadline: pd.Timestamp
    features: dict[str, float]
    atr_at_signal: float
    remaining: Decimal = _ZERO
    sl: Decimal = _ZERO
    phase: int = 1
    extended: bool = False
    best_close: float = float("nan")
    realized: Decimal = _ZERO  # cash P&L incl. commission
    partial_done: bool = False
    exit_time: pd.Timestamp | None = None
    exit_price: Decimal | None = None
    exit_reason: str = ""
    max_favorable_r: float = 0.0
    #: Worst adverse price excursion (in R, <= 0, commission excluded) traded before the exit.
    max_adverse_r: float = 0.0
    sl_history: list[tuple[pd.Timestamp, Decimal]] = field(default_factory=list)

    @property
    def r_multiple(self) -> float:
        return float(self.realized / self.risk_amount)

    def record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "symbol": self.symbol,
            "direction": self.direction,
            "signal_time": self.signal_time,
            "entry_time": self.entry_time,
            "exit_time": self.exit_time,
            "entry_price": float(self.entry_price),
            "exit_price": float(self.exit_price) if self.exit_price is not None else math.nan,
            "lots": float(self.lots),
            "initial_sl": float(self.initial_sl),
            "final_sl": float(self.sl),
            "tp": float(self.tp),
            "partial_price": float(self.partial_price),
            "partial_lots": float(self.partial_lots),
            "partial_mode": self.partial_mode,
            "partial_booked": self.partial_done,
            "max_phase": self.phase,
            "exit_reason": self.exit_reason,
            "pnl": float(self.realized),
            "risk_amount": float(self.risk_amount),
            "risk_pct": self.risk_pct,
            "r_multiple": self.r_multiple,
            "max_favorable_r": self.max_favorable_r,
            "mae_r": self.max_adverse_r,
            "sl_distance": float(self.sl_distance),
            "spread_at_entry": float(self.spread_at_entry),
            "spread_to_sl_ratio": self.spread_to_sl_ratio,
            "atr_at_signal": self.atr_at_signal,
            "holding_minutes": (
                (self.exit_time - self.entry_time).total_seconds() / 60.0
                if self.exit_time is not None
                else math.nan
            ),
        }
        rec.update(self.features)
        return rec


@dataclass(slots=True)
class BacktestResult:
    config: BacktestConfig
    trades: list[Trade]
    equity: pd.Series  # marked-to-market equity at each bar close
    rejections: Counter[str]
    candidates: int
    demotions: int
    demotion_times: list[pd.Timestamp]

    def trade_frame(self) -> pd.DataFrame:
        return pd.DataFrame([t.record() for t in self.trades])

    def export(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.config
        tag = f"{cfg.symbol}_{cfg.exit_mode.value}_{cfg.spread_multiplier:g}x"
        path = out_dir / f"{tag}.parquet"
        self.trade_frame().to_parquet(path)
        return path


# --------------------------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------------------------
def apply_spread_multiplier(bars: pd.DataFrame, multiplier: float, decimals: int) -> pd.DataFrame:
    """Widen the quoted spread by ``multiplier`` (>= 1.0), strictly against the trader.

    The extra half-spread comes from *synchronised* quotes only: ``open`` and ``close`` use their
    own Ask-Bid; ``high``/``low`` (whose Bid and Ask extrema need not be simultaneous) use the
    larger of the two. Bids move down (floored to the tick), Asks move up (ceiled), and each
    side's OHLC ordering ``low <= open, close <= high`` is preserved.
    """
    out = bars.copy()
    if multiplier == 1.0:
        return out
    scale = 10.0**decimals

    def extra(p: str) -> np.ndarray:
        gap = bars[f"ask_{p}"].to_numpy(dtype=float) - bars[f"bid_{p}"].to_numpy(dtype=float)
        return np.asarray((multiplier - 1.0) * np.maximum(gap, 0.0) / 2.0, dtype=float)

    extra_open, extra_close = extra("open"), extra("close")
    extra_hl = np.maximum(extra_open, extra_close)
    for p, ext in (("open", extra_open), ("close", extra_close), ("high", extra_hl),
                   ("low", extra_hl)):
        bid = bars[f"bid_{p}"].to_numpy(dtype=float) - ext
        ask = bars[f"ask_{p}"].to_numpy(dtype=float) + ext
        out[f"bid_{p}"] = np.floor(np.round(bid * scale, 6)) / scale
        out[f"ask_{p}"] = np.ceil(np.round(ask * scale, 6)) / scale
    for side in ("bid", "ask"):
        o, c = out[f"{side}_open"].to_numpy(), out[f"{side}_close"].to_numpy()
        out[f"{side}_high"] = np.maximum(out[f"{side}_high"].to_numpy(), np.maximum(o, c))
        out[f"{side}_low"] = np.minimum(out[f"{side}_low"].to_numpy(), np.minimum(o, c))
    out["spread"] = (out["ask_close"] - out["bid_close"]).round(decimals)
    return out


def account_scaling(mode: AccountMode, spec: InstrumentSpec) -> tuple[float, float]:
    """``(pip_value_per_lot, commission_factor)`` in the account's own lot and currency units.

    * ``STANDARD``: 1 lot = ``contract_size`` units, USD.
    * ``CENT``: 1 cent-lot = ``contract_size / 100`` units, valued in USC (x100) - same numbers.
    * ``UNITS``: 1 "lot" = 1 unit (1 oz XAUUSD, 1 FX base unit), USD.

    ``commission_factor`` converts USD-per-standard-lot commission into account units per lot.
    """
    mode = AccountMode(mode)
    if mode is AccountMode.STANDARD:
        units, ccy = spec.contract_size, 1.0
    elif mode is AccountMode.CENT:
        units, ccy = spec.contract_size / 100.0, 100.0
    else:
        units, ccy = 1.0, 1.0
    return spec.pip_size * units * ccy, units * ccy / spec.contract_size


def _dec(x: float) -> Decimal:
    return Decimal(str(x))


def _round_tick(value: Decimal, tick: Decimal, rounding: str) -> Decimal:
    return (value / tick).to_integral_value(rounding=rounding) * tick


# --------------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------------
class _Engine:
    def __init__(self, bars: pd.DataFrame, strategy_frame: pd.DataFrame, cfg: BacktestConfig):
        self.cfg = cfg
        self.spec: InstrumentSpec = INSTRUMENTS[cfg.symbol]
        self.tick = Decimal(1).scaleb(-self.spec.price_decimals)
        self.pip = _dec(self.spec.pip_size)
        pip_value, commission_factor = account_scaling(cfg.account_mode, self.spec)
        self.pip_value_f = pip_value
        self.commission_f = cfg.commission_per_lot * commission_factor
        self.pip_value = _dec(pip_value)
        self.usd_beta = USD_BETA_MAP[cfg.symbol]
        self.firewall = RiskFirewall(cfg.risk_config())
        self.bar_ns = int(pd.Timedelta(minutes=cfg.bar_minutes).value)
        self.vertical_minutes = self.firewall.config.vertical_exit_minutes
        self.halt_dd_pct = min(
            Decimal(str(t)) for t, scale in self.firewall.config.drawdown_tiers if scale == 0
        )

        stressed = apply_spread_multiplier(bars, cfg.spread_multiplier, self.spec.price_decimals)
        self.index = pd.DatetimeIndex(stressed.index)
        self.ts_ns = self.index.as_unit("ns").asi8.astype(np.int64)  # unit-safe (us vs ns)
        self.bo, self.bh, self.bl, self.bc = (
            stressed[f"bid_{p}"].to_numpy(dtype=float) for p in _PRICE_COLS
        )
        self.ao, self.ah, self.al, self.ac = (
            stressed[f"ask_{p}"].to_numpy(dtype=float) for p in _PRICE_COLS
        )
        self._bid = {"open": self.bo, "high": self.bh, "low": self.bl, "close": self.bc}
        self._ask = {"open": self.ao, "high": self.ah, "low": self.al, "close": self.ac}
        self.atr = strategy_frame["atr_14"].to_numpy(dtype=float)
        self.signal = strategy_frame["signal"].to_numpy(dtype=np.int64)
        self.feat_cols = [c for c in strategy_frame.columns if c.startswith("feat_")]
        self.feats = strategy_frame[self.feat_cols].to_numpy(dtype=float)
        #: Optional per-bar ML confidence (``None`` => the constant ``cfg.meta_prob``).
        self.meta: np.ndarray | None = (
            strategy_frame["meta_prob"].to_numpy(dtype=float)
            if "meta_prob" in strategy_frame.columns
            else None
        )

        self.cash = _dec(cfg.initial_equity)
        self.offset = _ZERO  # P&L carried from earlier (pre-demotion) segments
        self.peak = float(cfg.initial_equity)
        self.daily_start = float(cfg.initial_equity)
        self.last_close_equity = float(cfg.initial_equity)  # segment mark at the last bar close
        self.consecutive_losses = 0
        self.position: Trade | None = None
        self.trades: list[Trade] = []
        self.rejections: Counter[str] = Counter()
        self.candidates = 0
        self.demotions = 0
        #: Latched on an 8 % breach. Live: permanent. Paper: cleared by the restart once flat.
        self.halted = False
        self.demotion_times: list[pd.Timestamp] = []

    # ---- valuation ------------------------------------------------------------------------
    def _exit_px(self, j: int, field_: str) -> float:
        pos = self.position
        assert pos is not None
        side = self._bid if pos.direction == 1 else self._ask
        return float(side[field_][j])

    def _equity(self, j: int, field_: str) -> float:
        pos = self.position
        if pos is None:
            return float(self.cash)
        px = _dec(self._exit_px(j, field_))
        move = pos.direction * (px - pos.entry_price)
        floating = move / self.pip * self.pip_value * pos.remaining
        return float(self.cash + floating)

    # ---- fills ----------------------------------------------------------------------------
    def _close_lots(self, lots: Decimal, price: Decimal) -> None:
        pos = self.position
        assert pos is not None
        pnl = pos.direction * (price - pos.entry_price) / self.pip * self.pip_value * lots
        pos.realized += pnl
        pos.remaining -= lots
        self.cash += pnl

    def _finish(self, j: int, price: Decimal, reason: str) -> None:
        pos = self.position
        assert pos is not None
        self._close_lots(pos.remaining, price)
        pos.exit_time = self.index[j]
        pos.exit_price = price
        pos.exit_reason = reason
        if pos.realized < 0:
            self.consecutive_losses += 1
        elif pos.realized > 0:
            self.consecutive_losses = 0
        self.trades.append(pos)
        self.position = None
        self._mark(j, float(self.cash))

    def _stop_reason(self) -> str:
        pos = self.position
        assert pos is not None
        return {1: "SL", 2: "BE_STOP", 3: "TRAIL_STOP"}[pos.phase]

    def _set_sl(self, j: int, new_sl: Decimal) -> None:
        pos = self.position
        assert pos is not None
        if pos.direction * (new_sl - pos.sl) < 0:  # ratchet: never loosen
            raise RuntimeError("attempted to loosen a stop")
        if new_sl != pos.sl:
            pos.sl = new_sl
            pos.sl_history.append((self.index[j], new_sl))

    # ---- drawdown latch ---------------------------------------------------------------------
    def _mark(self, j: int, equity: float) -> None:
        """Update the high-water mark and latch the 8 % halt (bar closes, exits, entries)."""
        self.peak = max(self.peak, equity)
        if not self.halted:
            eff_peak = _dec(max(self.peak, self.daily_start))
            dd_pct = (eff_peak - _dec(equity)) / eff_peak * 100
            if dd_pct >= self.halt_dd_pct:
                self._breach(j)
        if self.halted and self.cfg.paper_restart_on_demotion and self.position is None:
            self._restart_paper()

    def _breach(self, j: int) -> None:
        self.halted = True
        self.demotions += 1
        self.demotion_times.append(self.index[j])

    # ---- per-bar position management -------------------------------------------------------
    def _credit_mfe(self, price: Decimal) -> None:
        pos = self.position
        assert pos is not None
        r = float(pos.direction * (price - pos.entry_price) / pos.sl_distance)
        pos.max_favorable_r = max(pos.max_favorable_r, r)

    def _debit_mae(self, price: Decimal) -> None:
        """Record an adverse excursion (open-trade trough) known to precede the exit."""
        pos = self.position
        assert pos is not None
        r = float(pos.direction * (price - pos.entry_price) / pos.sl_distance)
        pos.max_adverse_r = min(pos.max_adverse_r, r)

    def _take_partial(self, j: int) -> None:
        """+1R: book the partial at its limit (``SPLIT_50`` modes only); stop -> breakeven."""
        pos = self.position
        assert pos is not None
        if (
            self.cfg.exit_mode.books_partial
            and pos.partial_mode == PARTIAL_MODE_SPLIT_50
            and pos.partial_lots > 0
        ):
            self._close_lots(pos.partial_lots, pos.partial_price)
        pos.partial_done = True
        pos.phase = 2
        self._set_sl(j, pos.entry_price + pos.direction * pos.spread_at_entry)

    def _manage_open(self, j: int) -> None:
        """Bar ``j``'s OPEN, strictly in order: stop, partial, take-profit, time barrier."""
        pos = self.position
        if pos is None or self.index[j] <= pos.entry_time:
            return
        d = pos.direction
        px = _dec(self._exit_px(j, "open"))
        self._credit_mfe(px)
        self._debit_mae(px)
        if d * (px - pos.sl) <= 0:  # (a) gapped through the resting stop: fill at the open
            self._finish(j, px, self._stop_reason())
            return
        locks = self.cfg.exit_mode.locks_breakeven
        if locks and pos.phase == 1 and d * (px - pos.partial_price) >= 0:  # (b) through +1R
            self._take_partial(j)
        if d * (px - pos.tp) >= 0:  # (c) gapped through the hard TP: limit fill at the TP
            self._finish(j, pos.tp, "TP")
            return
        if self.index[j] >= pos.deadline:  # (d) vertical barrier
            if self.cfg.exit_mode.trails and pos.phase >= 2 and not pos.extended:
                pos.extended = True  # once only; an extension never shortens the barrier
                pos.deadline = max(
                    pos.deadline,
                    pos.entry_time + pd.Timedelta(minutes=self.cfg.extended_vertical_minutes),
                )
            if self.index[j] >= pos.deadline:
                self._finish(j, px, "TIME")

    def _manage_intrabar(self, j: int) -> None:
        """(e) Intrabar High/Low, worst case first: stop -> partial -> take-profit."""
        pos = self.position
        if pos is None:
            return
        d = pos.direction
        worst = _dec(self._exit_px(j, "low" if d == 1 else "high"))
        best = _dec(self._exit_px(j, "high" if d == 1 else "low"))
        if d * (worst - pos.sl) <= 0:  # stop first: this bar's favourable extreme is unknown
            self._debit_mae(pos.sl)  # prices beyond the stop trade after the exit
            self._finish(j, pos.sl, self._stop_reason())
            return
        self._debit_mae(worst)  # intrabar order unknown: count the bar's adverse extreme
        if (
            self.cfg.exit_mode.locks_breakeven
            and pos.phase == 1
            and d * (best - pos.partial_price) >= 0
        ):
            self._take_partial(j)
            if d * (worst - pos.sl) <= 0:  # both inside this bar: assume the worse order
                self._credit_mfe(pos.partial_price)
                self._finish(j, pos.sl, "BE_STOP")
                return
        if d * (best - pos.tp) >= 0:
            self._credit_mfe(pos.tp)
            self._finish(j, pos.tp, "TP")
            return
        self._credit_mfe(best)

    def _manage_close(self, j: int) -> None:
        """Bar-close bookkeeping for the trailing engine (effective from bar ``j+1``)."""
        pos = self.position
        if pos is None or not self.cfg.exit_mode.trails:
            return
        d = pos.direction
        close = self._exit_px(j, "close")
        pos.best_close = close if math.isnan(pos.best_close) else (
            max(pos.best_close, close) if d == 1 else min(pos.best_close, close)
        )
        if pos.phase == 2:
            gain_r = d * (_dec(close) - pos.entry_price) / pos.sl_distance
            if gain_r >= _dec(self.cfg.trail_activation_r):
                pos.phase = 3
        if pos.phase == 3 and math.isfinite(self.atr[j]) and self.atr[j] > 0:
            level = _dec(pos.best_close) - d * _dec(self.cfg.trail_atr_mult) * _dec(self.atr[j])
            level = _round_tick(level, self.tick, ROUND_FLOOR if d == 1 else ROUND_CEILING)
            if d * (level - pos.sl) > 0:
                self._set_sl(j, level)

    # ---- entries ----------------------------------------------------------------------------
    def _try_entry(self, i: int, j: int) -> None:
        """Signal on bar ``i`` -> firewall at bar ``j = i + 1`` open."""
        self.candidates += 1
        d = int(self.signal[i])
        now = self.index[j]
        equity = self._equity(j, "open")
        self._mark(j, equity)
        equity = self._equity(j, "open")  # a paper restart may have just re-based the book
        positions: tuple[OpenPosition, ...] = ()
        if self.position is not None:
            positions = (
                OpenPosition(
                    symbol=self.cfg.symbol,
                    direction=self.position.direction,
                    usd_beta=self.usd_beta,
                    risk_amount=float(self.position.risk_amount),
                ),
            )
        portfolio = PortfolioState(
            equity=equity,
            peak_equity=self.peak,
            daily_start_equity=self.daily_start,
            consecutive_losses=self.consecutive_losses,
            open_positions=positions,
        )
        meta_prob = self.cfg.meta_prob
        if self.meta is not None:
            raw = float(self.meta[i])
            meta_prob = raw if math.isfinite(raw) else 0.0  # no prediction => fail closed
        try:
            signal = TradeSignal.from_bid_ask(
                symbol=self.cfg.symbol,
                direction=d,
                bid=float(self.bo[j]),
                ask=float(self.ao[j]),
                atr_14=float(self.atr[i]),
                pip_value_per_lot=self.pip_value_f,
                meta_prob=meta_prob,
                usd_beta=self.usd_beta,
                is_news_blackout=False,  # rollover handled by session rules; no news feed yet
                price_decimals=self.spec.price_decimals,
                pip_size=self.spec.pip_size,
                commission_per_lot=self.commission_f,
            )
        except ValueError:
            self.rejections[RejectCode.INVALID_INPUT.value] += 1
            return
        decision = self.firewall.evaluate(signal, portfolio, now_utc=now.to_pydatetime())
        if decision.demote_to_paper and not self.halted:
            self._breach(j)
            self._mark(j, equity)  # paper: restart now if flat
        if self.halted:  # latched halt overrides any later approval
            code = "HALT_LATCHED" if decision.approved else decision.code.value
            self.rejections[code] += 1
            return
        if not decision.approved or decision.ticket is None:
            self.rejections[decision.code.value] += 1
            return
        self.rejections[RejectCode.APPROVED.value] += 1
        t = decision.ticket
        entry = _dec(t["entry_price"])
        sl_distance = _dec(t["sl_distance"])
        tp = _dec(t["broker_hard_tp"])
        if self.cfg.exit_mode.trails:
            rounding = ROUND_FLOOR if d == 1 else ROUND_CEILING
            tp = _round_tick(entry + d * _dec(self.cfg.trail_tp_cap_r) * sl_distance, self.tick,
                             rounding)
        lots = _dec(t["lots"])
        books_partial = self.cfg.exit_mode.books_partial
        vertical = t["vertical_exit_utc"]
        if isinstance(vertical, datetime):
            deadline = pd.Timestamp(vertical)
        else:
            deadline = now + pd.Timedelta(minutes=self.vertical_minutes)
        trade = Trade(
            symbol=self.cfg.symbol,
            direction=d,
            signal_time=self.index[i],
            entry_time=now,
            entry_price=entry,
            lots=lots,
            initial_sl=_dec(t["broker_hard_sl"]),
            tp=tp,
            partial_price=_dec(t["partial_50_price"]),
            partial_lots=_dec(t["partial_close_lots"]) if books_partial else _ZERO,
            partial_mode=str(t["partial_mode"]) if books_partial else PARTIAL_MODE_NONE,
            risk_amount=_dec(t["risk_amount"]),
            risk_pct=float(t["risk_pct"]),
            sl_distance=sl_distance,
            spread_at_entry=_dec(signal.live_spread),
            spread_to_sl_ratio=float(t["spread_to_sl_ratio"]),
            deadline=deadline,
            features={c: float(v) for c, v in zip(self.feat_cols, self.feats[i], strict=True)},
            atr_at_signal=float(self.atr[i]),
            remaining=lots,
            sl=_dec(t["broker_hard_sl"]),
        )
        trade.sl_history.append((now, trade.sl))
        commission = _dec(t["commission_amount"])
        trade.realized -= commission
        self.cash -= commission
        self.position = trade

    def _restart_paper(self) -> None:
        initial = _dec(self.cfg.initial_equity)
        self.offset += self.cash - initial
        self.cash = initial
        self.peak = self.daily_start = self.last_close_equity = float(initial)
        self.consecutive_losses = 0
        self.halted = False

    # ---- main loop --------------------------------------------------------------------------
    def run(self) -> BacktestResult:
        n = len(self.index)
        equity_curve = np.empty(n, dtype=float)
        day = -1
        days = (self.ts_ns // (86_400 * 10**9)).astype(np.int64)
        for j in range(n):
            if days[j] != day:  # UTC day change (even if the midnight bar itself is missing)
                day = int(days[j])
                # Prior day's closing mark: an overnight gap counts toward today's daily loss.
                self.daily_start = self.last_close_equity
                # A triggered 3-loss pause is served until the next UTC day; a streak that has
                # not yet reached the limit carries over (losses spanning days still count).
                if (
                    self.cfg.reset_consecutive_losses_daily
                    and self.consecutive_losses >= self.firewall.config.max_consecutive_losses
                ):
                    self.consecutive_losses = 0
            self._manage_open(j)
            i = j - 1
            if i >= 0 and self.signal[i] != 0 and self.ts_ns[j] - self.ts_ns[i] == self.bar_ns:
                self._try_entry(i, j)
            elif i >= 0 and self.signal[i] != 0:
                self.candidates += 1
                self.rejections["NO_CONTIGUOUS_NEXT_BAR"] += 1
            self._manage_intrabar(j)
            self._manage_close(j)
            self._mark(j, self._equity(j, "close"))
            self.last_close_equity = self._equity(j, "close")
            equity_curve[j] = float(self.offset) + self.last_close_equity
        if self.position is not None:
            self._finish(n - 1, _dec(self._exit_px(n - 1, "close")), "END_OF_DATA")
            equity_curve[-1] = float(self.offset + self.cash)
        return BacktestResult(
            config=self.cfg,
            trades=self.trades,
            equity=pd.Series(equity_curve, index=self.index, name="equity"),
            rejections=self.rejections,
            candidates=self.candidates,
            demotions=self.demotions,
            demotion_times=self.demotion_times,
        )


def run_backtest(
    bars: pd.DataFrame,
    strategy: CausalStrategy,
    cfg: BacktestConfig,
    *,
    strategy_frame: pd.DataFrame | None = None,
) -> BacktestResult:
    """Run one configuration. Signals are computed on the *unstressed* bars (mid prices)."""
    if strategy.symbol != cfg.symbol:
        raise ValueError(f"strategy is for {strategy.symbol}, config for {cfg.symbol}")
    frame = strategy.compute(bars) if strategy_frame is None else strategy_frame
    if not frame.index.equals(bars.index):
        raise ValueError("strategy frame must be aligned with the bars")
    with localcontext(_DECIMAL_CTX):
        return _Engine(bars, frame, cfg).run()
