"""Zero-leakage, bar-by-bar Bid/Ask backtest engine gated by :class:`RiskFirewall`.

Execution model (no look-ahead, conservative fills):

* A strategy signal on bar ``t`` (known at ``t``'s close) is executed at bar ``t+1``'s **open**,
  and only if ``t+1`` is the very next 15-minute bar (no fills across weekend / data gaps).
* EVERY candidate goes through ``RiskFirewall.evaluate`` with ``TradeSignal.from_bid_ask`` built
  from bar ``t+1``'s ``bid_open``/``ask_open``; the ticket is honoured verbatim (lots, SL, TP,
  partial, vertical barrier). The firewall sees marked-to-market equity, a rolling peak, the
  UTC-midnight ``daily_start_equity`` and the live ``consecutive_losses`` counter.
* Longs fill at the Ask and exit on Bid prices; shorts fill at the Bid and exit on Ask prices.
* Stops gapped through at the bar open fill at the (worse) open; take-profit / partial limits
  fill at their limit price (never better).
* Worst-case intrabar ordering: if one bar touches the stop AND the partial / take-profit, the
  stop is assumed to have hit first. When the +1R partial and the new breakeven stop are both
  inside one bar, the remainder is assumed stopped at breakeven.
* Round-turn commission is charged on the full size at entry.

Exit engines:

* ``FIXED_TRIPLE_BARRIER``: ticket SL (1.5 ATR), +1R partial (``SPLIT_50``) or breakeven-only
  (``BREAKEVEN_ONLY``) then SL -> entry + spread buffer, ticket TP (2R), 240-min time barrier.
* ``TRAILING_3PHASE``: phase 1 = ticket SL; phase 2 (+1R) = same partial / breakeven lock;
  phase 3 (a bar *closes* beyond +1.5R) = Chandelier trail ``best_close -/+ 2.0 * ATR``,
  updated on each closed bar, ratcheting strictly forward and effective from the next bar.
  The hard TP is a 6R safety cap. Once the stop is locked at breakeven or better, the time
  barrier extends from 240 to 480 minutes. The *initial* stop and size are never changed.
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
from src.strategy.base import BAR_DELTA, CausalStrategy

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "ExitMode",
    "Trade",
    "apply_spread_multiplier",
    "run_backtest",
]

_PRICE_COLS: Final[tuple[str, ...]] = ("open", "high", "low", "close")
_BAR_NS: Final[int] = int(BAR_DELTA.value)
_ZERO: Final[Decimal] = Decimal(0)
#: Isolated arithmetic context (the caller's ambient decimal settings never leak in).
_DECIMAL_CTX: Final[Context] = Context(
    prec=28, rounding=ROUND_HALF_EVEN, traps=[InvalidOperation, DivisionByZero, Overflow]
)


class ExitMode(StrEnum):
    FIXED_TRIPLE_BARRIER = "FIXED_TRIPLE_BARRIER"
    TRAILING_3PHASE = "TRAILING_3PHASE"


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    symbol: str
    exit_mode: ExitMode
    spread_multiplier: float = 1.0
    initial_equity: float = 10_000.0
    commission_per_lot: float = 7.0  # ECN round-turn, USD per 1.0 lot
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

    def __post_init__(self) -> None:
        if self.symbol not in INSTRUMENTS:
            raise ValueError(f"unknown symbol {self.symbol!r}")
        if not (math.isfinite(self.spread_multiplier) and self.spread_multiplier >= 1.0):
            raise ValueError("spread_multiplier must be finite and >= 1.0 (stress only widens)")
        if not self.initial_equity > 0:
            raise ValueError("initial_equity must be > 0")
        if self.trail_tp_cap_r <= self.trail_activation_r or self.trail_atr_mult <= 0:
            raise ValueError("invalid trailing parameters")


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
    """Widen every Bid/Ask pair symmetrically around its mid by ``multiplier`` (>= 1.0).

    Bid is floored and Ask ceiled to the tick grid (never narrower than requested).
    """
    out = bars.copy()
    if multiplier == 1.0:
        return out
    scale = 10.0**decimals
    for p in _PRICE_COLS:
        b = bars[f"bid_{p}"].to_numpy(dtype=float)
        a = bars[f"ask_{p}"].to_numpy(dtype=float)
        mid = (a + b) / 2.0
        half = (a - b) / 2.0 * multiplier
        out[f"bid_{p}"] = np.floor(np.round((mid - half) * scale, 6)) / scale
        out[f"ask_{p}"] = np.ceil(np.round((mid + half) * scale, 6)) / scale
    for side in ("bid", "ask"):
        cols = [f"{side}_{p}" for p in _PRICE_COLS]
        out[f"{side}_high"] = out[cols].max(axis=1)
        out[f"{side}_low"] = out[cols].min(axis=1)
    out["spread"] = (out["ask_close"] - out["bid_close"]).round(decimals)
    return out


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
        self.pip_value = _dec(self.spec.pip_value_per_lot)
        self.commission = _dec(cfg.commission_per_lot)
        self.usd_beta = USD_BETA_MAP[cfg.symbol]
        self.firewall = RiskFirewall(RiskConfig.for_account_mode(cfg.account_mode))
        self.vertical_minutes = self.firewall.config.vertical_exit_minutes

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

        self.cash = _dec(cfg.initial_equity)
        self.offset = _ZERO  # P&L carried from earlier (pre-demotion) segments
        self.peak = float(cfg.initial_equity)
        self.daily_start = float(cfg.initial_equity)
        self.consecutive_losses = 0
        self.position: Trade | None = None
        self.trades: list[Trade] = []
        self.rejections: Counter[str] = Counter()
        self.candidates = 0
        self.demotions = 0
        self.demoted = False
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

    # ---- per-bar position management -------------------------------------------------------
    def _manage_open(self, j: int) -> None:
        """Events at bar ``j``'s open: gapped stop, time barrier, gapped take-profit."""
        pos = self.position
        if pos is None or self.index[j] <= pos.entry_time:
            return
        d = pos.direction
        px = _dec(self._exit_px(j, "open"))
        if d * (px - pos.sl) <= 0:
            self._finish(j, px, self._stop_reason())
            return
        if self.index[j] >= pos.deadline:
            if (
                self.cfg.exit_mode is ExitMode.TRAILING_3PHASE
                and pos.phase >= 2
                and not pos.extended
            ):
                pos.extended = True
                pos.deadline = pos.entry_time + pd.Timedelta(
                    minutes=self.cfg.extended_vertical_minutes
                )
            if self.index[j] >= pos.deadline:
                self._finish(j, px, "TIME")
                return
        if d * (px - pos.tp) >= 0:
            self._finish(j, pos.tp, "TP")

    def _manage_intrabar(self, j: int) -> None:
        pos = self.position
        if pos is None:
            return
        d = pos.direction
        worst = _dec(self._exit_px(j, "low" if d == 1 else "high"))
        best = _dec(self._exit_px(j, "high" if d == 1 else "low"))
        pos.max_favorable_r = max(
            pos.max_favorable_r, float(d * (best - pos.entry_price) / pos.sl_distance)
        )
        if d * (worst - pos.sl) <= 0:  # worst case: the stop is hit first
            self._finish(j, pos.sl, self._stop_reason())
            return
        if pos.phase == 1 and d * (best - pos.partial_price) >= 0:
            if pos.partial_mode == PARTIAL_MODE_SPLIT_50 and pos.partial_lots > 0:
                self._close_lots(pos.partial_lots, pos.partial_price)
            pos.partial_done = True
            pos.phase = 2
            be = pos.entry_price + d * pos.spread_at_entry
            self._set_sl(j, be)
            if d * (worst - pos.sl) <= 0:  # both inside this bar: assume the worse order
                self._finish(j, pos.sl, "BE_STOP")
                return
        if d * (best - pos.tp) >= 0:
            self._finish(j, pos.tp, "TP")

    def _manage_close(self, j: int) -> None:
        """Bar-close bookkeeping for the trailing engine (effective from bar ``j+1``)."""
        pos = self.position
        if pos is None or self.cfg.exit_mode is not ExitMode.TRAILING_3PHASE:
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
        self.peak = max(self.peak, equity)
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
        try:
            signal = TradeSignal.from_bid_ask(
                symbol=self.cfg.symbol,
                direction=d,
                bid=float(self.bo[j]),
                ask=float(self.ao[j]),
                atr_14=float(self.atr[i]),
                pip_value_per_lot=self.spec.pip_value_per_lot,
                meta_prob=self.cfg.meta_prob,
                usd_beta=self.usd_beta,
                is_news_blackout=False,  # rollover handled by session rules; no news feed yet
                price_decimals=self.spec.price_decimals,
                pip_size=self.spec.pip_size,
                commission_per_lot=self.cfg.commission_per_lot,
            )
        except ValueError:
            self.rejections[RejectCode.INVALID_INPUT.value] += 1
            return
        decision = self.firewall.evaluate(signal, portfolio, now_utc=now.to_pydatetime())
        if decision.demote_to_paper and not self.demoted:
            self.demoted = True
            self.demotions += 1
            self.demotion_times.append(now)
        if decision.demote_to_paper and self.cfg.paper_restart_on_demotion and (
            self.position is None
        ):
            self._restart_paper()
        if not decision.approved or decision.ticket is None:
            self.rejections[decision.code.value] += 1
            return
        self.rejections[RejectCode.APPROVED.value] += 1
        t = decision.ticket
        entry = _dec(t["entry_price"])
        sl_distance = _dec(t["sl_distance"])
        tp = _dec(t["broker_hard_tp"])
        if self.cfg.exit_mode is ExitMode.TRAILING_3PHASE:
            rounding = ROUND_FLOOR if d == 1 else ROUND_CEILING
            tp = _round_tick(entry + d * _dec(self.cfg.trail_tp_cap_r) * sl_distance, self.tick,
                             rounding)
        lots = _dec(t["lots"])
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
            partial_lots=_dec(t["partial_close_lots"]),
            partial_mode=str(t["partial_mode"]),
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
        self.peak = self.daily_start = float(initial)
        self.consecutive_losses = 0
        self.demoted = False

    # ---- main loop --------------------------------------------------------------------------
    def run(self) -> BacktestResult:
        n = len(self.index)
        equity_curve = np.empty(n, dtype=float)
        day = -1
        days = (self.ts_ns // (86_400 * 10**9)).astype(np.int64)
        for j in range(n):
            if days[j] != day:  # UTC midnight reset (first bar of the new day, at its open)
                day = int(days[j])
                self.daily_start = self._equity(j, "open")
                # A triggered 3-loss pause is served until the next UTC day; a streak that has
                # not yet reached the limit carries over (losses spanning days still count).
                if (
                    self.cfg.reset_consecutive_losses_daily
                    and self.consecutive_losses >= self.firewall.config.max_consecutive_losses
                ):
                    self.consecutive_losses = 0
            self._manage_open(j)
            i = j - 1
            if i >= 0 and self.signal[i] != 0 and self.ts_ns[j] - self.ts_ns[i] == _BAR_NS:
                self._try_entry(i, j)
            elif i >= 0 and self.signal[i] != 0:
                self.candidates += 1
                self.rejections["NO_CONTIGUOUS_NEXT_BAR"] += 1
            self._manage_intrabar(j)
            self._manage_close(j)
            segment_equity = self._equity(j, "close")
            self.peak = max(self.peak, segment_equity)
            equity_curve[j] = float(self.offset) + segment_equity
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
