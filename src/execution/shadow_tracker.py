"""Stage 5: counterfactual shadow tracker - an unbiased label for EVERY ``gold_pullback`` signal.

The paper account only trades the signals that survive every gate (ML floor, news, pause, halt,
drift shield, one-trade-per-symbol). Training a Challenger only on those would be a biased,
self-selected sample. The shadow tracker therefore follows every raw candidate on an
**isolated $10,000 STANDARD reference unit**, exactly as the frozen labeller
(:func:`src.ml.meta_labeler.label_candidates`) does:

* fill at the open of the very next H1 bar through ``TradeSignal.from_bid_ask`` (Ask for a BUY,
  Bid for a SELL) + :meth:`RiskFirewall.evaluate` on a fresh portfolio (equity = peak = daily
  start = $10,000, no open positions, no losses), ``meta_prob = 0.80`` (1.0x size, the
  labeller's ``BacktestConfig`` default), ``is_news_blackout = False``, $7/lot ECN commission,
  TP 2.5R, 24 h vertical barrier (``paper_risk_config``);
* resolve with the certified Stage 2.0.1 ``FULL_FIXED`` exit order: open-gap SL -> open-gap TP
  -> vertical deadline (all at bar OPEN, only after the entry bar) -> intrabar SL-first ->
  intrabar TP. ``mae_r`` follows the engine's ``_debit_mae`` exactly.

So ``net_r`` / ``mae_r`` / ``label_y`` are bit-identical to an isolated ``run_backtest`` of the
same signal (asserted by the Stage 5 tests) - and they never touch the paper account's equity,
peak, loss streak, positions or the engine parity of the real book.

Lifecycle: ``PENDING_FILL`` (registered at the signal bar's close, with the signal-bar features
and the champion's prediction) -> ``OPEN`` (reference fill) -> ``RESOLVED``; ``VOID`` if the next
processed bar is not contiguous or even the reference ticket is refused (spread guard, ...).
All functions here are pure: the broker persists their output inside its per-bar commit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import Final

import pandas as pd

from src.backtest.engine import account_scaling
from src.data.dukascopy_loader import INSTRUMENTS, InstrumentSpec
from src.execution.state import ShadowSignal, ShadowStatus
from src.risk.firewall import (
    USD_BETA_MAP,
    AccountMode,
    PortfolioState,
    RejectCode,
    RiskConfig,
    RiskFirewall,
    TradeSignal,
)
from src.strategy.base import H1_DELTA

__all__ = [
    "REFERENCE_COMMISSION_PER_LOT",
    "REFERENCE_EQUITY",
    "REFERENCE_META_PROB",
    "ShadowBar",
    "ShadowTracker",
    "features_to_json",
    "json_to_features",
]

REFERENCE_EQUITY: Final[float] = 10_000.0
#: ``label_candidates`` runs the engine with ``BacktestConfig.meta_prob`` = 0.80 (1.0x size).
REFERENCE_META_PROB: Final[float] = 0.80
REFERENCE_COMMISSION_PER_LOT: Final[float] = 7.0
_DECIMAL_CTX: Final[Context] = Context(
    prec=28, rounding=ROUND_HALF_EVEN, traps=[InvalidOperation, DivisionByZero, Overflow]
)


def _d(x: float) -> Decimal:
    return Decimal(str(x))


def features_to_json(row: Mapping[str, float] | None) -> str | None:
    """Stable JSON of a feature row; non-finite values become ``null`` (=> scored fail-closed)."""
    if row is None:
        return None
    clean = {str(k): (float(v) if math.isfinite(float(v)) else None) for k, v in row.items()}
    return json.dumps(clean, sort_keys=True, allow_nan=False)


def json_to_features(text: str | None) -> dict[str, float] | None:
    if text is None:
        return None
    raw = json.loads(text)
    if not isinstance(raw, dict):
        return None
    return {str(k): (math.nan if v is None else float(v)) for k, v in raw.items()}


@dataclass(frozen=True, slots=True)
class ShadowBar:
    """One closed H1 bar's Bid/Ask OHLC (labelled by its open time)."""

    ts: pd.Timestamp
    bid_open: float
    bid_high: float
    bid_low: float
    ask_open: float
    ask_high: float
    ask_low: float


class ShadowTracker:
    """Pure state machine for the isolated reference unit (one per symbol)."""

    def __init__(self, symbol: str = "XAUUSD", config: RiskConfig | None = None) -> None:
        self.symbol = symbol
        self.spec: InstrumentSpec = INSTRUMENTS[symbol]
        cfg = config or RiskConfig.for_account_mode(
            AccountMode.STANDARD, tp_r_multiple=2.5, vertical_exit_minutes=1440
        )
        self.firewall = RiskFirewall(cfg)
        self.vertical = pd.Timedelta(minutes=cfg.vertical_exit_minutes)
        self.pip = _d(self.spec.pip_size)
        pip_value, commission_factor = account_scaling(AccountMode.STANDARD, self.spec)
        self.pip_value_f = pip_value
        self.pip_value = _d(pip_value)
        self.commission_f = REFERENCE_COMMISSION_PER_LOT * commission_factor
        self.usd_beta = USD_BETA_MAP[symbol]

    # ---- lifecycle -------------------------------------------------------------------------
    def register(
        self,
        signal_bar_utc: pd.Timestamp,
        direction: int,
        signal_atr: float,
        *,
        features: Mapping[str, float] | None,
        champion_model_id: str | None,
        champion_meta_prob_eq: float | None,
        champion_p_win: float | None,
    ) -> ShadowSignal:
        """A candidate known at its signal bar's close: ``PENDING_FILL`` for the next bar."""
        if direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")
        ts = pd.Timestamp(signal_bar_utc)

        def fin(x: float | None) -> float | None:
            return None if x is None or not math.isfinite(x) else float(x)

        return ShadowSignal(
            signal_bar_utc=ts,
            entry_bar_utc=ts + H1_DELTA,
            symbol=self.symbol,
            direction=int(direction),
            signal_atr=float(signal_atr),
            status=ShadowStatus.PENDING_FILL,
            features_json=features_to_json(features),
            champion_model_id=champion_model_id,
            champion_meta_prob_eq=fin(champion_meta_prob_eq),
            champion_p_win=fin(champion_p_win),
        )

    def fill(self, sig: ShadowSignal, bar: ShadowBar, *, was_executed: bool) -> ShadowSignal:
        """Reference fill at ``bar``'s OPEN (``label_candidates`` / ``_Engine._try_entry``)."""
        if sig.status is not ShadowStatus.PENDING_FILL:
            raise ValueError("only a PENDING_FILL shadow can be filled")
        if bar.ts - sig.signal_bar_utc != H1_DELTA:
            return replace(sig, status=ShadowStatus.VOID, exit_reason="NO_CONTIGUOUS_NEXT_BAR",
                           was_executed=False)
        with localcontext(_DECIMAL_CTX):
            try:
                signal = TradeSignal.from_bid_ask(
                    symbol=self.symbol,
                    direction=sig.direction,
                    bid=float(bar.bid_open),
                    ask=float(bar.ask_open),
                    atr_14=float(sig.signal_atr),
                    pip_value_per_lot=self.pip_value_f,
                    meta_prob=REFERENCE_META_PROB,
                    usd_beta=self.usd_beta,
                    is_news_blackout=False,
                    price_decimals=self.spec.price_decimals,
                    pip_size=self.spec.pip_size,
                    commission_per_lot=self.commission_f,
                )
            except ValueError:
                return replace(sig, status=ShadowStatus.VOID,
                               exit_reason=RejectCode.INVALID_INPUT.value, was_executed=False)
            fresh = PortfolioState(
                equity=REFERENCE_EQUITY,
                peak_equity=REFERENCE_EQUITY,
                daily_start_equity=REFERENCE_EQUITY,
                consecutive_losses=0,
                open_positions=(),
            )
            decision = self.firewall.evaluate(signal, fresh, now_utc=bar.ts.to_pydatetime())
            if not decision.approved or decision.ticket is None:
                return replace(sig, status=ShadowStatus.VOID, exit_reason=decision.code.value,
                               was_executed=False)
            t = decision.ticket
            vertical = t["vertical_exit_utc"]
            deadline = (pd.Timestamp(vertical) if isinstance(vertical, datetime)
                        else bar.ts + self.vertical)
            commission = _d(t["commission_amount"])
            return replace(
                sig,
                status=ShadowStatus.OPEN,
                entry_bar_utc=bar.ts,
                was_executed=bool(was_executed),
                entry_price=_d(t["entry_price"]),
                sl_price=_d(t["broker_hard_sl"]),
                tp_price=_d(t["broker_hard_tp"]),
                vertical_exit_utc=deadline.tz_convert("UTC"),
                ref_lots=_d(t["lots"]),
                ref_risk_amount=_d(t["risk_amount"]),
                ref_commission=commission,
                ref_sl_distance=_d(t["sl_distance"]),
                mae_r=0.0,
            )

    # ---- exits (FULL_FIXED, certified order) ----------------------------------------------
    @staticmethod
    def _parts(sig: ShadowSignal) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal,
                                          pd.Timestamp]:
        if (sig.entry_price is None or sig.sl_price is None or sig.tp_price is None
                or sig.ref_lots is None or sig.ref_risk_amount is None
                or sig.ref_sl_distance is None or sig.vertical_exit_utc is None):
            raise ValueError(f"OPEN shadow {sig.signal_bar_utc} is missing its reference ticket")
        return (sig.entry_price, sig.sl_price, sig.tp_price, sig.ref_lots, sig.ref_risk_amount,
                sig.ref_sl_distance, sig.vertical_exit_utc)

    def _mae(self, sig: ShadowSignal, price: Decimal) -> float:
        parts = self._parts(sig)
        r = float(sig.direction * (price - parts[0]) / parts[5])
        return min(sig.mae_r, r)

    def _resolve(self, sig: ShadowSignal, ts: pd.Timestamp, price: Decimal, reason: str,
                 mae_r: float) -> ShadowSignal:
        entry, _, _, lots, risk, _, _ = self._parts(sig)
        commission = sig.ref_commission if sig.ref_commission is not None else Decimal(0)
        pnl = sig.direction * (price - entry) / self.pip * self.pip_value * lots
        realized = (Decimal(0) - commission) + pnl  # the engine's running ``Trade.realized``
        return replace(
            sig,
            status=ShadowStatus.RESOLVED,
            exit_bar_utc=pd.Timestamp(ts),
            exit_price=price,
            exit_reason=reason,
            net_pnl_ref=realized,
            net_r=float(realized / risk),
            mae_r=mae_r,
            label_y=int(realized > 0),
        )

    def manage_open(self, sig: ShadowSignal, bar: ShadowBar) -> ShadowSignal:
        """Bar OPEN (strictly after the entry bar): gap SL -> gap TP -> vertical deadline."""
        if sig.status is not ShadowStatus.OPEN or bar.ts <= sig.entry_bar_utc:
            return sig
        with localcontext(_DECIMAL_CTX):
            _, sl, tp, _, _, _, deadline = self._parts(sig)
            d = sig.direction
            px = _d(bar.bid_open if d == 1 else bar.ask_open)
            mae = self._mae(sig, px)
            if d * (px - sl) <= 0:
                return self._resolve(sig, bar.ts, px, "SL", mae)
            if d * (px - tp) >= 0:
                return self._resolve(sig, bar.ts, tp, "TP", mae)
            if bar.ts >= deadline:
                return self._resolve(sig, bar.ts, px, "TIME", mae)
            return replace(sig, mae_r=mae)

    def manage_intrabar(self, sig: ShadowSignal, bar: ShadowBar) -> ShadowSignal:
        """Intrabar High/Low, worst case first: SL, then TP (also on the entry bar)."""
        if sig.status is not ShadowStatus.OPEN:
            return sig
        with localcontext(_DECIMAL_CTX):
            _, sl, tp, _, _, _, _ = self._parts(sig)
            d = sig.direction
            worst = _d(bar.bid_low if d == 1 else bar.ask_high)
            best = _d(bar.bid_high if d == 1 else bar.ask_low)
            if d * (worst - sl) <= 0:
                return self._resolve(sig, bar.ts, sl, "SL", self._mae(sig, sl))
            mae = self._mae(sig, worst)
            if d * (best - tp) >= 0:
                return self._resolve(sig, bar.ts, tp, "TP", mae)
            return replace(sig, mae_r=mae)

    def step(
        self,
        active: Sequence[ShadowSignal],
        bar: ShadowBar,
        *,
        executed_signal_bars: frozenset[pd.Timestamp] = frozenset(),
    ) -> list[ShadowSignal]:
        """Advance every PENDING_FILL / OPEN row through ``bar``; return the rows that changed.

        Order (as in the engine): exits at the OPEN for rows filled earlier, then reference
        fills at this OPEN, then the intrabar check for every open row (incl. new fills).
        """
        rows: list[ShadowSignal] = []
        for sig in active:
            new = sig
            if sig.status is ShadowStatus.OPEN:
                new = self.manage_open(sig, bar)
            elif sig.status is ShadowStatus.PENDING_FILL:
                new = self.fill(sig, bar,
                                was_executed=sig.signal_bar_utc in executed_signal_bars)
            rows.append(new)
        out: list[ShadowSignal] = []
        for before, sig in zip(active, rows, strict=True):
            new = self.manage_intrabar(sig, bar)
            if new != before:
                out.append(new)
        return out
