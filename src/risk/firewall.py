"""Deterministic pre-trade risk firewall (the symbolic half of the Neuro-Symbolic stack).

The ML layer may only supply ``TradeSignal.meta_prob``. Everything in this module is pure,
deterministic arithmetic: identical inputs always yield an identical :class:`RiskDecision`.
There is no randomness, no wall-clock read (``now_utc`` is injected) and no I/O.

Invariants enforced (see ``CLAUDE.md`` / ``AGENTS.md``):

* ZERO Martingale / grid: max one open trade per symbol; risk multipliers never increase as a
  function of losses.
* Base risk <= 1.0 % of equity, scaled only *down* by confidence (0.6x..1.0x) and drawdown.
* Net correlated USD exposure across all open positions <= 1.5 % of *current* equity.
* Gross open risk (sum of every open trade's cash risk, hedged or not) <= 3.0 % of equity.
* All-in risk: realised risk = SL loss + round-turn commission, never above the budget.
* Daily loss kill-switch at -2.0 %; pause after 3 consecutive losses.
* Drawdown throttle: >=3 % -> 0.5x, >=5 % -> 0.25x, >=8 % -> 0.0x (halt, demote to Paper Mode).
  Account-level kill-switches are evaluated *before* the signal is parsed, so corrupted signal
  data can never mask a halt.
* Spread guard: reject if ``live_spread / sl_distance > 0.12``.
* Only symbols in ``RiskConfig.symbol_registry`` may trade or be netted.
* Every approved ticket carries a broker-side hard SL/TP, a 1R (1:1) 50 % partial level and a
  triple-barrier vertical (time) exit. At the broker minimum lot (cannot split 50 %), the
  +1R level instead moves the SL to breakeven (``partial_mode == "BREAKEVEN_ONLY"``).

Units
-----
* Every ``*_pct`` value is in **percent** (``1.0`` == 1 %).
* ``entry_price``, ``atr_14``, ``live_spread``, ``pip_size`` and ``tick_size`` are in quote
  price units. ``entry_price`` is the *executable* quote: Ask for a BUY, Bid for a SELL.
* ``pip_value_per_lot`` is the account-currency P&L of a one-pip move for 1.0 lot at entry.

All money / price arithmetic uses :class:`decimal.Decimal` built from ``str(float)`` inside an
isolated 28-digit context, so lot flooring and tick rounding are exact and immune to the
caller's ambient ``decimal`` settings.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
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
from typing import Any, Final

__all__ = [
    "DEFAULT_VERTICAL_EXIT_MINUTES",
    "HARD_DRAWDOWN_TIERS",
    "HARD_MAX_BASE_RISK_PCT",
    "HARD_MAX_CONSECUTIVE_LOSSES",
    "HARD_MAX_DAILY_LOSS_PCT",
    "HARD_MAX_GROSS_OPEN_RISK_PCT",
    "HARD_MAX_NET_USD_EXPOSURE_PCT",
    "HARD_MAX_SPREAD_TO_SL_RATIO",
    "HARD_MIN_META_PROB_FLOOR",
    "MAX_CONFIDENCE_SCALE",
    "MIN_CONFIDENCE_SCALE",
    "PARTIAL_CLOSE_FRACTION",
    "PARTIAL_MODE_BREAKEVEN_ONLY",
    "PARTIAL_MODE_SPLIT_50",
    "PARTIAL_R_MULTIPLE",
    "USD_BETA_MAP",
    "AccountMode",
    "OpenPosition",
    "PortfolioState",
    "RejectCode",
    "RiskConfig",
    "RiskDecision",
    "RiskFirewall",
    "TradeSignal",
]

# --------------------------------------------------------------------------------------------
# NON-NEGOTIABLE hard limits. RiskConfig may be configured *tighter*, never looser.
# --------------------------------------------------------------------------------------------
HARD_MAX_BASE_RISK_PCT: Final[float] = 1.0
HARD_MAX_NET_USD_EXPOSURE_PCT: Final[float] = 1.5
HARD_MAX_GROSS_OPEN_RISK_PCT: Final[float] = 3.0
HARD_MAX_DAILY_LOSS_PCT: Final[float] = 2.0
HARD_MAX_CONSECUTIVE_LOSSES: Final[int] = 3
HARD_MAX_SPREAD_TO_SL_RATIO: Final[float] = 0.12
HARD_MIN_META_PROB_FLOOR: Final[float] = 0.62
#: ``(drawdown threshold %, risk multiplier)``; a tier applies when drawdown >= threshold.
HARD_DRAWDOWN_TIERS: Final[tuple[tuple[float, float], ...]] = (
    (3.0, 0.5),
    (5.0, 0.25),
    (8.0, 0.0),
)
MIN_CONFIDENCE_SCALE: Final[Decimal] = Decimal("0.6")
MAX_CONFIDENCE_SCALE: Final[Decimal] = Decimal("1.0")
#: 1:1 partial booking level (+1R) where 50 % of the position is closed.
PARTIAL_R_MULTIPLE: Final[Decimal] = Decimal("1")
PARTIAL_CLOSE_FRACTION: Final[Decimal] = Decimal("0.5")
#: Ticket ``partial_mode`` values: close 50 % at +1R, or (min-lot only) move SL to breakeven.
PARTIAL_MODE_SPLIT_50: Final[str] = "SPLIT_50"
PARTIAL_MODE_BREAKEVEN_ONLY: Final[str] = "BREAKEVEN_ONLY"
DEFAULT_VERTICAL_EXIT_MINUTES: Final[int] = 240
_MAX_VERTICAL_EXIT_MINUTES: Final[int] = 1440
_MAX_PRICE_DECIMALS: Final[int] = 10

#: Default symbol registry: USD beta of a LONG position (``-1`` => long the symbol is short
#: USD, ``+1`` => long USD). Only registered symbols may trade or be netted.
USD_BETA_MAP: Final[Mapping[str, int]] = {
    "XAUUSD": -1,
    "EURUSD": -1,
    "GBPUSD": -1,
    "USDJPY": 1,
    "USDCHF": 1,
}

_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z0-9]{3,12}$")
_HUNDRED: Final[Decimal] = Decimal(100)
_ZERO: Final[Decimal] = Decimal(0)
_ONE: Final[Decimal] = Decimal(1)

#: Isolated arithmetic context: the caller's ambient ``decimal`` context (e.g. ``prec=4``)
#: must never distort sizing or let a cap be bypassed.
_DECIMAL_CTX: Final[Context] = Context(
    prec=28,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[InvalidOperation, DivisionByZero, Overflow],
)


class RejectCode(StrEnum):
    """Machine-readable outcome codes. ``RiskDecision.reason`` always starts with one."""

    APPROVED = "APPROVED"
    INVALID_INPUT = "INVALID_INPUT"
    DRAWDOWN_HALT = "DRAWDOWN_HALT"
    DAILY_LOSS_LIMIT = "DAILY_LOSS_LIMIT"
    CONSECUTIVE_LOSS_PAUSE = "CONSECUTIVE_LOSS_PAUSE"
    NEWS_BLACKOUT = "NEWS_BLACKOUT"
    SYMBOL_ALREADY_OPEN = "SYMBOL_ALREADY_OPEN"
    META_PROB_BELOW_FLOOR = "META_PROB_BELOW_FLOOR"
    SPREAD_TOO_WIDE = "SPREAD_TOO_WIDE"
    BELOW_MIN_LOT = "BELOW_MIN_LOT"
    PARTIAL_SPLIT_IMPOSSIBLE = "PARTIAL_SPLIT_IMPOSSIBLE"
    USD_EXPOSURE_CAP = "USD_EXPOSURE_CAP"
    GROSS_RISK_CAP = "GROSS_RISK_CAP"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class AccountMode(StrEnum):
    """Retail account lot conventions (see :meth:`RiskConfig.for_account_mode`).

    * ``STANDARD``: 1.0 lot = 100k units (FX), equity / pip value in account currency.
    * ``CENT``: cent-lots; equity and ``pip_value_per_lot`` are denominated in USC (cents).
    * ``UNITS``: size is expressed in raw units; ``pip_value_per_lot`` is per 1 unit.
    """

    STANDARD = "STANDARD"
    CENT = "CENT"
    UNITS = "UNITS"


_ACCOUNT_MODE_PRESETS: Final[Mapping[AccountMode, Mapping[str, float]]] = {
    AccountMode.STANDARD: {"lot_step": 0.01, "min_lot": 0.01, "max_lot": 10.0},
    AccountMode.CENT: {"lot_step": 0.01, "min_lot": 0.01, "max_lot": 50.0},
    AccountMode.UNITS: {"lot_step": 1.0, "min_lot": 1.0, "max_lot": 1_000_000.0},
}


class _InvalidInputError(ValueError):
    """Raised internally on corrupted input; converted to an ``INVALID_INPUT`` rejection."""


# --------------------------------------------------------------------------------------------
# Numeric helpers (callers are responsible for running inside ``_DECIMAL_CTX``)
# --------------------------------------------------------------------------------------------
def _to_decimal(name: str, value: object) -> Decimal:
    """Convert a real, finite number to ``Decimal`` exactly as it prints (``str(float)``)."""
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
        raise _InvalidInputError(f"{name} must be a real number, got {type(value).__name__}")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise _InvalidInputError(f"{name} must be finite, got {value}")
        return value
    if not math.isfinite(value):
        raise _InvalidInputError(f"{name} must be finite, got {value!r}")
    return Decimal(str(value))


def _positive(name: str, value: object) -> Decimal:
    d = _to_decimal(name, value)
    if d <= 0:
        raise _InvalidInputError(f"{name} must be > 0, got {value!r}")
    return d


def _non_negative(name: str, value: object) -> Decimal:
    d = _to_decimal(name, value)
    if d < 0:
        raise _InvalidInputError(f"{name} must be >= 0, got {value!r}")
    return d


def _strict_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _InvalidInputError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _direction(name: str, value: object) -> int:
    d = _strict_int(name, value)
    if d not in (1, -1):
        raise _InvalidInputError(f"{name} must be +1 or -1, got {d}")
    return d


def _symbol(name: str, value: object) -> str:
    if not isinstance(value, str) or not _SYMBOL_RE.fullmatch(value):
        raise _InvalidInputError(f"{name} must match {_SYMBOL_RE.pattern}, got {value!r}")
    return value


def _floor_to_step(value: Decimal, step: Decimal) -> Decimal:
    """Round DOWN to a multiple of ``step`` (never rounds risk up)."""
    return (value / step).to_integral_value(rounding=ROUND_FLOOR) * step


def _round_to_tick(value: Decimal, tick: Decimal, rounding: str) -> Decimal:
    return (value / tick).to_integral_value(rounding=rounding) * tick


def _is_multiple(value: Decimal, step: Decimal) -> bool:
    return (value / step) == (value / step).to_integral_value()


def _cfg_dec(name: str, value: object) -> Decimal:
    """Config-time conversion: raises a plain ``ValueError`` with a clear message."""
    try:
        return _to_decimal(name, value)
    except _InvalidInputError as exc:
        raise ValueError(f"RiskConfig.{exc}") from None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"RiskConfig: {message}")


# --------------------------------------------------------------------------------------------
# Public data model
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Immutable risk parameters. Validated so it can only be *tighter* than the HARD limits."""

    base_risk_pct: float = HARD_MAX_BASE_RISK_PCT
    max_net_usd_exposure_pct: float = HARD_MAX_NET_USD_EXPOSURE_PCT
    max_gross_open_risk_pct: float = HARD_MAX_GROSS_OPEN_RISK_PCT
    daily_loss_limit_pct: float = HARD_MAX_DAILY_LOSS_PCT
    max_consecutive_losses: int = HARD_MAX_CONSECUTIVE_LOSSES
    drawdown_tiers: tuple[tuple[float, float], ...] = HARD_DRAWDOWN_TIERS
    max_spread_to_sl_ratio: float = HARD_MAX_SPREAD_TO_SL_RATIO
    meta_prob_floor: float = HARD_MIN_META_PROB_FLOOR
    meta_prob_full_size: float = 0.80
    sl_atr_multiple: float = 1.5
    tp_r_multiple: float = 2.0
    vertical_exit_minutes: int = DEFAULT_VERTICAL_EXIT_MINUTES
    lot_step: float = 0.01
    min_lot: float = 0.01
    max_lot: float = 50.0
    allow_breakeven_only_at_min_lot: bool = True
    #: Strict allowlist of ``(symbol, long-position USD beta)``. Broker aliases (``EURUSDm``,
    #: ``EURUSD.r``...) must be registered explicitly; unknown symbols are rejected.
    symbol_registry: tuple[tuple[str, int], ...] = tuple(USD_BETA_MAP.items())

    @classmethod
    def for_account_mode(cls, mode: AccountMode, **overrides: Any) -> RiskConfig:
        """Build a config with the lot conventions of ``mode``; ``overrides`` win."""
        preset = _ACCOUNT_MODE_PRESETS[AccountMode(mode)]
        return cls(**{**preset, **overrides})

    def __post_init__(self) -> None:
        with localcontext(_DECIMAL_CTX):
            self._validate()

    def _validate(self) -> None:
        base = _cfg_dec("base_risk_pct", self.base_risk_pct)
        _require(
            _ZERO < base <= Decimal(str(HARD_MAX_BASE_RISK_PCT)),
            f"base_risk_pct must be in (0, {HARD_MAX_BASE_RISK_PCT}], got {self.base_risk_pct}",
        )
        usd = _cfg_dec("max_net_usd_exposure_pct", self.max_net_usd_exposure_pct)
        _require(
            _ZERO < usd <= Decimal(str(HARD_MAX_NET_USD_EXPOSURE_PCT)),
            "max_net_usd_exposure_pct must be in "
            f"(0, {HARD_MAX_NET_USD_EXPOSURE_PCT}], got {self.max_net_usd_exposure_pct}",
        )
        gross = _cfg_dec("max_gross_open_risk_pct", self.max_gross_open_risk_pct)
        _require(
            _ZERO < gross <= Decimal(str(HARD_MAX_GROSS_OPEN_RISK_PCT)),
            "max_gross_open_risk_pct must be in "
            f"(0, {HARD_MAX_GROSS_OPEN_RISK_PCT}], got {self.max_gross_open_risk_pct}",
        )
        _require(
            gross >= base,
            f"max_gross_open_risk_pct ({self.max_gross_open_risk_pct}) must be >= "
            f"base_risk_pct ({self.base_risk_pct})",
        )
        _require(
            isinstance(self.allow_breakeven_only_at_min_lot, bool),
            "allow_breakeven_only_at_min_lot must be a bool",
        )
        daily = _cfg_dec("daily_loss_limit_pct", self.daily_loss_limit_pct)
        _require(
            _ZERO < daily <= Decimal(str(HARD_MAX_DAILY_LOSS_PCT)),
            f"daily_loss_limit_pct must be in (0, {HARD_MAX_DAILY_LOSS_PCT}], "
            f"got {self.daily_loss_limit_pct}",
        )
        _require(
            not isinstance(self.max_consecutive_losses, bool)
            and isinstance(self.max_consecutive_losses, int)
            and 1 <= self.max_consecutive_losses <= HARD_MAX_CONSECUTIVE_LOSSES,
            f"max_consecutive_losses must be an int in [1, {HARD_MAX_CONSECUTIVE_LOSSES}], "
            f"got {self.max_consecutive_losses!r}",
        )
        self._validate_drawdown_tiers()
        spread = _cfg_dec("max_spread_to_sl_ratio", self.max_spread_to_sl_ratio)
        _require(
            _ZERO < spread <= Decimal(str(HARD_MAX_SPREAD_TO_SL_RATIO)),
            f"max_spread_to_sl_ratio must be in (0, {HARD_MAX_SPREAD_TO_SL_RATIO}], "
            f"got {self.max_spread_to_sl_ratio}",
        )
        floor = _cfg_dec("meta_prob_floor", self.meta_prob_floor)
        full = _cfg_dec("meta_prob_full_size", self.meta_prob_full_size)
        _require(
            Decimal(str(HARD_MIN_META_PROB_FLOOR)) <= floor < full <= _ONE,
            f"require {HARD_MIN_META_PROB_FLOOR} <= meta_prob_floor < meta_prob_full_size <= 1, "
            f"got floor={self.meta_prob_floor}, full={self.meta_prob_full_size}",
        )
        _require(
            _cfg_dec("sl_atr_multiple", self.sl_atr_multiple) > 0,
            f"sl_atr_multiple must be > 0, got {self.sl_atr_multiple}",
        )
        _require(
            _cfg_dec("tp_r_multiple", self.tp_r_multiple) > PARTIAL_R_MULTIPLE,
            f"tp_r_multiple must be > {PARTIAL_R_MULTIPLE} (beyond the 1:1 partial level), "
            f"got {self.tp_r_multiple}",
        )
        _require(
            not isinstance(self.vertical_exit_minutes, bool)
            and isinstance(self.vertical_exit_minutes, int)
            and 1 <= self.vertical_exit_minutes <= _MAX_VERTICAL_EXIT_MINUTES,
            f"vertical_exit_minutes must be an int in [1, {_MAX_VERTICAL_EXIT_MINUTES}], "
            f"got {self.vertical_exit_minutes!r}",
        )
        step = _cfg_dec("lot_step", self.lot_step)
        min_lot = _cfg_dec("min_lot", self.min_lot)
        max_lot = _cfg_dec("max_lot", self.max_lot)
        _require(step > 0, f"lot_step must be > 0, got {self.lot_step}")
        _require(
            min_lot >= step and _is_multiple(min_lot, step),
            f"min_lot must be >= lot_step and a multiple of it, got {self.min_lot}",
        )
        _require(
            max_lot >= min_lot and _is_multiple(max_lot, step),
            f"max_lot must be >= min_lot and a multiple of lot_step, got {self.max_lot}",
        )
        self._validate_symbol_registry()

    def _validate_drawdown_tiers(self) -> None:
        tiers = self.drawdown_tiers
        _require(
            isinstance(tiers, tuple) and len(tiers) == len(HARD_DRAWDOWN_TIERS),
            f"drawdown_tiers must be a tuple of {len(HARD_DRAWDOWN_TIERS)} "
            "(threshold, scale) pairs",
        )
        prev_threshold = _ZERO
        prev_scale = _ONE
        for i, (tier, hard) in enumerate(zip(tiers, HARD_DRAWDOWN_TIERS, strict=True)):
            _require(
                isinstance(tier, tuple) and len(tier) == 2,
                f"drawdown_tiers[{i}] must be a (threshold, scale) pair",
            )
            threshold = _cfg_dec(f"drawdown_tiers[{i}].threshold", tier[0])
            scale = _cfg_dec(f"drawdown_tiers[{i}].scale", tier[1])
            _require(
                prev_threshold < threshold <= Decimal(str(hard[0])),
                f"drawdown_tiers[{i}] threshold must be ascending and <= {hard[0]}, got {tier[0]}",
            )
            _require(
                _ZERO <= scale <= Decimal(str(hard[1])) and scale <= prev_scale,
                f"drawdown_tiers[{i}] scale must be non-increasing and <= {hard[1]}, got {tier[1]}",
            )
            prev_threshold, prev_scale = threshold, scale
        _require(prev_scale == _ZERO, "final drawdown tier must halt trading (scale 0.0)")

    def _validate_symbol_registry(self) -> None:
        registry = self.symbol_registry
        _require(
            isinstance(registry, tuple) and len(registry) > 0,
            "symbol_registry must be a non-empty tuple of (symbol, usd_beta) pairs",
        )
        seen: set[str] = set()
        for i, entry in enumerate(registry):
            _require(
                isinstance(entry, tuple) and len(entry) == 2,
                f"symbol_registry[{i}] must be a (symbol, usd_beta) pair",
            )
            sym, beta = entry
            _require(
                isinstance(sym, str) and _SYMBOL_RE.fullmatch(sym) is not None,
                f"symbol_registry[{i}] symbol must match {_SYMBOL_RE.pattern}, got {sym!r}",
            )
            _require(sym not in seen, f"symbol_registry lists {sym!r} more than once")
            _require(
                not isinstance(beta, bool) and isinstance(beta, int) and beta in (-1, 0, 1),
                f"symbol_registry[{i}] usd_beta must be -1, 0 or +1, got {beta!r}",
            )
            seen.add(sym)


@dataclass(slots=True)
class TradeSignal:
    """A candidate trade. Only ``meta_prob`` comes from ML; the rest is market/strategy data.

    ``entry_price`` MUST be the executable quote: the **Ask** for a BUY (``direction=+1``) and
    the **Bid** for a SELL (``direction=-1``). Prefer :meth:`from_bid_ask`, which enforces this.

    Deliberately *not* self-validating: corrupted feed data must reach the firewall so it can be
    rejected fail-closed with an auditable reason, rather than crashing upstream.
    """

    symbol: str
    direction: int  # +1 long, -1 short
    entry_price: float  # executable quote: Ask for BUY, Bid for SELL
    atr_14: float
    live_spread: float  # price units (ask - bid)
    pip_value_per_lot: float  # account currency per pip per 1.0 lot, at entry
    meta_prob: float  # calibrated setup probability from the ML meta-model, in [0, 1]
    usd_beta: int  # USD beta of a LONG in this symbol: -1, 0, +1 (must match the registry)
    is_news_blackout: bool  # news / rollover window flag from src.macro
    price_decimals: int  # broker quote precision
    pip_size: float  # price units per pip (e.g. 0.0001 EURUSD, 0.01 USDJPY, 0.1 XAUUSD)
    commission_per_lot: float = 0.0  # round-turn commission, account currency per 1.0 lot
    tick_size: float | None = None  # executable tick; None => 10 ** -price_decimals

    @classmethod
    def from_bid_ask(
        cls,
        *,
        symbol: str,
        direction: int,
        bid: float,
        ask: float,
        atr_14: float,
        pip_value_per_lot: float,
        meta_prob: float,
        usd_beta: int,
        is_news_blackout: bool,
        price_decimals: int,
        pip_size: float,
        commission_per_lot: float = 0.0,
        tick_size: float | None = None,
    ) -> TradeSignal:
        """Build a signal from a raw quote: entry = Ask (BUY) / Bid (SELL), spread = Ask - Bid.

        Raises ``ValueError`` on a non-finite, non-positive or crossed (``ask < bid``) quote.
        """
        with localcontext(_DECIMAL_CTX):
            try:
                bid_d = _positive("bid", bid)
                ask_d = _positive("ask", ask)
                d = _direction("direction", direction)
            except _InvalidInputError as exc:
                raise ValueError(str(exc)) from None
            if ask_d < bid_d:
                raise ValueError(f"crossed quote: ask {ask} < bid {bid}")
            entry = ask_d if d == 1 else bid_d
            spread = ask_d - bid_d  # exact decimal subtraction (no 1.08502-1.0849 drift)
        return cls(
            symbol=symbol,
            direction=d,
            entry_price=float(entry),
            atr_14=atr_14,
            live_spread=float(spread),
            pip_value_per_lot=pip_value_per_lot,
            meta_prob=meta_prob,
            usd_beta=usd_beta,
            is_news_blackout=is_news_blackout,
            price_decimals=price_decimals,
            pip_size=pip_size,
            commission_per_lot=commission_per_lot,
            tick_size=tick_size,
        )


@dataclass(frozen=True, slots=True)
class OpenPosition:
    """An open trade as seen by the portfolio-level checks.

    Stores *cash* risk (``risk_amount``, account currency); its percentage is always recomputed
    against current equity, so exposure caps tighten as equity falls.
    """

    symbol: str
    direction: int
    usd_beta: int
    risk_amount: float  # cash at risk to the hard SL (incl. commission), account currency

    @classmethod
    def from_ticket(cls, ticket: Mapping[str, Any]) -> OpenPosition:
        """Build the position record from an approved :class:`RiskDecision` ticket."""
        return cls(
            symbol=str(ticket["symbol"]),
            direction=int(ticket["direction"]),
            usd_beta=int(ticket["usd_beta"]),
            risk_amount=float(ticket["risk_amount"]),
        )


@dataclass(slots=True)
class PortfolioState:
    """Account state. ``equity`` should be marked-to-market (includes floating P&L)."""

    equity: float
    peak_equity: float  # high-water mark
    daily_start_equity: float  # equity at the start of the trading day
    consecutive_losses: int
    open_positions: Sequence[OpenPosition] = ()


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Firewall verdict. ``ticket`` is populated only when ``approved`` is True."""

    approved: bool
    reason: str
    ticket: dict[str, Any] | None = None
    code: RejectCode = RejectCode.INTERNAL_ERROR
    demote_to_paper: bool = False


@dataclass(frozen=True, slots=True)
class _Signal:
    symbol: str
    direction: int
    entry_price: Decimal
    atr_14: Decimal
    live_spread: Decimal
    pip_value_per_lot: Decimal
    meta_prob: Decimal
    usd_beta: int
    is_news_blackout: bool
    price_decimals: int
    pip_size: Decimal
    commission_per_lot: Decimal
    tick: Decimal


@dataclass(frozen=True, slots=True)
class _Portfolio:
    equity: Decimal
    peak_equity: Decimal  # effective: max(peak, equity, daily_start)
    daily_start_equity: Decimal
    consecutive_losses: int
    positions: tuple[tuple[str, int, int, Decimal], ...]  # (symbol, direction, beta, risk_amt)


def _reject(code: RejectCode, detail: str, *, demote_to_paper: bool = False) -> RiskDecision:
    return RiskDecision(
        approved=False,
        reason=f"{code.value}: {detail}",
        ticket=None,
        code=code,
        demote_to_paper=demote_to_paper,
    )


# --------------------------------------------------------------------------------------------
# Firewall
# --------------------------------------------------------------------------------------------
class RiskFirewall:
    """Single mandatory, deterministic gate between a trade idea and the broker."""

    __slots__ = (
        "_base_risk_pct",
        "_cfg",
        "_daily_limit_pct",
        "_dd_tiers",
        "_full_prob",
        "_lot_step",
        "_max_gross_risk_pct",
        "_max_lot",
        "_max_spread_ratio",
        "_max_usd_pct",
        "_min_lot",
        "_prob_floor",
        "_registry",
        "_sl_atr_mult",
        "_tp_r",
    )

    def __init__(self, config: RiskConfig | None = None) -> None:
        cfg = RiskConfig() if config is None else config
        if not isinstance(cfg, RiskConfig):
            raise TypeError(f"config must be a RiskConfig, got {type(cfg).__name__}")
        self._cfg = cfg
        self._base_risk_pct = Decimal(str(cfg.base_risk_pct))
        self._max_usd_pct = Decimal(str(cfg.max_net_usd_exposure_pct))
        self._max_gross_risk_pct = Decimal(str(cfg.max_gross_open_risk_pct))
        self._daily_limit_pct = Decimal(str(cfg.daily_loss_limit_pct))
        self._dd_tiers = tuple((Decimal(str(t)), Decimal(str(s))) for t, s in cfg.drawdown_tiers)
        self._max_spread_ratio = Decimal(str(cfg.max_spread_to_sl_ratio))
        self._prob_floor = Decimal(str(cfg.meta_prob_floor))
        self._full_prob = Decimal(str(cfg.meta_prob_full_size))
        self._sl_atr_mult = Decimal(str(cfg.sl_atr_multiple))
        self._tp_r = Decimal(str(cfg.tp_r_multiple))
        self._lot_step = Decimal(str(cfg.lot_step))
        self._min_lot = Decimal(str(cfg.min_lot))
        self._max_lot = Decimal(str(cfg.max_lot))
        self._registry: Mapping[str, int] = dict(cfg.symbol_registry)

    @property
    def config(self) -> RiskConfig:
        return self._cfg

    # ---- public deterministic building blocks --------------------------------------------
    def confidence_scale(self, meta_prob: float | Decimal) -> Decimal:
        """Map ``meta_prob`` to a risk multiplier in ``[0.6, 1.0]`` (``0`` below the floor).

        Linear from 0.6x at ``meta_prob_floor`` to 1.0x at ``meta_prob_full_size``; clamped so it
        can never exceed 1.0x.
        """
        with localcontext(_DECIMAL_CTX):
            p = _to_decimal("meta_prob", meta_prob)
            if p < _ZERO or p > _ONE:
                raise ValueError(f"meta_prob must be in [0, 1], got {meta_prob!r}")
            if p < self._prob_floor:
                return _ZERO
            span = MAX_CONFIDENCE_SCALE - MIN_CONFIDENCE_SCALE
            scale = MIN_CONFIDENCE_SCALE + span * (p - self._prob_floor) / (
                self._full_prob - self._prob_floor
            )
            return min(scale, MAX_CONFIDENCE_SCALE)

    def drawdown_scale(self, drawdown_pct: Decimal) -> Decimal:
        """Risk multiplier for a peak-to-trough drawdown (in %). ``0`` means HALT."""
        with localcontext(_DECIMAL_CTX):
            scale = _ONE
            for threshold, tier_scale in self._dd_tiers:
                if drawdown_pct >= threshold:
                    scale = tier_scale
            return scale

    def net_usd_exposure_pct(self, positions: Sequence[OpenPosition], equity: float) -> Decimal:
        """Signed net USD exposure as % of *current* ``equity``.

        Sum of ``direction * usd_beta * risk_amount / equity * 100``. Negative = net short USD,
        positive = net long USD. Unregistered symbols or mismatched betas raise ``ValueError``.
        """
        with localcontext(_DECIMAL_CTX):
            eq = _positive("equity", equity)
            total = _ZERO
            for i, pos in enumerate(positions):
                _, beta = self._registered(f"open_positions[{i}].", pos.symbol, pos.usd_beta)
                d = _direction(f"open_positions[{i}].direction", pos.direction)
                amt = _non_negative(f"open_positions[{i}].risk_amount", pos.risk_amount)
                total += d * beta * amt / eq * _HUNDRED
            return total

    # ---- main entry point ----------------------------------------------------------------
    def evaluate(
        self,
        signal: TradeSignal,
        portfolio: PortfolioState,
        *,
        now_utc: datetime,
    ) -> RiskDecision:
        """Approve (with a broker ticket) or reject a trade. Never raises; fails closed."""
        try:
            with localcontext(_DECIMAL_CTX):
                return self._evaluate(signal, portfolio, now_utc)
        except _InvalidInputError as exc:
            return _reject(RejectCode.INVALID_INPUT, str(exc))
        except Exception as exc:  # fail closed on anything unexpected
            return _reject(RejectCode.INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")

    # ---- validation ----------------------------------------------------------------------
    def _registered(self, prefix: str, symbol: object, usd_beta: object) -> tuple[str, int]:
        """Strict allowlist: symbol must be registered and ``usd_beta`` must match it."""
        sym = _symbol(f"{prefix}symbol", symbol)
        expected = self._registry.get(sym)
        if expected is None:
            raise _InvalidInputError(
                f"{prefix}symbol {sym!r} is not in the symbol registry "
                "(register broker aliases explicitly)"
            )
        beta = _strict_int(f"{prefix}usd_beta", usd_beta)
        if beta != expected:
            raise _InvalidInputError(
                f"{prefix}usd_beta for {sym} must be {expected:+d} per the symbol registry, "
                f"got {beta:+d}"
            )
        return sym, beta

    @staticmethod
    def _validate_now(now_utc: object) -> datetime:
        if not isinstance(now_utc, datetime):
            raise _InvalidInputError(f"now_utc must be a datetime, got {type(now_utc).__name__}")
        if now_utc.tzinfo is None or now_utc.utcoffset() is None:
            raise _InvalidInputError("now_utc must be timezone-aware (UTC)")
        return now_utc.astimezone(UTC)

    def _validate_portfolio(self, portfolio: object) -> _Portfolio:
        if not isinstance(portfolio, PortfolioState):
            raise _InvalidInputError(
                f"portfolio must be a PortfolioState, got {type(portfolio).__name__}"
            )
        equity = _positive("equity", portfolio.equity)
        peak = _positive("peak_equity", portfolio.peak_equity)
        daily_start = _positive("daily_start_equity", portfolio.daily_start_equity)
        losses = _strict_int("consecutive_losses", portfolio.consecutive_losses)
        if losses < 0:
            raise _InvalidInputError(f"consecutive_losses must be >= 0, got {losses}")
        # Typed as Sequence[OpenPosition], but corrupted state may hold anything: check at runtime.
        raw_positions: object = portfolio.open_positions
        if isinstance(raw_positions, str | bytes) or not isinstance(raw_positions, Sequence):
            raise _InvalidInputError("open_positions must be a sequence of OpenPosition")
        positions: list[tuple[str, int, int, Decimal]] = []
        seen: set[str] = set()
        for i, pos in enumerate(raw_positions):
            if not isinstance(pos, OpenPosition):
                raise _InvalidInputError(
                    f"open_positions[{i}] must be an OpenPosition, got {type(pos).__name__}"
                )
            sym, beta = self._registered(f"open_positions[{i}].", pos.symbol, pos.usd_beta)
            if sym in seen:
                # The book itself already violates max-1-per-symbol: refuse to trade on it.
                raise _InvalidInputError(f"open_positions holds {sym} more than once")
            seen.add(sym)
            positions.append(
                (
                    sym,
                    _direction(f"open_positions[{i}].direction", pos.direction),
                    beta,
                    _non_negative(f"open_positions[{i}].risk_amount", pos.risk_amount),
                )
            )
        # The high-water mark can never be below today's start or current equity: a stale peak
        # must not hide an intraday drawdown (or report a negative one).
        return _Portfolio(
            equity=equity,
            peak_equity=max(peak, equity, daily_start),
            daily_start_equity=daily_start,
            consecutive_losses=losses,
            positions=tuple(positions),
        )

    def _validate_signal(self, signal: object) -> _Signal:
        if not isinstance(signal, TradeSignal):
            raise _InvalidInputError(f"signal must be a TradeSignal, got {type(signal).__name__}")
        symbol, usd_beta = self._registered("", signal.symbol, signal.usd_beta)
        decimals = _strict_int("price_decimals", signal.price_decimals)
        if not 0 <= decimals <= _MAX_PRICE_DECIMALS:
            raise _InvalidInputError(
                f"price_decimals must be in [0, {_MAX_PRICE_DECIMALS}], got {decimals}"
            )
        if signal.tick_size is None:
            tick = _ONE.scaleb(-decimals)
        else:
            tick = _positive("tick_size", signal.tick_size)
        entry = _positive("entry_price", signal.entry_price)
        if _round_to_tick(entry, tick, ROUND_FLOOR) != entry:
            raise _InvalidInputError(
                f"entry_price {signal.entry_price!r} is not on the {tick} tick grid"
            )
        prob = _to_decimal("meta_prob", signal.meta_prob)
        if prob < _ZERO or prob > _ONE:
            raise _InvalidInputError(f"meta_prob must be in [0, 1], got {signal.meta_prob!r}")
        if not isinstance(signal.is_news_blackout, bool):
            raise _InvalidInputError(
                f"is_news_blackout must be a bool, got {type(signal.is_news_blackout).__name__}"
            )
        return _Signal(
            symbol=symbol,
            direction=_direction("direction", signal.direction),
            entry_price=_round_to_tick(entry, tick, ROUND_FLOOR),
            atr_14=_positive("atr_14", signal.atr_14),
            live_spread=_non_negative("live_spread", signal.live_spread),
            pip_value_per_lot=_positive("pip_value_per_lot", signal.pip_value_per_lot),
            meta_prob=prob,
            usd_beta=usd_beta,
            is_news_blackout=signal.is_news_blackout,
            price_decimals=decimals,
            pip_size=_positive("pip_size", signal.pip_size),
            commission_per_lot=_non_negative("commission_per_lot", signal.commission_per_lot),
            tick=tick,
        )

    # ---- core logic (always runs inside _DECIMAL_CTX) ------------------------------------
    def _evaluate(self, signal: object, portfolio: object, now_utc: object) -> RiskDecision:
        now = self._validate_now(now_utc)
        pf = self._validate_portfolio(portfolio)

        # Account-level kill-switches run BEFORE the signal is parsed, so a corrupted signal can
        # never turn a mandatory halt / Paper-Mode demotion into a mere INVALID_INPUT.
        # 1. Peak-to-trough drawdown throttle (8 % => hard halt + demote to Paper Mode).
        drawdown_pct = (pf.peak_equity - pf.equity) / pf.peak_equity * _HUNDRED
        dd_scale = self.drawdown_scale(drawdown_pct)
        if dd_scale <= _ZERO:
            return _reject(
                RejectCode.DRAWDOWN_HALT,
                f"drawdown {drawdown_pct:.2f}% >= {self._dd_tiers[-1][0]}%; risk 0.0x, "
                "trading halted, demote to PAPER mode",
                demote_to_paper=True,
            )

        # 2. Daily loss kill-switch.
        daily_pnl_pct = (pf.equity - pf.daily_start_equity) / pf.daily_start_equity * _HUNDRED
        if daily_pnl_pct <= -self._daily_limit_pct:
            return _reject(
                RejectCode.DAILY_LOSS_LIMIT,
                f"daily P&L {daily_pnl_pct:.2f}% <= -{self._daily_limit_pct}%",
            )

        # 3. Consecutive-loss pause.
        if pf.consecutive_losses >= self._cfg.max_consecutive_losses:
            return _reject(
                RejectCode.CONSECUTIVE_LOSS_PAUSE,
                f"{pf.consecutive_losses} consecutive losses >= {self._cfg.max_consecutive_losses}",
            )

        sig = self._validate_signal(signal)

        # 4. News / rollover blackout.
        if sig.is_news_blackout:
            return _reject(RejectCode.NEWS_BLACKOUT, f"{sig.symbol} inside news/rollover window")

        # 5. Anti-grid / anti-Martingale: max one open trade per symbol (either direction).
        if any(sym == sig.symbol for sym, _, _, _ in pf.positions):
            return _reject(
                RejectCode.SYMBOL_ALREADY_OPEN,
                f"{sig.symbol} already has an open trade; no grid, averaging or Martingale",
            )

        # 6. AI meta-probability floor.
        if sig.meta_prob < self._prob_floor:
            return _reject(
                RejectCode.META_PROB_BELOW_FLOOR,
                f"meta_prob {sig.meta_prob} < floor {self._prob_floor}",
            )
        conf_scale = self.confidence_scale(sig.meta_prob)

        # 7. Triple-barrier price levels. SL rounded AWAY from entry, TP/partial TOWARD entry;
        #    long rounds down, short rounds up, which satisfies both rules.
        d = sig.direction
        rounding = ROUND_FLOOR if d == 1 else ROUND_CEILING
        entry = sig.entry_price
        raw_sl_distance = sig.atr_14 * self._sl_atr_mult
        sl = _round_to_tick(entry - d * raw_sl_distance, sig.tick, rounding)
        if sl <= 0:
            raise _InvalidInputError(f"computed stop-loss {sl} is not a positive price")
        sl_distance = abs(entry - sl)  # final distance actually used for sizing
        partial = _round_to_tick(entry + d * PARTIAL_R_MULTIPLE * sl_distance, sig.tick, rounding)
        tp = _round_to_tick(entry + d * self._tp_r * sl_distance, sig.tick, rounding)
        if partial <= 0 or tp <= 0:
            raise _InvalidInputError(
                f"non-positive barrier: partial {partial}, take-profit {tp} (entry {entry})"
            )
        if d * (tp - partial) <= 0:
            raise _InvalidInputError("take-profit collapses onto the 1:1 partial level")

        # 8. Microstructure spread guard.
        spread_ratio = sig.live_spread / sl_distance
        if spread_ratio > self._max_spread_ratio:
            return _reject(
                RejectCode.SPREAD_TOO_WIDE,
                f"spread/SL = {spread_ratio:.4f} > {self._max_spread_ratio}",
            )

        # 9. Position sizing (all-in: SL loss + round-turn commission). Floor to lot step,
        #    never round risk up. For USD-base pairs (USDJPY, USDCHF) the USD value of a pip
        #    is ``pip / price``: value the stop conservatively at the worse of entry and SL.
        sl_pip_value = sig.pip_value_per_lot
        if sig.usd_beta == 1:
            sl_pip_value = max(sig.pip_value_per_lot, sig.pip_value_per_lot * (entry / sl))
        effective_risk_pct = self._base_risk_pct * conf_scale * dd_scale
        risk_budget = pf.equity * effective_risk_pct / _HUNDRED
        sl_loss_per_lot = sl_distance / sig.pip_size * sl_pip_value
        risk_per_lot = sl_loss_per_lot + sig.commission_per_lot
        raw_lots = risk_budget / risk_per_lot
        lots = min(_floor_to_step(raw_lots, self._lot_step), self._max_lot)
        if lots < self._min_lot:
            return _reject(
                RejectCode.BELOW_MIN_LOT,
                f"risk budget {risk_budget:.2f} supports {raw_lots:.4f} lots < min lot "
                f"{self._min_lot}; equity too small for this stop",
            )
        partial_lots = _floor_to_step(lots * PARTIAL_CLOSE_FRACTION, self._lot_step)
        partial_mode = PARTIAL_MODE_SPLIT_50
        if partial_lots < self._min_lot:
            if not self._cfg.allow_breakeven_only_at_min_lot:
                return _reject(
                    RejectCode.PARTIAL_SPLIT_IMPOSSIBLE,
                    f"{lots} lots cannot be split into a 50% partial of >= {self._min_lot} lots",
                )
            # Too small to split: at +1R the execution layer moves SL to breakeven instead.
            partial_lots = _ZERO
            partial_mode = PARTIAL_MODE_BREAKEVEN_ONLY
        sl_loss_amount = lots * sl_loss_per_lot
        commission_amount = lots * sig.commission_per_lot
        risk_amount = sl_loss_amount + commission_amount
        risk_pct = risk_amount / pf.equity * _HUNDRED
        if risk_amount > risk_budget or risk_pct > self._base_risk_pct:
            # Defensive invariant check (not ``assert``: must survive ``python -O``).
            raise RuntimeError("sizing invariant violated: realised risk exceeds budget")

        # Open positions are re-priced against CURRENT equity (cash risk / equity), so the
        # caps tighten automatically as equity falls.
        live = tuple((pd, beta, amt / pf.equity * _HUNDRED) for _, pd, beta, amt in pf.positions)

        # 10. Gross open risk cap: hedged books still stack real loss potential.
        gross_risk_before = sum((pct for _, _, pct in live), start=_ZERO)
        gross_risk_after = gross_risk_before + risk_pct
        if gross_risk_after > self._max_gross_risk_pct:
            return _reject(
                RejectCode.GROSS_RISK_CAP,
                f"gross open risk {gross_risk_before:.4f}% -> {gross_risk_after:.4f}% "
                f"exceeds {self._max_gross_risk_pct}% cap",
            )

        # 11. Correlated net USD exposure cap.
        exposure_before = sum((pd * beta * pct for pd, beta, pct in live), start=_ZERO)
        trade_exposure = d * sig.usd_beta * risk_pct
        exposure_after = exposure_before + trade_exposure
        if abs(exposure_after) > self._max_usd_pct:
            return _reject(
                RejectCode.USD_EXPOSURE_CAP,
                f"net USD exposure {exposure_before:+.4f}% -> {exposure_after:+.4f}% "
                f"exceeds +/-{self._max_usd_pct}% cap",
            )

        # 12. Broker ticket (hard SL/TP attached server-side, 1:1 partial, time barrier).
        vertical_exit = now + timedelta(minutes=self._cfg.vertical_exit_minutes)
        ticket: dict[str, Any] = {
            "symbol": sig.symbol,
            "direction": d,
            "side": "BUY" if d == 1 else "SELL",
            "lots": float(lots),
            "entry_price": float(entry),
            "broker_hard_sl": float(sl),
            "broker_hard_tp": float(tp),
            "partial_50_price": float(partial),
            "partial_close_lots": float(partial_lots),
            "partial_mode": partial_mode,
            "vertical_exit_utc": vertical_exit,
            "price_decimals": sig.price_decimals,
            "tick_size": float(sig.tick),
            "sl_distance": float(sl_distance),
            "sl_pip_value": float(sl_pip_value),
            "sl_loss_amount": float(sl_loss_amount),
            "commission_amount": float(commission_amount),
            "risk_amount": float(risk_amount),
            "risk_pct": float(risk_pct),
            "risk_budget": float(risk_budget),
            "confidence_scale": float(conf_scale),
            "drawdown_pct": float(drawdown_pct),
            "drawdown_scale": float(dd_scale),
            "spread_to_sl_ratio": float(spread_ratio),
            "gross_open_risk_before_pct": float(gross_risk_before),
            "gross_open_risk_after_pct": float(gross_risk_after),
            "usd_beta": sig.usd_beta,
            "usd_exposure_pct": float(trade_exposure),
            "net_usd_exposure_before_pct": float(exposure_before),
            "net_usd_exposure_after_pct": float(exposure_after),
        }
        # Decimal is unbounded but the broker contract is IEEE floats: never emit inf/nan.
        for key, value in ticket.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise _InvalidInputError(f"ticket field {key!r} is not finite ({value!r})")
        return RiskDecision(
            approved=True,
            reason=(
                f"{RejectCode.APPROVED.value}: {ticket['side']} {lots} {sig.symbol} risking "
                f"{risk_pct:.4f}% (conf {conf_scale}x, dd {dd_scale}x)"
            ),
            ticket=ticket,
            code=RejectCode.APPROVED,
        )
