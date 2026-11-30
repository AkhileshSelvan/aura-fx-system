"""Broker-agnostic execution contracts.

Any venue adapter (the local :class:`~src.execution.paper_broker.PaperBroker` today; a regulated
broker such as an MCX Gold adapter later) implements :class:`BrokerAdapter`. Adapters receive an
already-approved :class:`~src.risk.firewall.RiskDecision` ticket and must honour it verbatim
(lots, hard SL, hard TP, vertical barrier). They never size, never pick stops and never touch
``src/risk`` or ``src/ml`` - so adding a venue cannot weaken a guardrail.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from src.execution.state import ClosedTrade, PositionRecord
from src.macro.news_guard import NewsCheck
from src.ml.model_store import PredictionResult
from src.risk.firewall import AccountMode

__all__ = [
    "AccountSnapshot",
    "BarFeed",
    "BrokerAdapter",
    "BrokerEvent",
    "MetaPredictor",
    "NewsOracle",
]


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    account_mode: AccountMode
    equity: Decimal  # realised cash
    mark_equity: float  # last bar-close mark (floating P&L included)
    peak_equity: float
    drawdown_pct: float
    consecutive_losses: int
    halt_latched: bool
    manual_paused: bool
    kill_switch_active: bool
    last_processed_bar_utc: pd.Timestamp | None
    model_id: str | None
    open_positions: int


@dataclass(frozen=True, slots=True)
class BrokerEvent:
    """Outbound alert produced by the broker (``ENTRY_FILLED``, ``TRADE_CLOSED``, ``DD_HALT``)."""

    kind: str
    text: str
    bar_utc: pd.Timestamp


class MetaPredictor(Protocol):
    """The ML layer's only channel: a feature row in, ``meta_prob_eq`` out."""

    def predict_meta_prob_eq(self, feature_row: Mapping[str, float]) -> PredictionResult: ...


class NewsOracle(Protocol):
    def check(self, now_utc: datetime, wall_clock_utc: datetime | None = None) -> NewsCheck: ...


class BarFeed(Protocol):
    """Source of *closed* H1 Bid/Ask bars, labelled by bar open time (UTC)."""

    def fetch_h1(self, symbol: str, end_exclusive: pd.Timestamp) -> pd.DataFrame: ...


@runtime_checkable
class BrokerAdapter(Protocol):
    def get_account_snapshot(self) -> AccountSnapshot: ...

    def get_open_positions(self) -> Sequence[PositionRecord]: ...

    def place_order(
        self,
        ticket: Mapping[str, Any],
        *,
        fill_time_utc: pd.Timestamp,
        signal_time_utc: pd.Timestamp,
        prediction: PredictionResult,
    ) -> PositionRecord: ...

    def close_position(
        self, symbol: str, *, price: Decimal, time_utc: pd.Timestamp, reason: str
    ) -> ClosedTrade: ...

    def fetch_latest_h1_bars(self, symbol: str, end_exclusive: pd.Timestamp) -> pd.DataFrame: ...
