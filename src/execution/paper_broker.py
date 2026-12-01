"""Crash-safe paper broker: the certified Stage 2/3 execution semantics, bar by bar, on SQLite.

For every newly **closed** XAUUSD H1 bar ``j`` (partner EURUSD supplies the cross-asset features)
the broker does, in this exact order (mirroring :mod:`src.backtest.engine`, ``FULL_FIXED``):

0. UTC-midnight roll: ``daily_start_equity`` = prior day's closing mark; a triggered 3-loss
   pause is served until the next UTC day.
1. Open-position management at bar ``j``'s OPEN: open-gap SL -> open-gap TP -> vertical (time)
   barrier. A latched ``/kill`` then flattens any survivor at the same OPEN.
2. Candidate from the signal on bar ``i = j-1`` (known at ``i``'s close, executed at ``j``'s
   open, only if ``j`` is the very next H1 bar). Order of gates: kill switch, 8 % halt latch,
   manual ``/pause``; otherwise the strictly causal Stage 3 features of bar ``i`` go through the
   frozen :class:`~src.ml.model_store.ModelArtifact` (``meta_prob_eq``), the
   :class:`~src.macro.news_guard.MacroNewsGuard` is checked at the fill time, and
   ``TradeSignal.from_bid_ask`` (Ask for a BUY, Bid for a SELL at bar ``j``'s open) goes through
   :meth:`RiskFirewall.evaluate`. The ticket is honoured verbatim.
3. Intrabar High/Low, worst case first: SL, then TP.
4. Bar-close mark-to-market; the continuous 8 % drawdown latch (``halt_latched``) is evaluated
   on every mark (entries, exits, closes) against ``max(peak, daily_start)``.
5. Stage 5 counterfactual shadow tracking (:mod:`src.execution.shadow_tracker`): every raw
   candidate - executed or not - is advanced on an isolated $10,000 reference unit with the
   same exit order, so it gets an unbiased label without touching the paper book.
6. Stage 5 drift auto-shield (``drift_auto_shield=True``, used by the daemon): if the last 10
   closed trades since the shield's last reset average ``< -0.35R`` or the drawdown since that
   reset exceeds 5 %, ``shadow_only_mode`` is latched in the same commit (``DRIFT_SHADOW_ONLY``
   alert). New entries are then refused (``SHADOW_ONLY_DRIFT_GUARD``) while exits, stops,
   ``/kill``, the 8 % latch and shadow tracking keep running.
7. ONE atomic SQLite commit (positions, trade history, account row, audit row, shadow rows,
   ``last_processed_bar_utc``). Re-processing an already committed bar is a strict no-op.

The drift shield is OFF by default so research replays keep exact trade-for-trade parity with
the certified engine (which has no such overlay); shadow tracking is always on and never moves
the paper account.

Strategy frame and features are computed once over the supplied history: both are strictly
causal (Stage 3 causality audit), so row ``i`` is identical to an incremental computation.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import Any, Final

import numpy as np
import pandas as pd

from src.backtest.engine import account_scaling
from src.data.dukascopy_loader import INSTRUMENTS, InstrumentSpec
from src.execution.broker import AccountSnapshot, BarFeed, BrokerEvent, MetaPredictor, NewsOracle
from src.execution.shadow_tracker import ShadowBar, ShadowTracker
from src.execution.state import (
    AccountState,
    AuditRecord,
    ClosedTrade,
    CommitResult,
    PositionRecord,
    ShadowSignal,
    ShadowStatus,
    SQLiteStateStore,
)
from src.ml.features import PARTNER, build_features
from src.ml.model_store import PredictionResult
from src.risk.firewall import (
    USD_BETA_MAP,
    PortfolioState,
    RejectCode,
    RiskConfig,
    RiskFirewall,
    TradeSignal,
)
from src.strategy.base import H1_DELTA
from src.strategy.gold_trend_pullback import GoldTrendPullback

__all__ = [
    "DEFAULT_COMMISSION_PER_LOT",
    "DRIFT_LOOKBACK",
    "DRIFT_MAX_DD_PCT",
    "DRIFT_MIN_AVG_R",
    "DriftStatus",
    "HealthReport",
    "PaperBroker",
    "ProcessReport",
    "evaluate_drift",
    "paper_risk_config",
    "shield_status",
]

DEFAULT_COMMISSION_PER_LOT: Final[float] = 7.0  # USD round-turn per standard lot (ECN)
TP_R_MULTIPLE: Final[float] = 2.5  # frozen Stage 3 FULL_FIXED payoff
VERTICAL_EXIT_MINUTES: Final[int] = 1440  # frozen Stage 3 H1 time barrier
DRIFT_LOOKBACK: Final[int] = 10
DRIFT_MIN_AVG_R: Final[float] = -0.35
DRIFT_MAX_DD_PCT: Final[float] = 5.0
_MAX_BAR_ATTEMPTS: Final[int] = 3
_DECIMAL_CTX: Final[Context] = Context(
    prec=28, rounding=ROUND_HALF_EVEN, traps=[InvalidOperation, DivisionByZero, Overflow]
)


def paper_risk_config(account_mode: Any) -> RiskConfig:
    """The frozen Stage 3 firewall config (validated against every HARD_* limit)."""
    return RiskConfig.for_account_mode(
        account_mode, tp_r_multiple=TP_R_MULTIPLE, vertical_exit_minutes=VERTICAL_EXIT_MINUTES
    )


def _d(x: float) -> Decimal:
    return Decimal(str(x))


@dataclass(frozen=True, slots=True)
class DriftStatus:
    """Drift-shield verdict: ``tripped`` iff 10-trade avg < -0.35R or shield DD > 5 %."""

    tripped: bool
    reason: str | None
    recent_trades: int
    recent_avg_r: float
    shield_drawdown_pct: float


def evaluate_drift(recent_net_r: Sequence[float], shield_drawdown_pct: float) -> DriftStatus:
    """Pure Stage 4 watchdog rule, reused by the Stage 5 auto-shield (newest trade first)."""
    window = list(recent_net_r)[:DRIFT_LOOKBACK]
    avg = float(np.mean(window)) if window else math.nan
    reasons: list[str] = []
    if len(window) >= DRIFT_LOOKBACK and avg < DRIFT_MIN_AVG_R:
        reasons.append(f"last {len(window)} trades avg {avg:+.3f}R < {DRIFT_MIN_AVG_R:+.2f}R")
    if shield_drawdown_pct > DRIFT_MAX_DD_PCT:
        reasons.append(f"drawdown {shield_drawdown_pct:.2f}% > {DRIFT_MAX_DD_PCT:.1f}%")
    return DriftStatus(bool(reasons), "; ".join(reasons) or None, len(window), avg,
                       shield_drawdown_pct)


def shield_status(store: SQLiteStateStore) -> DriftStatus:
    """Drift-shield measure from the committed state (trades / marks since the last reset)."""
    acct = store.load_account()
    recent = store.recent_net_r(DRIFT_LOOKBACK, after_id=acct.drift_baseline_trade_id)
    eq = acct.last_close_equity
    if acct.shield_peak_equity is None:
        dd = acct.drawdown_pct()
    else:
        eff = max(acct.shield_peak_equity, eq)
        dd = (eff - eq) / eff * 100.0 if eff > 0 else 0.0
    return evaluate_drift(recent, dd)


@dataclass(slots=True)
class ProcessReport:
    bars_processed: int = 0
    bars_skipped_already_done: int = 0
    signals: int = 0
    decisions: Counter[str] = field(default_factory=Counter)
    trades_closed: int = 0
    events: list[BrokerEvent] = field(default_factory=list)
    close_marks: list[float] = field(default_factory=list)
    concurrent_blocks: int = 0
    entry_block_reason: str | None = None
    shadow_registered: int = 0
    shadow_filled: int = 0
    shadow_resolved: int = 0
    shadow_void: int = 0
    drift_trips: int = 0

    @property
    def approved(self) -> int:
        return self.decisions[RejectCode.APPROVED.value]

    @property
    def news_blocked(self) -> int:
        return self.decisions[RejectCode.NEWS_BLACKOUT.value]


@dataclass(frozen=True, slots=True)
class HealthReport:
    ok: bool
    warnings: tuple[str, ...]
    recent_trades: int
    recent_avg_r: float
    drawdown_pct: float


@dataclass(frozen=True, slots=True)
class _BarInputs:
    j: int
    idx: pd.DatetimeIndex
    signal: np.ndarray
    atr: np.ndarray
    px: Mapping[str, np.ndarray]
    feature_row: Mapping[str, float] | None
    entry_block: str | None
    wall_clock: pd.Timestamp | None
    #: Features of bar ``j`` itself (bar ``j`` as a potential signal bar for shadow tracking).
    shadow_row: Mapping[str, float] | None = None


@dataclass(slots=True)
class _Book:
    """Mutable working copy of the account for one bar (committed atomically at the end)."""

    state: AccountState
    cash: Decimal
    peak: float
    daily_start: float
    last_close: float
    last_date: Any
    consecutive: int
    pause_until: Any
    halted: bool


class PaperBroker:
    """:class:`~src.execution.broker.BrokerAdapter` backed by SQLite + :class:`RiskFirewall`."""

    def __init__(
        self,
        store: SQLiteStateStore,
        predictor: MetaPredictor | None,
        news_guard: NewsOracle,
        *,
        feed: BarFeed | None = None,
        commission_per_lot: float = DEFAULT_COMMISSION_PER_LOT,
        model_id: str | None = None,
        max_entry_lag_minutes: int | None = None,
        artifact_cutoff_utc: pd.Timestamp | None = None,
        drift_auto_shield: bool = False,
    ) -> None:
        """``predictor=None`` => management-only mode (exits, /kill, 8 % latch; zero entries).

        ``max_entry_lag_minutes``: ``None`` for historical replay (exact engine parity); live
        ``run-once`` uses 90 so a catch-up after sleep never enters on stale bars.
        ``artifact_cutoff_utc`` defaults to the predictor's ``data_cutoff_utc`` (if any): a
        signal bar at or before it is never scored (``ARTIFACT_CUTOFF_CONFLICT``).
        ``drift_auto_shield``: latch ``shadow_only_mode`` when the drift watchdog trips (the
        daemon enables it; ``False`` keeps exact parity with the certified engine). An already
        latched ``shadow_only_mode`` blocks entries either way.
        """
        self.store = store
        self.predictor = predictor
        if max_entry_lag_minutes is not None and max_entry_lag_minutes <= 0:
            raise ValueError("max_entry_lag_minutes must be positive (or None)")
        self.max_entry_lag = (
            None if max_entry_lag_minutes is None
            else pd.Timedelta(minutes=max_entry_lag_minutes)
        )
        cutoff = artifact_cutoff_utc
        if cutoff is None:
            raw = getattr(predictor, "data_cutoff_utc", None)
            cutoff = None if raw is None else pd.Timestamp(raw)
        self.artifact_cutoff_utc = cutoff
        self.news = news_guard
        self.feed = feed
        self.model_id = model_id
        self.drift_auto_shield = drift_auto_shield
        self.strategy = GoldTrendPullback()
        self.symbol = self.strategy.symbol
        self.partner = PARTNER[self.symbol]
        acct = store.load_account()
        self.firewall = RiskFirewall(paper_risk_config(acct.account_mode))
        self.spec: InstrumentSpec = INSTRUMENTS[self.symbol]
        self.pip = _d(self.spec.pip_size)
        pip_value, commission_factor = account_scaling(acct.account_mode, self.spec)
        self.pip_value_f = pip_value
        self.pip_value = _d(pip_value)
        self.commission_f = commission_per_lot * commission_factor
        self.usd_beta = USD_BETA_MAP[self.symbol]
        self.shadow = ShadowTracker(self.symbol)
        self.max_losses = self.firewall.config.max_consecutive_losses
        self.halt_dd_pct = min(
            Decimal(str(t)) for t, s in self.firewall.config.drawdown_tiers if s == 0
        )
        # in-bar working state
        self._book: _Book | None = None
        self._positions: dict[str, PositionRecord] = {}
        self._opened: list[PositionRecord] = []
        self._closed: list[ClosedTrade] = []
        self._events: list[BrokerEvent] = []
        self._bar: pd.Timestamp | None = None
        self._shadow_stats: Counter[str] = Counter()

    # ---- BrokerAdapter -------------------------------------------------------------------
    def get_account_snapshot(self) -> AccountSnapshot:
        a = self.store.load_account()
        return AccountSnapshot(
            account_mode=a.account_mode,
            equity=a.equity,
            mark_equity=a.last_close_equity,
            peak_equity=a.peak_equity,
            drawdown_pct=a.drawdown_pct(),
            consecutive_losses=a.consecutive_losses,
            halt_latched=a.halt_latched,
            manual_paused=a.manual_paused,
            kill_switch_active=a.kill_switch_active,
            last_processed_bar_utc=a.last_processed_bar_utc,
            model_id=a.model_id,
            open_positions=len(self.store.load_open_positions()),
        )

    def get_open_positions(self) -> Sequence[PositionRecord]:
        return self.store.load_open_positions()

    def fetch_latest_h1_bars(self, symbol: str, end_exclusive: pd.Timestamp) -> pd.DataFrame:
        if self.feed is None:
            raise RuntimeError("no bar feed configured")
        return self.feed.fetch_h1(symbol, end_exclusive)

    def _require_bar(self) -> _Book:
        if self._book is None or self._bar is None:
            raise RuntimeError("paper fills happen only while a bar is being processed")
        return self._book

    def place_order(
        self,
        ticket: Mapping[str, Any],
        *,
        fill_time_utc: pd.Timestamp,
        signal_time_utc: pd.Timestamp,
        prediction: PredictionResult,
    ) -> PositionRecord:
        """Fill an APPROVED firewall ticket verbatim (commission charged at entry)."""
        book = self._require_bar()
        symbol = str(ticket["symbol"])
        if symbol in self._positions:  # defence in depth; the firewall already refuses this
            raise RuntimeError(f"{symbol} already open: no grid / averaging / Martingale")
        pos = PositionRecord(
            symbol=symbol,
            direction=int(ticket["direction"]),
            lots=_d(ticket["lots"]),
            entry_price=_d(ticket["entry_price"]),
            broker_hard_sl=_d(ticket["broker_hard_sl"]),
            broker_hard_tp=_d(ticket["broker_hard_tp"]),
            vertical_exit_utc=pd.Timestamp(ticket["vertical_exit_utc"]).tz_convert("UTC"),
            risk_amount=_d(ticket["risk_amount"]),
            commission_amount=_d(ticket["commission_amount"]),
            usd_beta=int(ticket["usd_beta"]),
            entry_time_utc=pd.Timestamp(fill_time_utc),
            signal_time_utc=pd.Timestamp(signal_time_utc),
            meta_prob_eq=prediction.meta_prob_eq,
            p_win=prediction.p_win if math.isfinite(prediction.p_win) else None,
            pred_er=prediction.pred_er if math.isfinite(prediction.pred_er) else None,
            risk_pct=float(ticket["risk_pct"]),
        )
        book.cash -= pos.commission_amount
        self._positions[symbol] = pos
        self._opened.append(pos)
        side = "BUY" if pos.direction == 1 else "SELL"
        self._events.append(BrokerEvent(
            "ENTRY_FILLED",
            f"ENTRY {side} {pos.lots} {symbol} @ {pos.entry_price} | SL {pos.broker_hard_sl} "
            f"TP {pos.broker_hard_tp} | risk {pos.risk_pct:.3f}% | meta_eq "
            f"{pos.meta_prob_eq:.3f} | time exit {pos.vertical_exit_utc:%Y-%m-%d %H:%M}Z",
            pd.Timestamp(fill_time_utc),
        ))
        return pos

    def close_position(
        self, symbol: str, *, price: Decimal, time_utc: pd.Timestamp, reason: str
    ) -> ClosedTrade:
        book = self._require_bar()
        pos = self._positions.pop(symbol)
        pnl = pos.direction * (price - pos.entry_price) / self.pip * self.pip_value * pos.lots
        book.cash += pnl
        realized = pnl - pos.commission_amount
        if realized < 0:
            book.consecutive += 1
            if book.consecutive >= self.max_losses:
                book.pause_until = (time_utc + pd.Timedelta(days=1)).date()
        elif realized > 0:
            book.consecutive = 0
        trade = ClosedTrade(pos, price, pd.Timestamp(time_utc), reason, realized)
        self._closed.append(trade)
        self._events.append(BrokerEvent(
            "TRADE_CLOSED",
            f"CLOSED {symbol} {reason} @ {price} | P&L {realized:+.2f} | "
            f"{trade.net_r:+.2f}R | equity {book.cash:.2f}",
            pd.Timestamp(time_utc),
        ))
        self._mark(float(book.cash))
        return trade

    # ---- valuation ------------------------------------------------------------------------
    def _equity(self, prices: Mapping[str, float]) -> float:
        book = self._require_bar()
        pos = self._positions.get(self.symbol)
        if pos is None:
            return float(book.cash)
        px = _d(prices["bid" if pos.direction == 1 else "ask"])
        floating = pos.direction * (px - pos.entry_price) / self.pip * self.pip_value * pos.lots
        return float(book.cash + floating)

    def _mark(self, equity: float, *, update_peak: bool = True) -> None:
        """Latch the 8 % halt on ``equity``. ``update_peak=False`` checks against the existing
        high-water mark without raising it (opening marks: keeps engine sizing parity)."""
        book = self._require_bar()
        if update_peak:
            book.peak = max(book.peak, equity)
        if not book.halted:
            eff = _d(max(book.peak, book.daily_start))
            dd = (eff - _d(equity)) / eff * 100
            if dd >= self.halt_dd_pct:
                book.halted = True
                assert self._bar is not None
                self._events.append(BrokerEvent(
                    "DD_HALT",
                    f"8% DRAWDOWN HALT latched ({dd:.2f}% from {eff:.2f}); demoted to PAPER, "
                    "no new entries ever (open trade still managed to its exits)",
                    self._bar,
                ))

    # ---- main entry points ----------------------------------------------------------------
    def process_bars(
        self,
        gold: pd.DataFrame,
        partner: pd.DataFrame | None,
        *,
        start_utc: pd.Timestamp | None = None,
        through_utc: pd.Timestamp | None = None,
        wall_clock_utc: pd.Timestamp | None = None,
    ) -> ProcessReport:
        """Process every closed bar in ``[start_utc, through_utc]`` after the last committed one.

        Position management (exits, ``/kill`` flattens, the 8 % latch) needs ONLY the XAUUSD
        bars. New entries additionally need the verified model and the EURUSD partner bars; if
        either is missing (``predictor is None`` / ``partner is None``) every candidate is
        recorded as ``ENTRY_DEPENDENCY_UNAVAILABLE`` (fail closed) while exits keep running.
        ``wall_clock_utc`` (live only) drives the stale-catch-up and calendar-expiry gates.
        """
        report = ProcessReport()
        if gold.empty:
            return report
        frame = self.strategy.compute(gold)
        entry_block: str | None = None
        feat_cols: list[str] = []
        feat_values: np.ndarray | None = None
        feat_error: str | None = None
        if partner is not None and not partner.empty:
            # Needed for entries AND for the shadow rows' features (even without a model).
            try:
                feats = build_features(gold, partner, frame, self.strategy.name)
                feat_cols = list(feats.columns)
                feat_values = feats.to_numpy(dtype=np.float64)
            except Exception as exc:  # fail closed: no features => no entries this run
                feat_error = f"feature build failed ({type(exc).__name__}: {exc})"
        if self.predictor is None:
            entry_block = "model artifact unavailable (missing or failed verification)"
        elif partner is None or partner.empty:
            entry_block = f"{self.partner} partner feed unavailable"
        elif feat_values is None:
            entry_block = feat_error or "features unavailable"
        report.entry_block_reason = entry_block
        idx = pd.DatetimeIndex(gold.index)
        signal = frame["signal"].to_numpy(dtype=np.int64)
        atr = frame["atr_14"].to_numpy(dtype=float)
        px = {k: gold[k].to_numpy(dtype=float) for k in (
            "bid_open", "bid_high", "bid_low", "bid_close",
            "ask_open", "ask_high", "ask_low", "ask_close")}
        wall = None if wall_clock_utc is None else pd.Timestamp(wall_clock_utc).tz_convert("UTC")
        with localcontext(_DECIMAL_CTX):
            for j in range(len(idx)):
                ts = pd.Timestamp(idx[j])
                if start_utc is not None and ts < start_utc:
                    continue
                if through_utc is not None and ts > through_utc:
                    break
                acct = self.store.load_account()
                if acct.last_processed_bar_utc is not None and ts <= acct.last_processed_bar_utc:
                    report.bars_skipped_already_done += 1
                    continue
                row: dict[str, float] | None = None
                shadow_row: dict[str, float] | None = None
                if feat_values is not None:
                    shadow_row = dict(zip(feat_cols, feat_values[j], strict=True))
                    if j:
                        row = dict(zip(feat_cols, feat_values[j - 1], strict=True))
                if entry_block is not None:
                    row = None
                ctx = _BarInputs(j, idx, signal, atr, px, row, entry_block, wall, shadow_row)
                result = self._process_bar(acct, ctx, report, force_block=None)
                attempts = 1
                while result.blocked_flag is not None and attempts < _MAX_BAR_ATTEMPTS:
                    # An operator flag / /kill / champion changed while this bar was evaluated:
                    # nothing was written. Redo the bar from fresh state with any entry blocked
                    # (a concurrent /kill now flattens on this exact bar).
                    report.concurrent_blocks += 1
                    acct = self.store.load_account()
                    result = self._process_bar(acct, ctx, report,
                                               force_block=result.blocked_flag)
                    attempts += 1
                if result.blocked_flag is not None:
                    # Still contended: stop here (never skip an uncommitted bar); the next
                    # run resumes from the last committed bar.
                    report.concurrent_blocks += 1
                    break
                if not result.committed:
                    report.bars_skipped_already_done += 1
        return report

    def run_once(self, now_utc: pd.Timestamp) -> ProcessReport:
        """Fetch closed H1 bars (end = top of the current hour) and process the new ones.

        The XAUUSD feed is mandatory (it manages exits); a failing EURUSD partner feed only
        disables new entries for this run.
        """
        now = pd.Timestamp(now_utc).tz_convert("UTC")
        end = now.floor("h")
        gold = self.fetch_latest_h1_bars(self.symbol, end)
        gold = gold[gold.index <= end - H1_DELTA]
        partner: pd.DataFrame | None
        try:
            partner = self.fetch_latest_h1_bars(self.partner, end)
        except Exception:
            partner = None
        acct = self.store.load_account()
        start = None
        if acct.last_processed_bar_utc is None and len(gold):
            start = pd.Timestamp(gold.index[-1])  # fresh store: start at the latest closed bar
        report = self.process_bars(gold, partner, start_utc=start, wall_clock_utc=now)
        if report.entry_block_reason is not None:
            report.events.append(BrokerEvent(
                "ENTRIES_DISABLED",
                f"NEW ENTRIES DISABLED (fail-closed): {report.entry_block_reason}. Exits, "
                "stops and /kill are still managed.",
                end,
            ))
        return report

    def _process_bar(
        self,
        acct: AccountState,
        ctx: _BarInputs,
        report: ProcessReport,
        *,
        force_block: str | None,
    ) -> CommitResult:
        j, px = ctx.j, ctx.px
        ts = pd.Timestamp(ctx.idx[j])
        self._bar = ts
        self._book = book = _Book(
            state=acct, cash=acct.equity, peak=acct.peak_equity,
            daily_start=acct.daily_start_equity, last_close=acct.last_close_equity,
            last_date=acct.last_utc_date, consecutive=acct.consecutive_losses,
            pause_until=acct.pause_until_utc_date, halted=acct.halt_latched,
        )
        self._positions = {p.symbol: p for p in self.store.load_open_positions()}
        self._opened, self._closed, self._events = [], [], []
        kill_at = acct.kill_requested_at_utc
        kill_at_open = acct.kill_switch_active and (kill_at is None or ts >= kill_at)
        kill_at_close = (
            acct.kill_switch_active and kill_at is not None and ts < kill_at < ts + H1_DELTA
        )
        try:
            # 0. UTC day roll.
            today = ts.date()
            if book.last_date != today:
                book.daily_start = book.last_close
                if book.consecutive >= self.max_losses:
                    book.consecutive = 0
                if book.pause_until is not None and today >= book.pause_until:
                    book.pause_until = None
                book.last_date = today
            open_q = {"bid": px["bid_open"][j], "ask": px["ask_open"][j]}

            # 1. Exits at the OPEN (certified order), then a /kill requested at or before this
            #    bar's open flattens at the open (never retroactively at an earlier bar).
            pos = self._positions.get(self.symbol)
            if pos is not None and ts > pos.entry_time_utc:
                d = pos.direction
                p = _d(open_q["bid" if d == 1 else "ask"])
                if d * (p - pos.broker_hard_sl) <= 0:
                    self.close_position(self.symbol, price=p, time_utc=ts, reason="SL")
                elif d * (p - pos.broker_hard_tp) >= 0:
                    self.close_position(self.symbol, price=pos.broker_hard_tp, time_utc=ts,
                                        reason="TP")
                elif ts >= pos.vertical_exit_utc:
                    self.close_position(self.symbol, price=p, time_utc=ts, reason="TIME")
            pos = self._positions.get(self.symbol)
            if pos is not None and kill_at_open:
                p = _d(open_q["bid" if pos.direction == 1 else "ask"])
                self.close_position(self.symbol, price=p, time_utc=ts, reason="KILL_SWITCH")

            # 1b. Unconditional opening-mark drawdown check (before any no-entry early exit):
            #     a bar that breaches 8 % at the open and recovers by the close still latches.
            if self.symbol in self._positions:
                self._mark(self._equity(open_q), update_peak=False)

            # 2. Candidate from bar i = j - 1.
            audit = self._evaluate_candidate(acct, ctx, open_q, force_block)

            # 3. Intrabar, worst case first (also for a position filled at this bar's open).
            pos = self._positions.get(self.symbol)
            if pos is not None:
                d = pos.direction
                worst = _d(px["bid_low"][j] if d == 1 else px["ask_high"][j])
                best = _d(px["bid_high"][j] if d == 1 else px["ask_low"][j])
                if d * (worst - pos.broker_hard_sl) <= 0:
                    self.close_position(self.symbol, price=pos.broker_hard_sl, time_utc=ts,
                                        reason="SL")
                elif d * (best - pos.broker_hard_tp) >= 0:
                    self.close_position(self.symbol, price=pos.broker_hard_tp, time_utc=ts,
                                        reason="TP")

            # 3b. /kill that arrived during this bar: flatten at the bar close.
            close_q = {"bid": px["bid_close"][j], "ask": px["ask_close"][j]}
            pos = self._positions.get(self.symbol)
            if pos is not None and kill_at_close:
                p = _d(close_q["bid" if pos.direction == 1 else "ask"])
                self.close_position(self.symbol, price=p, time_utc=ts + H1_DELTA,
                                    reason="KILL_SWITCH")

            # 4. Close mark + continuous 8 % latch.
            close_eq = self._equity(close_q)
            self._mark(close_eq)
            book.last_close = close_eq

            # 5. Counterfactual shadow tracking (isolated reference unit; never the book).
            shadow_rows = self._shadow_step(acct, ctx, ts)

            # 6. Drift auto-shield (latched in this same commit).
            shadow_only = acct.shadow_only_mode
            shadow_reason = acct.shadow_only_reason
            drift_tripped = False
            if self.drift_auto_shield and not shadow_only:
                drift = self._drift_after_bar(acct, close_eq, book.peak, book.daily_start)
                if drift.tripped:
                    shadow_only, shadow_reason, drift_tripped = True, drift.reason, True
                    self._events.append(BrokerEvent(
                        "DRIFT_SHADOW_ONLY",
                        f"DRIFT_SHADOW_ONLY: {drift.reason}. New entries are blocked "
                        "(SHADOW_ONLY_DRIFT_GUARD); exits, stops, /kill and shadow logging "
                        "continue until a Challenger is promoted or an authorised /resume.",
                        ts,
                    ))

            new_state = AccountState(
                account_mode=acct.account_mode,
                initial_equity=acct.initial_equity,
                equity=book.cash,
                peak_equity=book.peak,
                daily_start_equity=book.daily_start,
                last_close_equity=book.last_close,
                last_utc_date=book.last_date,
                consecutive_losses=book.consecutive,
                pause_until_utc_date=book.pause_until,
                halt_latched=book.halted,
                manual_paused=acct.manual_paused,
                kill_switch_active=acct.kill_switch_active,
                last_processed_bar_utc=ts,
                model_id=self.model_id,
                kill_requested_at_utc=acct.kill_requested_at_utc,
                shadow_only_mode=shadow_only,
                shadow_only_reason=shadow_reason,
                shield_peak_equity=acct.shield_peak_equity,
                drift_baseline_trade_id=acct.drift_baseline_trade_id,
                shield_epoch=acct.shield_epoch,
            )
            audit = replace(audit, equity_close=_d(close_eq),
                            drawdown_pct=new_state.drawdown_pct())
            # 7. One atomic commit (re-checks the operator flags under the write lock).
            result = self.store.commit_bar(
                account=new_state, opened=self._opened, closed=self._closed, audit=audit,
                shadow=shadow_rows, expected_model_id=self.model_id,
            )
            if result.committed:
                report.bars_processed += 1
                report.drift_trips += int(drift_tripped)
                stats = self._shadow_stats
                report.shadow_registered += stats["registered"]
                report.shadow_filled += stats["filled"]
                report.shadow_resolved += stats["resolved"]
                report.shadow_void += stats["void"]
                report.trades_closed += len(self._closed)
                report.decisions[audit.decision] += 1
                report.events.extend(self._events)
                report.close_marks.append(close_eq)
                if audit.signal != 0:
                    report.signals += 1
            return result
        finally:
            self._book, self._bar = None, None
            self._opened, self._closed, self._events = [], [], []

    def _evaluate_candidate(
        self,
        acct: AccountState,
        ctx: _BarInputs,
        open_q: Mapping[str, float],
        force_block: str | None,
    ) -> AuditRecord:
        j, idx = ctx.j, ctx.idx
        ts = pd.Timestamp(idx[j])
        zero = Decimal(0)

        def record(decision: str, reason: str, *, sig: int = 0,
                   sig_time: pd.Timestamp | None = None,
                   pred: PredictionResult | None = None,
                   news: tuple[bool, str] | None = None) -> AuditRecord:
            def fin(x: float) -> float | None:
                return x if math.isfinite(x) else None
            return AuditRecord(
                bar_utc=ts, symbol=self.symbol, signal_bar_utc=sig_time, signal=sig,
                decision=decision, reason=reason,
                meta_prob_eq=None if pred is None else pred.meta_prob_eq,
                p_win=None if pred is None else fin(pred.p_win),
                pred_er=None if pred is None else fin(pred.pred_er),
                is_news_blackout=None if news is None else news[0],
                news_reason=None if news is None else news[1],
                equity_close=zero, drawdown_pct=0.0,
            )

        if j == 0 or int(ctx.signal[j - 1]) == 0:
            return record("NO_SIGNAL", "no strategy signal on the previous bar")
        i = j - 1
        sig = int(ctx.signal[i])
        sig_time = pd.Timestamp(idx[i])
        if acct.last_processed_bar_utc is None or acct.last_processed_bar_utc != sig_time:
            return record("SIGNAL_BEFORE_START", "signal bar precedes this store's first bar",
                          sig=sig, sig_time=sig_time)
        if ts - sig_time != H1_DELTA:
            return record("NO_CONTIGUOUS_NEXT_BAR", f"gap {ts - sig_time} after the signal bar",
                          sig=sig, sig_time=sig_time)
        book = self._require_bar()
        equity_open = self._equity(open_q)
        self._mark(equity_open)
        blocked: tuple[str, str] | None = None
        if force_block == "CONCURRENT_MODEL_CHANGE":
            blocked = ("CONCURRENT_MODEL_CHANGE",
                       f"the registry CHAMPION changed while this bar was scored by "
                       f"{self.model_id}; entry aborted (no stale-model trade)")
        elif force_block is not None:
            blocked = ("CONCURRENT_OPERATOR_BLOCK",
                       f"{force_block} was set while this bar was evaluated; entry aborted")
        elif acct.kill_switch_active:
            blocked = ("KILL_SWITCH", "/kill is active: no new entries")
        elif book.halted:
            blocked = ("HALT_LATCHED", "permanent 8% drawdown latch: no new entries")
        elif acct.manual_paused:
            blocked = ("MANUAL_PAUSE", "/pause is active: no new entries")
        elif acct.shadow_only_mode:
            blocked = ("SHADOW_ONLY_DRIFT_GUARD",
                       f"drift shield active ({acct.shadow_only_reason or 'drift'}): signal is "
                       "logged and resolved in shadow only")
        elif (self.max_entry_lag is not None and ctx.wall_clock is not None
              and ts < ctx.wall_clock - self.max_entry_lag):
            blocked = ("STALE_CATCHUP_BAR",
                       f"fill bar {ts:%Y-%m-%d %H:%M}Z is older than wall clock "
                       f"{ctx.wall_clock:%Y-%m-%d %H:%M}Z - {self.max_entry_lag}")
        elif ctx.entry_block is not None or ctx.feature_row is None or self.predictor is None:
            blocked = ("ENTRY_DEPENDENCY_UNAVAILABLE", ctx.entry_block or "no feature row")
        elif self.artifact_cutoff_utc is not None and sig_time <= self.artifact_cutoff_utc:
            blocked = ("ARTIFACT_CUTOFF_CONFLICT",
                       f"signal bar {sig_time:%Y-%m-%d %H:%M}Z <= model data cutoff "
                       f"{self.artifact_cutoff_utc:%Y-%m-%d %H:%M}Z (would be in-sample)")
        if blocked is not None:
            return record(blocked[0], blocked[1], sig=sig, sig_time=sig_time)
        assert self.predictor is not None and ctx.feature_row is not None
        pred = self.predictor.predict_meta_prob_eq(ctx.feature_row)
        wall = None if ctx.wall_clock is None else ctx.wall_clock.to_pydatetime()
        nc = self.news.check(ts.to_pydatetime(), wall)
        news = (nc.is_blackout, nc.reason)
        try:
            trade_signal = TradeSignal.from_bid_ask(
                symbol=self.symbol,
                direction=sig,
                bid=float(open_q["bid"]),
                ask=float(open_q["ask"]),
                atr_14=float(ctx.atr[i]),
                pip_value_per_lot=self.pip_value_f,
                meta_prob=pred.meta_prob_eq,
                usd_beta=self.usd_beta,
                is_news_blackout=nc.is_blackout,
                price_decimals=self.spec.price_decimals,
                pip_size=self.spec.pip_size,
                commission_per_lot=self.commission_f,
            )
        except ValueError as exc:
            return record(RejectCode.INVALID_INPUT.value, f"bad quote: {exc}",
                          sig=sig, sig_time=sig_time, pred=pred, news=news)
        portfolio = PortfolioState(
            equity=equity_open,
            peak_equity=book.peak,
            daily_start_equity=book.daily_start,
            consecutive_losses=book.consecutive,
            open_positions=tuple(p.to_open_position() for p in self._positions.values()),
        )
        decision = self.firewall.evaluate(trade_signal, portfolio, now_utc=ts.to_pydatetime())
        if decision.demote_to_paper and not book.halted:
            book.halted = True
            self._events.append(BrokerEvent(
                "DD_HALT", f"8% DRAWDOWN HALT (firewall): {decision.reason}", ts))
        if decision.approved and decision.ticket is not None and not book.halted:
            self.place_order(decision.ticket, fill_time_utc=ts, signal_time_utc=sig_time,
                             prediction=pred)
        return record(decision.code.value, decision.reason, sig=sig, sig_time=sig_time,
                      pred=pred, news=news)

    # ---- Stage 5: shadow tracking + drift shield --------------------------------------------
    def _shadow_step(self, acct: AccountState, ctx: _BarInputs,
                     ts: pd.Timestamp) -> list[ShadowSignal]:
        j, px = ctx.j, ctx.px
        bar = ShadowBar(
            ts=ts,
            bid_open=float(px["bid_open"][j]), bid_high=float(px["bid_high"][j]),
            bid_low=float(px["bid_low"][j]), ask_open=float(px["ask_open"][j]),
            ask_high=float(px["ask_high"][j]), ask_low=float(px["ask_low"][j]),
        )
        active = self.store.load_shadow_signals((ShadowStatus.PENDING_FILL, ShadowStatus.OPEN))
        executed = frozenset(p.signal_time_utc for p in self._opened)
        changed = self.shadow.step(active, bar, executed_signal_bars=executed)
        before = {s.signal_bar_utc: s.status for s in active}
        stats: Counter[str] = Counter()
        for row in changed:
            was = before.get(row.signal_bar_utc)
            if was is ShadowStatus.PENDING_FILL and row.status is not ShadowStatus.VOID:
                stats["filled"] += 1
            if row.status is ShadowStatus.RESOLVED:
                stats["resolved"] += 1
            elif row.status is ShadowStatus.VOID:
                stats["void"] += 1
        sig = int(ctx.signal[j])
        if sig != 0:
            changed.append(self._register_shadow(ctx, ts, sig))
            stats["registered"] += 1
        self._shadow_stats = stats
        return changed

    def _register_shadow(self, ctx: _BarInputs, ts: pd.Timestamp, sig: int) -> ShadowSignal:
        """Bar ``j`` is a signal bar: log it with its features and the champion's view."""
        pred: PredictionResult | None = None
        in_sample = self.artifact_cutoff_utc is not None and ts <= self.artifact_cutoff_utc
        if self.predictor is not None and ctx.shadow_row is not None and not in_sample:
            pred = self.predictor.predict_meta_prob_eq(ctx.shadow_row)
        return self.shadow.register(
            ts, sig, float(ctx.atr[ctx.j]),
            features=ctx.shadow_row,
            champion_model_id=self.model_id if pred is not None else None,
            champion_meta_prob_eq=None if pred is None else pred.meta_prob_eq,
            champion_p_win=None if pred is None else pred.p_win,
        )

    def _drift_after_bar(self, acct: AccountState, close_eq: float, peak: float,
                         daily_start: float) -> DriftStatus:
        """Drift rule over the trades / marks since the shield's last reset (incl. this bar)."""
        closed_now = [t.net_r for t in reversed(self._closed)]
        recent = closed_now + self.store.recent_net_r(
            DRIFT_LOOKBACK, after_id=acct.drift_baseline_trade_id)
        if acct.shield_peak_equity is None:  # never reset: the account's own drawdown
            eff = max(peak, daily_start, close_eq)
        else:
            eff = max(acct.shield_peak_equity, close_eq)
        dd = (eff - close_eq) / eff * 100.0 if eff > 0 else 0.0
        return evaluate_drift(recent, dd)

    def drift_status(self) -> DriftStatus:
        """Current drift-shield measure (for ``shadow-status`` / ``/model``)."""
        return shield_status(self.store)

    # ---- live drift watchdog ----------------------------------------------------------------
    def check_health(self) -> HealthReport:
        acct = self.store.load_account()
        recent = self.store.recent_net_r(DRIFT_LOOKBACK)
        avg = float(np.mean(recent)) if recent else math.nan
        dd = acct.drawdown_pct()
        warnings: list[str] = []
        if len(recent) >= DRIFT_LOOKBACK and avg < DRIFT_MIN_AVG_R:
            warnings.append(
                f"DRIFT: last {len(recent)} paper trades average {avg:+.3f}R < "
                f"{DRIFT_MIN_AVG_R:+.2f}R"
            )
        if dd > DRIFT_MAX_DD_PCT:
            warnings.append(f"DRAWDOWN: {dd:.2f}% > {DRIFT_MAX_DD_PCT:.1f}%")
        return HealthReport(not warnings, tuple(warnings), len(recent), avg, dd)
