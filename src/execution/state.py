"""Crash-safe SQLite state store for the paper/live daemon (stdlib ``sqlite3``, WAL mode).

Tables
------
* ``account_state`` (single row): account mode, realised ``equity`` (cash, Decimal text),
  ``peak_equity``, ``daily_start_equity``, ``last_close_equity``, ``last_utc_date``,
  ``consecutive_losses``, ``pause_until_utc_date``, ``halt_latched`` (permanent 8 % latch),
  ``manual_paused`` (``/pause``), ``kill_switch_active`` (``/kill``), ``last_processed_bar_utc``.
* ``open_positions``: everything needed to rebuild :class:`~src.risk.firewall.OpenPosition` and to
  keep managing the trade after a restart. ``symbol`` is UNIQUE: the database itself refuses a
  second open trade per symbol (no grid / averaging even if the engine were wrong).
* ``trade_history``: closed trades with realised P&L (commission included), net R, exit reason.
* ``decision_audit_log``: one row per processed H1 bar (``bar_utc`` PRIMARY KEY).
* ``kv``: small operational key/values (Telegram update offset, alert de-duplication).
* ``shadow_signals`` (Stage 5): every raw ``gold_pullback`` candidate, executed or not, tracked on
  an isolated $10,000 reference unit until it resolves (``PENDING_FILL -> OPEN -> RESOLVED``, or
  ``VOID`` if even the reference ticket cannot be filled). ``signal_bar_utc`` is UNIQUE and a
  ``RESOLVED`` / ``VOID`` row can never be rewritten (the upsert is guarded by its status).
* ``model_registry`` / ``promotion_audit_log`` (Stage 5): champion-challenger registry; a partial
  UNIQUE index lets the database itself refuse a second ``CHAMPION`` row.

Crash safety & idempotency
--------------------------
:meth:`SQLiteStateStore.commit_bar` writes a bar's complete outcome (closed trades, new
positions, account row, audit row, ``last_processed_bar_utc``) in ONE ``BEGIN IMMEDIATE``
transaction. Either all of it lands or none of it does. Re-committing a bar at or before
``last_processed_bar_utc`` is a strict no-op, so a crash/restart can never double-enter a trade.

Operator flags (``manual_paused``, ``kill_switch_active``) are written only by
:meth:`set_manual_paused` / :meth:`activate_kill_switch`; ``commit_bar`` never overwrites them,
and it can only ever *set* ``halt_latched`` (``MAX(old, new)``) - nothing in this module clears it.

Stage 5 drift shield: ``commit_bar`` may only *set* ``shadow_only_mode`` (``MAX``), and only if
the shield epoch it evaluated against is still current. :meth:`reset_drift_shield` (called on a
Challenger promotion or an authorised ``/resume`` without halt/kill) is the only way to clear it;
it bumps ``shield_epoch``, re-bases the shield's high-water mark at the current mark and starts a
new trade window, so a stale bar evaluation can never re-trip a freshly cleared shield.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.risk.firewall import AccountMode, OpenPosition

__all__ = [
    "AccountState",
    "AuditRecord",
    "ClosedTrade",
    "CommitResult",
    "PositionRecord",
    "SQLiteStateStore",
    "ShadowSignal",
    "ShadowStatus",
    "iso_utc",
    "parse_utc",
]

SCHEMA_VERSION: Final[int] = 1
_H1: Final[pd.Timedelta] = pd.Timedelta(hours=1)

_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS account_state (
    id                     INTEGER PRIMARY KEY CHECK (id = 1),
    account_mode           TEXT    NOT NULL,
    initial_equity         TEXT    NOT NULL,
    equity                 TEXT    NOT NULL,
    peak_equity            TEXT    NOT NULL,
    daily_start_equity     TEXT    NOT NULL,
    last_close_equity      TEXT    NOT NULL,
    last_utc_date          TEXT,
    consecutive_losses     INTEGER NOT NULL DEFAULT 0,
    pause_until_utc_date   TEXT,
    halt_latched           INTEGER NOT NULL DEFAULT 0 CHECK (halt_latched IN (0, 1)),
    manual_paused          INTEGER NOT NULL DEFAULT 0 CHECK (manual_paused IN (0, 1)),
    kill_switch_active     INTEGER NOT NULL DEFAULT 0 CHECK (kill_switch_active IN (0, 1)),
    kill_requested_at_utc  TEXT,
    last_processed_bar_utc TEXT,
    model_id               TEXT,
    schema_version         INTEGER NOT NULL,
    shadow_only_mode       INTEGER NOT NULL DEFAULT 0 CHECK (shadow_only_mode IN (0, 1)),
    shadow_only_reason     TEXT,
    shield_peak_equity     REAL,
    drift_baseline_trade_id INTEGER NOT NULL DEFAULT 0,
    shield_epoch           INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS open_positions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    position_key      TEXT    NOT NULL UNIQUE,
    symbol            TEXT    NOT NULL UNIQUE,
    direction         INTEGER NOT NULL CHECK (direction IN (-1, 1)),
    lots              TEXT    NOT NULL,
    entry_price       TEXT    NOT NULL,
    broker_hard_sl    TEXT    NOT NULL,
    broker_hard_tp    TEXT    NOT NULL,
    vertical_exit_utc TEXT    NOT NULL,
    risk_amount       TEXT    NOT NULL,
    commission_amount TEXT    NOT NULL,
    usd_beta          INTEGER NOT NULL,
    entry_time_utc    TEXT    NOT NULL,
    signal_time_utc   TEXT    NOT NULL,
    meta_prob_eq      REAL    NOT NULL,
    p_win             REAL,
    pred_er           REAL,
    risk_pct          REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS trade_history (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    position_key      TEXT    NOT NULL UNIQUE,
    symbol            TEXT    NOT NULL,
    direction         INTEGER NOT NULL,
    lots              TEXT    NOT NULL,
    entry_price       TEXT    NOT NULL,
    exit_price        TEXT    NOT NULL,
    entry_time_utc    TEXT    NOT NULL,
    exit_time_utc     TEXT    NOT NULL,
    exit_reason       TEXT    NOT NULL,
    realized_pnl      TEXT    NOT NULL,
    net_r             REAL    NOT NULL,
    risk_amount       TEXT    NOT NULL,
    meta_prob_eq      REAL    NOT NULL,
    p_win             REAL,
    pred_er           REAL
);
CREATE TABLE IF NOT EXISTS decision_audit_log (
    bar_utc           TEXT    PRIMARY KEY,
    symbol            TEXT    NOT NULL,
    signal_bar_utc    TEXT,
    signal            INTEGER NOT NULL,
    decision          TEXT    NOT NULL,
    reason            TEXT    NOT NULL,
    meta_prob_eq      REAL,
    p_win             REAL,
    pred_er           REAL,
    is_news_blackout  INTEGER,
    news_reason       TEXT,
    equity_close      TEXT    NOT NULL,
    drawdown_pct      REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS telegram_state (
    id                      INTEGER PRIMARY KEY CHECK (id = 1),
    last_telegram_update_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shadow_signals (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_bar_utc        TEXT    NOT NULL UNIQUE,
    entry_bar_utc         TEXT    NOT NULL,
    symbol                TEXT    NOT NULL,
    direction             INTEGER NOT NULL CHECK (direction IN (-1, 1)),
    signal_atr            REAL    NOT NULL,
    features_json         TEXT,
    champion_model_id     TEXT,
    champion_meta_prob_eq REAL,
    champion_p_win        REAL,
    was_executed          INTEGER NOT NULL DEFAULT 0 CHECK (was_executed IN (0, 1)),
    status                TEXT    NOT NULL
                          CHECK (status IN ('PENDING_FILL', 'OPEN', 'RESOLVED', 'VOID')),
    entry_price           TEXT,
    sl_price              TEXT,
    tp_price              TEXT,
    vertical_exit_utc     TEXT,
    ref_lots              TEXT,
    ref_risk_amount       TEXT,
    ref_commission        TEXT,
    ref_sl_distance       TEXT,
    exit_bar_utc          TEXT,
    exit_price            TEXT,
    exit_reason           TEXT,
    net_r                 REAL,
    mae_r                 REAL    NOT NULL DEFAULT 0.0,
    net_pnl_ref           TEXT,
    label_y               INTEGER CHECK (label_y IS NULL OR label_y IN (0, 1))
);
CREATE INDEX IF NOT EXISTS shadow_status_idx ON shadow_signals (status);
CREATE TABLE IF NOT EXISTS model_registry (
    model_id             TEXT    PRIMARY KEY,
    artifact_dir         TEXT    NOT NULL,
    sha256               TEXT    NOT NULL,
    data_cutoff_utc      TEXT    NOT NULL,
    train_sample_count   INTEGER NOT NULL,
    role                 TEXT    NOT NULL
                         CHECK (role IN ('CHAMPION', 'CHALLENGER', 'ARCHIVED', 'ROLLED_BACK')),
    promoted_at_utc      TEXT,
    previous_champion_id TEXT,
    metrics_json         TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_champion_idx ON model_registry (role)
    WHERE role = 'CHAMPION';
CREATE TABLE IF NOT EXISTS promotion_audit_log (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc       TEXT    NOT NULL,
    challenger_model_id TEXT,
    champion_model_id   TEXT,
    decision            TEXT    NOT NULL CHECK (decision IN ('PROMOTED', 'REJECTED', 'ROLLBACK')),
    reason              TEXT    NOT NULL,
    metrics_diff_json   TEXT
);
"""

#: Forward migrations for databases created by an earlier stage (column -> DDL suffix).
_ACCOUNT_MIGRATIONS: Final[tuple[tuple[str, str], ...]] = (
    ("kill_requested_at_utc", "TEXT"),
    ("shadow_only_mode",
     "INTEGER NOT NULL DEFAULT 0 CHECK (shadow_only_mode IN (0, 1))"),
    ("shadow_only_reason", "TEXT"),
    ("shield_peak_equity", "REAL"),
    ("drift_baseline_trade_id", "INTEGER NOT NULL DEFAULT 0"),
    ("shield_epoch", "INTEGER NOT NULL DEFAULT 0"),
)


class ShadowStatus(StrEnum):
    PENDING_FILL = "PENDING_FILL"  # signal bar closed; reference fill at the next bar's open
    OPEN = "OPEN"  # reference trade live (isolated $10,000 unit)
    RESOLVED = "RESOLVED"  # exit known: net_r / mae_r / label_y final (immutable)
    VOID = "VOID"  # the reference ticket itself could not be filled (no label, immutable)


def iso_utc(ts: datetime | pd.Timestamp) -> str:
    """Canonical, lexicographically sortable UTC text: ``YYYY-mm-ddTHH:MM:SSZ``."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text: str) -> pd.Timestamp:
    ts = pd.Timestamp(text)
    if ts.tzinfo is None:
        raise ValueError(f"stored timestamp {text!r} has no timezone")
    return ts.tz_convert("UTC")


@dataclass(frozen=True, slots=True)
class AccountState:
    account_mode: AccountMode
    initial_equity: Decimal
    equity: Decimal  # realised cash (commission included)
    peak_equity: float  # high-water mark of every mark-to-market valuation
    daily_start_equity: float  # prior UTC day's closing mark
    last_close_equity: float  # mark at the last processed bar close
    last_utc_date: date | None
    consecutive_losses: int
    pause_until_utc_date: date | None
    halt_latched: bool
    manual_paused: bool
    kill_switch_active: bool
    last_processed_bar_utc: pd.Timestamp | None
    model_id: str | None
    kill_requested_at_utc: pd.Timestamp | None = None
    #: Stage 5 drift auto-shield: entries blocked (exits, stops, /kill, shadow tracking go on).
    shadow_only_mode: bool = False
    shadow_only_reason: str | None = None
    #: Shield high-water mark since its last reset (``None`` => the account's own peak).
    shield_peak_equity: float | None = None
    #: The drift trade window only counts trades with ``trade_history.id`` above this.
    drift_baseline_trade_id: int = 0
    shield_epoch: int = 0

    def drawdown_pct(self, equity: float | None = None) -> float:
        eq = self.last_close_equity if equity is None else equity
        peak = max(self.peak_equity, self.daily_start_equity, eq)
        return (peak - eq) / peak * 100.0 if peak > 0 else 0.0


@dataclass(frozen=True, slots=True)
class PositionRecord:
    symbol: str
    direction: int
    lots: Decimal
    entry_price: Decimal
    broker_hard_sl: Decimal
    broker_hard_tp: Decimal
    vertical_exit_utc: pd.Timestamp
    risk_amount: Decimal
    commission_amount: Decimal
    usd_beta: int
    entry_time_utc: pd.Timestamp
    signal_time_utc: pd.Timestamp
    meta_prob_eq: float
    p_win: float | None
    pred_er: float | None
    risk_pct: float

    @property
    def position_key(self) -> str:
        """Stable client-side id (one trade per symbol per entry bar)."""
        return f"{self.symbol}@{iso_utc(self.entry_time_utc)}"

    def to_open_position(self) -> OpenPosition:
        return OpenPosition(
            symbol=self.symbol,
            direction=self.direction,
            usd_beta=self.usd_beta,
            risk_amount=float(self.risk_amount),
        )


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    position: PositionRecord
    exit_price: Decimal
    exit_time_utc: pd.Timestamp
    exit_reason: str
    realized_pnl: Decimal  # incl. commission

    @property
    def net_r(self) -> float:
        return float(self.realized_pnl / self.position.risk_amount)


@dataclass(frozen=True, slots=True)
class ShadowSignal:
    """One counterfactual candidate on the isolated $10,000 reference unit (see shadow_tracker)."""

    signal_bar_utc: pd.Timestamp
    entry_bar_utc: pd.Timestamp  # expected fill bar (signal + 1h); the actual fill bar if OPEN
    symbol: str
    direction: int
    signal_atr: float
    status: ShadowStatus
    features_json: str | None = None
    champion_model_id: str | None = None
    champion_meta_prob_eq: float | None = None
    champion_p_win: float | None = None
    was_executed: bool = False
    entry_price: Decimal | None = None
    sl_price: Decimal | None = None
    tp_price: Decimal | None = None
    vertical_exit_utc: pd.Timestamp | None = None
    ref_lots: Decimal | None = None
    ref_risk_amount: Decimal | None = None
    ref_commission: Decimal | None = None
    ref_sl_distance: Decimal | None = None
    exit_bar_utc: pd.Timestamp | None = None
    exit_price: Decimal | None = None
    exit_reason: str | None = None
    net_r: float | None = None
    mae_r: float = 0.0
    net_pnl_ref: Decimal | None = None
    label_y: int | None = None


_SHADOW_COLS: Final[tuple[str, ...]] = (
    "signal_bar_utc", "entry_bar_utc", "symbol", "direction", "signal_atr", "features_json",
    "champion_model_id", "champion_meta_prob_eq", "champion_p_win", "was_executed", "status",
    "entry_price", "sl_price", "tp_price", "vertical_exit_utc", "ref_lots", "ref_risk_amount",
    "ref_commission", "ref_sl_distance", "exit_bar_utc", "exit_price", "exit_reason", "net_r",
    "mae_r", "net_pnl_ref", "label_y",
)


def _opt_text(x: Decimal | None) -> str | None:
    return None if x is None else str(x)


def _opt_iso(x: pd.Timestamp | None) -> str | None:
    return None if x is None else iso_utc(x)


def _opt_dec(x: str | None) -> Decimal | None:
    return None if x is None else Decimal(x)


def _opt_ts(x: str | None) -> pd.Timestamp | None:
    return None if x is None else parse_utc(x)


def _shadow_params(s: ShadowSignal) -> tuple[Any, ...]:
    return (
        iso_utc(s.signal_bar_utc), iso_utc(s.entry_bar_utc), s.symbol, int(s.direction),
        float(s.signal_atr), s.features_json, s.champion_model_id,
        _opt_float(s.champion_meta_prob_eq), _opt_float(s.champion_p_win), int(s.was_executed),
        ShadowStatus(s.status).value, _opt_text(s.entry_price), _opt_text(s.sl_price),
        _opt_text(s.tp_price), _opt_iso(s.vertical_exit_utc), _opt_text(s.ref_lots),
        _opt_text(s.ref_risk_amount), _opt_text(s.ref_commission), _opt_text(s.ref_sl_distance),
        _opt_iso(s.exit_bar_utc), _opt_text(s.exit_price), s.exit_reason, _opt_float(s.net_r),
        float(s.mae_r), _opt_text(s.net_pnl_ref), s.label_y,
    )


def _shadow_from_row(r: sqlite3.Row) -> ShadowSignal:
    return ShadowSignal(
        signal_bar_utc=parse_utc(r["signal_bar_utc"]),
        entry_bar_utc=parse_utc(r["entry_bar_utc"]),
        symbol=r["symbol"],
        direction=int(r["direction"]),
        signal_atr=float(r["signal_atr"]),
        status=ShadowStatus(r["status"]),
        features_json=r["features_json"],
        champion_model_id=r["champion_model_id"],
        champion_meta_prob_eq=r["champion_meta_prob_eq"],
        champion_p_win=r["champion_p_win"],
        was_executed=bool(r["was_executed"]),
        entry_price=_opt_dec(r["entry_price"]),
        sl_price=_opt_dec(r["sl_price"]),
        tp_price=_opt_dec(r["tp_price"]),
        vertical_exit_utc=_opt_ts(r["vertical_exit_utc"]),
        ref_lots=_opt_dec(r["ref_lots"]),
        ref_risk_amount=_opt_dec(r["ref_risk_amount"]),
        ref_commission=_opt_dec(r["ref_commission"]),
        ref_sl_distance=_opt_dec(r["ref_sl_distance"]),
        exit_bar_utc=_opt_ts(r["exit_bar_utc"]),
        exit_price=_opt_dec(r["exit_price"]),
        exit_reason=r["exit_reason"],
        net_r=r["net_r"],
        mae_r=float(r["mae_r"]),
        net_pnl_ref=_opt_dec(r["net_pnl_ref"]),
        label_y=None if r["label_y"] is None else int(r["label_y"]),
    )


_SHADOW_UPSERT: Final[str] = (
    f"INSERT INTO shadow_signals ({', '.join(_SHADOW_COLS)}) "
    f"VALUES ({', '.join('?' for _ in _SHADOW_COLS)}) "
    "ON CONFLICT(signal_bar_utc) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in _SHADOW_COLS if c != "signal_bar_utc")
    # a RESOLVED / VOID label is final: it can never be rewritten
    + " WHERE shadow_signals.status IN ('PENDING_FILL', 'OPEN')"
)


@dataclass(frozen=True, slots=True)
class AuditRecord:
    bar_utc: pd.Timestamp
    symbol: str
    signal_bar_utc: pd.Timestamp | None
    signal: int
    decision: str  # "APPROVED", a RejectCode value, or an operational code (NO_SIGNAL, ...)
    reason: str
    meta_prob_eq: float | None
    p_win: float | None
    pred_er: float | None
    is_news_blackout: bool | None
    news_reason: str | None
    equity_close: Decimal
    drawdown_pct: float


@dataclass(frozen=True, slots=True)
class CommitResult:
    """Outcome of :meth:`SQLiteStateStore.commit_bar` (truthy iff the bar was written)."""

    committed: bool
    blocked_flag: str | None = None

    def __bool__(self) -> bool:
        return self.committed


def _opt_float(x: float | None) -> float | None:
    return None if x is None else float(x)


class SQLiteStateStore:
    """Single-writer state store. Every public mutation is one atomic transaction."""

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        """``read_only=True`` opens an existing DB with ``mode=ro``: SQLite itself refuses every
        write (``check-retrain --dry-run`` relies on this for its zero-write guarantee)."""
        self.path = path
        self.read_only = read_only
        if read_only:
            if not path.is_file():
                raise FileNotFoundError(f"no state DB at {path}")
            self._conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True,
                                         isolation_level=None, timeout=30.0)
            self._conn.row_factory = sqlite3.Row
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), isolation_level=None, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(account_state)")}
        for name, ddl in _ACCOUNT_MIGRATIONS:  # forward migration of earlier-stage databases
            if name not in cols:
                self._conn.execute(f"ALTER TABLE account_state ADD COLUMN {name} {ddl}")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteStateStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    @contextmanager
    def transaction(self, conn: sqlite3.Connection | None = None) -> Iterator[sqlite3.Connection]:
        """Public ``BEGIN IMMEDIATE`` transaction (or join the caller's ``conn``)."""
        with self._maybe_tx(conn) as c:
            yield c

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        """Read-only helper (sees the caller's open transaction on this connection)."""
        return self._conn.execute(sql, tuple(params)).fetchall()

    # ---- account --------------------------------------------------------------------------
    def is_initialized(self) -> bool:
        row = self._conn.execute("SELECT COUNT(*) FROM account_state").fetchone()
        return bool(row[0])

    def initialize(
        self,
        *,
        account_mode: AccountMode,
        initial_equity: Decimal,
        model_id: str | None = None,
    ) -> AccountState:
        """Create the account row once. Re-initialising an existing store is a no-op."""
        if not (initial_equity.is_finite() and initial_equity > 0):
            raise ValueError("initial_equity must be a positive finite Decimal")
        eq = str(initial_equity)
        f = repr(float(initial_equity))
        with self._tx() as c:
            c.execute(
                "INSERT OR IGNORE INTO account_state (id, account_mode, initial_equity, equity, "
                "peak_equity, daily_start_equity, last_close_equity, model_id, schema_version) "
                "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)",
                (AccountMode(account_mode).value, eq, eq, f, f, f, model_id, SCHEMA_VERSION),
            )
        return self.load_account()

    def load_account(self) -> AccountState:
        row = self._conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
        if row is None:
            raise RuntimeError("state store not initialised")
        return AccountState(
            account_mode=AccountMode(row["account_mode"]),
            initial_equity=Decimal(row["initial_equity"]),
            equity=Decimal(row["equity"]),
            peak_equity=float(row["peak_equity"]),
            daily_start_equity=float(row["daily_start_equity"]),
            last_close_equity=float(row["last_close_equity"]),
            last_utc_date=(
                date.fromisoformat(row["last_utc_date"]) if row["last_utc_date"] else None
            ),
            consecutive_losses=int(row["consecutive_losses"]),
            pause_until_utc_date=(
                date.fromisoformat(row["pause_until_utc_date"])
                if row["pause_until_utc_date"]
                else None
            ),
            halt_latched=bool(row["halt_latched"]),
            manual_paused=bool(row["manual_paused"]),
            kill_switch_active=bool(row["kill_switch_active"]),
            last_processed_bar_utc=(
                parse_utc(row["last_processed_bar_utc"])
                if row["last_processed_bar_utc"]
                else None
            ),
            model_id=row["model_id"],
            kill_requested_at_utc=(
                parse_utc(row["kill_requested_at_utc"])
                if row["kill_requested_at_utc"]
                else None
            ),
            shadow_only_mode=bool(row["shadow_only_mode"]),
            shadow_only_reason=row["shadow_only_reason"],
            shield_peak_equity=(
                None if row["shield_peak_equity"] is None else float(row["shield_peak_equity"])
            ),
            drift_baseline_trade_id=int(row["drift_baseline_trade_id"]),
            shield_epoch=int(row["shield_epoch"]),
        )

    def set_model_id(self, model_id: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE account_state SET model_id = ? WHERE id = 1", (model_id,))

    # ---- operator controls (Telegram) ----------------------------------------------------
    @contextmanager
    def _maybe_tx(self, conn: sqlite3.Connection | None) -> Iterator[sqlite3.Connection]:
        """Join the caller's open transaction, or run in a fresh one."""
        if conn is not None:
            yield conn
            return
        with self._tx() as c:
            yield c

    def set_manual_paused(self, paused: bool, *, conn: sqlite3.Connection | None = None) -> None:
        """``/pause`` / ``/resume``. Never touches ``halt_latched`` or ``kill_switch_active``."""
        with self._maybe_tx(conn) as c:
            c.execute("UPDATE account_state SET manual_paused = ? WHERE id = 1", (int(paused),))

    def activate_kill_switch(
        self, requested_at_utc: datetime | pd.Timestamp, *, conn: sqlite3.Connection | None = None
    ) -> None:
        """``/kill``: latch the kill switch, timestamped.

        The broker flattens only at the first bar OPEN ``>= kill_requested_at_utc`` (or at the
        close of the bar during which it arrived) - never retroactively at an earlier price.
        The earliest request wins if ``/kill`` is sent twice.
        """
        at = iso_utc(requested_at_utc)
        with self._maybe_tx(conn) as c:
            c.execute(
                "UPDATE account_state SET kill_switch_active = 1, kill_requested_at_utc = "
                "COALESCE(kill_requested_at_utc, ?) WHERE id = 1",
                (at,),
            )

    def reset_drift_shield(self, *, conn: sqlite3.Connection | None = None) -> None:
        """Clear ``shadow_only_mode`` and re-arm the drift shield from the current state.

        Called ONLY on a Challenger promotion or an authorised ``/resume`` (which itself refuses
        while ``halt_latched`` / ``kill_switch_active`` is set). Never touches either of those.
        The shield's high-water mark restarts at the last close mark, its trade window starts
        after the newest closed trade, and ``shield_epoch`` is bumped so a bar evaluated against
        the old epoch cannot re-trip it.
        """
        with self._maybe_tx(conn) as c:
            c.execute(
                "UPDATE account_state SET shadow_only_mode = 0, shadow_only_reason = NULL, "
                "shield_peak_equity = CAST(last_close_equity AS REAL), "
                "drift_baseline_trade_id = (SELECT COALESCE(MAX(id), 0) FROM trade_history), "
                "shield_epoch = shield_epoch + 1 WHERE id = 1"
            )

    @contextmanager
    def telegram_update(self, update_id: int) -> Iterator[sqlite3.Connection | None]:
        """One atomic transaction per Telegram update: command effect + offset advance.

        Yields ``None`` (and changes nothing) if ``update_id`` was already applied, so a crash
        between "apply" and "ack" can never replay a command.
        """
        with self._tx() as c:
            row = c.execute(
                "SELECT last_telegram_update_id FROM telegram_state WHERE id = 1"
            ).fetchone()
            if row is not None and update_id <= int(row[0]):
                yield None
                return
            yield c
            c.execute(
                "INSERT INTO telegram_state (id, last_telegram_update_id) VALUES (1, ?) "
                "ON CONFLICT(id) DO UPDATE SET last_telegram_update_id = excluded."
                "last_telegram_update_id",
                (update_id,),
            )

    def last_telegram_update_id(self) -> int | None:
        row = self._conn.execute(
            "SELECT last_telegram_update_id FROM telegram_state WHERE id = 1"
        ).fetchone()
        return None if row is None else int(row[0])

    # ---- positions / history / audit -----------------------------------------------------
    @staticmethod
    def _position(row: sqlite3.Row) -> PositionRecord:
        return PositionRecord(
            symbol=row["symbol"],
            direction=int(row["direction"]),
            lots=Decimal(row["lots"]),
            entry_price=Decimal(row["entry_price"]),
            broker_hard_sl=Decimal(row["broker_hard_sl"]),
            broker_hard_tp=Decimal(row["broker_hard_tp"]),
            vertical_exit_utc=parse_utc(row["vertical_exit_utc"]),
            risk_amount=Decimal(row["risk_amount"]),
            commission_amount=Decimal(row["commission_amount"]),
            usd_beta=int(row["usd_beta"]),
            entry_time_utc=parse_utc(row["entry_time_utc"]),
            signal_time_utc=parse_utc(row["signal_time_utc"]),
            meta_prob_eq=float(row["meta_prob_eq"]),
            p_win=row["p_win"],
            pred_er=row["pred_er"],
            risk_pct=float(row["risk_pct"]),
        )

    def load_open_positions(self) -> list[PositionRecord]:
        rows = self._conn.execute("SELECT * FROM open_positions ORDER BY id").fetchall()
        return [self._position(r) for r in rows]

    def trade_history(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM trade_history ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def recent_net_r(self, n: int, *, after_id: int = 0) -> list[float]:
        """Newest first: the last ``n`` closed trades with ``trade_history.id > after_id``."""
        rows = self._conn.execute(
            "SELECT net_r FROM trade_history WHERE id > ? ORDER BY id DESC LIMIT ?", (after_id, n)
        ).fetchall()
        return [float(r[0]) for r in rows]

    def audit_rows(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM decision_audit_log ORDER BY bar_utc").fetchall()
        return [dict(r) for r in rows]

    def count(self, table: str) -> int:
        if table not in {"open_positions", "trade_history", "decision_audit_log", "kv",
                         "shadow_signals", "model_registry", "promotion_audit_log"}:
            raise ValueError(f"unknown table {table!r}")
        return int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    # ---- shadow signals (Stage 5) ---------------------------------------------------------
    def load_shadow_signals(
        self, statuses: Iterable[ShadowStatus] | None = None
    ) -> list[ShadowSignal]:
        """Shadow rows ordered by signal bar (optionally filtered by status)."""
        if statuses is None:
            rows = self._conn.execute(
                "SELECT * FROM shadow_signals ORDER BY signal_bar_utc").fetchall()
        else:
            wanted = [ShadowStatus(s).value for s in statuses]
            marks = ", ".join("?" for _ in wanted)
            rows = self._conn.execute(
                f"SELECT * FROM shadow_signals WHERE status IN ({marks}) "
                "ORDER BY signal_bar_utc", wanted).fetchall()
        return [_shadow_from_row(r) for r in rows]

    def shadow_counts(self) -> dict[str, int]:
        out = {s.value: 0 for s in ShadowStatus}
        for status, n in self._conn.execute(
            "SELECT status, COUNT(*) FROM shadow_signals GROUP BY status"
        ):
            out[str(status)] = int(n)
        return out

    # ---- kv -------------------------------------------------------------------------------
    def kv_get(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def kv_set(self, key: str, value: str) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT INTO kv (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ---- the atomic per-bar commit -------------------------------------------------------
    def commit_bar(
        self,
        *,
        account: AccountState,
        opened: Sequence[PositionRecord],
        closed: Sequence[ClosedTrade],
        audit: AuditRecord,
        shadow: Sequence[ShadowSignal] = (),
        expected_model_id: str | None = None,
    ) -> CommitResult:
        """Persist one processed bar atomically.

        Returns ``CommitResult(False)`` (no-op) if the bar is already processed. Inside the
        ``BEGIN IMMEDIATE`` write lock the operator flags are re-read; if the bar wants to open
        a position but ``kill_switch_active`` / ``halt_latched`` / ``manual_paused`` is now set
        (flipped concurrently while the bar was evaluated), NOTHING is written and the result
        carries ``blocked_flag`` - the caller re-evaluates the bar with the entry blocked.

        ``shadow``: the bar's new / advanced counterfactual rows, upserted in the SAME
        transaction (a final ``RESOLVED`` / ``VOID`` row is never rewritten). The drift shield
        (``account.shadow_only_mode``) is only ever *set* here, and only if
        ``account.shield_epoch`` is still the stored epoch.

        Stage 5.1 in-lock re-checks (each returns a ``blocked_flag`` with NOTHING written; the
        broker re-runs the bar from fresh state):

        * ``CONCURRENT_MODEL_CHANGE`` - the bar opens a position but ``model_registry``'s active
          ``CHAMPION`` is no longer ``expected_model_id`` (a promotion / rollback landed while
          the bar was scored by the old model).
        * ``kill_switch_active`` - a position will still be open after this bar, yet a ``/kill``
          committed concurrently requires flattening it on THIS bar (requested before the bar's
          end) and the evaluated bar did not.

        ``account_state.model_id`` is always synced to the active ``CHAMPION`` when one exists
        (never written backward with a stale id).
        """
        bar = audit.bar_utc
        if account.last_processed_bar_utc is None or account.last_processed_bar_utc != bar:
            raise ValueError("account.last_processed_bar_utc must equal the audited bar")
        with self._tx() as c:
            row = c.execute(
                "SELECT last_processed_bar_utc FROM account_state WHERE id = 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("state store not initialised")
            last = row[0]
            if last is not None and parse_utc(last) >= bar:
                return CommitResult(False)  # idempotent: already committed
            if opened:
                names = ("kill_switch_active", "halt_latched", "manual_paused", "shadow_only_mode")
                flags = c.execute(
                    f"SELECT {', '.join(names)} FROM account_state WHERE id = 1"
                ).fetchone()
                for name, value in zip(names, flags, strict=True):
                    if value:
                        return CommitResult(False, blocked_flag=name)  # nothing written
                champ = c.execute(
                    "SELECT model_id FROM model_registry WHERE role = 'CHAMPION'").fetchone()
                if champ is not None and champ[0] != expected_model_id:
                    return CommitResult(False, blocked_flag="CONCURRENT_MODEL_CHANGE")
            opened_keys = {p.position_key for p in opened}
            closed_keys = {t.position.position_key for t in closed}
            surviving = [k for (k,) in c.execute("SELECT position_key FROM open_positions")
                         if k not in closed_keys]
            surviving += [k for k in opened_keys if k not in closed_keys]
            if surviving:
                # A /kill committed while this bar was evaluated: if it must flatten on THIS
                # bar and the evaluation left a position open, refuse the commit.
                kill = c.execute(
                    "SELECT kill_switch_active, kill_requested_at_utc FROM account_state "
                    "WHERE id = 1").fetchone()
                if kill[0]:
                    req = None if kill[1] is None else parse_utc(kill[1])
                    if req is None or req < bar + _H1:
                        return CommitResult(False, blocked_flag="kill_switch_active")
            for t in closed:
                p = t.position
                if p.position_key not in opened_keys:  # opened in an earlier bar
                    deleted = c.execute(
                        "DELETE FROM open_positions WHERE position_key = ?", (p.position_key,)
                    ).rowcount
                    if deleted != 1:
                        raise RuntimeError(f"position {p.position_key} is not open")
                c.execute(
                    "INSERT INTO trade_history (position_key, symbol, direction, lots, "
                    "entry_price, exit_price, entry_time_utc, exit_time_utc, exit_reason, "
                    "realized_pnl, net_r, risk_amount, meta_prob_eq, p_win, pred_er) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        p.position_key, p.symbol, p.direction, str(p.lots), str(p.entry_price),
                        str(t.exit_price), iso_utc(p.entry_time_utc), iso_utc(t.exit_time_utc),
                        t.exit_reason, str(t.realized_pnl), t.net_r, str(p.risk_amount),
                        p.meta_prob_eq, _opt_float(p.p_win), _opt_float(p.pred_er),
                    ),
                )
            for p in opened:
                if p.position_key in closed_keys:
                    continue  # opened and closed inside this same bar
                c.execute(
                    "INSERT INTO open_positions (position_key, symbol, direction, lots, "
                    "entry_price, broker_hard_sl, broker_hard_tp, vertical_exit_utc, risk_amount, "
                    "commission_amount, usd_beta, entry_time_utc, signal_time_utc, "
                    "meta_prob_eq, p_win, pred_er, risk_pct) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        p.position_key, p.symbol, p.direction, str(p.lots), str(p.entry_price),
                        str(p.broker_hard_sl), str(p.broker_hard_tp),
                        iso_utc(p.vertical_exit_utc), str(p.risk_amount),
                        str(p.commission_amount), p.usd_beta, iso_utc(p.entry_time_utc),
                        iso_utc(p.signal_time_utc), p.meta_prob_eq, _opt_float(p.p_win),
                        _opt_float(p.pred_er), p.risk_pct,
                    ),
                )
            c.execute(
                "UPDATE account_state SET equity = ?, peak_equity = ?, daily_start_equity = ?, "
                "last_close_equity = ?, last_utc_date = ?, consecutive_losses = ?, "
                "pause_until_utc_date = ?, halt_latched = MAX(halt_latched, ?), "
                "last_processed_bar_utc = ?, model_id = COALESCE((SELECT model_id FROM "
                "model_registry WHERE role = 'CHAMPION'), ?, model_id), "
                # reason first: SQLite evaluates every SET expression against the OLD row
                "shadow_only_reason = CASE WHEN shadow_only_mode = 1 THEN shadow_only_reason "
                "WHEN shield_epoch = ? AND ? = 1 THEN ? ELSE shadow_only_reason END, "
                "shadow_only_mode = CASE WHEN shield_epoch = ? THEN MAX(shadow_only_mode, ?) "
                "ELSE shadow_only_mode END, "
                "shield_peak_equity = CASE WHEN shield_peak_equity IS NULL THEN NULL "
                "ELSE MAX(shield_peak_equity, ?) END WHERE id = 1",
                (
                    str(account.equity), repr(account.peak_equity),
                    repr(account.daily_start_equity), repr(account.last_close_equity),
                    account.last_utc_date.isoformat() if account.last_utc_date else None,
                    account.consecutive_losses,
                    (account.pause_until_utc_date.isoformat()
                     if account.pause_until_utc_date else None),
                    int(account.halt_latched), iso_utc(bar), account.model_id,
                    account.shield_epoch, int(account.shadow_only_mode),
                    account.shadow_only_reason,
                    account.shield_epoch, int(account.shadow_only_mode),
                    account.last_close_equity,
                ),
            )
            for sig in shadow:
                c.execute(_SHADOW_UPSERT, _shadow_params(sig))
            c.execute(
                "INSERT INTO decision_audit_log (bar_utc, symbol, signal_bar_utc, signal, "
                "decision, reason, meta_prob_eq, p_win, pred_er, is_news_blackout, news_reason, "
                "equity_close, drawdown_pct) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    iso_utc(bar), audit.symbol,
                    iso_utc(audit.signal_bar_utc) if audit.signal_bar_utc is not None else None,
                    audit.signal, audit.decision, audit.reason, _opt_float(audit.meta_prob_eq),
                    _opt_float(audit.p_win), _opt_float(audit.pred_er),
                    None if audit.is_news_blackout is None else int(audit.is_news_blackout),
                    audit.news_reason, str(audit.equity_close), audit.drawdown_pct,
                ),
            )
        return CommitResult(True)
