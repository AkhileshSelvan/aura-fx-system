"""Stage 4/5 autonomous paper daemon CLI (100 % local, no paid API, no LLM calls).

    .venv/bin/python scripts/run_paper_daemon.py train-artifact [--as-of 2026-11-30T00:00Z]
    .venv/bin/python scripts/run_paper_daemon.py replay --days 90
    .venv/bin/python scripts/run_paper_daemon.py run-once          # launchd: hourly at :05
    .venv/bin/python scripts/run_paper_daemon.py shadow-status
    .venv/bin/python scripts/run_paper_daemon.py check-retrain [--as-of ..] [--dry-run]
    .venv/bin/python scripts/run_paper_daemon.py simulate-self-improve

* ``train-artifact`` fits the frozen XAUUSD ``gold_pullback`` LGBM_REG artifact on every local
  label with ``exit_time < as_of - 24h`` and re-loads it through the SHA-256 verifier.
* ``replay`` runs the real PaperBroker + SQLiteStateStore + MacroNewsGuard + ModelArtifact bar
  by bar over the last N days of local H1 data, into a scratch replay SQLite DB. To stay leak-free
  it uses a POINT-IN-TIME artifact trained with ``as_of = replay start`` (unless ``--artifact``
  points at one whose data cutoff precedes the window).
* ``run-once`` downloads the latest Dukascopy bars, handles authorised Telegram commands,
  resolves the active Champion from ``model_registry`` (registering ``--artifact`` / the latest
  local artifact on a first run), processes any newly closed H1 bar idempotently (incl.
  counterfactual shadow tracking and the drift auto-shield), runs a scheduled / drift-triggered
  Challenger cycle when due, sends alerts, and exits.
* ``shadow-status`` prints the Champion, ``shadow_only_mode``, shadow-signal counts, the drift
  measure and the recent promotion audit log.
* ``check-retrain`` runs one Champion-vs-Challenger cycle and prints the scorecard.
* ``simulate-self-improve`` replays 2025-01-01 -> end of local data quarter by quarter from a
  pre-2025 Champion in a scratch SQLite DB: shadow logging -> quarterly Challenger cycles ->
  promotion / rejection -> rollback checks.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import math
import shutil
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Final

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.execution.broker import BarFeed  # noqa: E402
from src.execution.feeds import DukascopyFeed, LocalParquetFeed  # noqa: E402
from src.execution.paper_broker import PaperBroker, ProcessReport, shield_status  # noqa: E402
from src.execution.state import SQLiteStateStore, iso_utc, parse_utc  # noqa: E402
from src.execution.telegram_bot import (  # noqa: E402
    CommandController,
    NullNotifier,
    TelegramNotifier,
    notifier_from_env,
)
from src.macro.news_guard import (  # noqa: E402
    CLEAR,
    ROLLOVER,
    ROLLOVER_END_UTC,
    ROLLOVER_START_UTC,
    MacroNewsGuard,
    NewsCheck,
)
from src.ml.challenger import (  # noqa: E402
    DEFAULT_EVAL_DAYS,
    HARD_MIN_CHALLENGER_TRADES,
    HARD_MIN_EVAL_SIGNALS,
    CycleResult,
    ModelScore,
    PromotionConfig,
    format_scorecard,
    load_training_bars,
    run_challenger_cycle,
)
from src.ml.model_store import (  # noqa: E402
    ModelArtifact,
    latest_artifact_dir,
    load_artifact,
    load_h1_until,
    train_and_save_artifact,
)
from src.ml.registry import ModelRegistry, RegistryError, verify_artifact  # noqa: E402
from src.risk.firewall import AccountMode  # noqa: E402
from src.strategy.base import H1_DELTA  # noqa: E402

RAW_DIR: Final[Path] = ROOT / "data" / "raw"
LIVE_DIR: Final[Path] = ROOT / "data" / "live"
MODEL_ROOT: Final[Path] = ROOT / "data" / "models"
PAPER_DB: Final[Path] = ROOT / "data" / "paper" / "paper_state.sqlite"
REPLAY_DIR: Final[Path] = ROOT / "data" / "replay"
CHALLENGER_ROOT: Final[Path] = MODEL_ROOT / "challengers"
SIM_DIR: Final[Path] = REPLAY_DIR / "self_improve"
RETRAIN_EVERY_DAYS: Final[int] = 90
DRIFT_RETRAIN_MIN_GAP: Final[pd.Timedelta] = pd.Timedelta(hours=24)
RETRAIN_TIMEOUT_SECONDS: Final[float] = 120.0
INITIAL_EQUITY: Final[Decimal] = Decimal("10000")
#: Live catch-up guard: never enter on a fill bar older than wall clock - 90 min.
LIVE_MAX_ENTRY_LAG_MINUTES: Final[int] = 90


def _ts(text: str) -> pd.Timestamp:
    ts = pd.Timestamp(text)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _local_end() -> pd.Timestamp:
    """Exclusive end of the local cache: last XAUUSD M15 bar's hour + 1h."""
    last = pd.read_parquet(RAW_DIR / "XAUUSD_M15.parquet", columns=["bid_close"]).index.max()
    return pd.Timestamp(last).floor("h") + H1_DELTA


def _print_manifest(art: ModelArtifact) -> None:
    m = art.manifest
    print(f"  model_id          {art.model_id}")
    print(f"  data_cutoff_utc   {m['data_cutoff_utc']}  (labels exit < as_of - 24h)")
    print(f"  train_sample_count {m['train_sample_count']}")
    print(f"  sha256            {str(m['sha256'])[:16]}...")
    print(f"  avg_win_r         {art.avg_win_r:.4f}")
    print(f"  avg_loss_r        {art.avg_loss_r:.4f}")
    print(f"  base_win_rate     {art.base_win_rate:.4f}")


# --------------------------------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> int:
    as_of = _ts(args.as_of) if args.as_of else _local_end()
    gold = load_h1_until("XAUUSD", as_of, RAW_DIR)
    eur = load_h1_until("EURUSD", as_of, RAW_DIR)
    out = train_and_save_artifact(gold, eur, as_of_utc=as_of, out_root=MODEL_ROOT)
    art = load_artifact(out)  # round-trip through the SHA-256 + schema verifier
    print(f"=== Frozen artifact written & verified: {out.relative_to(ROOT)} ===")
    _print_manifest(art)
    return 0


# --------------------------------------------------------------------------------------------
def _max_dd(initial: float, marks: list[float]) -> float:
    peak, worst = initial, 0.0
    for m in marks:
        peak = max(peak, m)
        worst = max(worst, (peak - m) / peak * 100.0)
    return worst


def cmd_replay(args: argparse.Namespace) -> int:
    end = _local_end()
    start = (end - pd.Timedelta(days=args.days)).floor("h")
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    if args.artifact:
        art = load_artifact(Path(args.artifact))
        if art.data_cutoff_utc >= start:
            print(f"refusing {art.model_id}: data cutoff {art.data_cutoff_utc} is inside the "
                  f"replay window (starts {start}) - that would be in-sample")
            return 2
    else:
        art_dir = train_and_save_artifact(
            load_h1_until("XAUUSD", start, RAW_DIR), load_h1_until("EURUSD", start, RAW_DIR),
            as_of_utc=start, out_root=REPLAY_DIR / "models",
        )
        art = load_artifact(art_dir)
    db = REPLAY_DIR / f"paper_replay_{args.days}d.sqlite"
    for suffix in ("", "-wal", "-shm"):  # scratch replay DB: always start clean
        Path(str(db) + suffix).unlink(missing_ok=True)

    gold = load_h1_until("XAUUSD", end, RAW_DIR)
    eur = load_h1_until("EURUSD", end, RAW_DIR)
    guard = MacroNewsGuard()
    store = SQLiteStateStore(db)
    store.initialize(account_mode=AccountMode.STANDARD, initial_equity=INITIAL_EQUITY,
                     model_id=art.model_id)
    broker = PaperBroker(store, art, guard, model_id=art.model_id)
    rep: ProcessReport = broker.process_bars(gold, eur, start_utc=start)

    # ---- SQLite verification: row counts, idempotent re-run, restart recovery -------------
    audit_n = store.count("decision_audit_log")
    hist_n = store.count("trade_history")
    open_n = store.count("open_positions")
    before = store.load_account()
    rerun = broker.process_bars(gold, eur, start_utc=start)
    store.close()
    reopened = SQLiteStateStore(db)
    after = reopened.load_account()
    checks = {
        "audit rows == bars processed": audit_n == rep.bars_processed,
        "trade_history rows == trades closed": hist_n == rep.trades_closed,
        "open_positions <= 1": open_n <= 1,
        "re-run processed 0 bars (idempotent)": rerun.bars_processed == 0,
        "row counts unchanged after re-run": (
            reopened.count("decision_audit_log"), reopened.count("trade_history"))
        == (audit_n, hist_n),
        "state survives restart": after == before,
    }
    reopened.close()
    ok = all(checks.values())
    final_eq = float(before.equity)
    final_mark = before.last_close_equity
    dd = _max_dd(float(INITIAL_EQUITY), rep.close_marks)
    blocked_other = {k: v for k, v in sorted(rep.decisions.items())
                     if k not in ("NO_SIGNAL", "APPROVED")}

    print(f"=== PaperBroker SQLite replay | last {args.days} days "
          f"[{start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M}) UTC | $10,000 STANDARD, $7/lot ===")
    cutoff = f"{art.data_cutoff_utc:%Y-%m-%d %H:%M}Z"
    valid = f"{guard.valid_through_utc:%Y-%m-%d}" if guard.valid_through_utc else "n/a"
    print(f"  model: {art.model_id} (point-in-time, data cutoff {cutoff} < window start) | "
          f"calendar {guard.version} valid through {valid}")
    print(f"  bars processed {rep.bars_processed} | signals {rep.signals} | approved "
          f"{rep.approved} | news-blocked {rep.news_blocked} | trades closed "
          f"{rep.trades_closed} | final equity {final_eq:,.2f} (mark {final_mark:,.2f}) | "
          f"MaxDD {dd:.2f}% | SQLite rows verified: {'YES' if ok else 'NO'} "
          f"({audit_n} audit / {hist_n} trades / {open_n} open)")
    print("  decisions: " + ", ".join(f"{k}={v}" for k, v in blocked_other.items()))
    for name, passed in checks.items():
        print(f"    [{'OK' if passed else 'FAIL'}] {name}")
    if hist_n:
        print("  trades:")
        tmp = SQLiteStateStore(db)
        for t in tmp.trade_history():
            print(f"    {t['entry_time_utc']} {'BUY ' if t['direction'] == 1 else 'SELL'} "
                  f"{t['lots']:>5} @ {t['entry_price']:>9} -> {t['exit_reason']:<4} "
                  f"{t['exit_time_utc']} {t['net_r']:+.2f}R pnl {float(t['realized_pnl']):+.2f} "
                  f"(meta_eq {t['meta_prob_eq']:.3f})")
        tmp.close()
    print(f"  replay DB: {db.relative_to(ROOT)}")
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------
def cmd_run_once(args: argparse.Namespace) -> int:
    """Exit-first, fail-safe hourly tick.

    Order: (1) open SQLite, (2) poll Telegram (so /kill, /pause always land), (3) verify the
    artifact - a failure only disables entries, (4) fetch bars - XAUUSD is required for
    exits; a failing EURUSD partner only disables entries, (5) process bars, (6) alerts.
    """
    now = pd.Timestamp(datetime.now(UTC)) if args.now is None else _ts(args.now)
    notifier: TelegramNotifier | NullNotifier = notifier_from_env()
    store = SQLiteStateStore(Path(args.db))
    if not store.is_initialized():
        store.initialize(account_mode=AccountMode(args.account_mode),
                         initial_equity=Decimal(args.equity))
    chat_id = notifier.chat_id if isinstance(notifier, TelegramNotifier) else ""
    handled = notifier.poll_commands(CommandController(store, chat_id), store)

    art: ModelArtifact | None = None
    registry = ModelRegistry(store)
    try:
        if registry.is_empty():  # first run: register --artifact (or the latest local one)
            art_dir = Path(args.artifact) if args.artifact else latest_artifact_dir(MODEL_ROOT)
            if art_dir is None:
                raise FileNotFoundError("no artifact found; run `train-artifact`")
            entry = registry.register_initial_champion(art_dir, now_utc=now)
            notifier.send(f"MODEL REGISTRY initialised: CHAMPION {entry.model_id} (cutoff "
                          f"{entry.data_cutoff_utc:%Y-%m-%d %H:%M}Z)")
        elif args.artifact:
            champ = registry.champion()
            if champ is not None and Path(args.artifact).resolve() != champ.artifact_dir:
                print(f"note: --artifact ignored; the registry CHAMPION {champ.model_id} is "
                      "authoritative (promote / rollback through the registry)")
        # registry champion, re-verified: single-read SHA-256 == the registered hash
        art = registry.load_champion_artifact()
    except Exception as exc:
        key = f"artifact_alert_{now:%Y-%m-%d}"
        if store.kv_get(key) is None:
            notifier.send(f"ARTIFACT UNAVAILABLE ({type(exc).__name__}: {exc}). New entries "
                          "disabled; exits and /kill still managed.")
            store.kv_set(key, "sent")

    guard = MacroNewsGuard()
    if not guard.calendar_ok(now.to_pydatetime(), now.to_pydatetime()):
        key = f"calendar_alert_{now:%Y-%m-%d}"
        if store.kv_get(key) is None:
            notifier.send("CALENDAR EXPIRED, EMPTY OR MISSING: every new entry is blocked "
                          f"(fail-closed). {guard.load_error or ''}".strip())
            store.kv_set(key, "sent")

    feed = LocalParquetFeed(RAW_DIR) if args.offline else DukascopyFeed(RAW_DIR, LIVE_DIR)
    broker = PaperBroker(store, art, guard, feed=feed,
                         model_id=None if art is None else art.model_id,
                         max_entry_lag_minutes=LIVE_MAX_ENTRY_LAG_MINUTES,
                         drift_auto_shield=True)
    try:
        rep = broker.run_once(now)
    except Exception as exc:  # XAUUSD feed down: nothing can be managed this tick
        notifier.send(f"XAUUSD FEED FAILED ({type(exc).__name__}: {exc}); no bar processed. "
                      "Broker-side hard SL/TP remain the only protection until the next tick.")
        store.close()
        print(f"run-once {now:%Y-%m-%d %H:%M}Z | XAUUSD feed failed: {exc}")
        return 1
    for ev in rep.events:
        notifier.send(ev.text)
    health = broker.check_health()
    if not health.ok:
        acct = store.load_account()
        key = f"health_alert_{acct.last_processed_bar_utc}"
        if store.kv_get(key) is None:
            notifier.send("WATCHDOG: " + " | ".join(health.warnings))
            store.kv_set(key, "sent")
    cycle = None
    if art is not None and not args.no_auto_retrain:
        # Fully isolated + time-boxed: bars, exits and /kill are already committed above.
        cycle = _maybe_auto_retrain(store, feed, now, notifier, args.retrain_every_days,
                                    args.retrain_timeout_seconds)
    acct = store.load_account()
    store.close()
    if cycle is not None:
        print(format_scorecard(cycle))
    print(f"run-once {now:%Y-%m-%d %H:%M}Z | commands {handled} | bars processed "
          f"{rep.bars_processed} | decisions {dict(rep.decisions)} | events {len(rep.events)} | "
          f"entries {'DISABLED: ' + rep.entry_block_reason if rep.entry_block_reason else 'ok'}"
          f" | equity {acct.equity:.2f} | last bar {acct.last_processed_bar_utc} | health "
          f"{'OK' if health.ok else 'WARN'} | shadow_only "
          f"{'ON' if acct.shadow_only_mode else 'off'} | shadow +{rep.shadow_registered} "
          f"registered / +{rep.shadow_resolved} resolved | telegram "
          f"{'on' if notifier.enabled else 'off (dry)'}")
    return 0


class RetrainTimeoutError(Exception):
    """The auto-retrain cycle exceeded its wall-clock budget (``RETRAIN_TIMEOUT``)."""


@contextlib.contextmanager
def _deadline(seconds: float) -> Iterator[None]:
    """Raise :class:`RetrainTimeoutError` after ``seconds`` of wall-clock time (POSIX main thread).

    SQLite work interrupted by it rolls back (``BEGIN IMMEDIATE`` blocks re-raise after
    ``ROLLBACK``); a dry/temp artifact directory is cleaned by its context manager.
    """
    usable = (seconds > 0 and hasattr(signal, "SIGALRM")
              and threading.current_thread() is threading.main_thread())
    if not usable:
        yield
        return

    def _fire(signum: int, frame: object) -> None:
        raise RetrainTimeoutError(f"auto-retrain exceeded {seconds:.0f}s")

    previous = signal.signal(signal.SIGALRM, _fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _safe_send(notifier: TelegramNotifier | NullNotifier, text: str) -> None:
    with contextlib.suppress(Exception):
        notifier.send(text[:3900])


def _maybe_auto_retrain(
    store: SQLiteStateStore, feed: BarFeed, now: pd.Timestamp,
    notifier: TelegramNotifier | NullNotifier, every_days: int,
    timeout_s: float = RETRAIN_TIMEOUT_SECONDS,
) -> CycleResult | None:
    """Scheduled (every ``every_days``) or drift-triggered (<= once / 24 h) Challenger cycle.

    EVERYTHING here - the due check, the attempt marker, training, promotion and alerts - is
    isolated: any exception (disk full, I/O, a bad bar) or the ``timeout_s`` wall-clock budget
    is caught, logged (``RETRAIN_FAILED`` / ``RETRAIN_TIMEOUT``) and swallowed, so ``run-once``
    always returns normally and the next hourly tick is never blocked.
    """
    try:
        with _deadline(timeout_s):
            return _auto_retrain_body(store, feed, now, notifier, every_days)
    except RetrainTimeoutError as exc:
        print(f"RETRAIN_TIMEOUT: {exc}; the next tick proceeds normally")
        _safe_send(notifier, f"RETRAIN_TIMEOUT: {exc}. Trading state unaffected.")
    except Exception as exc:
        print(f"RETRAIN_FAILED: {type(exc).__name__}: {exc}")
        _safe_send(notifier, f"CHALLENGER CYCLE FAILED: {type(exc).__name__}: {exc}. "
                             "Trading state unaffected.")
    return None


def _auto_retrain_body(
    store: SQLiteStateStore, feed: BarFeed, now: pd.Timestamp,
    notifier: TelegramNotifier | NullNotifier, every_days: int,
) -> CycleResult | None:
    registry = ModelRegistry(store)
    champ = registry.champion()
    if champ is None:
        return None
    acct = store.load_account()
    last_txt = store.kv_get("last_challenger_cycle_utc")
    last = parse_utc(last_txt) if last_txt else None
    base = last if last is not None else (champ.promoted_at_utc or now)
    due: str | None = None
    if acct.shadow_only_mode and (last is None or now - last >= DRIFT_RETRAIN_MIN_GAP):
        due = "DRIFT_SHIELD"
    elif now - base >= pd.Timedelta(days=every_days):
        due = f"CADENCE_{every_days}D"
    if due is None:
        return None
    # Attempt marker FIRST: a failing / timed-out cycle is not retried every hour.
    store.kv_set("last_challenger_cycle_utc", iso_utc(now))
    as_of = now.floor("h")
    gold = feed.fetch_h1("XAUUSD", as_of)  # complete-hour bars (4-of-4), like training
    eur = feed.fetch_h1("EURUSD", as_of)
    res = run_challenger_cycle(store, gold, eur, as_of_utc=as_of,
                               challenger_root=CHALLENGER_ROOT, now_utc=now)
    _safe_send(notifier, f"CHALLENGER CYCLE ({due}): {res.decision}\n{format_scorecard(res)}")
    return res


# --------------------------------------------------------------------------------------------
def _open_store(db: Path) -> SQLiteStateStore | None:
    if not db.is_file():
        print(f"no state DB at {db} (run `run-once` first)")
        return None
    return SQLiteStateStore(db)


def cmd_shadow_status(args: argparse.Namespace) -> int:
    store = _open_store(Path(args.db))
    if store is None:
        return 1
    if not store.is_initialized():
        print("state DB not initialised")
        store.close()
        return 1
    reg = ModelRegistry(store)
    acct = store.load_account()
    champ = reg.champion()
    print(f"=== shadow-status | {Path(args.db)} ===")
    if champ is None:
        print("  CHAMPION: none (registry empty)")
    else:
        try:
            reg.load_champion_artifact()
            integrity = "VERIFIED"
        except RegistryError as exc:
            integrity = f"FAILED ({exc})"
        print(f"  CHAMPION: {champ.model_id} | cutoff {champ.data_cutoff_utc:%Y-%m-%d %H:%M}Z | "
              f"sha256 {champ.sha256[:12]}.. | previous {champ.previous_champion_id or '-'} | "
              f"artifact {integrity}")
    shield = f"ON - {acct.shadow_only_reason}" if acct.shadow_only_mode else "off"
    print(f"  shadow_only_mode: {shield} | halt_latched {acct.halt_latched} | kill_switch "
          f"{acct.kill_switch_active} | manual_paused {acct.manual_paused}")
    counts = store.shadow_counts()
    print("  shadow signals: " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + f" | total {sum(counts.values())}")
    drift = shield_status(store)
    avg = "n/a" if math.isnan(drift.recent_avg_r) else f"{drift.recent_avg_r:+.3f}R"
    verdict = f"TRIPPED: {drift.reason}" if drift.tripped else "OK"
    print(f"  drift: last {drift.recent_trades} trades since shield reset avg {avg} | shield DD "
          f"{drift.shield_drawdown_pct:.2f}% | {verdict}")
    print("  recent promotion_audit_log:")
    for e in reg.audit_log(limit=args.limit):
        print(f"    #{e.id} {e.timestamp_utc:%Y-%m-%d %H:%M}Z {e.decision.value:<9} challenger "
              f"{e.challenger_model_id or '-'} vs champion {e.champion_model_id or '-'}: "
              f"{e.reason[:150]}")
    store.close()
    return 0


def cmd_check_retrain(args: argparse.Namespace) -> int:
    """One cycle. ``--dry-run`` opens SQLite READ-ONLY and trains in a temp dir: zero writes."""
    db = Path(args.db)
    if not db.is_file():
        print(f"no state DB at {db} (run `run-once` first)")
        return 1
    store = SQLiteStateStore(db, read_only=args.dry_run)
    reg = ModelRegistry(store)
    baseline = None
    try:
        if reg.is_empty():
            if not args.artifact:
                print("registry empty: pass --artifact (initial CHAMPION / dry-run baseline)")
                return 1
            if args.dry_run:  # verified in memory only: nothing is registered
                baseline = verify_artifact(Path(args.artifact))
            else:
                reg.register_initial_champion(Path(args.artifact))
        as_of = _ts(args.as_of) if args.as_of else _local_end()
        gold, eur = load_training_bars(RAW_DIR, as_of)
        cfg = PromotionConfig(eval_days=args.eval_days, min_eval_signals=args.min_eval_signals,
                              min_challenger_trades=args.min_challenger_trades)
        res = run_challenger_cycle(store, gold, eur, as_of_utc=as_of,
                                   challenger_root=CHALLENGER_ROOT, config=cfg,
                                   dry_run=args.dry_run, baseline_champion=baseline)
    except RegistryError as exc:
        print(f"check-retrain refused (fail-closed): {exc}")
        return 2
    finally:
        store.close()
    print(format_scorecard(res))
    return 0


def _int_at_least(floor: int, name: str) -> Callable[[str], int]:
    """argparse type: an int that may only tighten the hard contract floor."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{name} must be an integer") from None
        if value < floor:
            raise argparse.ArgumentTypeError(
                f"{name}={value} is below the hard floor {floor} (may only be tightened)")
        return value

    return parse


# --------------------------------------------------------------------------------------------
class _SimulationNewsOracle:
    """Simulation-only blackout oracle.

    The shipped official calendar is only valid from its ``valid_from_utc`` (2026-08-01);
    before that, the multi-quarter simulation applies the deterministic 21:00-23:00 UTC
    rollover blackout only (event dates before the calendar are not invented). Inside the
    calendar window it is exactly :class:`MacroNewsGuard`. Live trading never uses this class.
    """

    def __init__(self, guard: MacroNewsGuard) -> None:
        self.guard = guard
        cal = getattr(guard, "_cal", None)
        self.valid_from = None if cal is None else pd.Timestamp(cal.valid_from_utc)

    def check(self, now_utc: datetime, wall_clock_utc: datetime | None = None) -> NewsCheck:
        now = pd.Timestamp(now_utc).tz_convert("UTC")
        if self.valid_from is not None and now < self.valid_from:
            t = now.time()
            if ROLLOVER_START_UTC <= t < ROLLOVER_END_UTC:
                return NewsCheck(True, ROLLOVER)
            return NewsCheck(False, CLEAR)
        return self.guard.check(now_utc, wall_clock_utc)


def _fmt(x: float | None, spec: str) -> str:
    return "n/a" if x is None or not math.isfinite(x) else format(x, spec)


def _score_txt(s: ModelScore) -> str:
    return (f"{s.n_approved}tr {_fmt(s.avg_r, '+.3f')}R/{_fmt(s.brier, '.4f')}/"
            f"{_fmt(s.mc_p_halt_pct, '.2f')}%")


def cmd_simulate(args: argparse.Namespace) -> int:
    start = _ts(args.start)
    end = _ts(args.end) if args.end else _local_end()
    out = SIM_DIR
    if out.exists():  # scratch only: never anything outside data/replay/self_improve
        assert out.resolve().is_relative_to(REPLAY_DIR.resolve())
        shutil.rmtree(out)
    out.mkdir(parents=True)
    gold_all, eur_all = load_training_bars(RAW_DIR, end)  # complete-hour bars (4-of-4)

    # 1. pre-2025 Champion (point-in-time: labels exit < start - 24h)
    champ_dir = train_and_save_artifact(
        gold_all[gold_all.index < start], eur_all[eur_all.index < start], as_of_utc=start,
        out_root=out / "models" / "initial", trained_at_utc=start.to_pydatetime())
    store = SQLiteStateStore(out / "self_improve.sqlite")
    store.initialize(account_mode=AccountMode.STANDARD, initial_equity=INITIAL_EQUITY)
    reg = ModelRegistry(store)
    reg.register_initial_champion(champ_dir, now_utc=start)
    oracle = _SimulationNewsOracle(MacroNewsGuard())
    cfg = PromotionConfig(eval_days=args.eval_days, min_eval_signals=args.min_eval_signals,
                          min_challenger_trades=args.min_challenger_trades)

    bounds: list[pd.Timestamp] = []
    q = start
    while q < end:
        bounds.append(q)
        q = q + pd.DateOffset(months=args.months)
    bounds.append(end)
    first = load_artifact(champ_dir)
    print(f"=== simulate-self-improve | {start:%Y-%m-%d} -> {end:%Y-%m-%d %H:%M} UTC | "
          f"$10,000 STANDARD paper book, $7/lot | initial CHAMPION {first.model_id} "
          f"(cutoff {first.data_cutoff_utc:%Y-%m-%d %H:%M}Z) | "
          f"eval {cfg.eval_days}d, >= {cfg.min_eval_signals} signals, >= "
          f"{cfg.min_challenger_trades} trades, Brier +{cfg.brier_tolerance}, MC halt <= "
          f"{cfg.max_mc_halt_pct}% ({cfg.mc_sims} paths, block {cfg.mc_block}, seed "
          f"{cfg.mc_seed}) ===")
    print("  news: rollover-only blackout before the official calendar's valid_from "
          "(2026-08-01), MacroNewsGuard after it (simulation only)")
    rows: list[dict[str, str]] = []
    for qs, qe in itertools.pairwise(bounds):
        art = reg.load_champion_artifact()
        broker = PaperBroker(store, art, oracle, model_id=art.model_id, drift_auto_shield=True)
        gold = gold_all[gold_all.index < qe]
        eur = eur_all[eur_all.index < qe]
        trades_before = store.count("trade_history")
        shield_before = store.load_account().shadow_only_mode
        rep = broker.process_bars(gold, eur, start_utc=start, through_utc=qe - H1_DELTA)
        shield_on = store.load_account().shadow_only_mode
        res = run_challenger_cycle(store, gold_all, eur_all, as_of_utc=qe,
                                   challenger_root=out / "models" / "challengers", config=cfg,
                                   now_utc=qe)
        acct = store.load_account()
        ch = res.challenger
        c = res.champion
        vs = (f"{_score_txt(c)} vs " + ("n/a" if ch is None else _score_txt(ch)))
        decision = res.decision + (": " + res.reason if res.failures
                                   else f": {res.candidate_model_id} now CHAMPION")
        if shield_before or shield_on or acct.shadow_only_mode:
            state = (f"{'ON' if shield_before else 'off'}->{'ON' if shield_on else 'off'}"
                     f"{' (TRIPPED)' if shield_on and not shield_before else ''}, "
                     f"{'still ON' if acct.shadow_only_mode else 'cleared by promotion'}")
            decision += (f" [drift shield {state}; "
                         f"{rep.decisions['SHADOW_ONLY_DRIFT_GUARD']} entries shadow-only]")
        rows.append({
            "Quarter": f"{qs:%Y-%m-%d}..{(qe - H1_DELTA):%Y-%m-%d}",
            "Resolved Shadow Signals": f"{rep.shadow_resolved} ({res.n_scored} scored)",
            "Champion vs Challenger AvgR/Brier/MC Halt": vs,
            "Decision & Reason": decision,
        })
        print(f"  [{qs:%Y-%m-%d} .. {qe:%Y-%m-%d}) bars {rep.bars_processed} | paper trades "
              f"{store.count('trade_history') - trades_before} | shadow +{rep.shadow_registered}"
              f" registered / +{rep.shadow_resolved} resolved | {res.decision}", flush=True)

    # 3. Rollback checks: tampered archive must fail closed, then a clean rollback succeeds.
    rb: list[str] = []
    acct0 = store.load_account()
    cur = reg.champion()
    prev = reg.get(cur.previous_champion_id) if cur and cur.previous_champion_id else None
    if cur is not None and prev is not None:
        target = prev.artifact_dir / "model.joblib"
        original = target.read_bytes()
        target.write_bytes(original + b"\x00")  # tamper the archived (scratch) artifact
        snapshot = [(e.model_id, e.role) for e in reg.entries()]
        audit_n = store.count("promotion_audit_log")
        try:
            reg.rollback_to_previous_champion("SIMULATION_TAMPER_CHECK", now_utc=end)
            rb.append("tampered rollback: ACCEPTED (BUG)")
        except RegistryError as exc:
            same = (snapshot == [(e.model_id, e.role) for e in reg.entries()]
                    and audit_n == store.count("promotion_audit_log"))
            rb.append(f"tampered rollback to {prev.model_id}: REFUSED "
                      f"({str(exc).split(':')[0]}); registry + audit unchanged={same}")
        target.write_bytes(original)  # restore the genuine bytes
        restored = reg.rollback_to_previous_champion("SIMULATION_ROLLBACK_CHECK", now_utc=end)
        rolled = reg.get(cur.model_id)
        ok = (restored.model_id == prev.model_id and rolled is not None
              and rolled.role.value == "ROLLED_BACK"
              and store.load_account().model_id == prev.model_id)
        rb.append(f"clean rollback {cur.model_id} -> {restored.model_id}: "
                  f"{'OK (artifact re-verified, atomic swap, ROLLBACK audited)' if ok else 'FAIL'}")
    try:
        reg.rollback_to_previous_champion("SIMULATION_EXHAUSTED_CHECK", now_utc=end)
        rb.append("rollback past the first champion: ACCEPTED (BUG)")
    except RegistryError as exc:
        rb.append(f"rollback past the first champion: REFUSED ({str(exc).split(':')[0]})")
    acct1 = store.load_account()
    rb.append(f"halt_latched {acct0.halt_latched}->{acct1.halt_latched}, kill_switch "
              f"{acct0.kill_switch_active}->{acct1.kill_switch_active} (never touched)")

    cols = list(rows[0])
    widths = {k: max(len(k), *(len(r[k]) for r in rows)) for k in cols[:-1]}
    print()
    head = " | ".join(f"{k:<{widths[k]}}" for k in cols[:-1]) + f" | {cols[-1]}"
    print(head)
    print("-" * len(head))
    for r in rows:
        print(" | ".join(f"{r[k]:<{widths[k]}}" for k in cols[:-1]) + f" | {r[cols[-1]]}")
    print()
    counts = store.shadow_counts()
    a = store.load_account()
    final = reg.champion()
    print(f"  shadow_signals: {counts} | paper equity {a.equity:,.2f} | trades "
          f"{store.count('trade_history')} | promotions "
          f"{sum(e.decision.value == 'PROMOTED' for e in reg.audit_log()) - 1} | "
          f"audit rows {store.count('promotion_audit_log')} | final CHAMPION "
          f"{final.model_id if final else '-'}")
    for line in rb:
        print(f"  {line}")
    print(f"  scratch DB: {(out / 'self_improve.sqlite').relative_to(ROOT)}")
    store.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-artifact", help="fit + verify the frozen XAUUSD artifact")
    t.add_argument("--as-of", default=None, help="UTC as-of (default: end of local data)")
    t.set_defaults(fn=cmd_train)
    r = sub.add_parser("replay", help="bar-by-bar PaperBroker replay into a scratch SQLite DB")
    r.add_argument("--days", type=int, default=60)
    r.add_argument("--artifact", default=None, help="pre-trained artifact dir (must be OOS)")
    r.set_defaults(fn=cmd_replay)
    o = sub.add_parser("run-once", help="process newly closed live bars once and exit")
    o.add_argument("--db", default=str(PAPER_DB))
    o.add_argument("--artifact", default=None)
    o.add_argument("--account-mode", default=AccountMode.STANDARD.value,
                   choices=[m.value for m in AccountMode])
    o.add_argument("--equity", default=str(INITIAL_EQUITY))
    o.add_argument("--offline", action="store_true", help="use the local Parquet cache")
    o.add_argument("--now", default=None, help="override wall clock (UTC), for dry runs")
    o.add_argument("--retrain-every-days", type=int, default=RETRAIN_EVERY_DAYS)
    o.add_argument("--no-auto-retrain", action="store_true",
                   help="never run a scheduled / drift-triggered Challenger cycle")
    o.add_argument("--retrain-timeout-seconds", type=float, default=RETRAIN_TIMEOUT_SECONDS,
                   help="wall-clock budget of an auto-retrain cycle (RETRAIN_TIMEOUT)")
    o.set_defaults(fn=cmd_run_once)
    st = sub.add_parser("shadow-status", help="champion, drift shield, shadow counts, audit")
    st.add_argument("--db", default=str(PAPER_DB))
    st.add_argument("--limit", type=int, default=10)
    st.set_defaults(fn=cmd_shadow_status)
    cr = sub.add_parser("check-retrain", help="one Champion-vs-Challenger cycle + scorecard")
    cr.add_argument("--db", default=str(PAPER_DB))
    cr.add_argument("--as-of", default=None, help="UTC as-of (default: end of local data)")
    cr.add_argument("--eval-days", type=int, default=DEFAULT_EVAL_DAYS)
    cr.add_argument("--min-eval-signals", default=HARD_MIN_EVAL_SIGNALS,
                    type=_int_at_least(HARD_MIN_EVAL_SIGNALS, "--min-eval-signals"))
    cr.add_argument("--min-challenger-trades", default=HARD_MIN_CHALLENGER_TRADES,
                    type=_int_at_least(HARD_MIN_CHALLENGER_TRADES, "--min-challenger-trades"))
    cr.add_argument("--dry-run", action="store_true",
                    help="read-only SQLite + temp-dir training: zero side effects")
    cr.add_argument("--artifact", default=None,
                    help="initial champion if the registry is empty (dry run: in-memory only)")
    cr.set_defaults(fn=cmd_check_retrain)
    sm = sub.add_parser("simulate-self-improve", help="multi-quarter offline self-improve demo")
    sm.add_argument("--start", default="2025-01-01T00:00Z")
    sm.add_argument("--end", default=None, help="exclusive end (default: end of local data)")
    sm.add_argument("--months", type=int, default=3)
    sm.add_argument("--eval-days", type=int, default=DEFAULT_EVAL_DAYS)
    sm.add_argument("--min-eval-signals", default=HARD_MIN_EVAL_SIGNALS,
                    type=_int_at_least(HARD_MIN_EVAL_SIGNALS, "--min-eval-signals"))
    sm.add_argument("--min-challenger-trades", default=HARD_MIN_CHALLENGER_TRADES,
                    type=_int_at_least(HARD_MIN_CHALLENGER_TRADES, "--min-challenger-trades"))
    sm.set_defaults(fn=cmd_simulate)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
