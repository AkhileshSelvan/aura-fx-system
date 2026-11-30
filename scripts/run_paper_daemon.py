"""Stage 4 autonomous paper daemon CLI (100 % local, no paid API, no LLM calls).

    .venv/bin/python scripts/run_paper_daemon.py train-artifact [--as-of 2026-11-30T00:00Z]
    .venv/bin/python scripts/run_paper_daemon.py replay --days 90
    .venv/bin/python scripts/run_paper_daemon.py run-once          # launchd: hourly at :05

* ``train-artifact`` fits the frozen XAUUSD ``gold_pullback`` LGBM_REG artifact on every local
  label with ``exit_time < as_of - 24h`` and re-loads it through the SHA-256 verifier.
* ``replay`` runs the real PaperBroker + SQLiteStateStore + MacroNewsGuard + ModelArtifact bar
  by bar over the last N days of local H1 data, into a scratch replay SQLite DB. To stay leak-free
  it uses a POINT-IN-TIME artifact trained with ``as_of = replay start`` (unless ``--artifact``
  points at one whose data cutoff precedes the window).
* ``run-once`` downloads the latest Dukascopy bars, handles authorised Telegram commands,
  processes any newly closed H1 bar idempotently, sends alerts, and exits.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Final

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.execution.feeds import DukascopyFeed, LocalParquetFeed  # noqa: E402
from src.execution.paper_broker import PaperBroker, ProcessReport  # noqa: E402
from src.execution.state import SQLiteStateStore  # noqa: E402
from src.execution.telegram_bot import (  # noqa: E402
    CommandController,
    NullNotifier,
    TelegramNotifier,
    notifier_from_env,
)
from src.macro.news_guard import MacroNewsGuard  # noqa: E402
from src.ml.model_store import (  # noqa: E402
    ModelArtifact,
    latest_artifact_dir,
    load_artifact,
    load_h1_until,
    train_and_save_artifact,
)
from src.risk.firewall import AccountMode  # noqa: E402
from src.strategy.base import H1_DELTA  # noqa: E402

RAW_DIR: Final[Path] = ROOT / "data" / "raw"
LIVE_DIR: Final[Path] = ROOT / "data" / "live"
MODEL_ROOT: Final[Path] = ROOT / "data" / "models"
PAPER_DB: Final[Path] = ROOT / "data" / "paper" / "paper_state.sqlite"
REPLAY_DIR: Final[Path] = ROOT / "data" / "replay"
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
    try:
        art_dir = Path(args.artifact) if args.artifact else latest_artifact_dir(MODEL_ROOT)
        if art_dir is None:
            raise FileNotFoundError("no artifact found; run `train-artifact`")
        art = load_artifact(art_dir)  # single-read SHA-256 + embedded-metadata binding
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
                         max_entry_lag_minutes=LIVE_MAX_ENTRY_LAG_MINUTES)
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
    acct = store.load_account()
    store.close()
    print(f"run-once {now:%Y-%m-%d %H:%M}Z | commands {handled} | bars processed "
          f"{rep.bars_processed} | decisions {dict(rep.decisions)} | events {len(rep.events)} | "
          f"entries {'DISABLED: ' + rep.entry_block_reason if rep.entry_block_reason else 'ok'}"
          f" | equity {acct.equity:.2f} | last bar {acct.last_processed_bar_utc} | health "
          f"{'OK' if health.ok else 'WARN'} | telegram {'on' if notifier.enabled else 'off (dry)'}")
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
    o.set_defaults(fn=cmd_run_once)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
