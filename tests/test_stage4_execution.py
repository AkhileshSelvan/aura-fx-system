"""Stage 4: artifact store, news guard, SQLite state, paper broker, Telegram controller.

Offline and deterministic: synthetic bars only, temporary directories, a fake HTTP transport.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import BacktestConfig, ExitMode, run_backtest
from src.execution.broker import BrokerAdapter
from src.execution.paper_broker import PaperBroker
from src.execution.state import AccountState, AuditRecord, PositionRecord, SQLiteStateStore
from src.execution.telegram_bot import (
    CommandController,
    NullNotifier,
    TelegramNotifier,
    notifier_from_env,
)
from src.macro.news_guard import (
    CALENDAR_EXPIRED_OR_MISSING,
    DEFAULT_CALENDAR_PATH,
    ROLLOVER,
    MacroNewsGuard,
)
from src.ml.features import build_features, feature_names
from src.ml.meta_labeler import ModelKind, fit_predict_fold
from src.ml.model_store import (
    ArtifactIntegrityError,
    PredictionResult,
    build_training_set,
    load_artifact,
    train_and_save_artifact,
)
from src.risk.firewall import AccountMode
from src.strategy.gold_trend_pullback import GoldTrendPullback

UTC_ = "UTC"


# --------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------
def _h1(start: str, n: int, price: float, vol: float, spread: float, decimals: int,
        seed: int) -> pd.DataFrame:
    """Random-walk H1 Bid/Ask bars on weekdays only (valid OHLC, ask = bid + spread)."""
    idx = pd.date_range(start, periods=int(n * 1.5), freq="1h", tz=UTC_, name="timestamp")
    idx = idx[idx.day_of_week < 5][:n]
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    open_ = np.concatenate([[price], close[:-1]])
    wiggle = np.abs(rng.normal(0.0, vol, (n, 2))) * close[:, None]
    high = np.maximum(open_, close) + wiggle[:, 0]
    low = np.minimum(open_, close) - wiggle[:, 1]
    df = pd.DataFrame(index=idx)
    for p, v in (("open", open_), ("high", high), ("low", low), ("close", close)):
        df[f"bid_{p}"] = np.round(v, decimals)
        df[f"ask_{p}"] = np.round(v + spread, decimals)
    df["volume"] = 1.0
    df["spread"] = np.round(df["ask_close"] - df["bid_close"], decimals)
    return df


@pytest.fixture(scope="module")
def gold() -> pd.DataFrame:
    return _h1("2022-01-03", 3000, 1800.0, 0.0025, 0.3, 3, seed=11)


@pytest.fixture(scope="module")
def eur() -> pd.DataFrame:
    return _h1("2022-01-03", 3000, 1.10, 0.0012, 0.00008, 5, seed=12)


AS_OF = pd.Timestamp("2022-05-16 00:00:00+00:00")


@pytest.fixture(scope="module")
def artifact_dir(gold: pd.DataFrame, eur: pd.DataFrame,
                 tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("models")
    return train_and_save_artifact(
        gold, eur, as_of_utc=AS_OF, out_root=root,
        trained_at_utc=datetime(2022, 5, 16, tzinfo=UTC),
    )


def _calendar(path: Path, events: list[dict[str, str]], *, valid_from: str = "2021-01-01",
              valid_through: str = "2030-01-01") -> Path:
    path.write_text(json.dumps({
        "version": "test", "valid_from_utc": f"{valid_from}T00:00:00Z",
        "valid_through_utc": f"{valid_through}T00:00:00Z", "events": events,
    }))
    return path


class ConstPredictor:
    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = 0

    def predict_meta_prob_eq(self, feature_row: Mapping[str, float]) -> PredictionResult:
        self.calls += 1
        er = 2.0 * self.value - 1.0
        return PredictionResult(0.5, 0.5, er, self.value)


def _store(tmp_path: Path, name: str = "state.sqlite") -> SQLiteStateStore:
    s = SQLiteStateStore(tmp_path / name)
    s.initialize(account_mode=AccountMode.STANDARD, initial_equity=Decimal("10000"))
    return s


def _clear_guard(tmp_path: Path) -> MacroNewsGuard:
    return MacroNewsGuard(_calendar(tmp_path / "cal.json", []))


# --------------------------------------------------------------------------------------------
# 1. Artifact store
# --------------------------------------------------------------------------------------------
def test_artifact_manifest_and_purge(artifact_dir: Path, gold: pd.DataFrame,
                                     eur: pd.DataFrame) -> None:
    art = load_artifact(artifact_dir)
    m = art.manifest
    assert art.model_id == "gold_pullback_lgbm_20220516T000000Z"
    assert m["symbol"] == "XAUUSD" and m["strategy"] == "gold_pullback"
    assert m["feature_columns"] == list(feature_names("gold_trend_pullback"))
    assert m["data_cutoff_utc"] == "2022-05-15T00:00:00Z"
    assert len(m["sha256"]) == 64
    train = build_training_set(gold, eur, AS_OF)
    assert m["train_sample_count"] == len(train) > 20
    assert (pd.DatetimeIndex(train["exit_time"]) < AS_OF - pd.Timedelta(hours=24)).all()
    assert (train["outcome"] != "END_OF_DATA").all()
    assert art.avg_win_r > 0 and art.avg_loss_r > 0


def test_artifact_predictions_equal_frozen_fit_predict_fold(
    artifact_dir: Path, gold: pd.DataFrame, eur: pd.DataFrame
) -> None:
    art = load_artifact(artifact_dir)
    train = build_training_set(gold, eur, AS_OF)
    strat = GoldTrendPullback()
    frame = strat.compute(gold)
    feats = build_features(gold, eur, frame, strat.name)
    rows = feats[(frame["signal"] != 0).to_numpy() & (feats.index >= AS_OF)].dropna().head(15)
    assert len(rows) >= 5
    test = rows.copy()
    test["labeled"] = False
    preds, info = fit_predict_fold(train, test, list(art.feature_columns), ModelKind.LGBM_REG)
    assert info.avg_win_r == art.avg_win_r and info.avg_loss_r == art.avg_loss_r
    for k in range(len(rows)):
        feat = {str(c): float(v) for c, v in rows.iloc[k].items()}
        res = art.predict_meta_prob_eq(feat)
        assert res.ok
        assert res.raw_score == pytest.approx(float(preds["p_raw"].iloc[k]), abs=1e-12)
        assert res.meta_prob_eq == pytest.approx(float(preds["meta_prob_eq"].iloc[k]), abs=1e-12)


def test_artifact_sha256_tamper_detected(artifact_dir: Path, tmp_path: Path) -> None:
    bad = tmp_path / "tampered"
    bad.mkdir()
    for f in ("model.joblib", "manifest.json"):
        (bad / f).write_bytes((artifact_dir / f).read_bytes())
    with (bad / "model.joblib").open("ab") as fh:
        fh.write(b"\x00")  # one byte appended => checksum mismatch, never unpickled
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        load_artifact(bad)


def test_artifact_manifest_tamper_and_schema(artifact_dir: Path, tmp_path: Path) -> None:
    def clone(name: str, edit: dict[str, Any] | None = None, drop: str | None = None) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "model.joblib").write_bytes((artifact_dir / "model.joblib").read_bytes())
        m = json.loads((artifact_dir / "manifest.json").read_text())
        m.update(edit or {})
        if drop:
            del m[drop]
        (d / "manifest.json").write_text(json.dumps(m))
        return d

    with pytest.raises(ArtifactIntegrityError, match="disagrees"):
        load_artifact(clone("payoff", {"avg_win_r": 9.0}))  # inflate payoff => caught
    with pytest.raises(ArtifactIntegrityError, match="missing keys"):
        load_artifact(clone("schema", drop="feature_columns"))
    with pytest.raises(ArtifactIntegrityError, match="frozen"):
        load_artifact(clone("order", {"feature_columns": list(reversed(
            feature_names("gold_trend_pullback")))}))
    with pytest.raises(ArtifactIntegrityError):
        load_artifact(tmp_path / "does_not_exist")


def test_artifact_missing_or_nan_feature_fails_closed(artifact_dir: Path) -> None:
    art = load_artifact(artifact_dir)
    row = {c: 0.5 for c in art.feature_columns}
    row["direction"] = 1.0
    assert art.predict_meta_prob_eq(row).ok
    missing = dict(row)
    del missing["vol_realized24"]
    res = art.predict_meta_prob_eq(missing)
    assert res.meta_prob_eq == 0.0 and not res.ok and "MISSING" in res.reason
    for bad in (math.nan, math.inf):
        r2 = art.predict_meta_prob_eq({**row, "htf_range_pos120": bad})
        assert r2.meta_prob_eq == 0.0 and math.isnan(r2.p_win)


# --------------------------------------------------------------------------------------------
# 2. News guard
# --------------------------------------------------------------------------------------------
def _t(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def test_news_guard_rollover_and_event_window(tmp_path: Path) -> None:
    g = MacroNewsGuard(_calendar(tmp_path / "c.json", [
        {"event": "NFP", "time_utc": "2026-12-04T13:30:00Z"},
        {"event": "FOMC", "time_utc": "2026-12-09T19:00:00Z"},
    ]))
    assert g.check(_t("2026-12-01T21:00:00")).reason == ROLLOVER
    assert g.check(_t("2026-12-01T22:59:00")).is_blackout
    assert not g.check(_t("2026-12-01T23:00:00")).is_blackout
    assert not g.check(_t("2026-12-01T20:59:00")).is_blackout
    assert g.check(_t("2026-12-04T12:45:00")).is_blackout  # exactly -45m
    assert g.check(_t("2026-12-04T14:15:00")).is_blackout  # exactly +45m
    assert "NFP" in g.check(_t("2026-12-04T13:30:00")).reason
    assert not g.check(_t("2026-12-04T12:44:00")).is_blackout
    assert not g.check(_t("2026-12-04T14:16:00")).is_blackout
    assert "FOMC" in g.check(_t("2026-12-09T18:30:00")).reason


def test_news_guard_fails_closed_on_expired_missing_or_bad_calendar(tmp_path: Path) -> None:
    exp = MacroNewsGuard(_calendar(tmp_path / "e.json", [], valid_through="2026-06-01"))
    chk = exp.check(_t("2026-06-02T10:00:00"))
    assert chk.is_blackout and chk.reason == CALENDAR_EXPIRED_OR_MISSING
    early = MacroNewsGuard(_calendar(tmp_path / "f.json", [], valid_from="2027-01-01"))
    assert early.check(_t("2026-06-02T10:00:00")).reason == CALENDAR_EXPIRED_OR_MISSING
    missing = MacroNewsGuard(tmp_path / "nope.json")
    assert missing.check(_t("2026-12-02T10:00:00")).reason == CALENDAR_EXPIRED_OR_MISSING
    assert missing.load_error is not None
    (tmp_path / "bad.json").write_text("{not json")
    assert MacroNewsGuard(tmp_path / "bad.json").check(_t("2026-12-02T10:00:00")).is_blackout
    _calendar(tmp_path / "u.json", [{"event": "GDP", "time_utc": "2026-12-04T13:30:00Z"}])
    assert MacroNewsGuard(tmp_path / "u.json").check(_t("2026-12-02T10:00:00")).is_blackout
    ok = MacroNewsGuard(_calendar(tmp_path / "ok.json", []))
    assert ok.check(datetime(2026, 12, 2, 10)).is_blackout  # naive time => fail closed


def test_shipped_calendar_is_valid_and_covers_window() -> None:
    g = MacroNewsGuard(DEFAULT_CALENDAR_PATH)
    assert g.load_error is None
    assert g.valid_through_utc is not None and g.valid_through_utc.year == 2027
    names = {e.name for e in g.events}
    assert names == {"FOMC", "NFP", "CPI", "CORE_PCE"}
    assert g.check(_t("2026-12-04T13:30:00")).is_blackout  # Nov-2026 NFP (EST)
    assert not g.check(_t("2026-12-02T10:00:00")).is_blackout
    assert g.check(_t("2028-01-02T10:00:00")).reason == CALENDAR_EXPIRED_OR_MISSING


# --------------------------------------------------------------------------------------------
# 3. SQLite state store
# --------------------------------------------------------------------------------------------
def _position(entry: str = "2026-12-01T10:00:00Z") -> PositionRecord:
    t = pd.Timestamp(entry)
    return PositionRecord(
        symbol="XAUUSD", direction=1, lots=Decimal("0.02"), entry_price=Decimal("4000.123"),
        broker_hard_sl=Decimal("3975.000"), broker_hard_tp=Decimal("4062.900"),
        vertical_exit_utc=t + pd.Timedelta(hours=24), risk_amount=Decimal("50.25"),
        commission_amount=Decimal("0.14"), usd_beta=-1, entry_time_utc=t,
        signal_time_utc=t - pd.Timedelta(hours=1), meta_prob_eq=0.7, p_win=0.45,
        pred_er=0.4, risk_pct=0.5,
    )


def _commit(store: SQLiteStateStore, bar: str, *, halt: bool = False,
            opened: list[PositionRecord] | None = None) -> bool:
    a = store.load_account()
    ts = pd.Timestamp(bar)
    state = AccountState(**{**{f: getattr(a, f) for f in AccountState.__slots__},
                            "last_processed_bar_utc": ts, "halt_latched": halt or a.halt_latched})
    audit = AuditRecord(ts, "XAUUSD", None, 0, "NO_SIGNAL", "-", None, None, None, None, None,
                        Decimal("10000"), 0.0)
    return store.commit_bar(account=state, opened=opened or [], closed=[], audit=audit)


def test_sqlite_idempotent_commit_and_crash_recovery(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert _commit(store, "2026-12-01T10:00:00Z", opened=[_position()])
    assert not _commit(store, "2026-12-01T10:00:00Z", opened=[_position()])  # no-op
    assert not _commit(store, "2026-12-01T09:00:00Z")  # older bar: no-op
    assert store.count("open_positions") == 1 and store.count("decision_audit_log") == 1
    store.set_manual_paused(True)
    _commit(store, "2026-12-01T11:00:00Z", halt=True)
    store.close()  # "crash" + restart
    again = SQLiteStateStore(tmp_path / "state.sqlite")
    a = again.load_account()
    assert a.halt_latched and a.manual_paused
    assert a.last_processed_bar_utc == pd.Timestamp("2026-12-01T11:00:00Z")
    pos = again.load_open_positions()
    assert pos == [_position()]  # every ticket field survives (Decimal-exact)
    _commit(again, "2026-12-01T12:00:00Z", halt=False)  # commit can never clear the latch
    assert again.load_account().halt_latched
    with pytest.raises(Exception, match="UNIQUE"):  # DB-level: one open trade per symbol
        _commit(again, "2026-12-01T13:00:00Z", opened=[_position("2026-12-01T13:00:00Z")])
    assert again.count("open_positions") == 1  # the failed bar rolled back atomically
    assert again.load_account().last_processed_bar_utc == pd.Timestamp("2026-12-01T12:00:00Z")
    again.close()


# --------------------------------------------------------------------------------------------
# 4. Telegram controller
# --------------------------------------------------------------------------------------------
def test_telegram_rejects_unauthorized_chat(tmp_path: Path) -> None:
    store = _store(tmp_path)
    ctl = CommandController(store, "12345")
    assert ctl.handle(99999, "/pause") is None
    assert ctl.handle("-12345", "/kill") is None
    a = store.load_account()
    assert not a.manual_paused and not a.kill_switch_active
    assert CommandController(store, "").handle("", "/pause") is None  # unset id never matches
    assert not store.load_account().manual_paused


def test_telegram_pause_resume_and_resume_cannot_override_halt_or_kill(tmp_path: Path) -> None:
    store = _store(tmp_path)
    ctl = CommandController(store, "12345")
    assert "PAUSED" in (ctl.handle(12345, "/pause") or "")
    assert store.load_account().manual_paused
    assert "RESUMED" in (ctl.handle("12345", "/resume") or "")
    assert not store.load_account().manual_paused
    assert "flat" in (ctl.handle(12345, "/positions") or "")
    _commit(store, "2026-12-01T10:00:00Z", halt=True)
    reply = ctl.handle(12345, "/resume") or ""
    assert "BLOCKED" in reply and store.load_account().halt_latched
    store2 = _store(tmp_path, "k.sqlite")
    ctl2 = CommandController(store2, "12345")
    ctl2.handle(12345, "/kill")
    assert "BLOCKED" in (ctl2.handle(12345, "/resume") or "")
    assert store2.load_account().kill_switch_active
    status = ctl2.handle(12345, "/status") or ""
    assert "KILL_SWITCH" in status and "STANDARD" in status


def test_telegram_poll_uses_offset_and_filters_chat(tmp_path: Path) -> None:
    store = _store(tmp_path)
    calls: list[tuple[str, dict[str, str]]] = []
    updates = [
        {"update_id": 7, "message": {"chat": {"id": 666}, "text": "/kill"}},
        {"update_id": 8, "message": {"chat": {"id": 12345}, "text": "/pause"}},
    ]

    def transport(url: str, fields: Mapping[str, str], timeout: float) -> Mapping[str, Any]:
        calls.append((url.rsplit("/", 1)[-1], dict(fields)))
        if url.endswith("getUpdates"):
            return {"ok": True, "result": updates if fields["offset"] == "0" else []}
        return {"ok": True}

    bot = TelegramNotifier("SECRET", "12345", transport=transport)
    assert "SECRET" not in repr(bot)
    assert bot.poll_commands(CommandController(store, "12345"), store) == 1
    a = store.load_account()
    assert a.manual_paused and not a.kill_switch_active
    sends = [f for m, f in calls if m == "sendMessage"]
    assert len(sends) == 1 and sends[0]["chat_id"] == "12345"
    assert store.kv_get("telegram_update_offset") == "9"
    assert bot.poll_commands(CommandController(store, "12345"), store) == 0
    assert calls[-1][1]["offset"] == "9"


def test_null_notifier_when_env_missing() -> None:
    assert isinstance(notifier_from_env({}), NullNotifier)
    assert isinstance(notifier_from_env({"AURA_TELEGRAM_BOT_TOKEN": "x"}), NullNotifier)
    n = notifier_from_env({"AURA_TELEGRAM_BOT_TOKEN": "x", "AURA_TELEGRAM_CHAT_ID": "1"})
    assert isinstance(n, TelegramNotifier)


# --------------------------------------------------------------------------------------------
# 5. Paper broker end to end
# --------------------------------------------------------------------------------------------
def _engine_trades(gold: pd.DataFrame, start: pd.Timestamp, meta: float) -> pd.DataFrame:
    window = gold[gold.index >= start]
    cfg = BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FULL_FIXED, meta_prob=meta,
                         bar_minutes=60, vertical_exit_minutes=1440, tp_r_multiple=2.5)
    strat = GoldTrendPullback()
    frame = strat.compute(gold).loc[window.index]
    tf = run_backtest(window, strat, cfg, strategy_frame=frame).trade_frame()
    return tf[tf["exit_reason"] != "END_OF_DATA"].reset_index(drop=True)


def test_paper_broker_matches_certified_engine(gold: pd.DataFrame, eur: pd.DataFrame,
                                               tmp_path: Path) -> None:
    start = pd.Timestamp("2022-02-01 00:00:00+00:00")
    store = _store(tmp_path)
    broker = PaperBroker(store, ConstPredictor(0.80), _clear_guard(tmp_path))
    assert isinstance(broker, BrokerAdapter)
    rep = broker.process_bars(gold, eur, start_utc=start)
    hist = pd.DataFrame(store.trade_history())
    ref = _engine_trades(gold, start, 0.80)
    assert len(ref) >= 10 and len(hist) == len(ref)
    assert list(hist["entry_time_utc"]) == [f"{t:%Y-%m-%dT%H:%M:%SZ}" for t in ref["entry_time"]]
    assert list(hist["exit_time_utc"]) == [f"{t:%Y-%m-%dT%H:%M:%SZ}" for t in ref["exit_time"]]
    assert list(hist["exit_reason"]) == list(ref["exit_reason"])
    np.testing.assert_allclose(hist["realized_pnl"].astype(float), ref["pnl"], atol=1e-9)
    np.testing.assert_allclose(hist["net_r"], ref["r_multiple"], atol=1e-12)
    assert rep.bars_processed == store.count("decision_audit_log") == int(
        (gold.index >= start).sum())
    # idempotent re-run: nothing new, nothing duplicated
    again = broker.process_bars(gold, eur, start_utc=start)
    assert again.bars_processed == 0 and store.count("trade_history") == len(ref)


def test_paper_broker_crash_restart_equals_single_run(gold: pd.DataFrame, eur: pd.DataFrame,
                                                      tmp_path: Path) -> None:
    start = pd.Timestamp("2022-02-01 00:00:00+00:00")
    one = _store(tmp_path, "one.sqlite")
    PaperBroker(one, ConstPredictor(0.80), _clear_guard(tmp_path)).process_bars(
        gold, eur, start_utc=start)
    two = _store(tmp_path, "two.sqlite")
    cut = pd.Timestamp(gold.index[1500])
    PaperBroker(two, ConstPredictor(0.80), _clear_guard(tmp_path)).process_bars(
        gold, eur, start_utc=start, through_utc=cut)
    two.close()  # crash
    two = SQLiteStateStore(tmp_path / "two.sqlite")  # restart: fresh objects, same DB
    rep = PaperBroker(two, ConstPredictor(0.80), _clear_guard(tmp_path)).process_bars(
        gold, eur, start_utc=start)
    assert rep.bars_skipped_already_done > 0
    assert two.trade_history() == one.trade_history()
    assert two.load_account() == one.load_account()
    assert two.audit_rows() == one.audit_rows()


def test_paper_broker_gates_floor_news_pause_kill(gold: pd.DataFrame, eur: pd.DataFrame,
                                                  tmp_path: Path) -> None:
    start = pd.Timestamp("2022-02-01 00:00:00+00:00")
    low = _store(tmp_path, "low.sqlite")
    rep = PaperBroker(low, ConstPredictor(0.61), _clear_guard(tmp_path)).process_bars(
        gold, eur, start_utc=start)
    assert rep.signals > 0 and rep.approved == 0 and low.count("trade_history") == 0
    assert rep.decisions["META_PROB_BELOW_FLOOR"] > 0

    news = _store(tmp_path, "news.sqlite")
    expired = MacroNewsGuard(_calendar(tmp_path / "x.json", [], valid_through="2021-06-01"))
    rep = PaperBroker(news, ConstPredictor(0.80), expired).process_bars(
        gold, eur, start_utc=start)
    assert rep.approved == 0 and rep.news_blocked > 0
    rows = [r for r in news.audit_rows() if r["decision"] == "NEWS_BLACKOUT"]
    assert rows and all(r["news_reason"] == CALENDAR_EXPIRED_OR_MISSING for r in rows)

    paused = _store(tmp_path, "paused.sqlite")
    paused.set_manual_paused(True)
    rep = PaperBroker(paused, ConstPredictor(0.80), _clear_guard(tmp_path)).process_bars(
        gold, eur, start_utc=start)
    assert rep.approved == 0 and rep.decisions["MANUAL_PAUSE"] == rep.signals - rep.decisions[
        "SIGNAL_BEFORE_START"] - rep.decisions["NO_CONTIGUOUS_NEXT_BAR"]


def test_kill_switch_flattens_on_next_bar(gold: pd.DataFrame, eur: pd.DataFrame,
                                          tmp_path: Path) -> None:
    start = pd.Timestamp("2022-02-01 00:00:00+00:00")
    store = _store(tmp_path)
    broker = PaperBroker(store, ConstPredictor(0.80), _clear_guard(tmp_path))
    ref = _engine_trades(gold, start, 0.80)
    entry = pd.Timestamp(ref.loc[ref["exit_time"] - ref["entry_time"]
                                 >= pd.Timedelta(hours=3), "entry_time"].iloc[0])
    broker.process_bars(gold, eur, start_utc=start, through_utc=entry)
    assert len(store.load_open_positions()) == 1
    store.activate_kill_switch()
    rep = broker.process_bars(gold, eur, start_utc=start)
    hist = store.trade_history()
    kill = [t for t in hist if t["exit_reason"] == "KILL_SWITCH"]
    flat_at = entry + pd.Timedelta(hours=1)
    assert len(kill) == 1 and kill[0]["exit_time_utc"] == f"{flat_at:%Y-%m-%dT%H:%M:%SZ}"
    assert rep.approved == 0 and store.count("open_positions") == 0
    assert rep.decisions["KILL_SWITCH"] > 0


def test_halt_latch_blocks_entries_and_survives_resume(gold: pd.DataFrame, eur: pd.DataFrame,
                                                       tmp_path: Path) -> None:
    start = pd.Timestamp("2022-02-01 00:00:00+00:00")
    store = _store(tmp_path)
    _commit(store, f"{start - pd.Timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}", halt=True)
    CommandController(store, "1").handle(1, "/resume")
    rep = PaperBroker(store, ConstPredictor(0.80), _clear_guard(tmp_path)).process_bars(
        gold, eur, start_utc=start)
    assert rep.approved == 0 and rep.decisions["HALT_LATCHED"] > 0
    assert store.load_account().halt_latched


def test_end_to_end_with_real_artifact_and_health(artifact_dir: Path, gold: pd.DataFrame,
                                                  eur: pd.DataFrame, tmp_path: Path) -> None:
    art = load_artifact(artifact_dir)
    store = _store(tmp_path)
    broker = PaperBroker(store, art, _clear_guard(tmp_path), model_id=art.model_id)
    rep = broker.process_bars(gold, eur, start_utc=AS_OF)  # strictly after the artifact cutoff
    audit = store.audit_rows()
    evaluated = [r for r in audit if r["meta_prob_eq"] is not None]
    assert rep.signals > 0 and evaluated
    assert all(0.0 <= r["meta_prob_eq"] <= 1.0 for r in evaluated)
    approved = [r for r in audit if r["decision"] == "APPROVED"]
    assert all(r["meta_prob_eq"] >= 0.62 for r in approved)
    assert len(approved) == len(store.trade_history()) + store.count("open_positions")
    assert store.load_account().model_id == art.model_id
    health = broker.check_health()
    assert health.drawdown_pct >= 0.0
    if health.recent_trades >= 10 and health.recent_avg_r < -0.35:
        assert not health.ok


def test_drift_watchdog_flags_losing_streak(tmp_path: Path) -> None:
    store = _store(tmp_path)
    broker = PaperBroker(store, ConstPredictor(0.8), _clear_guard(tmp_path))
    assert broker.check_health().ok
    with store._tx() as c:  # seed 10 losing paper trades
        for k in range(10):
            c.execute(
                "INSERT INTO trade_history (position_key, symbol, direction, lots, entry_price, "
                "exit_price, entry_time_utc, exit_time_utc, exit_reason, realized_pnl, net_r, "
                "risk_amount, meta_prob_eq) VALUES (?, 'XAUUSD', 1, '0.02', '1', '1', 'a', 'b', "
                "'SL', '-50', -0.5, '50', 0.7)", (f"k{k}",))
    h = broker.check_health()
    assert not h.ok and h.recent_avg_r == pytest.approx(-0.5)
    assert any("DRIFT" in w for w in h.warnings)


def test_complete_h1_drops_unfinished_hour() -> None:
    from src.execution.feeds import complete_h1

    idx = pd.date_range("2026-12-01 08:00", periods=7, freq="15min", tz=UTC_, name="timestamp")
    m15 = pd.DataFrame({f"{s}_{p}": 100.0 + (0.1 if s == "ask" else 0.0)
                        for s in ("bid", "ask") for p in ("open", "high", "low", "close")},
                       index=idx)
    m15["volume"] = 1.0
    m15["spread"] = 0.1
    # 08:00 hour complete (4 bars); 09:00 hour has only 3 of 4 M15 bars -> dropped.
    out = complete_h1(m15, pd.Timestamp("2026-12-01 10:00", tz=UTC_))
    assert list(out.index) == [pd.Timestamp("2026-12-01 08:00", tz=UTC_)]
    assert complete_h1(m15, pd.Timestamp("2026-12-01 09:00", tz=UTC_)).index.max() == idx[0]


class _FakeFeed:
    def __init__(self, bars: Mapping[str, pd.DataFrame]) -> None:
        self.bars = bars

    def fetch_h1(self, symbol: str, end_exclusive: pd.Timestamp) -> pd.DataFrame:
        b = self.bars[symbol]
        return b[b.index < end_exclusive]


def test_run_once_is_idempotent_per_hour(gold: pd.DataFrame, eur: pd.DataFrame,
                                         tmp_path: Path) -> None:
    store = _store(tmp_path)
    broker = PaperBroker(store, ConstPredictor(0.8), _clear_guard(tmp_path),
                         feed=_FakeFeed({"XAUUSD": gold, "EURUSD": eur}))
    now = pd.Timestamp(gold.index[2000]) + pd.Timedelta(hours=1, minutes=5)
    first = broker.run_once(now)
    assert first.bars_processed == 1  # fresh store starts at the latest closed bar
    assert broker.run_once(now).bars_processed == 0  # same hour again: strict no-op
    later = broker.run_once(now + pd.Timedelta(hours=3))
    assert later.bars_processed == 3
    assert store.load_account().last_processed_bar_utc == pd.Timestamp(gold.index[2003])
