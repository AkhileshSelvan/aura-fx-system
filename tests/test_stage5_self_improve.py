"""Stage 5: counterfactual shadow tracker, model registry, challenger gate, drift shield, Telegram.

Offline and deterministic: synthetic random-walk bars, temporary directories / SQLite files and
a fake Telegram transport. Nothing here touches the network or the real ``data/`` tree.
"""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

import src.ml.challenger as challenger_mod
from src.backtest.engine import BacktestConfig, ExitMode, run_backtest
from src.execution.paper_broker import PaperBroker, evaluate_drift
from src.execution.shadow_tracker import ShadowTracker
from src.execution.state import (
    AccountState,
    AuditRecord,
    PositionRecord,
    ShadowSignal,
    ShadowStatus,
    SQLiteStateStore,
)
from src.execution.telegram_bot import CommandController, TelegramNotifier
from src.macro.news_guard import MacroNewsGuard
from src.ml.challenger import (
    ModelScore,
    PromotionConfig,
    eval_window_frame,
    run_challenger_cycle,
    score_model,
)
from src.ml.meta_labeler import label_candidates
from src.ml.model_store import (
    ModelArtifact,
    PredictionResult,
    build_training_set,
    load_artifact,
    train_and_save_artifact,
)
from src.ml.registry import ModelRegistry, ModelRole, PromotionDecision, RegistryError
from src.risk.firewall import AccountMode
from src.strategy.base import H1_DELTA
from src.strategy.gold_trend_pullback import GoldTrendPullback

UTC_ = "UTC"
START = pd.Timestamp("2022-02-01 00:00:00+00:00")
DAY = pd.Timedelta(hours=24)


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
def gold() -> pd.DataFrame:  # identical to the Stage 4 fixture (a drifting stretch)
    return _h1("2022-01-03", 3000, 1800.0, 0.0025, 0.3, 3, seed=11)


@pytest.fixture(scope="module")
def eur() -> pd.DataFrame:
    return _h1("2022-01-03", 3000, 1.10, 0.0012, 0.00008, 5, seed=12)


@pytest.fixture(scope="module")
def gold5() -> pd.DataFrame:  # ~10 months: enough for train pool + eval window
    return _h1("2022-01-03", 5000, 1800.0, 0.0025, 0.3, 3, seed=21)


@pytest.fixture(scope="module")
def eur5() -> pd.DataFrame:
    return _h1("2022-01-03", 5000, 1.10, 0.0012, 0.00008, 5, seed=22)


A_AS_OF = pd.Timestamp("2022-05-16 00:00:00+00:00")
B_AS_OF = pd.Timestamp("2022-06-15 00:00:00+00:00")
C_AS_OF = pd.Timestamp("2022-09-01 00:00:00+00:00")
CYCLE_AS_OF = pd.Timestamp("2022-10-03 00:00:00+00:00")


@pytest.fixture(scope="module")
def artifacts(gold5: pd.DataFrame, eur5: pd.DataFrame,
              tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("models5")
    out: dict[str, Path] = {}
    for name, as_of in (("A", A_AS_OF), ("B", B_AS_OF), ("C", C_AS_OF)):
        out[name] = train_and_save_artifact(
            gold5[gold5.index < as_of], eur5[eur5.index < as_of], as_of_utc=as_of,
            out_root=root / name, trained_at_utc=as_of.to_pydatetime())
    return out


def _copy_art(src: Path, dst_root: Path) -> Path:
    dst = dst_root / src.name
    shutil.copytree(src, dst)
    return dst


def _calendar(path: Path) -> Path:
    path.write_text(json.dumps({
        "version": "test", "valid_from_utc": "2021-01-01T00:00:00Z",
        "valid_through_utc": "2030-01-01T00:00:00Z",
        "events": [{"event": "CPI", "time_utc": "2021-01-13T13:30:00Z"}],
    }))
    return path


def _guard(tmp_path: Path) -> MacroNewsGuard:
    return MacroNewsGuard(_calendar(tmp_path / "cal.json"))


class ConstPredictor:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict_meta_prob_eq(self, feature_row: Mapping[str, float]) -> PredictionResult:
        return PredictionResult(0.5, 0.5, 2.0 * self.value - 1.0, self.value)


def _store(path: Path) -> SQLiteStateStore:
    s = SQLiteStateStore(path)
    s.initialize(account_mode=AccountMode.STANDARD, initial_equity=Decimal("10000"))
    return s


def _engine_trades(gold: pd.DataFrame, start: pd.Timestamp, meta: float) -> pd.DataFrame:
    window = gold[gold.index >= start]
    cfg = BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FULL_FIXED, meta_prob=meta,
                         bar_minutes=60, vertical_exit_minutes=1440, tp_r_multiple=2.5)
    strat = GoldTrendPullback()
    frame = strat.compute(gold).loc[window.index]
    tf = run_backtest(window, strat, cfg, strategy_frame=frame).trade_frame()
    return tf[tf["exit_reason"] != "END_OF_DATA"].reset_index(drop=True)


def _isolated_engine_trade(gold: pd.DataFrame, frame: pd.DataFrame,
                           signal_time: pd.Timestamp) -> dict[str, Any] | None:
    """Exactly ``label_candidates``' isolated sub-window run, keeping the engine's mae_r."""
    index = pd.DatetimeIndex(gold.index)
    i = int(index.searchsorted(signal_time, side="left"))
    assert index[i] == signal_time
    stop = int(index.searchsorted(signal_time + DAY + H1_DELTA, side="left")) + 1
    sub = gold.iloc[i: stop + 1]
    sub_frame = frame.iloc[i: stop + 1].copy()
    sig = np.zeros(len(sub_frame), dtype=np.int8)
    sig[0] = int(frame["signal"].iloc[i])
    sub_frame["signal"] = sig
    cfg = BacktestConfig(symbol="XAUUSD", exit_mode=ExitMode.FULL_FIXED, bar_minutes=60,
                         vertical_exit_minutes=1440, tp_r_multiple=2.5)
    res = run_backtest(sub, GoldTrendPullback(), cfg, strategy_frame=sub_frame)
    return res.trades[0].record() if res.trades else None


@pytest.fixture(scope="module")
def shadow_db(gold5: pd.DataFrame, eur5: pd.DataFrame, artifacts: dict[str, Path],
              tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Paper DB with champion A registered and shadow rows logged from A's cutoff onward."""
    d = tmp_path_factory.mktemp("shadowdb")
    store = _store(d / "paper.sqlite")
    ModelRegistry(store).register_initial_champion(artifacts["A"], now_utc=A_AS_OF)
    art = load_artifact(artifacts["A"])
    broker = PaperBroker(store, art, _guard(d), model_id=art.model_id)
    broker.process_bars(gold5[gold5.index < CYCLE_AS_OF], eur5[eur5.index < CYCLE_AS_OF],
                        start_utc=A_AS_OF)
    store.close()
    return d / "paper.sqlite"


def _db_copy(src: Path, tmp_path: Path) -> SQLiteStateStore:
    dst = tmp_path / "copy.sqlite"
    shutil.copy(src, dst)
    return SQLiteStateStore(dst)


# --------------------------------------------------------------------------------------------
# 1. Counterfactual shadow tracker
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("meta", [0.61, 0.80])
def test_shadow_logs_every_signal_and_matches_engine(gold: pd.DataFrame, eur: pd.DataFrame,
                                                     tmp_path: Path, meta: float) -> None:
    store = _store(tmp_path / "s.sqlite")
    rep = PaperBroker(store, ConstPredictor(meta), _guard(tmp_path)).process_bars(
        gold, eur, start_utc=START)
    strat = GoldTrendPullback()
    frame = strat.compute(gold)
    labels = label_candidates(gold, strat, frame, start=START)
    rows = {s.signal_bar_utc: s for s in store.load_shadow_signals()}
    # Every raw candidate is logged - approved (0.80) or rejected by the ML floor (0.61).
    assert set(rows) == set(pd.DatetimeIndex(labels["signal_time"]))
    assert rep.shadow_registered == len(rows) and rep.signals > 0
    resolved = 0
    for _, lab in labels.iterrows():
        s = rows[pd.Timestamp(lab["signal_time"])]
        if not lab["labeled"]:
            assert s.status is ShadowStatus.VOID and s.label_y is None
            continue
        if lab["outcome"] == "END_OF_DATA":
            assert s.status in (ShadowStatus.OPEN, ShadowStatus.PENDING_FILL)
            continue
        resolved += 1
        ref = _isolated_engine_trade(gold, frame, pd.Timestamp(lab["signal_time"]))
        assert ref is not None
        assert s.status is ShadowStatus.RESOLVED
        assert s.exit_reason == lab["outcome"] == ref["exit_reason"]
        assert s.exit_bar_utc == lab["exit_time"] == ref["exit_time"]
        assert s.net_r == lab["net_r"] == ref["r_multiple"]  # bit-identical
        assert s.mae_r == ref["mae_r"]  # bit-identical engine MAE
        assert s.net_pnl_ref is not None and float(s.net_pnl_ref) == pytest.approx(
            ref["pnl"], abs=1e-12)
        assert s.label_y == lab["y"]
        assert s.features_json is not None and len(json.loads(s.features_json)) == 15
    assert resolved >= 20 and store.shadow_counts()["RESOLVED"] == resolved
    executed = {s.signal_bar_utc for s in rows.values() if s.was_executed}
    hist = store.trade_history()
    if meta < 0.62:
        # Rejected by the ML floor: nothing traded, account untouched, labels still unbiased.
        assert rep.approved == 0 and not hist and not executed
        assert store.load_account().equity == Decimal("10000")
        assert all(s.champion_meta_prob_eq == 0.61 for s in rows.values()
                   if s.champion_meta_prob_eq is not None)
    else:
        traded = {pd.Timestamp(p.signal_time_utc) for p in store.load_open_positions()}
        traded |= {pd.Timestamp(t["entry_time_utc"]) - H1_DELTA for t in hist}
        assert executed == traded and executed
        # The shadow book never perturbs the certified paper book (engine parity holds).
        engine = _engine_trades(gold, START, 0.80)
        assert [t["net_r"] for t in hist] == list(engine["r_multiple"])


def test_shadow_rows_commit_atomically_and_resolved_rows_are_immutable(tmp_path: Path) -> None:
    store = _store(tmp_path / "s.sqlite")
    tracker = ShadowTracker()
    t0 = pd.Timestamp("2026-12-01T10:00:00Z")
    pending = tracker.register(t0, 1, 5.0, features={"a": 1.0, "b": math.nan},
                               champion_model_id="m", champion_meta_prob_eq=0.7,
                               champion_p_win=0.4)

    def commit(bar: pd.Timestamp, shadow: list[ShadowSignal],
               opened: list[PositionRecord] | None = None) -> bool:
        a = store.load_account()
        state = replace(a, last_processed_bar_utc=bar)
        audit = AuditRecord(bar, "XAUUSD", None, 0, "NO_SIGNAL", "-", None, None, None, None,
                            None, Decimal("10000"), 0.0)
        return bool(store.commit_bar(account=state, opened=opened or [], closed=[],
                                     audit=audit, shadow=shadow))

    assert commit(t0, [pending])
    assert store.load_shadow_signals() == [pending]
    assert json.loads(pending.features_json or "{}") == {"a": 1.0, "b": None}
    assert not commit(t0, [replace(pending, status=ShadowStatus.VOID)])  # idempotent no-op
    assert store.load_shadow_signals()[0].status is ShadowStatus.PENDING_FILL
    # A failing commit (DB-level one-position-per-symbol) rolls the shadow write back too.
    pos = PositionRecord(
        symbol="XAUUSD", direction=1, lots=Decimal("0.02"), entry_price=Decimal("4000"),
        broker_hard_sl=Decimal("3990"), broker_hard_tp=Decimal("4025"),
        vertical_exit_utc=t0 + DAY, risk_amount=Decimal("20"), commission_amount=Decimal("0.14"),
        usd_beta=-1, entry_time_utc=t0, signal_time_utc=t0 - H1_DELTA, meta_prob_eq=0.7,
        p_win=0.4, pred_er=0.4, risk_pct=0.2)
    t1, t2 = t0 + H1_DELTA, t0 + 2 * H1_DELTA
    resolved = replace(pending, status=ShadowStatus.RESOLVED, net_r=1.5, label_y=1,
                       exit_bar_utc=t1, exit_reason="TP")
    assert commit(t1, [resolved], opened=[pos])
    second = replace(pos, entry_time_utc=t2)
    other = tracker.register(t2 - H1_DELTA, -1, 4.0, features=None, champion_model_id=None,
                             champion_meta_prob_eq=None, champion_p_win=None)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        commit(t2, [other], opened=[second])
    assert store.count("shadow_signals") == 1  # `other` rolled back with the failed bar
    # RESOLVED is final: a later upsert can never rewrite the label.
    assert commit(t0 + 3 * H1_DELTA, [replace(pending, status=ShadowStatus.OPEN, net_r=-1.0)])
    final = store.load_shadow_signals()[0]
    assert final.status is ShadowStatus.RESOLVED and final.net_r == 1.5 and final.label_y == 1


def test_shadow_crash_restart_equals_single_run(gold: pd.DataFrame, eur: pd.DataFrame,
                                                tmp_path: Path) -> None:
    one = _store(tmp_path / "one.sqlite")
    PaperBroker(one, ConstPredictor(0.80), _guard(tmp_path)).process_bars(
        gold, eur, start_utc=START)
    two = _store(tmp_path / "two.sqlite")
    PaperBroker(two, ConstPredictor(0.80), _guard(tmp_path)).process_bars(
        gold, eur, start_utc=START, through_utc=pd.Timestamp(gold.index[1777]))
    two.close()  # crash with shadow trades OPEN / PENDING
    two = SQLiteStateStore(tmp_path / "two.sqlite")
    PaperBroker(two, ConstPredictor(0.80), _guard(tmp_path)).process_bars(
        gold, eur, start_utc=START)
    assert two.load_shadow_signals() == one.load_shadow_signals()
    assert two.trade_history() == one.trade_history()


# --------------------------------------------------------------------------------------------
# 2. Challenger split: zero leakage
# --------------------------------------------------------------------------------------------
def test_challenger_split_has_zero_leakage(shadow_db: Path, gold5: pd.DataFrame,
                                           eur5: pd.DataFrame, artifacts: dict[str, Path],
                                           tmp_path: Path) -> None:
    store = _db_copy(shadow_db, tmp_path)
    cfg = PromotionConfig(eval_days=60, min_eval_signals=5, min_challenger_trades=1)
    res = run_challenger_cycle(store, gold5, eur5, as_of_utc=CYCLE_AS_OF,
                               challenger_root=tmp_path / "ch", config=cfg, dry_run=True)
    eval_start = CYCLE_AS_OF - pd.Timedelta(days=60)
    assert res.eval_start_utc == eval_start
    # train_pool: every label exits strictly before eval_start - 24h (purge + embargo)
    assert res.train_last_exit_utc is not None and res.train_last_exit_utc < eval_start - DAY
    pool = build_training_set(gold5[gold5.index < eval_start], eur5[eur5.index < eval_start],
                              eval_start)
    assert len(pool) == res.train_pool_size > 20
    assert pd.DatetimeIndex(pool["exit_time"]).max() < eval_start - DAY
    # eval window: resolved shadow labels in [eval_start, as_of), known by as_of
    window = eval_window_frame(store, eval_start, CYCLE_AS_OF)
    assert len(window) == res.n_eval_window >= 5
    assert (window["signal_time"] >= eval_start).all()
    assert (window["exit_time"] + H1_DELTA <= CYCLE_AS_OF).all()
    assert res.eval_artifact_dir is not None
    proxy = load_artifact(res.eval_artifact_dir)
    assert proxy.data_cutoff_utc == eval_start - DAY < window["signal_time"].min()
    champ_a = load_artifact(artifacts["A"])
    assert res.champion_min_scored_signal_utc is not None
    assert res.champion_min_scored_signal_utc > champ_a.data_cutoff_utc
    assert store.count("promotion_audit_log") == 1  # dry run wrote nothing (only the init row)

    # A champion whose cutoff lies INSIDE the window is scored only on rows after it.
    ModelRegistry(store).promote_challenger(artifacts["C"], {}, now_utc=C_AS_OF)
    res2 = run_challenger_cycle(store, gold5, eur5, as_of_utc=CYCLE_AS_OF,
                                challenger_root=tmp_path / "ch2", config=cfg, dry_run=True)
    champ_c = load_artifact(artifacts["C"])
    assert eval_start < champ_c.data_cutoff_utc < CYCLE_AS_OF
    in_sample = int((window["signal_time"] <= champ_c.data_cutoff_utc).sum())
    assert in_sample > 0 and res2.n_scored == res2.n_eval_window - in_sample
    assert res2.champion_min_scored_signal_utc is not None
    assert res2.champion_min_scored_signal_utc > champ_c.data_cutoff_utc
    assert res2.champion.n_scored == res2.n_scored
    store.close()


# --------------------------------------------------------------------------------------------
# 3. Promotion gate
# --------------------------------------------------------------------------------------------
def _score(model_id: str, *, n_scored: int = 30, n_approved: int = 10, avg_r: float = 0.20,
           brier: float = 0.220, halt: float = 0.0) -> ModelScore:
    return ModelScore(model_id, "2022-01-01T00:00:00Z", n_scored, n_approved, avg_r, 0.45,
                      brier, halt, 4.0, 2.0)


def _fake_scores(monkeypatch: pytest.MonkeyPatch, champion_id: str,
                 champ: ModelScore, chal: ModelScore) -> None:
    def fake(art: ModelArtifact, frame: pd.DataFrame,
             cfg: PromotionConfig) -> tuple[pd.DataFrame, ModelScore]:
        s = champ if art.model_id == champion_id else chal
        preds = pd.DataFrame({"approved": np.ones(len(frame), dtype=bool)})
        return preds, replace(s, model_id=art.model_id, n_scored=len(frame))

    monkeypatch.setattr(challenger_mod, "score_model", fake)


@pytest.mark.parametrize(("chal_kw", "code"), [
    ({"brier": 0.240}, "BRIER_WORSE"),
    ({"avg_r": -0.10}, "NON_POSITIVE_AVG_R"),
    ({"avg_r": 0.10}, "AVG_R_BELOW_CHAMPION"),
    ({"n_approved": 0, "avg_r": 0.0}, "CHALLENGER_NO_SKILL_COLLAPSE"),
    ({"n_approved": 3}, "INSUFFICIENT_CHALLENGER_TRADES"),
    ({"halt": 2.5}, "MC_HALT_RISK"),
])
def test_promotion_gate_rejects_bad_challengers(
    shadow_db: Path, gold5: pd.DataFrame, eur5: pd.DataFrame, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, chal_kw: dict[str, Any], code: str,
) -> None:
    store = _db_copy(shadow_db, tmp_path)
    reg = ModelRegistry(store)
    champ = reg.champion()
    assert champ is not None
    _fake_scores(monkeypatch, champ.model_id, _score(champ.model_id),
                 _score("x", **chal_kw))
    cfg = PromotionConfig(eval_days=60, min_eval_signals=5, min_challenger_trades=5)
    res = run_challenger_cycle(store, gold5, eur5, as_of_utc=CYCLE_AS_OF,
                               challenger_root=tmp_path / "ch", config=cfg)
    assert res.decision == "REJECTED" and any(f.startswith(code) for f in res.failures)
    assert res.deploy_artifact_dir is None and not (tmp_path / "ch" / (
        f"cycle_{CYCLE_AS_OF:%Y%m%dT%H%M%SZ}") / "deploy").exists()
    after = reg.champion()
    assert after is not None and after.model_id == champ.model_id  # champion stays
    last = reg.audit_log(limit=1)[0]
    assert last.decision is PromotionDecision.REJECTED and code in last.reason
    diff = json.loads(last.metrics_diff_json or "{}")
    assert diff["failures"] == list(res.failures) and diff["champion"]["model_id"] == (
        champ.model_id)
    store.close()


def test_promotion_gate_rejects_undersampled_window(
    shadow_db: Path, gold5: pd.DataFrame, eur5: pd.DataFrame, tmp_path: Path,
) -> None:
    store = _db_copy(shadow_db, tmp_path)
    cfg = PromotionConfig(eval_days=60, min_eval_signals=10_000)
    res = run_challenger_cycle(store, gold5, eur5, as_of_utc=CYCLE_AS_OF,
                               challenger_root=tmp_path / "ch", config=cfg)
    assert res.decision == "REJECTED"
    assert res.failures[0].startswith("INSUFFICIENT_EVAL_SIGNALS")
    assert not res.gates["1_sample_sufficiency"]
    store.close()


def test_promotion_gate_promotes_passing_challenger_atomically(
    shadow_db: Path, gold5: pd.DataFrame, eur5: pd.DataFrame, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _db_copy(shadow_db, tmp_path)
    reg = ModelRegistry(store)
    old = reg.champion()
    assert old is not None
    with store.transaction() as c:  # a tripped drift shield must clear on promotion
        c.execute("UPDATE account_state SET shadow_only_mode = 1, shadow_only_reason = 'x'")
    epoch = store.load_account().shield_epoch
    _fake_scores(monkeypatch, old.model_id, _score(old.model_id),
                 _score("x", avg_r=0.35, brier=0.221, halt=0.4))
    cfg = PromotionConfig(eval_days=60, min_eval_signals=5)
    res = run_challenger_cycle(store, gold5, eur5, as_of_utc=CYCLE_AS_OF,
                               challenger_root=tmp_path / "ch", config=cfg,
                               now_utc=CYCLE_AS_OF)
    assert res.decision == "PROMOTED" and res.passed and all(res.gates.values())
    new = reg.champion()
    assert new is not None and res.promoted is not None
    assert new.model_id == res.candidate_model_id == "gold_pullback_lgbm_20221003T000000Z"
    assert new.previous_champion_id == old.model_id
    assert new.data_cutoff_utc == CYCLE_AS_OF - DAY > old.data_cutoff_utc
    prev = reg.get(old.model_id)
    assert prev is not None and prev.role is ModelRole.ARCHIVED
    assert [e.role for e in reg.entries()].count(ModelRole.CHAMPION) == 1
    deploy = load_artifact(new.artifact_dir)  # the promoted artifact verifies on disk
    assert str(deploy.manifest["sha256"]) == new.sha256
    assert pd.Timestamp(str(deploy.manifest["train_last_exit_utc"])) < CYCLE_AS_OF - DAY
    last = reg.audit_log(limit=1)[0]
    assert last.decision is PromotionDecision.PROMOTED
    assert last.challenger_model_id == new.model_id and last.champion_model_id == old.model_id
    assert json.loads(last.metrics_diff_json or "{}")["gates"]["4_mc_safety"] is True
    acct = store.load_account()
    assert acct.model_id == new.model_id and not acct.shadow_only_mode
    assert acct.shield_epoch == epoch + 1
    store.close()


def test_score_model_flags_collapse_and_mc_halt_risk(tmp_path: Path) -> None:
    feats = {"f": 1.0}
    n = 40
    frame = pd.DataFrame({
        "signal_time": pd.date_range("2026-01-05", periods=n, freq="7h", tz=UTC_),
        "entry_time": pd.date_range("2026-01-05 01:00", periods=n, freq="7h", tz=UTC_),
        "exit_time": pd.date_range("2026-01-05 05:00", periods=n, freq="7h", tz=UTC_),
        "net_r": [-1.0] * n, "mae_r": [-1.0] * n, "y": [0] * n, "features": [feats] * n,
    })

    class Stub:
        model_id = "stub"
        data_cutoff_utc = pd.Timestamp("2025-12-01T00:00:00Z")

        def __init__(self, meq: float) -> None:
            self.meq = meq

        def predict_meta_prob_eq(self, row: Mapping[str, float]) -> PredictionResult:
            return PredictionResult(0.3, 0.3, 2 * self.meq - 1, self.meq)

    cfg = PromotionConfig()
    # A calibrator collapsed to the base rate never clears the 0.62 floor: zero approvals.
    _, collapsed = score_model(cast(ModelArtifact, Stub(0.55)), frame, cfg)
    assert collapsed.n_approved == 0 and collapsed.avg_r == 0.0
    assert math.isnan(collapsed.mc_p_halt_pct)
    assert collapsed.brier == pytest.approx(0.09)
    # A model approving a long losing streak: the MAE-aware MC sees the 8 % halt.
    _, reckless = score_model(cast(ModelArtifact, Stub(0.80)), frame, cfg)
    assert reckless.n_approved == n and reckless.avg_r == -1.0
    assert reckless.mc_p_halt_pct > 1.0
    with pytest.raises(ValueError, match="tighten"):
        PromotionConfig(max_mc_halt_pct=2.0)
    with pytest.raises(ValueError, match="tighten"):
        PromotionConfig(brier_tolerance=0.01)
    with pytest.raises(ValueError, match="mc_sims"):
        PromotionConfig(mc_sims=100)


# --------------------------------------------------------------------------------------------
# 4. Registry: promotion / rollback integrity
# --------------------------------------------------------------------------------------------
def test_registry_rollback_restores_previous_champion_atomically(
    artifacts: dict[str, Path], gold5: pd.DataFrame, eur5: pd.DataFrame, tmp_path: Path
) -> None:
    store = _store(tmp_path / "r.sqlite")
    reg = ModelRegistry(store)
    a = reg.register_initial_champion(artifacts["A"], now_utc=A_AS_OF)
    with pytest.raises(RegistryError, match="CHAMPION_EXISTS"):
        reg.register_initial_champion(artifacts["B"])
    b = reg.promote_challenger(artifacts["B"], {"why": "test"}, now_utc=B_AS_OF)
    c = reg.promote_challenger(artifacts["C"], {"why": "test"}, now_utc=C_AS_OF)
    assert c.previous_champion_id == b.model_id and b.previous_champion_id == a.model_id
    with pytest.raises(RegistryError, match="DUPLICATE_MODEL_ID"):
        reg.promote_challenger(_copy_art(artifacts["B"], tmp_path / "old"), {})
    older_as_of = pd.Timestamp("2022-07-01T00:00:00Z")  # new id, but older than champion C
    older = train_and_save_artifact(
        gold5[gold5.index < older_as_of], eur5[eur5.index < older_as_of],
        as_of_utc=older_as_of, out_root=tmp_path / "older")
    with pytest.raises(RegistryError, match="NOT_FRESHER"):
        reg.promote_challenger(older, {})
    assert store.count("model_registry") == 3
    # the database itself refuses a second CHAMPION
    with pytest.raises(sqlite3.IntegrityError), store.transaction() as conn:
        conn.execute("UPDATE model_registry SET role = 'CHAMPION' WHERE model_id = ?",
                     (a.model_id,))
    restored = reg.rollback_to_previous_champion("TEST", now_utc=C_AS_OF + DAY)
    assert restored.model_id == b.model_id and restored.role is ModelRole.CHAMPION
    rolled = reg.get(c.model_id)
    assert rolled is not None and rolled.role is ModelRole.ROLLED_BACK
    assert store.load_account().model_id == b.model_id
    entry = reg.audit_log(limit=1)[0]
    assert entry.decision is PromotionDecision.ROLLBACK and entry.reason == "TEST"
    assert reg.rollback_to_previous_champion("TEST2").model_id == a.model_id
    with pytest.raises(RegistryError, match="NO_PREVIOUS_CHAMPION"):
        reg.rollback_to_previous_champion("TEST3")
    roles = {e.model_id: e.role for e in reg.entries()}
    assert roles == {a.model_id: ModelRole.CHAMPION, b.model_id: ModelRole.ROLLED_BACK,
                     c.model_id: ModelRole.ROLLED_BACK}
    store.close()


@pytest.mark.parametrize("attack", ["append_byte", "swap_valid_artifact", "delete"])
def test_registry_rollback_fails_closed_on_tampered_previous(
    artifacts: dict[str, Path], tmp_path: Path, attack: str
) -> None:
    a_dir = _copy_art(artifacts["A"], tmp_path / "a")
    store = _store(tmp_path / "r.sqlite")
    reg = ModelRegistry(store)
    reg.register_initial_champion(a_dir, now_utc=A_AS_OF)
    b = reg.promote_challenger(artifacts["B"], {}, now_utc=B_AS_OF)
    if attack == "append_byte":
        with (a_dir / "model.joblib").open("ab") as fh:
            fh.write(b"\x00")
    elif attack == "swap_valid_artifact":  # a self-consistent but different artifact
        for f in ("model.joblib", "manifest.json"):
            shutil.copy(artifacts["C"] / f, a_dir / f)
    else:
        shutil.rmtree(a_dir)
    snapshot = [(e.model_id, e.role) for e in reg.entries()]
    audit_n = store.count("promotion_audit_log")
    with pytest.raises(RegistryError, match="ARTIFACT"):
        reg.rollback_to_previous_champion("TAMPER")
    assert [(e.model_id, e.role) for e in reg.entries()] == snapshot  # nothing changed
    assert store.count("promotion_audit_log") == audit_n
    champ = reg.champion()
    assert champ is not None and champ.model_id == b.model_id
    assert store.load_account().model_id == b.model_id
    store.close()


def test_registry_promotion_verifies_challenger_before_lock(
    artifacts: dict[str, Path], tmp_path: Path
) -> None:
    store = _store(tmp_path / "r.sqlite")
    reg = ModelRegistry(store)
    reg.register_initial_champion(artifacts["A"])
    bad = _copy_art(artifacts["B"], tmp_path / "bad")
    with (bad / "model.joblib").open("ab") as fh:
        fh.write(b"\x00")
    with pytest.raises(RegistryError, match="ARTIFACT_INTEGRITY"):
        reg.promote_challenger(bad, {})
    champ = reg.champion()
    assert champ is not None and champ.model_id == load_artifact(artifacts["A"]).model_id
    assert store.count("model_registry") == 1
    with pytest.raises(RegistryError, match=r"DUPLICATE_MODEL_ID|NOT_FRESHER"):
        reg.promote_challenger(artifacts["A"], {})
    store.close()


# --------------------------------------------------------------------------------------------
# 5. Drift auto-shield (shadow_only_mode)
# --------------------------------------------------------------------------------------------
def test_drift_shield_engages_blocks_entries_and_keeps_managing(
    gold: pd.DataFrame, eur: pd.DataFrame, artifacts: dict[str, Path], tmp_path: Path
) -> None:
    store = _store(tmp_path / "d.sqlite")
    reg = ModelRegistry(store)
    reg.register_initial_champion(artifacts["A"])
    broker = PaperBroker(store, ConstPredictor(0.80), _guard(tmp_path), drift_auto_shield=True)
    cut = pd.Timestamp(gold.index[2300])
    rep = broker.process_bars(gold, eur, start_utc=START, through_utc=cut)
    acct = store.load_account()
    assert acct.shadow_only_mode and acct.shadow_only_reason
    assert rep.drift_trips == 1
    trip = [e for e in rep.events if e.kind == "DRIFT_SHADOW_ONLY"]
    assert len(trip) == 1 and "DRIFT_SHADOW_ONLY" in trip[0].text
    trip_bar = trip[0].bar_utc
    # Until the trip the paper book is exactly the certified engine's.
    ref = _engine_trades(gold, START, 0.80)
    hist = pd.DataFrame(store.trade_history())
    before = ref[ref["entry_time"] <= trip_bar]
    assert list(hist["entry_time_utc"])[: len(before)] == [
        f"{t:%Y-%m-%dT%H:%M:%SZ}" for t in before["entry_time"]]
    audit = store.audit_rows()
    after = [r for r in audit if pd.Timestamp(r["bar_utc"]) > trip_bar]
    assert not [r for r in after if r["decision"] == "APPROVED"]
    guarded = [r for r in after if r["decision"] == "SHADOW_ONLY_DRIFT_GUARD"]
    assert guarded and rep.decisions["SHADOW_ONLY_DRIFT_GUARD"] == len(guarded)
    # Shadow logging and resolution continue while shielded.
    shielded = [s for s in store.load_shadow_signals() if s.signal_bar_utc > trip_bar]
    assert shielded and all(not s.was_executed for s in shielded)
    assert any(s.status is ShadowStatus.RESOLVED for s in shielded)
    # The latch survives a restart and a later bar never clears it by itself.
    store.close()
    store = SQLiteStateStore(tmp_path / "d.sqlite")
    broker = PaperBroker(store, ConstPredictor(0.80), _guard(tmp_path), drift_auto_shield=True)
    mid = pd.Timestamp(gold.index[2500])
    broker.process_bars(gold, eur, start_utc=START, through_utc=mid)
    assert store.load_account().shadow_only_mode
    # A promoted Challenger clears the shield; entries resume on the next candidate.
    reg = ModelRegistry(store)
    reg.promote_challenger(artifacts["B"], {}, now_utc=mid)
    acct = store.load_account()
    assert not acct.shadow_only_mode and acct.shield_peak_equity == acct.last_close_equity
    assert acct.drift_baseline_trade_id == store.count("trade_history")
    rep2 = broker.process_bars(gold, eur, start_utc=START)
    later = [r for r in store.audit_rows() if pd.Timestamp(r["bar_utc"]) > mid
             and r["signal"] != 0 and r["decision"] not in ("NO_CONTIGUOUS_NEXT_BAR",)]
    assert later and later[0]["decision"] != "SHADOW_ONLY_DRIFT_GUARD"
    assert rep2.bars_processed > 0
    store.close()


def test_shadow_only_mode_still_manages_open_trade_exits(gold: pd.DataFrame, eur: pd.DataFrame,
                                                         tmp_path: Path) -> None:
    ref = _engine_trades(gold, START, 0.80)
    held = ref[ref["exit_time"] - ref["entry_time"] >= pd.Timedelta(hours=4)].iloc[0]
    store = _store(tmp_path / "x.sqlite")
    broker = PaperBroker(store, ConstPredictor(0.80), _guard(tmp_path))
    broker.process_bars(gold, eur, start_utc=START, through_utc=held["entry_time"])
    assert len(store.load_open_positions()) == 1
    with store.transaction() as c:  # shield latched while the trade is open
        c.execute("UPDATE account_state SET shadow_only_mode = 1, shadow_only_reason = 't'")
    broker.process_bars(gold, eur, start_utc=START, through_utc=held["exit_time"])
    hist = store.trade_history()
    last = hist[-1]
    assert last["exit_time_utc"] == f"{held['exit_time']:%Y-%m-%dT%H:%M:%SZ}"
    assert last["exit_reason"] == held["exit_reason"]
    assert last["net_r"] == held["r_multiple"]  # exits exactly as the engine
    assert store.count("open_positions") == 0


def test_drift_rule_and_stale_epoch_cannot_retrip(tmp_path: Path) -> None:
    assert evaluate_drift([-0.5] * 10, 0.0).tripped
    assert not evaluate_drift([-0.5] * 9, 0.0).tripped  # needs a full 10-trade window
    assert not evaluate_drift([-0.30] * 10, 4.9).tripped
    assert evaluate_drift([], 5.01).tripped
    store = _store(tmp_path / "e.sqlite")
    stale = store.load_account()
    store.reset_drift_shield()  # e.g. a promotion between evaluation and commit
    bar = pd.Timestamp("2026-12-01T10:00:00Z")
    state = replace(stale, last_processed_bar_utc=bar, shadow_only_mode=True,
                    shadow_only_reason="stale")
    audit = AuditRecord(bar, "XAUUSD", None, 0, "NO_SIGNAL", "-", None, None, None, None, None,
                        Decimal("10000"), 0.0)
    assert store.commit_bar(account=state, opened=[], closed=[], audit=audit)
    acct = store.load_account()
    assert not acct.shadow_only_mode and acct.shield_epoch == stale.shield_epoch + 1
    fresh = replace(acct, last_processed_bar_utc=bar + H1_DELTA, shadow_only_mode=True,
                    shadow_only_reason="fresh")
    store.commit_bar(account=fresh, opened=[], closed=[],
                     audit=replace(audit, bar_utc=bar + H1_DELTA))
    acct = store.load_account()
    assert acct.shadow_only_mode and acct.shadow_only_reason == "fresh"
    store.close()


def test_resume_clears_shadow_only_but_never_halt_or_kill(tmp_path: Path) -> None:
    store = _store(tmp_path / "t.sqlite")
    ctl = CommandController(store, "12345")

    def latch() -> None:
        with store.transaction() as c:
            c.execute("UPDATE account_state SET shadow_only_mode = 1, shadow_only_reason = 'd'")

    latch()
    assert ctl.handle("/resume", chat_id=777, chat_type="private", from_id=777) is None
    assert store.load_account().shadow_only_mode  # unauthorised: nothing changes
    reply = ctl.handle("/resume", chat_id=12345, chat_type="private", from_id=12345) or ""
    assert "drift shield cleared" in reply and not store.load_account().shadow_only_mode
    latch()
    store.activate_kill_switch(datetime(2026, 12, 1, tzinfo=UTC))
    reply = ctl.handle("/resume", chat_id=12345, chat_type="private", from_id=12345) or ""
    a = store.load_account()
    assert "BLOCKED" in reply and a.shadow_only_mode and a.kill_switch_active
    store.close()


# --------------------------------------------------------------------------------------------
# 6. Telegram /model and /rollback
# --------------------------------------------------------------------------------------------
def _registry_store(tmp_path: Path, artifacts: dict[str, Path]) -> SQLiteStateStore:
    store = _store(tmp_path / "tg.sqlite")
    reg = ModelRegistry(store)
    reg.register_initial_champion(artifacts["A"], now_utc=A_AS_OF)
    reg.promote_challenger(artifacts["B"], {"gates": "ok"}, now_utc=B_AS_OF)
    return store


def test_telegram_model_command_reports_champion(artifacts: dict[str, Path],
                                                 tmp_path: Path) -> None:
    store = _registry_store(tmp_path, artifacts)
    ctl = CommandController(store, "12345")
    assert ctl.handle("/model", chat_id=12345, chat_type="group", from_id=12345) is None
    assert ctl.handle("/model", chat_id=12345, chat_type="private", from_id=99) is None
    reply = ctl.handle("/model", chat_id=12345, chat_type="private", from_id=12345) or ""
    b = load_artifact(artifacts["B"])
    assert b.model_id in reply and "2022-06-14 00:00Z" in reply
    assert str(b.manifest["sha256"])[:12] in reply
    assert "shadow_only_mode: OFF" in reply and "resolved shadow signals: 0" in reply
    assert "last promotion audit: PROMOTED" in reply
    store.close()


def test_telegram_rollback_is_private_atomic_and_never_clears_halt_or_kill(
    artifacts: dict[str, Path], tmp_path: Path
) -> None:
    store = _registry_store(tmp_path, artifacts)
    a_id, b_id = load_artifact(artifacts["A"]).model_id, load_artifact(artifacts["B"]).model_id
    with store.transaction() as c:
        c.execute("UPDATE account_state SET halt_latched = 1")
    store.activate_kill_switch(datetime(2026, 12, 1, tzinfo=UTC))
    updates = [
        {"update_id": 50, "message": {"chat": {"id": 12345, "type": "group"},
                                      "from": {"id": 12345}, "text": "/rollback"}},
        {"update_id": 51, "message": {"chat": {"id": 12345, "type": "private"},
                                      "from": {"id": 4242}, "text": "/rollback"}},
        {"update_id": 52, "message": {"chat": {"id": 12345, "type": "private"},
                                      "from": {"id": 12345}, "text": "/rollback"}},
    ]
    sent: list[str] = []

    def transport(url: str, fields: Mapping[str, str], timeout: float) -> Mapping[str, Any]:
        if url.endswith("getUpdates"):  # re-delivers the batch until acked
            return {"ok": True, "result": updates}
        sent.append(fields["text"])
        return {"ok": True}

    class CrashAfterApply(CommandController):
        def handle(self, text: str, **kw: Any) -> str | None:
            out = CommandController.handle(self, text, **kw)
            if out is not None:
                raise RuntimeError("power loss between apply and ack")
            return out

    bot = TelegramNotifier("T", "12345", transport=transport)
    reg = ModelRegistry(store)
    with pytest.raises(RuntimeError, match="power loss"):
        bot.poll_commands(CrashAfterApply(store, "12345"), store)
    champ = reg.champion()
    assert champ is not None and champ.model_id == b_id  # the rollback rolled back too
    assert store.last_telegram_update_id() == 51  # only the ignored updates were acked
    assert bot.poll_commands(CommandController(store, "12345"), store) == 1
    champ = reg.champion()
    assert champ is not None and champ.model_id == a_id
    assert sent and "ROLLBACK DONE" in sent[-1] and a_id in sent[-1]
    a = store.load_account()
    assert a.halt_latched and a.kill_switch_active and a.model_id == a_id
    assert store.last_telegram_update_id() == 52
    audit_n = store.count("promotion_audit_log")
    assert bot.poll_commands(CommandController(store, "12345"), store) == 0  # no replay
    assert store.count("promotion_audit_log") == audit_n
    # No predecessor left: refused, nothing changed, the offset still advances atomically.
    updates[:] = [{"update_id": 53, "message": {"chat": {"id": 12345, "type": "private"},
                                                "from": {"id": 12345}, "text": "/rollback"}}]
    assert bot.poll_commands(CommandController(store, "12345"), store) == 1
    assert "ROLLBACK REFUSED" in sent[-1] and "NO_PREVIOUS_CHAMPION" in sent[-1]
    champ = reg.champion()
    assert champ is not None and champ.model_id == a_id
    assert store.last_telegram_update_id() == 53
    assert store.count("promotion_audit_log") == audit_n
    a = store.load_account()
    assert a.halt_latched and a.kill_switch_active
    store.close()


def test_account_state_migration_adds_stage5_columns(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE account_state (id INTEGER PRIMARY KEY CHECK (id = 1),
          account_mode TEXT NOT NULL, initial_equity TEXT NOT NULL, equity TEXT NOT NULL,
          peak_equity TEXT NOT NULL, daily_start_equity TEXT NOT NULL,
          last_close_equity TEXT NOT NULL, last_utc_date TEXT,
          consecutive_losses INTEGER NOT NULL DEFAULT 0, pause_until_utc_date TEXT,
          halt_latched INTEGER NOT NULL DEFAULT 0, manual_paused INTEGER NOT NULL DEFAULT 0,
          kill_switch_active INTEGER NOT NULL DEFAULT 0, last_processed_bar_utc TEXT,
          model_id TEXT, schema_version INTEGER NOT NULL);
        INSERT INTO account_state (id, account_mode, initial_equity, equity, peak_equity,
          daily_start_equity, last_close_equity, schema_version)
          VALUES (1, 'STANDARD', '10000', '10000', '10000.0', '10000.0', '10000.0', 1);
    """)
    conn.close()
    store = SQLiteStateStore(path)  # Stage 4 database opened by Stage 5 code
    a = store.load_account()
    assert isinstance(a, AccountState) and not a.shadow_only_mode and a.shield_epoch == 0
    assert a.shield_peak_equity is None and store.count("shadow_signals") == 0
    store.close()
