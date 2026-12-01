"""Stage 5 / 5.1: scheduled Challenger retrainer + hard 4-gate automated promotion contract.

:func:`run_challenger_cycle` is designed to run on a fixed cadence (default every 90 days) or
when the drift shield trips. It never changes the frozen recipe: a Challenger is exactly
:func:`~src.ml.model_store.train_and_save_artifact` (``LGBM_REG`` + forward-only monotone Platt
+ payoff stats) - only the data window moves.

Strict anti-leakage split (``eval_start = as_of - eval_days``, default 60 days):

1. ``train_pool`` - isolated engine labels (bit-identical to the shadow labels, see
   :mod:`src.execution.shadow_tracker`) with ``exit_time < eval_start - 24h`` (full exit purge
   + 24 h embargo), recomputed from complete-hour H1 bars ``< eval_start``. The Challenger is
   trained ONCE on this pool and never sees the evaluation window.
2. ``eval_window`` - the RESOLVED counterfactual ``shadow_signals`` with
   ``eval_start <= signal_bar < as_of`` whose exit bar had closed by ``as_of``.

``NO_NEW_TRAINING_DATA`` (checked before any training): the Challenger's cutoff
``eval_start - 24h`` must be strictly later than the Champion's ``data_cutoff_utc``; otherwise
the Challenger would be trained on the Champion's own window and could promote on a tie.

**Exactly the evaluated artifact is promoted.** There is no second, unvalidated refit: the
artifact that passed all four gates on ``eval_window`` (bound by its SHA-256) is the one the
registry promotes, and only if the Champion it was compared against is still the Champion.

Scoring: a row counts only if its logged feature vector is complete and finite AND both the
Champion and the Challenger produced a valid (non fail-closed) prediction for it; the Champion
is additionally never scored on a row at or before its own ``data_cutoff_utc``. Both models are
compared on exactly that intersection. "Approved" means ``meta_prob_eq >=
RiskConfig.meta_prob_floor`` (0.62, the firewall floor); outcomes are the reference unit's
``net_r`` / ``mae_r``.

Hard 4-gate contract (:class:`PromotionConfig`, may only be tightened):

1. Sample sufficiency - ``>= 20`` scored rows and ``>= 5`` Challenger approvals (hard floors);
   zero approvals = ``CHALLENGER_NO_SKILL_COLLAPSE``.
2. Integrity & freshness - the Challenger artifact passes ``load_artifact`` (single-read
   SHA-256 before unpickling) and its ``data_cutoff_utc`` is strictly later than the Champion's.
3. Calibration & expectancy - Challenger Brier ``<= champion + 0.005`` and approved-trade
   ``AvgR >= champion AvgR`` with ``AvgR > 0`` (a Champion with no approvals has AvgR 0).
4. Safety - 5,000-path MAE-aware block bootstrap (block 3, seed 42) on the Challenger's
   approved eval trades: ``P(8 % halt) <= 1.0 %``.

A dry run trains inside a :class:`tempfile.TemporaryDirectory` (removed before returning) and
writes nothing to SQLite; with an empty registry it may compare against an in-memory, verified
``baseline_champion``.
"""

from __future__ import annotations

import contextlib
import json
import math
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.execution.shadow_tracker import json_to_features
from src.execution.state import ShadowStatus, SQLiteStateStore, iso_utc
from src.ml.meta_labeler import EMBARGO
from src.ml.model_store import (
    STRATEGY,
    TRAIN_START,
    ModelArtifact,
    load_h1_until,
    train_and_save_artifact,
)
from src.ml.monte_carlo import run_monte_carlo
from src.ml.registry import (
    ModelRegistry,
    RegistryEntry,
    RegistryError,
    StaleChampionError,
    verify_artifact,
)
from src.risk.firewall import AccountMode, RiskConfig
from src.strategy.base import H1_DELTA

__all__ = [
    "DEFAULT_EVAL_DAYS",
    "HARD_MIN_CHALLENGER_TRADES",
    "HARD_MIN_EVAL_SIGNALS",
    "CycleResult",
    "ModelScore",
    "PromotionConfig",
    "eval_window_frame",
    "format_scorecard",
    "load_training_bars",
    "metrics_json",
    "predict_rows",
    "run_challenger_cycle",
    "score_model",
]

#: The hard contract values; a PromotionConfig may only be configured stricter.
HARD_MAX_BRIER_TOLERANCE: Final[float] = 0.005
HARD_MAX_MC_HALT_PCT: Final[float] = 1.0
HARD_MIN_EVAL_SIGNALS: Final[int] = 20
HARD_MIN_CHALLENGER_TRADES: Final[int] = 5
MIN_MC_SIMS: Final[int] = 5000
DEFAULT_EVAL_DAYS: Final[int] = 60

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class PromotionConfig:
    eval_days: int = DEFAULT_EVAL_DAYS
    min_eval_signals: int = HARD_MIN_EVAL_SIGNALS
    min_challenger_trades: int = HARD_MIN_CHALLENGER_TRADES
    brier_tolerance: float = HARD_MAX_BRIER_TOLERANCE
    max_mc_halt_pct: float = HARD_MAX_MC_HALT_PCT
    mc_sims: int = MIN_MC_SIMS
    mc_block: int = 3
    mc_seed: int = 42

    def __post_init__(self) -> None:
        if self.eval_days < 1:
            raise ValueError("eval_days must be >= 1")
        if self.min_eval_signals < HARD_MIN_EVAL_SIGNALS:
            raise ValueError(f"min_eval_signals may only tighten (>= {HARD_MIN_EVAL_SIGNALS})")
        if self.min_challenger_trades < HARD_MIN_CHALLENGER_TRADES:
            raise ValueError(
                f"min_challenger_trades may only tighten (>= {HARD_MIN_CHALLENGER_TRADES})")
        if not 0.0 <= self.brier_tolerance <= HARD_MAX_BRIER_TOLERANCE:
            raise ValueError(f"brier_tolerance may only tighten (<= {HARD_MAX_BRIER_TOLERANCE})")
        if not 0.0 <= self.max_mc_halt_pct <= HARD_MAX_MC_HALT_PCT:
            raise ValueError(f"max_mc_halt_pct may only tighten (<= {HARD_MAX_MC_HALT_PCT}%)")
        if self.mc_sims < MIN_MC_SIMS or self.mc_block < 1:
            raise ValueError(f"mc_sims must be >= {MIN_MC_SIMS} and mc_block >= 1")


@dataclass(frozen=True, slots=True)
class ModelScore:
    model_id: str
    data_cutoff_utc: str
    n_scored: int
    n_approved: int
    avg_r: float  # mean net_r of approved trades (0.0 if none)
    win_rate: float
    brier: float  # mean (p_win - y)^2 over the scored rows
    mc_p_halt_pct: float  # nan if no approved trade
    mc_p95_max_dd_pct: float
    mc_median_return_pct: float

    def as_dict(self) -> dict[str, Any]:
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in asdict(self).items()}


@dataclass(frozen=True, slots=True)
class CycleResult:
    as_of_utc: pd.Timestamp
    eval_start_utc: pd.Timestamp
    n_eval_window: int  # resolved shadow labels in the window (incl. unusable rows)
    n_valid_features: int  # ... with a complete, finite feature vector
    n_scored: int  # ... ALSO validly scored by BOTH models (the gate-1 count)
    train_pool_size: int
    train_last_exit_utc: pd.Timestamp | None
    champion: ModelScore
    challenger: ModelScore | None
    gates: dict[str, bool]
    failures: tuple[str, ...]
    decision: str  # PROMOTED | REJECTED | ABORTED_STALE_CHAMPION | DRY_RUN_PASS | DRY_RUN_REJECT
    reason: str
    candidate_model_id: str
    eval_model_id: str | None
    eval_artifact_dir: Path | None  # None for a dry run (temp dir already removed)
    eval_sha256: str | None
    eval_data_cutoff_utc: pd.Timestamp | None
    promoted: RegistryEntry | None
    dry_run: bool
    champion_min_scored_signal_utc: pd.Timestamp | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.failures

    def metrics_diff(self) -> dict[str, Any]:
        ch = self.challenger
        return {
            "as_of_utc": iso_utc(self.as_of_utc),
            "eval_start_utc": iso_utc(self.eval_start_utc),
            "n_eval_window": self.n_eval_window,
            "n_valid_features": self.n_valid_features,
            "n_scored": self.n_scored,
            "train_pool_size": self.train_pool_size,
            "train_last_exit_utc": (None if self.train_last_exit_utc is None
                                    else iso_utc(self.train_last_exit_utc)),
            "eval_model_id": self.eval_model_id,
            "eval_sha256": self.eval_sha256,
            "candidate_model_id": self.candidate_model_id,
            "champion": self.champion.as_dict(),
            "challenger": None if ch is None else ch.as_dict(),
            "delta": None if ch is None else {
                "avg_r": _delta(ch.avg_r, self.champion.avg_r),
                "brier": _delta(ch.brier, self.champion.brier),
                "mc_p_halt_pct": _delta(ch.mc_p_halt_pct, self.champion.mc_p_halt_pct),
            },
            "gates": dict(self.gates),
            "failures": list(self.failures),
        }


def _delta(a: float, b: float) -> float | None:
    d = a - b
    return d if math.isfinite(d) else None


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def load_training_bars(raw_dir: Path, as_of_utc: pd.Timestamp,
                       partner: str = "EURUSD") -> tuple[pd.DataFrame, pd.DataFrame]:
    """XAUUSD + partner COMPLETE-hour H1 bars ``< as_of`` (the live feed's 4-of-4 rule)."""
    as_of = pd.Timestamp(as_of_utc)
    return load_h1_until("XAUUSD", as_of, raw_dir), load_h1_until(partner, as_of, raw_dir)


def eval_window_frame(
    store: SQLiteStateStore, eval_start_utc: pd.Timestamp, as_of_utc: pd.Timestamp
) -> pd.DataFrame:
    """RESOLVED, labelled shadow rows with ``eval_start <= signal < as_of``, known by ``as_of``.

    A row is known once its exit bar has closed: ``exit_bar_utc + 1h <= as_of``.
    """
    rows: list[dict[str, Any]] = []
    for s in store.load_shadow_signals((ShadowStatus.RESOLVED,)):
        if s.label_y is None or s.net_r is None or s.exit_bar_utc is None:
            continue
        if not eval_start_utc <= s.signal_bar_utc < as_of_utc:
            continue
        if s.exit_bar_utc + H1_DELTA > as_of_utc:
            continue
        rows.append({
            "signal_time": s.signal_bar_utc,
            "entry_time": s.entry_bar_utc,
            "exit_time": s.exit_bar_utc,
            "net_r": float(s.net_r),
            "mae_r": float(s.mae_r),
            "y": int(s.label_y),
            "features": json_to_features(s.features_json),
        })
    frame = pd.DataFrame(rows, columns=["signal_time", "entry_time", "exit_time", "net_r",
                                        "mae_r", "y", "features"])
    return frame.sort_values("signal_time").reset_index(drop=True)


def _valid_features(frame: pd.DataFrame, columns: tuple[str, ...]) -> BoolArray:
    """Rows whose logged feature vector has every model column, all finite."""
    out = np.zeros(len(frame), dtype=bool)
    for k, feats in enumerate(frame["features"]):
        if isinstance(feats, dict):
            out[k] = all(c in feats and math.isfinite(float(feats[c])) for c in columns)
    return out


def _floor() -> float:
    return float(RiskConfig.for_account_mode(AccountMode.STANDARD).meta_prob_floor)


def predict_rows(art: ModelArtifact,
                 frame: pd.DataFrame) -> tuple[FloatArray, FloatArray, BoolArray]:
    """``(p_win, meta_prob_eq, ok)``; ``ok`` False where the prediction failed closed."""
    p_win = np.full(len(frame), np.nan)
    meq = np.zeros(len(frame))
    ok = np.zeros(len(frame), dtype=bool)
    for k, feats in enumerate(frame["features"]):
        if not isinstance(feats, dict):
            continue
        res = art.predict_meta_prob_eq(feats)
        if res.ok and math.isfinite(res.p_win):
            p_win[k], meq[k], ok[k] = res.p_win, res.meta_prob_eq, True
    return p_win, meq, ok


def score_model(
    art: ModelArtifact, frame: pd.DataFrame, cfg: PromotionConfig
) -> tuple[pd.DataFrame, ModelScore]:
    """Gate metrics on ``frame`` (the caller passes the both-models-scored intersection)."""
    p_win, meq, ok = predict_rows(art, frame)
    approved = ok & (meq >= _floor())
    preds = frame[["signal_time", "net_r", "mae_r", "y"]].copy()
    preds["p_win"] = p_win
    preds["meta_prob_eq"] = meq
    preds["approved"] = approved
    y = frame["y"].to_numpy(dtype=np.float64)
    brier = float(np.mean((p_win[ok] - y[ok]) ** 2)) if ok.any() else math.nan
    r = frame["net_r"].to_numpy(dtype=np.float64)[approved]
    mae = frame["mae_r"].to_numpy(dtype=np.float64)[approved]
    if len(r):
        mc = run_monte_carlo(r, mae_r=mae, n_sims=cfg.mc_sims, block_size=cfg.mc_block,
                             seed=cfg.mc_seed)
        p_halt, p95, med = mc.p_halt, mc.p95_max_dd_pct, mc.median_return_pct
    else:
        p_halt = p95 = med = math.nan
    score = ModelScore(
        model_id=art.model_id,
        data_cutoff_utc=iso_utc(art.data_cutoff_utc),
        n_scored=int(ok.sum()),
        n_approved=int(approved.sum()),
        avg_r=float(r.mean()) if len(r) else 0.0,
        win_rate=float((r > 0).mean()) if len(r) else math.nan,
        brier=brier,
        mc_p_halt_pct=p_halt,
        mc_p95_max_dd_pct=p95,
        mc_median_return_pct=med,
    )
    return preds, score


# --------------------------------------------------------------------------------------------
# The cycle
# --------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _artifact_root(challenger_root: Path, as_of: pd.Timestamp, dry_run: bool) -> Iterator[Path]:
    if dry_run:  # zero side effects: removed (with every file in it) before returning
        with tempfile.TemporaryDirectory(prefix="aura-challenger-dryrun-") as tmp:
            yield Path(tmp)
    else:
        yield Path(challenger_root) / f"cycle_{as_of:%Y%m%dT%H%M%SZ}"


def run_challenger_cycle(
    store: SQLiteStateStore,
    gold_h1: pd.DataFrame,
    partner_h1: pd.DataFrame,
    *,
    as_of_utc: pd.Timestamp,
    challenger_root: Path,
    config: PromotionConfig | None = None,
    dry_run: bool = False,
    now_utc: datetime | pd.Timestamp | None = None,
    train_start: pd.Timestamp = TRAIN_START,
    baseline_champion: ModelArtifact | None = None,
) -> CycleResult:
    """One Champion-vs-Challenger evaluation; promotes the evaluated artifact if all gates pass.

    ``gold_h1`` / ``partner_h1`` must be complete-hour H1 bars (:func:`load_training_bars` or
    the live :class:`~src.execution.feeds.DukascopyFeed`).
    """
    cfg = config or PromotionConfig()
    as_of = pd.Timestamp(as_of_utc)
    if as_of.tzinfo is None:
        raise ValueError("as_of_utc must be timezone-aware")
    as_of = as_of.tz_convert("UTC")
    stamp = now_utc if now_utc is not None else as_of
    registry = ModelRegistry(store)
    if registry.champion() is not None:
        champion = registry.load_champion_artifact()  # trusted-digest verified (raises)
    elif dry_run and baseline_champion is not None:
        champion = baseline_champion  # read-only, in-memory baseline (nothing registered)
    else:
        raise RegistryError("NO_CHAMPION: register an initial champion before a cycle")
    eval_start = as_of - pd.Timedelta(days=cfg.eval_days)
    challenger_cutoff = eval_start - EMBARGO
    candidate_id = f"{STRATEGY}_lgbm_{eval_start:%Y%m%dT%H%M%SZ}"

    # Point-in-time inputs: nothing at or after as_of is ever visible.
    gold = gold_h1[gold_h1.index < as_of]
    partner = partner_h1[partner_h1.index < as_of]
    window = eval_window_frame(store, eval_start, as_of)
    after_cutoff = window[window["signal_time"] > champion.data_cutoff_utc]
    valid = after_cutoff[_valid_features(after_cutoff, champion.feature_columns)]
    valid = valid.reset_index(drop=True)

    gates = {"1_sample_sufficiency": False, "2_integrity_freshness": False,
             "3_calibration_expectancy": False, "4_mc_safety": False}
    nan_champ = ModelScore(champion.model_id, iso_utc(champion.data_cutoff_utc), 0, 0, 0.0,
                           math.nan, math.nan, math.nan, math.nan, math.nan)
    base: dict[str, Any] = dict(
        as_of_utc=as_of, eval_start_utc=eval_start, n_eval_window=len(window),
        n_valid_features=len(valid), dry_run=dry_run, candidate_model_id=candidate_id,
    )

    def reject(fails: list[str], *, scored: int, champ: ModelScore, ch: ModelScore | None,
               art: ModelArtifact | None, art_dir: Path | None, pool: int,
               last_exit: pd.Timestamp | None,
               min_sig: pd.Timestamp | None) -> CycleResult:
        reason = "; ".join(fails)
        res = CycleResult(
            n_scored=scored, train_pool_size=pool, train_last_exit_utc=last_exit,
            champion=champ, challenger=ch, gates=gates, failures=tuple(fails),
            decision="DRY_RUN_REJECT" if dry_run else "REJECTED", reason=reason,
            eval_model_id=None if art is None else art.model_id,
            eval_artifact_dir=None if dry_run else art_dir,
            eval_sha256=None if art is None else str(art.manifest["sha256"]),
            eval_data_cutoff_utc=None if art is None else art.data_cutoff_utc,
            promoted=None, champion_min_scored_signal_utc=min_sig, **base)
        if not dry_run:
            registry.record_rejection(candidate_id, reason, res.metrics_diff(), now_utc=stamp)
        return res

    # Fail closed BEFORE training: the Challenger must see data the Champion never saw.
    if not challenger_cutoff > champion.data_cutoff_utc:
        return reject(
            [f"NO_NEW_TRAINING_DATA(challenger cutoff {iso_utc(challenger_cutoff)} <= "
             f"champion cutoff {iso_utc(champion.data_cutoff_utc)})"],
            scored=0, champ=nan_champ, ch=None, art=None, art_dir=None, pool=0,
            last_exit=None, min_sig=None)

    with _artifact_root(challenger_root, as_of, dry_run) as root:
        failures: list[str] = []
        eval_art: ModelArtifact | None = None
        eval_dir: Path | None = None
        pool, last_exit = 0, None
        try:
            eval_dir = train_and_save_artifact(
                gold[gold.index < eval_start], partner[partner.index < eval_start],
                as_of_utc=eval_start, out_root=root,
                trained_at_utc=pd.Timestamp(stamp).to_pydatetime(), train_start=train_start,
            )
            eval_art = verify_artifact(eval_dir)  # single-read SHA-256 before unpickling
        except RegistryError as exc:
            failures.append(f"CHALLENGER_INTEGRITY: {exc}")
        except (ValueError, OSError) as exc:
            failures.append(f"CHALLENGER_TRAIN_FAILED: {type(exc).__name__}: {exc}")
        if eval_art is not None:
            m = eval_art.manifest
            pool = int(m["train_sample_count"])
            last_exit = pd.Timestamp(str(m["train_last_exit_utc"]))
            # Hard anti-leakage invariants (violations raise; they are bugs, not gate failures).
            if not last_exit < eval_start - EMBARGO:
                raise AssertionError(f"LEAK: train exit {last_exit} >= eval_start - 24h")
            if eval_art.data_cutoff_utc != challenger_cutoff:
                raise AssertionError("challenger cutoff differs from eval_start - 24h")
            if len(window) and not eval_art.data_cutoff_utc < window["signal_time"].min():
                raise AssertionError("LEAK: challenger cutoff is not before the eval window")

        # Scored intersection: valid features AND a valid prediction from BOTH models.
        _, _, ok_c = predict_rows(champion, valid)
        ok = ok_c.copy()
        if eval_art is not None:
            ok &= predict_rows(eval_art, valid)[2]
        scored = valid[ok].reset_index(drop=True)
        if len(scored) and not (scored["signal_time"] > champion.data_cutoff_utc).all():
            raise AssertionError("champion would be scored in-sample")
        min_sig = pd.Timestamp(scored["signal_time"].min()) if len(scored) else None
        _, champ_score = score_model(champion, scored, cfg)
        ch_score: ModelScore | None = None
        if eval_art is not None:
            _, ch_score = score_model(eval_art, scored, cfg)

        # Gate 1: sample sufficiency (strict scored-intersection count).
        g1: list[str] = []
        if len(scored) < cfg.min_eval_signals:
            g1.append(f"INSUFFICIENT_EVAL_SIGNALS({len(scored)}<{cfg.min_eval_signals})")
        if ch_score is not None:
            if ch_score.n_approved == 0:
                g1.append("CHALLENGER_NO_SKILL_COLLAPSE(0 approved trades)")
            elif ch_score.n_approved < cfg.min_challenger_trades:
                g1.append(f"INSUFFICIENT_CHALLENGER_TRADES({ch_score.n_approved}"
                          f"<{cfg.min_challenger_trades})")
        gates["1_sample_sufficiency"] = ch_score is not None and not g1
        # Gate 2: integrity & freshness of THE artifact that would be promoted.
        g2: list[str] = []
        if eval_art is None:
            g2.append("CHALLENGER_ARTIFACT_UNVERIFIED")
        elif not eval_art.data_cutoff_utc > champion.data_cutoff_utc:
            g2.append(f"NOT_FRESHER_THAN_CHAMPION({iso_utc(eval_art.data_cutoff_utc)}"
                      f"<={iso_utc(champion.data_cutoff_utc)})")
        if registry.get(candidate_id) is not None:
            g2.append(f"CANDIDATE_ALREADY_REGISTERED({candidate_id})")
        gates["2_integrity_freshness"] = not g2
        # Gate 3: calibration & expectancy.
        g3: list[str] = []
        if ch_score is not None:
            if not (math.isfinite(ch_score.brier) and math.isfinite(champ_score.brier)
                    and ch_score.brier <= champ_score.brier + cfg.brier_tolerance):
                g3.append(f"BRIER_WORSE({ch_score.brier:.4f}>{champ_score.brier:.4f}"
                          f"+{cfg.brier_tolerance})")
            if not ch_score.avg_r > 0.0:
                g3.append(f"NON_POSITIVE_AVG_R({ch_score.avg_r:+.3f})")
            if not ch_score.avg_r >= champ_score.avg_r:
                g3.append(f"AVG_R_BELOW_CHAMPION({ch_score.avg_r:+.3f}"
                          f"<{champ_score.avg_r:+.3f})")
        gates["3_calibration_expectancy"] = ch_score is not None and not g3
        # Gate 4: Monte Carlo safety.
        g4: list[str] = []
        if ch_score is not None and ch_score.n_approved > 0 and not (
                ch_score.mc_p_halt_pct <= cfg.max_mc_halt_pct):
            g4.append(f"MC_HALT_RISK({ch_score.mc_p_halt_pct:.2f}%>{cfg.max_mc_halt_pct:.2f}%)")
        gates["4_mc_safety"] = ch_score is not None and ch_score.n_approved > 0 and not g4
        failures += g1 + g2 + g3 + g4

        common: dict[str, Any] = dict(
            scored=len(scored), champ=champ_score, ch=ch_score, art=eval_art, art_dir=eval_dir,
            pool=pool, last_exit=last_exit, min_sig=min_sig)
        if failures:
            return reject(failures, **common)
        assert eval_art is not None and eval_dir is not None
        sha = str(eval_art.manifest["sha256"])
        ok_kw: dict[str, Any] = dict(
            n_scored=len(scored), train_pool_size=pool, train_last_exit_utc=last_exit,
            champion=champ_score, challenger=ch_score, gates=gates, failures=(),
            reason="ALL_GATES_PASSED", eval_model_id=eval_art.model_id,
            eval_sha256=sha, eval_data_cutoff_utc=eval_art.data_cutoff_utc,
            champion_min_scored_signal_utc=min_sig, **base)
        if dry_run:
            return CycleResult(decision="DRY_RUN_PASS", eval_artifact_dir=None, promoted=None,
                               **{**ok_kw, "reason": "ALL_GATES_PASSED (dry run: nothing "
                                  "registered, temp artifact removed)"})
        draft = CycleResult(decision="PROMOTED", eval_artifact_dir=eval_dir, promoted=None,
                            **ok_kw)
        # Promote EXACTLY the evaluated bytes, against EXACTLY the evaluated champion.
        try:
            promoted = registry.promote_challenger(
                eval_dir, draft.metrics_diff(), expected_champion_id=champion.model_id,
                expected_sha256=sha, now_utc=stamp)
        except StaleChampionError as exc:
            return CycleResult(decision="ABORTED_STALE_CHAMPION",
                               eval_artifact_dir=eval_dir, promoted=None,
                               **{**ok_kw, "failures": (str(exc),), "reason": str(exc)})
        except RegistryError as exc:
            return reject([f"PROMOTION_REFUSED: {exc}"], **common)
        return CycleResult(decision="PROMOTED", eval_artifact_dir=eval_dir,
                           promoted=promoted, **ok_kw)


def format_scorecard(res: CycleResult) -> str:
    """Human-readable Champion-vs-Challenger scorecard (CLI / Telegram)."""

    def f(x: float | None, spec: str) -> str:
        return "n/a" if x is None or not math.isfinite(x) else format(x, spec)

    ch = res.challenger
    lines = [
        f"Challenger cycle as_of {iso_utc(res.as_of_utc)} | eval window "
        f"[{iso_utc(res.eval_start_utc)}, {iso_utc(res.as_of_utc)}) | dry_run={res.dry_run}",
        f"  train_pool {res.train_pool_size} labels (last exit "
        f"{'-' if res.train_last_exit_utc is None else iso_utc(res.train_last_exit_utc)} < "
        f"eval_start - 24h) | eval window {res.n_eval_window} resolved shadow labels | "
        f"valid features {res.n_valid_features} | scored by both {res.n_scored}",
        f"  {'':<12}{'model':<38}{'cutoff':<22}{'approved':>9}{'AvgR':>9}{'Brier':>9}"
        f"{'MC halt%':>10}",
    ]
    rows = [("Champion", res.champion)] + ([("Challenger", ch)] if ch is not None else [])
    for name, s in rows:
        lines.append(f"  {name:<12}{s.model_id:<38}{s.data_cutoff_utc:<22}{s.n_approved:>9}"
                     f"{f(s.avg_r, '+.3f'):>9}{f(s.brier, '.4f'):>9}"
                     f"{f(s.mc_p_halt_pct, '.2f'):>10}")
    lines.append("  gates: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}"
                                         for k, v in res.gates.items()))
    lines.append(f"  decision: {res.decision} - {res.reason}")
    if res.promoted is not None:
        lines.append(f"  new CHAMPION: {res.promoted.model_id} (sha256 "
                     f"{res.promoted.sha256[:12]}.., previous {res.promoted.previous_champion_id})")
    return "\n".join(lines)


def metrics_json(res: CycleResult) -> str:
    return json.dumps(res.metrics_diff(), sort_keys=True, indent=2, default=str)
