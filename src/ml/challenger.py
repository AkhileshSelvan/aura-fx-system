"""Stage 5: scheduled Challenger retrainer + hard 4-gate automated promotion contract.

:func:`run_challenger_cycle` is designed to run on a fixed cadence (default every 90 days) or
when the drift shield trips. It never changes the frozen recipe: a Challenger is exactly
:func:`~src.ml.model_store.train_and_save_artifact` (``LGBM_REG`` + forward-only monotone Platt
+ payoff stats) - only the data window moves.

Strict anti-leakage split (``eval_start = as_of - eval_days``):

1. ``train_pool`` - isolated engine labels (bit-identical to the shadow labels, see
   :mod:`src.execution.shadow_tracker`) with ``exit_time < eval_start - 24h`` (full exit purge
   + 24 h embargo), recomputed from H1 bars ``< eval_start``. The *evaluation* Challenger is
   trained on this pool only and never sees the evaluation window.
2. ``eval_window`` - the RESOLVED counterfactual ``shadow_signals`` with
   ``eval_start <= signal_bar < as_of`` whose exit bar had closed by ``as_of``.

The active Champion is scored ONLY on eval rows whose signal bar is strictly after its own
``data_cutoff_utc`` (it is never scored in-sample); both models are compared on exactly those
rows. "Approved" means ``meta_prob_eq >= RiskConfig.meta_prob_floor`` (0.62, the firewall
floor); a trade's outcome is the reference unit's ``net_r`` / ``mae_r``.

Hard 4-gate contract (:class:`PromotionConfig`), ALL must pass:

1. Sample sufficiency - ``>= min_eval_signals`` scored rows and ``>= min_challenger_trades``
   Challenger approvals; zero approvals = ``CHALLENGER_NO_SKILL_COLLAPSE``.
2. Integrity & freshness - the Challenger artifact passes ``load_artifact`` (single-read
   SHA-256) and the deployable Challenger's ``data_cutoff_utc`` (``as_of - 24h``) is strictly
   later than the Champion's.
3. Calibration & expectancy - Challenger Brier ``<= champion + 0.005`` and approved-trade
   ``AvgR >= champion AvgR`` with ``AvgR > 0`` (a Champion with no approvals has AvgR 0).
4. Safety - 5,000-path MAE-aware block bootstrap (block 3, seed 42) on the Challenger's
   approved eval trades: ``P(8 % halt) <= 1.0 %``.

Only if all pass (and ``dry_run=False``) is the deployable Challenger trained on the full purged
history (``exit_time < as_of - 24h``), re-verified and atomically promoted; otherwise the
Champion stays and the exact failed gates are written to ``promotion_audit_log``. A dry run
writes nothing to the registry.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.execution.shadow_tracker import json_to_features
from src.execution.state import ShadowStatus, SQLiteStateStore, iso_utc
from src.ml.meta_labeler import EMBARGO
from src.ml.model_store import STRATEGY, TRAIN_START, ModelArtifact, train_and_save_artifact
from src.ml.monte_carlo import run_monte_carlo
from src.ml.registry import ModelRegistry, RegistryEntry, RegistryError, verify_artifact
from src.risk.firewall import AccountMode, RiskConfig
from src.strategy.base import H1_DELTA

__all__ = [
    "CycleResult",
    "ModelScore",
    "PromotionConfig",
    "eval_window_frame",
    "format_scorecard",
    "metrics_json",
    "run_challenger_cycle",
    "score_model",
]

#: The hard contract values; a PromotionConfig may only be configured stricter.
HARD_MAX_BRIER_TOLERANCE: Final[float] = 0.005
HARD_MAX_MC_HALT_PCT: Final[float] = 1.0
MIN_MC_SIMS: Final[int] = 5000


@dataclass(frozen=True, slots=True)
class PromotionConfig:
    eval_days: int = 90
    min_eval_signals: int = 20
    min_challenger_trades: int = 5
    brier_tolerance: float = HARD_MAX_BRIER_TOLERANCE
    max_mc_halt_pct: float = HARD_MAX_MC_HALT_PCT
    mc_sims: int = MIN_MC_SIMS
    mc_block: int = 3
    mc_seed: int = 42

    def __post_init__(self) -> None:
        if self.eval_days < 1 or self.min_eval_signals < 1 or self.min_challenger_trades < 1:
            raise ValueError("eval_days, min_eval_signals, min_challenger_trades must be >= 1")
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
    brier: float  # mean (p_win - y)^2 over rows with a finite p_win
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
    n_eval_window: int
    n_scored: int
    train_pool_size: int
    train_last_exit_utc: pd.Timestamp | None
    champion: ModelScore
    challenger: ModelScore | None
    gates: dict[str, bool]
    failures: tuple[str, ...]
    decision: str  # PROMOTED | REJECTED | DRY_RUN_PASS | DRY_RUN_REJECT
    reason: str
    candidate_model_id: str
    eval_model_id: str | None
    eval_artifact_dir: Path | None
    deploy_artifact_dir: Path | None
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
            "n_scored": self.n_scored,
            "train_pool_size": self.train_pool_size,
            "train_last_exit_utc": (None if self.train_last_exit_utc is None
                                    else iso_utc(self.train_last_exit_utc)),
            "eval_model_id": self.eval_model_id,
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
# Evaluation data
# --------------------------------------------------------------------------------------------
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


def _floor() -> float:
    return float(RiskConfig.for_account_mode(AccountMode.STANDARD).meta_prob_floor)


def score_model(
    art: ModelArtifact, frame: pd.DataFrame, cfg: PromotionConfig
) -> tuple[pd.DataFrame, ModelScore]:
    """Predict every row (fail closed on missing features), then the gate metrics."""
    floor = _floor()
    p_win = np.full(len(frame), np.nan)
    meq = np.zeros(len(frame))
    for k, feats in enumerate(frame["features"]):
        if feats is None:
            continue  # no feature row was logged: never approved
        res = art.predict_meta_prob_eq(feats)
        if res.ok:
            p_win[k] = res.p_win
            meq[k] = res.meta_prob_eq
    approved = meq >= floor
    preds = frame[["signal_time", "net_r", "mae_r", "y"]].copy()
    preds["p_win"] = p_win
    preds["meta_prob_eq"] = meq
    preds["approved"] = approved
    y = frame["y"].to_numpy(dtype=np.float64)
    finite = np.isfinite(p_win)
    brier = float(np.mean((p_win[finite] - y[finite]) ** 2)) if finite.any() else math.nan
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
        n_scored=len(frame),
        n_approved=int(approved.sum()),
        avg_r=float(r.mean()) if len(r) else 0.0,
        win_rate=float((r > 0).mean()) if len(r) else math.nan,
        brier=brier,
        mc_p_halt_pct=p_halt,
        mc_p95_max_dd_pct=p95,
        mc_median_return_pct=med,
    )
    return preds, score


def _empty_score(model_id: str, cutoff: str) -> ModelScore:
    nan = math.nan
    return ModelScore(model_id, cutoff, 0, 0, 0.0, nan, nan, nan, nan, nan)


# --------------------------------------------------------------------------------------------
# The cycle
# --------------------------------------------------------------------------------------------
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
) -> CycleResult:
    """One Champion-vs-Challenger evaluation (and promotion if every gate passes)."""
    cfg = config or PromotionConfig()
    as_of = pd.Timestamp(as_of_utc)
    if as_of.tzinfo is None:
        raise ValueError("as_of_utc must be timezone-aware")
    as_of = as_of.tz_convert("UTC")
    stamp = now_utc if now_utc is not None else as_of
    registry = ModelRegistry(store)
    champ_entry = registry.champion()
    if champ_entry is None:
        raise RegistryError("NO_CHAMPION: register an initial champion before a cycle")
    champion = registry.load_champion_artifact()  # tampered champion => fail closed (raises)
    eval_start = as_of - pd.Timedelta(days=cfg.eval_days)
    candidate_id = f"{STRATEGY}_lgbm_{as_of:%Y%m%dT%H%M%SZ}"
    deploy_cutoff = as_of - EMBARGO

    # Point-in-time inputs: nothing at or after as_of is ever visible.
    gold = gold_h1[gold_h1.index < as_of]
    partner = partner_h1[partner_h1.index < as_of]
    window = eval_window_frame(store, eval_start, as_of)
    scored = window[window["signal_time"] > champion.data_cutoff_utc].reset_index(drop=True)
    if len(scored) and not (scored["signal_time"] > champion.data_cutoff_utc).all():
        raise AssertionError("champion would be scored in-sample")

    failures: list[str] = []
    gates = {"1_sample_sufficiency": False, "2_integrity_freshness": False,
             "3_calibration_expectancy": False, "4_mc_safety": False}

    # ---- evaluation Challenger: trained on train_pool only ---------------------------------
    cycle_dir = Path(challenger_root) / f"cycle_{as_of:%Y%m%dT%H%M%SZ}"
    eval_art: ModelArtifact | None = None
    eval_dir: Path | None = None
    train_pool = 0
    train_last_exit: pd.Timestamp | None = None
    try:
        eval_dir = train_and_save_artifact(
            gold[gold.index < eval_start], partner[partner.index < eval_start],
            as_of_utc=eval_start, out_root=cycle_dir / "eval",
            trained_at_utc=pd.Timestamp(stamp).to_pydatetime(), train_start=train_start,
        )
        eval_art = verify_artifact(eval_dir)  # single-read SHA-256 + schema
    except RegistryError as exc:
        failures.append(f"CHALLENGER_INTEGRITY: {exc}")
    except ValueError as exc:
        failures.append(f"CHALLENGER_TRAIN_FAILED: {exc}")
    if eval_art is not None:
        m = eval_art.manifest
        train_pool = int(m["train_sample_count"])
        train_last_exit = pd.Timestamp(str(m["train_last_exit_utc"]))
        # Hard anti-leakage invariants (violations raise; they are bugs, not gate failures).
        if not train_last_exit < eval_start - EMBARGO:
            raise AssertionError(f"LEAK: train exit {train_last_exit} >= eval_start - 24h")
        if len(window) and not eval_art.data_cutoff_utc < window["signal_time"].min():
            raise AssertionError("LEAK: challenger cutoff is not before the eval window")

    champ_preds, champ_score = score_model(champion, scored, cfg)
    ch_score: ModelScore | None = None
    if eval_art is not None:
        _, ch_score = score_model(eval_art, scored, cfg)

    # Gate 1: sample sufficiency.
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
    # Gate 2: integrity & freshness.
    g2: list[str] = []
    if eval_art is None:
        g2.append("CHALLENGER_ARTIFACT_UNVERIFIED")
    if not deploy_cutoff > champion.data_cutoff_utc:
        g2.append(f"NOT_FRESHER_THAN_CHAMPION({iso_utc(deploy_cutoff)}"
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
            g3.append(f"AVG_R_BELOW_CHAMPION({ch_score.avg_r:+.3f}<{champ_score.avg_r:+.3f})")
    gates["3_calibration_expectancy"] = ch_score is not None and not g3
    # Gate 4: Monte Carlo safety.
    g4: list[str] = []
    if ch_score is not None and ch_score.n_approved > 0 and not (
            ch_score.mc_p_halt_pct <= cfg.max_mc_halt_pct):
        g4.append(f"MC_HALT_RISK({ch_score.mc_p_halt_pct:.2f}%>{cfg.max_mc_halt_pct:.2f}%)")
    gates["4_mc_safety"] = (ch_score is not None and ch_score.n_approved > 0 and not g4)
    failures += g1 + g2 + g3 + g4

    result_kw: dict[str, Any] = dict(
        as_of_utc=as_of, eval_start_utc=eval_start, n_eval_window=len(window),
        n_scored=len(scored), train_pool_size=train_pool, train_last_exit_utc=train_last_exit,
        champion=champ_score, challenger=ch_score, gates=gates,
        candidate_model_id=candidate_id,
        eval_model_id=None if eval_art is None else eval_art.model_id,
        eval_artifact_dir=eval_dir, dry_run=dry_run,
        champion_min_scored_signal_utc=(
            pd.Timestamp(scored["signal_time"].min()) if len(scored) else None),
        extra={"champion_approved": int(champ_preds["approved"].sum()) if len(scored) else 0},
    )

    def finish(decision: str, reason: str, fails: list[str], deploy: Path | None,
               promoted: RegistryEntry | None) -> CycleResult:
        return CycleResult(failures=tuple(fails), decision=decision, reason=reason,
                           deploy_artifact_dir=deploy, promoted=promoted, **result_kw)

    if failures:
        reason = "; ".join(failures)
        res = finish("DRY_RUN_REJECT" if dry_run else "REJECTED", reason, failures, None, None)
        if not dry_run:
            registry.record_rejection(candidate_id, reason, res.metrics_diff(), now_utc=stamp)
        return res
    if dry_run:
        return finish("DRY_RUN_PASS", "ALL_GATES_PASSED (dry run: nothing deployed)", [],
                      None, None)

    # ---- every gate passed: train, verify and promote the deployable Challenger ------------
    try:
        deploy_dir = train_and_save_artifact(
            gold, partner, as_of_utc=as_of, out_root=cycle_dir / "deploy",
            trained_at_utc=pd.Timestamp(stamp).to_pydatetime(), train_start=train_start,
        )
        deploy_art = verify_artifact(deploy_dir)
        if deploy_art.model_id != candidate_id or deploy_art.data_cutoff_utc != deploy_cutoff:
            raise RegistryError("DEPLOY_IDENTITY_MISMATCH")
        last_exit = pd.Timestamp(str(deploy_art.manifest["train_last_exit_utc"]))
        if not last_exit < as_of - EMBARGO:
            raise AssertionError(f"LEAK: deploy train exit {last_exit} >= as_of - 24h")
        res = finish("PROMOTED", "ALL_GATES_PASSED", [], deploy_dir, None)
        promoted = registry.promote_challenger(deploy_dir, res.metrics_diff(), now_utc=stamp)
    except (RegistryError, ValueError) as exc:
        reason = f"DEPLOY_FAILED: {exc}"
        res = finish("REJECTED", reason, [reason], None, None)
        registry.record_rejection(candidate_id, reason, res.metrics_diff(), now_utc=stamp)
        return res
    return finish("PROMOTED", "ALL_GATES_PASSED", [], deploy_dir, promoted)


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
        f"scored (after champion cutoff) {res.n_scored}",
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
        lines.append(f"  new CHAMPION: {res.promoted.model_id} (previous "
                     f"{res.promoted.previous_champion_id})")
    return "\n".join(lines)


def metrics_json(res: CycleResult) -> str:
    return json.dumps(res.metrics_diff(), sort_keys=True, indent=2, default=str)
