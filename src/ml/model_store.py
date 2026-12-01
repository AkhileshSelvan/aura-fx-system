"""Stage 4: frozen, checksummed model artifact store for the live/paper ``gold_pullback`` model.

The artifact is the exact frozen Stage 3 recipe - nothing is re-tuned:

* labels: every ``GoldTrendPullback`` signal from 2022-01-01, simulated **in isolation** by the
  certified engine (``label_candidates``: ``FULL_FIXED``, TP 2.5R, 24 h vertical barrier,
  $7/lot), keeping only rows with ``exit_time < as_of_utc - 24h`` (purge + embargo) and never a
  truncated ``END_OF_DATA`` label. Bars are loaded strictly ``< as_of_utc``.
* features: the 15 causal Stage 3 features (:func:`src.ml.features.build_features`).
* model: ``make_model(ModelKind.LGBM_REG)`` (frozen hyper-parameters), a forward-only monotone
  Platt calibrator fitted on strictly-earlier inner out-of-fold scores
  (:func:`~src.ml.meta_labeler.forward_inner_splits`), and the payoff stats
  ``avg_win_r`` / ``avg_loss_r`` - byte-for-byte the computation of
  :func:`~src.ml.meta_labeler.fit_predict_fold`.

Layout (Stage 5.1, immutable + content-addressed):
``<out_root>/gold_pullback_lgbm_<YYYYmmddTHHMMSSZ>_<sha256[:12]>/{model.joblib, manifest.json}``.
The files are written into a hidden temp sibling directory and published with one atomic
``os.rename``; an existing artifact directory is never overwritten in place (a byte-identical
re-train re-uses the existing, re-verified directory; anything else is refused).
:func:`load_artifact` verifies the SHA-256 of ``model.joblib`` - against the manifest AND, when
given, against a trusted ``expected_sha256`` (e.g. the registry row) - **before** unpickling (a
pickle can execute code) and checks the manifest schema and its agreement with the bundle.

Bars: :func:`load_h1_until` keeps only COMPLETE H1 hours (all four M15 bars ``:00 :15 :30
:45``), exactly like the live :class:`~src.execution.feeds.DukascopyFeed`, so training labels,
live shadow labels and Challenger evaluation labels share one bar-eligibility rule.

:meth:`ModelArtifact.predict_meta_prob_eq` fails closed: any missing / non-finite feature or any
internal error yields ``meta_prob_eq = 0.0`` (below every firewall floor => rejected).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, NamedTuple

import joblib
import numpy as np
import pandas as pd

import src.ml.meta_labeler as meta_mod
from src.data.resample import load_bars_before, resample_bid_ask
from src.ml.features import build_features, feature_names
from src.ml.meta_labeler import (
    EMBARGO,
    INNER_SPLITS,
    ModelKind,
    PlattCalibrator,
    attach_features,
    expected_r,
    forward_inner_splits,
    label_candidates,
    make_model,
    meta_prob_eq,
    payoff_stats,
)
from src.strategy.gold_trend_pullback import GoldTrendPullback

__all__ = [
    "COMPLETE_QUARTERS",
    "MANIFEST_KEYS",
    "STRATEGY",
    "SYMBOL",
    "TRAIN_START",
    "ArtifactExistsError",
    "ArtifactIntegrityError",
    "ModelArtifact",
    "PredictionResult",
    "build_training_set",
    "complete_hours_h1",
    "latest_artifact_dir",
    "load_artifact",
    "load_h1_until",
    "sha256_file",
    "train_and_save_artifact",
]

SYMBOL: Final[str] = "XAUUSD"
STRATEGY: Final[str] = "gold_pullback"
KIND: Final[ModelKind] = ModelKind.LGBM_REG
TRAIN_START: Final[pd.Timestamp] = pd.Timestamp("2022-01-01 00:00:00+00:00")
MODEL_FILE: Final[str] = "model.joblib"
MANIFEST_FILE: Final[str] = "manifest.json"
SCHEMA_VERSION: Final[int] = 1
MANIFEST_KEYS: Final[tuple[str, ...]] = (
    "model_id",
    "symbol",
    "strategy",
    "trained_at_utc",
    "data_cutoff_utc",
    "train_sample_count",
    "feature_columns",
    "avg_win_r",
    "avg_loss_r",
    "base_win_rate",
    "sha256",
    "schema_version",
)


COMPLETE_QUARTERS: Final[frozenset[int]] = frozenset({0, 15, 30, 45})


class ArtifactIntegrityError(ValueError):
    """Checksum mismatch, missing file or schema violation - the artifact must not be used."""


class ArtifactExistsError(FileExistsError):
    """An artifact directory already exists with different content: never overwritten."""


class PredictionResult(NamedTuple):
    raw_score: float
    p_win: float
    pred_er: float
    meta_prob_eq: float
    reason: str = "OK"

    @property
    def ok(self) -> bool:
        return self.reason == "OK"


def _fail_closed(reason: str) -> PredictionResult:
    nan = math.nan
    return PredictionResult(nan, nan, nan, 0.0, reason)


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def complete_hours_h1(m15: pd.DataFrame) -> pd.DataFrame:
    """Resample M15 -> H1 keeping ONLY hours whose M15 minute set is exactly ``{0,15,30,45}``.

    The single bar-eligibility rule shared by the live feed, artifact training, shadow
    tracking and Challenger evaluation (an incomplete hour - a missing ``:00`` open, a missing
    ``:15`` - is dropped everywhere, so no label is computed on a bar the live feed would
    never deliver). :func:`src.data.resample.resample_bid_ask` itself is unchanged.
    """
    if m15.empty:
        return resample_bid_ask(m15) if len(m15.columns) else m15
    idx = pd.DatetimeIndex(m15.index)
    if not (idx.second == 0).all() or not np.isin(idx.minute, sorted(COMPLETE_QUARTERS)).all():
        raise ValueError("M15 timestamps must sit on exact quarter-hours")
    if not idx.is_unique:
        raise ValueError("M15 timestamps must be unique")
    # Unique stamps on exact quarter-hours => 4 rows in an hour <=> minute set {0,15,30,45}.
    per_hour = pd.Series(np.ones(len(idx), dtype=np.int64), index=idx.floor("h"))
    sizes = per_hour.groupby(level=0).sum()
    complete = sizes.index[(sizes == len(COMPLETE_QUARTERS)).to_numpy(dtype=bool)]
    h1 = resample_bid_ask(m15)
    return h1[h1.index.isin(complete)]


def load_h1_until(symbol: str, end_exclusive: pd.Timestamp, raw_dir: Path) -> pd.DataFrame:
    """Local COMPLETE-hour H1 Bid/Ask bars strictly ``< end_exclusive`` (see
    :func:`complete_hours_h1`).

    Stage 4 is operational: the one-shot Vault exam is complete, so this production loader
    explicitly opts in to post-2024 rows up to (excluding) ``end_exclusive``.
    """
    end = pd.Timestamp(end_exclusive)
    m15 = load_bars_before(symbol, end, raw_dir=raw_dir, allow_vault_through_utc=end)
    h1 = complete_hours_h1(m15)
    h1 = h1[h1.index < end]
    if len(h1) and not h1.index.max() < end:
        raise AssertionError(f"{symbol}: H1 rows at/after {end}")
    return h1


@contextmanager
def _training_fence(end: pd.Timestamp) -> Iterator[None]:
    """Move the frozen modules' vault guard to ``end`` (same check, operational bound)."""
    cols = ("signal_time", "entry_time", "exit_time")

    def check(obj: pd.DataFrame | pd.Series, what: str) -> None:
        stamps: list[pd.DatetimeIndex] = []
        if isinstance(obj.index, pd.DatetimeIndex):
            stamps.append(obj.index)
        if isinstance(obj, pd.DataFrame):
            stamps += [pd.DatetimeIndex(obj[c].dropna()) for c in cols if c in obj.columns]
        for idx in stamps:
            if len(idx) and not idx.max() < end:
                raise AssertionError(f"TRAINING FENCE BREACH in {what}: {idx.max()} >= {end}")

    saved = getattr(meta_mod, "assert_vault")  # noqa: B009
    setattr(meta_mod, "assert_vault", check)  # noqa: B010
    try:
        yield
    finally:
        setattr(meta_mod, "assert_vault", saved)  # noqa: B010


def build_training_set(
    gold_h1: pd.DataFrame,
    partner_h1: pd.DataFrame,
    as_of_utc: pd.Timestamp,
    *,
    train_start: pd.Timestamp = TRAIN_START,
) -> pd.DataFrame:
    """Isolated, purged ``gold_pullback`` labels + features known strictly before ``as_of``."""
    as_of = pd.Timestamp(as_of_utc)
    if as_of.tzinfo is None:
        raise ValueError("as_of_utc must be timezone-aware")
    gold = gold_h1[gold_h1.index < as_of]
    partner = partner_h1[partner_h1.index < as_of]
    strat = GoldTrendPullback()
    with _training_fence(as_of):
        frame = strat.compute(gold)
        feats = build_features(gold, partner, frame, strat.name)
        cands = attach_features(label_candidates(gold, strat, frame, start=train_start), feats)
    if cands.empty:
        return cands
    cutoff = as_of - EMBARGO
    keep = (
        cands["labeled"].to_numpy(dtype=bool)
        & (cands["outcome"] != "END_OF_DATA").to_numpy()
        & np.asarray(pd.DatetimeIndex(cands["exit_time"]) < cutoff)
        & np.asarray(pd.DatetimeIndex(cands["entry_time"]) < cutoff)
    )
    return cands[keep].reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# Fit (mirror of meta_labeler.fit_predict_fold, keeping the fitted objects)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Fitted:
    model: Any
    platt: PlattCalibrator
    avg_win_r: float
    avg_loss_r: float
    base_rate: float


def _fit(train: pd.DataFrame, cols: list[str]) -> _Fitted:
    x = train[cols].to_numpy(dtype=np.float64)
    y = train["y"].to_numpy(dtype=np.int64)
    r = train["net_r"].to_numpy(dtype=np.float64)
    if len(np.unique(y)) < 2:
        raise ValueError("training labels contain a single class; refusing a constant model")
    oof = np.full(len(train), np.nan)
    if len(train) >= 2 * INNER_SPLITS:
        inner = forward_inner_splits(
            pd.DatetimeIndex(train["entry_time"]),
            pd.DatetimeIndex(train["exit_time"]),
            n_blocks=INNER_SPLITS,
            embargo=EMBARGO,
        )
        for _, tr_mask, te_mask in inner:
            if tr_mask.sum() == 0 or te_mask.sum() == 0:
                continue
            y_in = y[tr_mask]
            if len(np.unique(y_in)) < 2:
                oof[te_mask] = float(y_in.mean()) if len(y_in) else 0.5
                continue
            m = make_model(KIND)
            m.fit(x[tr_mask], y_in)
            oof[te_mask] = np.asarray(m.predict_proba(x[te_mask])[:, 1], dtype=np.float64)
    seen = ~np.isnan(oof)
    platt = PlattCalibrator.fit(oof[seen], y[seen])
    model = make_model(KIND)
    model.fit(x, y)
    avg_win, avg_loss = payoff_stats(r, y)
    return _Fitted(model, platt, avg_win, avg_loss, float(y.mean()))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iso(ts: datetime | pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def train_and_save_artifact(
    gold_h1: pd.DataFrame,
    partner_h1: pd.DataFrame,
    *,
    as_of_utc: pd.Timestamp,
    out_root: Path,
    trained_at_utc: datetime | None = None,
    train_start: pd.Timestamp = TRAIN_START,
) -> Path:
    """Fit the frozen artifact on labels with ``exit_time < as_of - 24h``; return its directory."""
    as_of = pd.Timestamp(as_of_utc)
    train = build_training_set(gold_h1, partner_h1, as_of, train_start=train_start)
    if len(train) < 2 * INNER_SPLITS:
        raise ValueError(f"only {len(train)} labelled samples before {as_of}; cannot train")
    cols = list(feature_names(GoldTrendPullback.name))
    fitted = _fit(train, cols)
    model_id = f"{STRATEGY}_lgbm_{as_of:%Y%m%dT%H%M%SZ}"
    data_cutoff = _iso(as_of - EMBARGO)
    bundle = {
        # Identity metadata is embedded INSIDE the checksummed payload, so a manifest edit
        # (e.g. moving data_cutoff_utc) can never re-bind a model to another training window.
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "data_cutoff_utc": data_cutoff,
        "model_kind": KIND.value,
        "model": fitted.model,
        "platt_a": fitted.platt.a,
        "platt_b": fitted.platt.b,
        "feature_columns": cols,
        "avg_win_r": fitted.avg_win_r,
        "avg_loss_r": fitted.avg_loss_r,
        "base_win_rate": fitted.base_rate,
    }
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    raw_bytes = buf.getvalue()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    import lightgbm
    import sklearn

    manifest: dict[str, Any] = {
        "model_id": model_id,
        "symbol": SYMBOL,
        "strategy": STRATEGY,
        "trained_at_utc": _iso(trained_at_utc or datetime.now(UTC)),
        "data_cutoff_utc": data_cutoff,
        "as_of_utc": _iso(as_of),
        "train_start_utc": _iso(train_start),
        "train_sample_count": len(train),
        "train_first_entry_utc": _iso(pd.DatetimeIndex(train["entry_time"]).min()),
        "train_last_exit_utc": _iso(pd.DatetimeIndex(train["exit_time"]).max()),
        "feature_columns": cols,
        "avg_win_r": fitted.avg_win_r,
        "avg_loss_r": fitted.avg_loss_r,
        "base_win_rate": fitted.base_rate,
        "platt_a": fitted.platt.a,
        "platt_b": fitted.platt.b,
        "model_kind": KIND.value,
        "exit_mode": "FULL_FIXED",
        "tp_r_multiple": 2.5,
        "vertical_exit_minutes": 1440,
        "schema_version": SCHEMA_VERSION,
        "lightgbm_version": lightgbm.__version__,
        "sklearn_version": sklearn.__version__,
        "sha256": digest,
    }
    return _publish(out_root, model_id, raw_bytes, manifest)


def _publish(out_root: Path, model_id: str, raw_bytes: bytes,
             manifest: Mapping[str, Any]) -> Path:
    """Write into a temp sibling, fsync, then ONE atomic rename to ``{model_id}_{sha12}``."""
    digest = str(manifest["sha256"])
    out_root.mkdir(parents=True, exist_ok=True)
    final = out_root / f"{model_id}_{digest[:12]}"
    if final.exists():
        return _reuse_identical(final, digest)
    tmp = out_root / f".tmp-{model_id}-{uuid.uuid4().hex}"
    tmp.mkdir()
    try:
        for name, data in ((MODEL_FILE, raw_bytes),
                           (MANIFEST_FILE, (json.dumps(manifest, indent=2, sort_keys=True)
                                            + "\n").encode("utf-8"))):
            with (tmp / name).open("wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        try:
            os.rename(tmp, final)  # atomic; fails if a non-empty ``final`` appeared meanwhile
        except OSError:
            if final.exists():
                return _reuse_identical(final, digest)
            raise
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return final


def _reuse_identical(existing: Path, digest: str) -> Path:
    """Content-addressed dedupe: an existing directory is re-used only if it verifies against
    the exact same digest; otherwise it is refused (never overwritten in place)."""
    try:
        load_artifact(existing, expected_sha256=digest)
    except ArtifactIntegrityError as exc:
        raise ArtifactExistsError(
            f"refusing to overwrite existing artifact directory {existing}: {exc}") from None
    return existing


# --------------------------------------------------------------------------------------------
# Load / predict
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ModelArtifact:
    model_id: str
    manifest: Mapping[str, Any]
    feature_columns: tuple[str, ...]
    avg_win_r: float
    avg_loss_r: float
    base_win_rate: float
    data_cutoff_utc: pd.Timestamp
    _model: Any
    _platt: PlattCalibrator

    def predict_meta_prob_eq(self, feature_row: Mapping[str, float]) -> PredictionResult:
        """``(raw_score, p_win, pred_er, meta_prob_eq)`` in the frozen feature order.

        Fails closed (``meta_prob_eq = 0.0``) on a missing / non-finite feature or any error.
        """
        try:
            values: list[float] = []
            for col in self.feature_columns:
                if col not in feature_row:
                    return _fail_closed(f"MISSING_FEATURE:{col}")
                v = float(feature_row[col])
                if not math.isfinite(v):
                    return _fail_closed(f"NON_FINITE_FEATURE:{col}")
                values.append(v)
            x = np.asarray([values], dtype=np.float64)
            raw = float(np.asarray(self._model.predict_proba(x))[0, 1])
            p_win = float(self._platt(np.asarray([raw], dtype=np.float64))[0])
            er = float(expected_r(p_win, self.avg_win_r, self.avg_loss_r))
            meq = float(meta_prob_eq(er))
            if not all(math.isfinite(v) for v in (raw, p_win, er, meq)) or not 0.0 <= meq <= 1.0:
                return _fail_closed("NON_FINITE_PREDICTION")
            return PredictionResult(raw, p_win, er, meq)
        except Exception as exc:
            return _fail_closed(f"PREDICT_ERROR:{type(exc).__name__}")


def _finite_float(manifest: Mapping[str, Any], key: str) -> float:
    v = manifest[key]
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(float(v)):
        raise ArtifactIntegrityError(f"manifest {key!r} must be a finite number")
    return float(v)


def load_artifact(artifact_dir: Path, *, expected_sha256: str | None = None) -> ModelArtifact:
    """Verify checksum + schema, then unpickle. Raises :class:`ArtifactIntegrityError`.

    ``expected_sha256``: a trusted digest recorded OUTSIDE the artifact directory (the SQLite
    model registry). The single-read bytes must hash to it AND to the manifest's ``sha256``
    strictly before ``joblib.load`` is ever called.
    """
    manifest_path = artifact_dir / MANIFEST_FILE
    model_path = artifact_dir / MODEL_FILE
    if not manifest_path.is_file() or not model_path.is_file():
        raise ArtifactIntegrityError(f"{artifact_dir}: missing {MANIFEST_FILE} or {MODEL_FILE}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArtifactIntegrityError(f"unreadable manifest: {exc}") from None
    if not isinstance(manifest, dict):
        raise ArtifactIntegrityError("manifest root must be an object")
    missing = [k for k in MANIFEST_KEYS if k not in manifest]
    if missing:
        raise ArtifactIntegrityError(f"manifest missing keys: {missing}")
    if manifest["symbol"] != SYMBOL or manifest["strategy"] != STRATEGY:
        raise ArtifactIntegrityError("artifact is not an XAUUSD gold_pullback model")
    schema = manifest["schema_version"]
    if isinstance(schema, bool) or schema != SCHEMA_VERSION:
        raise ArtifactIntegrityError(
            f"manifest schema_version {schema!r} != supported {SCHEMA_VERSION}"
        )
    # Single read (no TOCTOU): the exact bytes that are hashed are the bytes that are unpickled.
    raw_bytes = model_path.read_bytes()
    expected = str(manifest["sha256"])
    actual = hashlib.sha256(raw_bytes).hexdigest()  # BEFORE unpickling: tampered => never run
    if actual != expected:
        raise ArtifactIntegrityError(
            f"SHA-256 mismatch for {model_path}: {actual[:12]}.. != {expected[:12]}.."
        )
    if expected_sha256 is not None and actual != expected_sha256:
        raise ArtifactIntegrityError(
            f"SHA-256 mismatch for {model_path} vs trusted digest: {actual[:12]}.. != "
            f"{expected_sha256[:12]}.. (artifact replaced or tampered)"
        )
    cols = manifest["feature_columns"]
    if not isinstance(cols, list) or not cols or not all(isinstance(c, str) for c in cols):
        raise ArtifactIntegrityError("feature_columns must be a non-empty list of strings")
    if tuple(cols) != feature_names(GoldTrendPullback.name):
        raise ArtifactIntegrityError("feature_columns differ from the frozen Stage 3 order")
    count = manifest["train_sample_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ArtifactIntegrityError("train_sample_count must be a positive int")
    avg_win = _finite_float(manifest, "avg_win_r")
    avg_loss = _finite_float(manifest, "avg_loss_r")
    base = _finite_float(manifest, "base_win_rate")
    try:
        cutoff = pd.Timestamp(str(manifest["data_cutoff_utc"]))
    except ValueError:
        raise ArtifactIntegrityError("data_cutoff_utc is not a timestamp") from None
    if cutoff.tzinfo is None:
        raise ArtifactIntegrityError("data_cutoff_utc must be UTC")
    # joblib/pickle can execute code: only reached after the SHA-256 of these very bytes matched
    # the manifest written by train_and_save_artifact (artifacts are produced locally).
    bundle = joblib.load(io.BytesIO(raw_bytes))
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ArtifactIntegrityError("model bundle has an unexpected structure")
    # Embedded identity must match the manifest identically (binds manifest <-> payload).
    for key in ("schema_version", "model_id", "data_cutoff_utc", "feature_columns"):
        if key not in bundle:
            raise ArtifactIntegrityError(f"payload lacks embedded {key!r} (re-train artifact)")
        if bundle[key] != manifest[key] or type(bundle[key]) is not type(manifest[key]):
            raise ArtifactIntegrityError(f"embedded {key} disagrees with the manifest")
    for key, value in (("avg_win_r", avg_win), ("avg_loss_r", avg_loss),
                       ("base_win_rate", base)):
        if float(bundle.get(key, math.nan)) != value:
            raise ArtifactIntegrityError(f"bundle {key} disagrees with the manifest")
    model = bundle["model"]
    if not callable(getattr(model, "predict_proba", None)):
        raise ArtifactIntegrityError("bundled model has no predict_proba")
    platt = PlattCalibrator(a=float(bundle["platt_a"]), b=float(bundle["platt_b"]))
    if not (math.isfinite(platt.a) and math.isfinite(platt.b) and platt.a >= 0.0):
        raise ArtifactIntegrityError("invalid Platt calibrator")
    return ModelArtifact(
        model_id=str(manifest["model_id"]),
        manifest=manifest,
        feature_columns=tuple(cols),
        avg_win_r=avg_win,
        avg_loss_r=avg_loss,
        base_win_rate=base,
        data_cutoff_utc=cutoff.tz_convert("UTC"),
        _model=model,
        _platt=platt,
    )


def latest_artifact_dir(root: Path) -> Path | None:
    """Most recent ``gold_pullback_lgbm_*`` directory (lexicographic = chronological)."""
    if not root.is_dir():
        return None
    dirs = sorted(p for p in root.glob(f"{STRATEGY}_lgbm_*") if (p / MANIFEST_FILE).is_file())
    return dirs[-1] if dirs else None

