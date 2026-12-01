"""Stage 5: atomic champion-challenger model registry (lives in the daemon's SQLite store).

Tables (created by :class:`~src.execution.state.SQLiteStateStore`):

* ``model_registry``: ``model_id`` (PK), ``artifact_dir``, ``sha256``, ``data_cutoff_utc``,
  ``train_sample_count``, ``role`` (``CHAMPION`` / ``CHALLENGER`` / ``ARCHIVED`` /
  ``ROLLED_BACK``), ``promoted_at_utc``, ``previous_champion_id``, ``metrics_json``. A partial
  UNIQUE index makes a second ``CHAMPION`` row impossible at the database level.
* ``promotion_audit_log``: every ``PROMOTED`` / ``REJECTED`` / ``ROLLBACK`` decision with its
  reason and the Champion-vs-Challenger metrics diff.

Integrity rules (fail closed - a :class:`RegistryError` and NO state change):

* every artifact is verified with :func:`~src.ml.model_store.load_artifact` (single-read
  SHA-256 before unpickling, embedded-metadata binding, ``schema_version == 1``) **before** the
  ``BEGIN IMMEDIATE`` write lock is taken;
* a promotion names the champion it was evaluated against (``expected_champion_id``); inside
  the lock the current ``CHAMPION`` must still be exactly that model, else
  :class:`StaleChampionError` (``CONCURRENT_CHAMPION_CHANGED``) and nothing is written. It also
  needs a never-registered ``model_id``, a strictly newer ``data_cutoff_utc`` and (optionally)
  the exact SHA-256 that was evaluated;
* a registered artifact is always re-loaded with the registry's recorded SHA-256 as the trusted
  digest, checked on the raw bytes BEFORE anything is unpickled;
* a rollback restores ``previous_champion_id`` only if that row is ``ARCHIVED`` and its artifact
  on disk still verifies AND still hashes to the SHA-256 recorded at registration;
* nothing here can touch ``halt_latched`` or ``kill_switch_active``. A promotion (and only a
  promotion) re-arms the drift shield (clears ``shadow_only_mode``).

The ML layer still only produces ``meta_prob_eq``; the registry merely decides *which* verified,
frozen-recipe artifact produces it. Every order keeps passing :class:`RiskFirewall`.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.execution.state import SQLiteStateStore, iso_utc, parse_utc
from src.ml.model_store import (
    SCHEMA_VERSION,
    ArtifactIntegrityError,
    ModelArtifact,
    load_artifact,
)

__all__ = [
    "AuditEntry",
    "ModelRegistry",
    "ModelRole",
    "PromotionDecision",
    "RegistryEntry",
    "RegistryError",
    "StaleChampionError",
    "verify_artifact",
]

_REQUIRED_SCHEMA: Final[int] = 1


class RegistryError(RuntimeError):
    """Registry operation refused (fail closed: nothing was written)."""


class StaleChampionError(RegistryError):
    """The champion changed (concurrent promotion / rollback) since the caller evaluated it."""


class ModelRole(StrEnum):
    CHAMPION = "CHAMPION"  # the single model allowed to produce live meta_prob_eq
    CHALLENGER = "CHALLENGER"  # reserved: a verified candidate awaiting a decision
    ARCHIVED = "ARCHIVED"  # a demoted champion (a valid rollback target)
    ROLLED_BACK = "ROLLED_BACK"  # withdrawn by a rollback; never restored automatically


class PromotionDecision(StrEnum):
    PROMOTED = "PROMOTED"
    REJECTED = "REJECTED"
    ROLLBACK = "ROLLBACK"


@dataclass(frozen=True, slots=True)
class RegistryEntry:
    model_id: str
    artifact_dir: Path
    sha256: str
    data_cutoff_utc: pd.Timestamp
    train_sample_count: int
    role: ModelRole
    promoted_at_utc: pd.Timestamp | None
    previous_champion_id: str | None
    metrics_json: str | None


@dataclass(frozen=True, slots=True)
class AuditEntry:
    id: int
    timestamp_utc: pd.Timestamp
    challenger_model_id: str | None
    champion_model_id: str | None
    decision: PromotionDecision
    reason: str
    metrics_diff_json: str | None


def verify_artifact(artifact_dir: Path, *, expected_sha256: str | None = None) -> ModelArtifact:
    """``load_artifact`` + explicit schema / registry-hash binding. Raises :class:`RegistryError`.

    ``load_artifact`` reads ``model.joblib`` ONCE, hashes those bytes and - only if they match
    the manifest AND ``expected_sha256`` - unpickles them from memory, so the verified bytes are
    exactly the executed bytes and a mismatching file is never deserialised.
    """
    try:
        art = load_artifact(Path(artifact_dir), expected_sha256=expected_sha256)
    except ArtifactIntegrityError as exc:
        raise RegistryError(f"ARTIFACT_INTEGRITY: {exc}") from None
    except Exception as exc:
        raise RegistryError(f"ARTIFACT_UNREADABLE: {type(exc).__name__}: {exc}") from None
    schema = art.manifest.get("schema_version")
    if SCHEMA_VERSION != _REQUIRED_SCHEMA or schema != _REQUIRED_SCHEMA:
        raise RegistryError(f"ARTIFACT_SCHEMA: schema_version {schema!r} != {_REQUIRED_SCHEMA}")
    if expected_sha256 is not None and str(art.manifest["sha256"]) != expected_sha256:
        raise RegistryError(
            f"ARTIFACT_HASH_MISMATCH: {art.model_id} on disk hashes to "
            f"{str(art.manifest['sha256'])[:12]}.., registry recorded {expected_sha256[:12]}.."
        )
    return art


def _now(now_utc: datetime | pd.Timestamp | None) -> str:
    return iso_utc(pd.Timestamp(now_utc) if now_utc is not None else datetime.now(UTC))


def _entry(row: sqlite3.Row) -> RegistryEntry:
    return RegistryEntry(
        model_id=str(row["model_id"]),
        artifact_dir=Path(row["artifact_dir"]),
        sha256=str(row["sha256"]),
        data_cutoff_utc=parse_utc(row["data_cutoff_utc"]),
        train_sample_count=int(row["train_sample_count"]),
        role=ModelRole(row["role"]),
        promoted_at_utc=None if row["promoted_at_utc"] is None else parse_utc(
            row["promoted_at_utc"]),
        previous_champion_id=row["previous_champion_id"],
        metrics_json=row["metrics_json"],
    )


def _dumps(obj: Mapping[str, Any] | None) -> str | None:
    return None if obj is None else json.dumps(obj, sort_keys=True, default=str)


class ModelRegistry:
    """Champion-challenger registry on the daemon's :class:`SQLiteStateStore` connection."""

    def __init__(self, store: SQLiteStateStore) -> None:
        self.store = store

    # ---- reads ----------------------------------------------------------------------------
    def champion(self) -> RegistryEntry | None:
        rows = self.store.query("SELECT * FROM model_registry WHERE role = 'CHAMPION'")
        if len(rows) > 1:  # impossible with the partial UNIQUE index; fail closed anyway
            raise RegistryError("REGISTRY_CORRUPT: more than one CHAMPION")
        return _entry(rows[0]) if rows else None

    def get(self, model_id: str) -> RegistryEntry | None:
        rows = self.store.query("SELECT * FROM model_registry WHERE model_id = ?", (model_id,))
        return _entry(rows[0]) if rows else None

    def entries(self) -> list[RegistryEntry]:
        rows = self.store.query(
            "SELECT * FROM model_registry ORDER BY data_cutoff_utc, model_id")
        return [_entry(r) for r in rows]

    def audit_log(self, limit: int | None = None) -> list[AuditEntry]:
        sql = "SELECT * FROM promotion_audit_log ORDER BY id DESC"
        rows = self.store.query(sql + (" LIMIT ?" if limit else ""),
                                (limit,) if limit else ())
        return [
            AuditEntry(
                id=int(r["id"]), timestamp_utc=parse_utc(r["timestamp_utc"]),
                challenger_model_id=r["challenger_model_id"],
                champion_model_id=r["champion_model_id"],
                decision=PromotionDecision(r["decision"]), reason=str(r["reason"]),
                metrics_diff_json=r["metrics_diff_json"],
            )
            for r in rows
        ]

    def is_empty(self) -> bool:
        return self.store.count("model_registry") == 0

    def load_champion_artifact(self) -> ModelArtifact:
        """The active champion, re-verified on disk against its registered SHA-256."""
        champ = self.champion()
        if champ is None:
            raise RegistryError("NO_CHAMPION: registry is empty")
        art = verify_artifact(champ.artifact_dir, expected_sha256=champ.sha256)
        if art.model_id != champ.model_id or art.data_cutoff_utc != champ.data_cutoff_utc:
            raise RegistryError("ARTIFACT_IDENTITY_MISMATCH: artifact differs from registry row")
        return art

    # ---- writes ---------------------------------------------------------------------------
    @staticmethod
    def _audit(c: sqlite3.Connection, *, at: str, challenger: str | None, champion: str | None,
               decision: PromotionDecision, reason: str,
               metrics: Mapping[str, Any] | None) -> None:
        c.execute(
            "INSERT INTO promotion_audit_log (timestamp_utc, challenger_model_id, "
            "champion_model_id, decision, reason, metrics_diff_json) VALUES (?, ?, ?, ?, ?, ?)",
            (at, challenger, champion, decision.value, reason, _dumps(metrics)),
        )

    @staticmethod
    def _insert(c: sqlite3.Connection, art: ModelArtifact, artifact_dir: Path, *,
                role: ModelRole, at: str, previous: str | None,
                metrics: Mapping[str, Any] | None) -> None:
        c.execute(
            "INSERT INTO model_registry (model_id, artifact_dir, sha256, data_cutoff_utc, "
            "train_sample_count, role, promoted_at_utc, previous_champion_id, metrics_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (art.model_id, str(Path(artifact_dir).resolve()), str(art.manifest["sha256"]),
             iso_utc(art.data_cutoff_utc), int(art.manifest["train_sample_count"]), role.value,
             at, previous, _dumps(metrics)),
        )

    def register_initial_champion(
        self, artifact_dir: Path, *, now_utc: datetime | pd.Timestamp | None = None
    ) -> RegistryEntry:
        """Verify, then register the first CHAMPION. Refused if any champion already exists."""
        art = verify_artifact(artifact_dir)  # before BEGIN IMMEDIATE
        at = _now(now_utc)
        with self.store.transaction() as c:
            if c.execute("SELECT 1 FROM model_registry WHERE role = 'CHAMPION'").fetchone():
                raise RegistryError("CHAMPION_EXISTS: use promote_challenger")
            if c.execute("SELECT 1 FROM model_registry WHERE model_id = ?",
                         (art.model_id,)).fetchone():
                raise RegistryError(f"DUPLICATE_MODEL_ID: {art.model_id}")
            self._insert(c, art, artifact_dir, role=ModelRole.CHAMPION, at=at, previous=None,
                         metrics=None)
            self._audit(c, at=at, challenger=art.model_id, champion=None,
                        decision=PromotionDecision.PROMOTED, reason="INITIAL_CHAMPION_REGISTERED",
                        metrics={"data_cutoff_utc": iso_utc(art.data_cutoff_utc)})
            c.execute("UPDATE account_state SET model_id = ? WHERE id = 1", (art.model_id,))
        entry = self.get(art.model_id)
        assert entry is not None
        return entry

    def promote_challenger(
        self,
        challenger_dir: Path,
        metrics_diff: Mapping[str, Any],
        *,
        expected_champion_id: str,
        expected_sha256: str | None = None,
        now_utc: datetime | pd.Timestamp | None = None,
        reason: str = "ALL_GATES_PASSED",
    ) -> RegistryEntry:
        """Atomically: CHAMPION -> ARCHIVED, challenger -> CHAMPION, audit row, shield reset.

        ``expected_champion_id``: the champion the challenger was evaluated against. If the
        current champion differs inside the write lock, :class:`StaleChampionError` is raised and
        nothing changes. ``expected_sha256``: the exact evaluated bytes (promote what was tested).
        """
        # Verified before BEGIN IMMEDIATE (no lock held during disk IO / hashing).
        art = verify_artifact(challenger_dir, expected_sha256=expected_sha256)
        at = _now(now_utc)
        with self.store.transaction() as c:
            row = c.execute("SELECT * FROM model_registry WHERE role = 'CHAMPION'").fetchone()
            if row is None:
                raise RegistryError("NO_CHAMPION: register an initial champion first")
            if row["model_id"] != expected_champion_id:
                raise StaleChampionError(
                    f"CONCURRENT_CHAMPION_CHANGED: evaluated against {expected_champion_id}, "
                    f"current champion is {row['model_id']}; nothing changed")
            champ = _entry(row)
            if c.execute("SELECT 1 FROM model_registry WHERE model_id = ?",
                         (art.model_id,)).fetchone():
                raise RegistryError(f"DUPLICATE_MODEL_ID: {art.model_id}")
            if not art.data_cutoff_utc > champ.data_cutoff_utc:
                raise RegistryError(
                    f"NOT_FRESHER_THAN_CHAMPION: {art.data_cutoff_utc} <= "
                    f"{champ.data_cutoff_utc}")
            c.execute("UPDATE model_registry SET role = 'ARCHIVED' WHERE model_id = ?",
                      (champ.model_id,))
            self._insert(c, art, challenger_dir, role=ModelRole.CHAMPION, at=at,
                         previous=champ.model_id, metrics=metrics_diff)
            self._audit(c, at=at, challenger=art.model_id, champion=champ.model_id,
                        decision=PromotionDecision.PROMOTED, reason=reason, metrics=metrics_diff)
            c.execute("UPDATE account_state SET model_id = ? WHERE id = 1", (art.model_id,))
            self.store.reset_drift_shield(conn=c)  # a fresh champion takes over
        entry = self.get(art.model_id)
        assert entry is not None
        return entry

    def record_rejection(
        self,
        challenger_model_id: str | None,
        reason: str,
        metrics_diff: Mapping[str, Any] | None,
        *,
        now_utc: datetime | pd.Timestamp | None = None,
    ) -> None:
        champ = self.champion()
        with self.store.transaction() as c:
            self._audit(c, at=_now(now_utc), challenger=challenger_model_id,
                        champion=None if champ is None else champ.model_id,
                        decision=PromotionDecision.REJECTED, reason=reason, metrics=metrics_diff)

    def rollback_to_previous_champion(
        self,
        reason: str,
        *,
        now_utc: datetime | pd.Timestamp | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> RegistryEntry:
        """Restore the previous champion (verified on disk first). Raises :class:`RegistryError`.

        ``conn``: join the caller's open transaction (Telegram: command + update offset commit
        together); the artifact is still verified before any write. Without ``conn`` the
        verification runs before ``BEGIN IMMEDIATE`` and the champion is re-checked inside.
        """
        champ = self.champion()
        if champ is None:
            raise RegistryError("NO_CHAMPION: nothing to roll back")
        if not champ.previous_champion_id:
            raise RegistryError(f"NO_PREVIOUS_CHAMPION: {champ.model_id} has no predecessor")
        prev = self.get(champ.previous_champion_id)
        if prev is None:
            raise RegistryError(f"PREVIOUS_CHAMPION_MISSING: {champ.previous_champion_id}")
        if prev.role is not ModelRole.ARCHIVED:
            raise RegistryError(f"PREVIOUS_CHAMPION_NOT_ARCHIVED: {prev.model_id} is {prev.role}")
        art = verify_artifact(prev.artifact_dir, expected_sha256=prev.sha256)
        if art.model_id != prev.model_id or art.data_cutoff_utc != prev.data_cutoff_utc:
            raise RegistryError("ARTIFACT_IDENTITY_MISMATCH: archived artifact was replaced")
        at = _now(now_utc)
        with self.store.transaction(conn) as c:
            row = c.execute("SELECT model_id FROM model_registry WHERE role = 'CHAMPION'"
                            ).fetchone()
            prow = c.execute("SELECT role FROM model_registry WHERE model_id = ?",
                             (prev.model_id,)).fetchone()
            if row is None or row[0] != champ.model_id or prow is None or prow[0] != "ARCHIVED":
                raise RegistryError("CONCURRENT_REGISTRY_CHANGE: registry changed; retry")
            c.execute("UPDATE model_registry SET role = 'ROLLED_BACK' WHERE model_id = ?",
                      (champ.model_id,))
            c.execute("UPDATE model_registry SET role = 'CHAMPION', promoted_at_utc = ? "
                      "WHERE model_id = ?", (at, prev.model_id))
            self._audit(c, at=at, challenger=champ.model_id, champion=prev.model_id,
                        decision=PromotionDecision.ROLLBACK, reason=reason,
                        metrics={"rolled_back": champ.model_id, "restored": prev.model_id})
            c.execute("UPDATE account_state SET model_id = ? WHERE id = 1", (prev.model_id,))
        restored = self.get(prev.model_id)
        assert restored is not None
        return restored
