"""Deterministic macro-news & rollover blackout guard (``is_news_blackout`` for the firewall).

Pure and offline: no paid API, no LLM, no network. Rules, evaluated at an injected ``now_utc``:

1. **Fail closed on the calendar itself.** A missing file, or ``now_utc`` (or the optional live
   ``wall_clock_utc``) outside ``[valid_from_utc, valid_through_utc]``, returns
   ``NewsCheck(is_blackout=True, reason="CALENDAR_EXPIRED_OR_MISSING")``; an unreadable,
   malformed or EMPTY (``"events": []``) calendar returns ``"CALENDAR_EMPTY_OR_INVALID"`` - the
   bot never trades blind through a release it does not know about. Passing the wall clock
   stops a backlog of old bars (whose bar time is still "valid") from trading on an expired
   calendar.
2. **Daily rollover:** ``21:00 <= time < 23:00`` UTC is always a blackout (``ROLLOVER``).
3. **High-impact USD events** (``FOMC``, ``NFP``, ``CPI``, ``CORE_PCE``): blackout while
   ``event - pre_minutes <= now <= event + post_minutes`` (default +/- 45 min).

The calendar is loaded once at construction; a load failure is remembered (not raised), so every
later :meth:`MacroNewsGuard.check` keeps failing closed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Final

__all__ = [
    "CALENDAR_EMPTY_OR_INVALID",
    "CALENDAR_EXPIRED_OR_MISSING",
    "DEFAULT_CALENDAR_PATH",
    "HIGH_IMPACT_EVENTS",
    "ROLLOVER",
    "ROLLOVER_END_UTC",
    "ROLLOVER_START_UTC",
    "MacroEvent",
    "MacroNewsGuard",
    "NewsCheck",
    "load_calendar",
]

DEFAULT_CALENDAR_PATH: Final[Path] = (
    Path(__file__).resolve().parents[2] / "config" / "macro_calendar_usd.json"
)
HIGH_IMPACT_EVENTS: Final[frozenset[str]] = frozenset({"FOMC", "NFP", "CPI", "CORE_PCE"})
ROLLOVER_START_UTC: Final[time] = time(21, 0)
ROLLOVER_END_UTC: Final[time] = time(23, 0)
CALENDAR_EXPIRED_OR_MISSING: Final[str] = "CALENDAR_EXPIRED_OR_MISSING"
CALENDAR_EMPTY_OR_INVALID: Final[str] = "CALENDAR_EMPTY_OR_INVALID"
ROLLOVER: Final[str] = "ROLLOVER"
CLEAR: Final[str] = "CLEAR"


@dataclass(frozen=True, slots=True)
class MacroEvent:
    name: str
    time_utc: datetime


@dataclass(frozen=True, slots=True)
class NewsCheck:
    is_blackout: bool
    reason: str


@dataclass(frozen=True, slots=True)
class _Calendar:
    version: str
    valid_from_utc: datetime
    valid_through_utc: datetime
    events: tuple[MacroEvent, ...]


def _parse_utc(value: object, what: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be an ISO-8601 string")
    ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        raise ValueError(f"{what} must carry a UTC offset")
    return ts.astimezone(UTC)


def load_calendar(path: Path) -> _Calendar:
    """Parse and validate the calendar JSON. Raises on any problem (callers fail closed)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("calendar root must be an object")
    valid_from = _parse_utc(doc.get("valid_from_utc"), "valid_from_utc")
    valid_through = _parse_utc(doc.get("valid_through_utc"), "valid_through_utc")
    if valid_through <= valid_from:
        raise ValueError("valid_through_utc must be after valid_from_utc")
    raw_events = doc.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise ValueError("events must be a non-empty list")
    events: list[MacroEvent] = []
    for k, item in enumerate(raw_events):
        if not isinstance(item, dict):
            raise ValueError(f"event #{k} must be an object")
        name = item.get("event")
        if name not in HIGH_IMPACT_EVENTS:
            raise ValueError(f"event #{k}: unknown event type {name!r}")
        events.append(MacroEvent(str(name), _parse_utc(item.get("time_utc"), f"event #{k}")))
    return _Calendar(
        version=str(doc.get("version", "")),
        valid_from_utc=valid_from,
        valid_through_utc=valid_through,
        events=tuple(sorted(events, key=lambda e: e.time_utc)),
    )


class MacroNewsGuard:
    """Deterministic blackout oracle. Identical ``now_utc`` => identical :class:`NewsCheck`."""

    def __init__(
        self,
        calendar_path: Path = DEFAULT_CALENDAR_PATH,
        *,
        pre_minutes: int = 45,
        post_minutes: int = 45,
    ) -> None:
        if pre_minutes < 0 or post_minutes < 0:
            raise ValueError("blackout windows must be non-negative")
        self.calendar_path = calendar_path
        self.pre = timedelta(minutes=pre_minutes)
        self.post = timedelta(minutes=post_minutes)
        self.load_error: str | None = None
        self._fail_reason = CALENDAR_EXPIRED_OR_MISSING
        self._cal: _Calendar | None = None
        try:
            self._cal = load_calendar(calendar_path)
        except FileNotFoundError as exc:  # fail closed: remembered, never raised
            self.load_error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            self._fail_reason = CALENDAR_EMPTY_OR_INVALID

    @property
    def version(self) -> str | None:
        return None if self._cal is None else self._cal.version

    @property
    def valid_through_utc(self) -> datetime | None:
        return None if self._cal is None else self._cal.valid_through_utc

    @property
    def events(self) -> Sequence[MacroEvent]:
        return () if self._cal is None else self._cal.events

    def calendar_ok(self, now_utc: datetime, wall_clock_utc: datetime | None = None) -> bool:
        """Calendar loaded and covering ``now_utc`` (and ``wall_clock_utc`` when given)."""
        cal = self._cal
        if cal is None:
            return False
        stamps = [self._now(now_utc)]
        if wall_clock_utc is not None:
            stamps.append(self._now(wall_clock_utc))
        return all(cal.valid_from_utc <= t <= cal.valid_through_utc for t in stamps)

    @staticmethod
    def _now(now_utc: datetime) -> datetime:
        if not isinstance(now_utc, datetime) or now_utc.tzinfo is None:
            raise ValueError("now_utc must be a timezone-aware datetime")
        return now_utc.astimezone(UTC)

    def check(self, now_utc: datetime, wall_clock_utc: datetime | None = None) -> NewsCheck:
        """Blackout verdict for an entry at ``now_utc`` (bar time), optionally also requiring
        the live ``wall_clock_utc`` to lie inside the calendar's validity window."""
        try:
            now = self._now(now_utc)
            ok = self.calendar_ok(now, wall_clock_utc)
        except ValueError:
            return NewsCheck(True, "INVALID_TIME")
        if self._cal is None:
            return NewsCheck(True, self._fail_reason)
        if not ok:
            return NewsCheck(True, CALENDAR_EXPIRED_OR_MISSING)
        if ROLLOVER_START_UTC <= now.time() < ROLLOVER_END_UTC:
            return NewsCheck(True, ROLLOVER)
        assert self._cal is not None
        for ev in self._cal.events:
            if ev.time_utc - self.pre <= now <= ev.time_utc + self.post:
                return NewsCheck(True, f"EVENT_{ev.name}@{ev.time_utc:%Y-%m-%dT%H:%MZ}")
            if ev.time_utc - self.pre > now:
                break  # sorted: every later event is further away
        return NewsCheck(False, CLEAR)
