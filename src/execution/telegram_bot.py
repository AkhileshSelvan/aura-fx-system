"""Telegram notifier + command controller (stdlib ``urllib.request``; no framework, no LLM).

Configuration is environment-only: ``AURA_TELEGRAM_BOT_TOKEN`` and ``AURA_TELEGRAM_CHAT_ID``.
If either is missing, :func:`notifier_from_env` returns a :class:`NullNotifier` (dry / offline
mode: alerts are dropped, no command is ever read).

Security: an inbound update is acted on ONLY if ``chat.type == "private"`` AND ``chat.id`` AND
the sender ``from.id`` all equal the configured id; group chats and foreign senders are ignored
silently (no reply, no state change). Each command and its update-offset ack commit in one
SQLite transaction (no replay after a crash). The token is never logged.

Commands (handled by :class:`CommandController`, transport-independent and unit-testable):

* ``/status``    equity, drawdown %, mode, pause / kill / halt state, last bar, model id
* ``/positions`` open trade details, or ``flat``
* ``/pause``     ``manual_paused = True`` (open trades keep being managed to their exits)
* ``/resume``    clears ``manual_paused``; if neither ``halt_latched`` nor ``kill_switch_active``
                 is set it also clears the Stage 5 drift shield (``shadow_only_mode``). It can
                 never clear the permanent 8 % ``halt_latched`` or an active ``/kill``
* ``/kill``      ``kill_switch_active = True``: no new entries; the next processed bar flattens
* ``/model``     active Champion (id, data cutoff, SHA-256 prefix), ``shadow_only_mode``,
                 resolved shadow-signal count and the last promotion-audit decision
* ``/rollback``  restore the previous Champion (artifact re-verified on disk first; fails closed
                 if none / missing / tampered). Never touches ``halt_latched`` or ``/kill``
"""

from __future__ import annotations

import json
import os
import sqlite3
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, Protocol

from src.execution.state import SQLiteStateStore
from src.ml.registry import ModelRegistry, RegistryError

__all__ = [
    "ENV_CHAT_ID",
    "ENV_TOKEN",
    "CommandController",
    "Notifier",
    "NullNotifier",
    "TelegramNotifier",
    "notifier_from_env",
]

ENV_TOKEN: Final[str] = "AURA_TELEGRAM_BOT_TOKEN"
ENV_CHAT_ID: Final[str] = "AURA_TELEGRAM_CHAT_ID"
_API: Final[str] = "https://api.telegram.org/bot{token}/{method}"

#: ``(url, form_fields, timeout_s) -> decoded JSON`` - injectable for offline tests.
Transport = Callable[[str, Mapping[str, str], float], Mapping[str, Any]]


def _urllib_transport(url: str, fields: Mapping[str, str], timeout: float) -> Mapping[str, Any]:
    data = urllib.parse.urlencode(dict(fields)).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("unexpected Telegram response")
    return payload


class Notifier(Protocol):
    enabled: bool

    def send(self, text: str) -> bool: ...

    def poll_commands(self, controller: CommandController, store: SQLiteStateStore) -> int: ...


class NullNotifier:
    """Dry / offline mode: drops alerts, reads no commands."""

    enabled = False

    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, text: str) -> bool:
        self.sent.append(text)  # kept in memory for tests / dry-run printing
        return False

    def poll_commands(self, controller: CommandController, store: SQLiteStateStore) -> int:
        return 0


@dataclass(slots=True)
class CommandController:
    """Maps an authorised private-chat message to a store mutation + reply text."""

    store: SQLiteStateStore
    authorized_chat_id: str

    def is_authorized(self, *, chat_id: object, chat_type: object, from_id: object) -> bool:
        """Private chat only, and BOTH the chat and the sender must be the configured id."""
        allowed = str(self.authorized_chat_id).strip()
        return (
            bool(allowed)
            and chat_type == "private"
            and str(chat_id) == allowed
            and str(from_id) == allowed
        )

    def handle(
        self,
        text: str,
        *,
        chat_id: object,
        chat_type: object,
        from_id: object,
        sent_at_utc: datetime | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> str | None:
        """Return the reply, or ``None`` if ignored (unauthorised / not a command).

        ``conn``: the caller's open transaction (so the command and the Telegram offset commit
        together). ``sent_at_utc`` timestamps ``/kill`` (defaults to the wall clock).
        """
        if not self.is_authorized(chat_id=chat_id, chat_type=chat_type, from_id=from_id):
            return None
        cmd = text.strip().split()[0].split("@")[0].lower() if text.strip() else ""
        if cmd == "/status":
            return self._status()
        if cmd == "/positions":
            return self._positions()
        if cmd == "/pause":
            self.store.set_manual_paused(True, conn=conn)
            return "PAUSED: no new entries. Open positions keep their broker SL/TP/time exits."
        if cmd == "/resume":
            self.store.set_manual_paused(False, conn=conn)
            a = self.store.load_account()
            if a.halt_latched or a.kill_switch_active:
                return (
                    "Manual pause cleared, but trading stays BLOCKED: "
                    f"{self._state_line()}. /resume cannot override the 8% halt or /kill."
                )
            if a.shadow_only_mode:
                self.store.reset_drift_shield(conn=conn)
                return ("RESUMED: drift shield cleared (shadow-only mode OFF, drift window "
                        "re-armed); entries allowed (every firewall rule still applies).")
            return "RESUMED: entries allowed (every firewall rule still applies)."
        if cmd == "/model":
            return self._model()
        if cmd == "/rollback":
            try:
                restored = ModelRegistry(self.store).rollback_to_previous_champion(
                    "TELEGRAM_ROLLBACK", now_utc=sent_at_utc or datetime.now(UTC), conn=conn)
            except RegistryError as exc:
                return f"ROLLBACK REFUSED (fail-closed, nothing changed): {exc}"
            return (f"ROLLBACK DONE: active Champion is now {restored.model_id} (data cutoff "
                    f"{restored.data_cutoff_utc:%Y-%m-%d %H:%M}Z, sha256 "
                    f"{restored.sha256[:12]}..). Halt latch and /kill are unchanged: "
                    f"{self._state_line()}.")
        if cmd == "/kill":
            at = sent_at_utc or datetime.now(UTC)
            self.store.activate_kill_switch(at, conn=conn)
            return (
                f"KILL SWITCH ACTIVE (requested {at:%Y-%m-%d %H:%M:%S}Z): any open position is "
                "flattened at the first bar at/after that time; no new entries."
            )
        if cmd.startswith("/"):
            return ("Unknown command. Use /status /positions /pause /resume /kill /model "
                    "/rollback")
        return None

    def _state_line(self) -> str:
        a = self.store.load_account()
        flags = []
        if a.halt_latched:
            flags.append("HALT_LATCHED(8% DD, permanent)")
        if a.kill_switch_active:
            flags.append("KILL_SWITCH")
        if a.manual_paused:
            flags.append("PAUSED")
        if a.shadow_only_mode:
            flags.append("SHADOW_ONLY(drift)")
        return ", ".join(flags) if flags else "ACTIVE"

    def _model(self) -> str:
        reg = ModelRegistry(self.store)
        a = self.store.load_account()
        try:
            champ = reg.champion()
        except RegistryError as exc:
            champ, err = None, str(exc)
        else:
            err = "registry empty"
        resolved = self.store.shadow_counts().get("RESOLVED", 0)
        last = reg.audit_log(limit=1)
        last_line = (f"{last[0].decision.value} {last[0].timestamp_utc:%Y-%m-%d %H:%M}Z: "
                     f"{last[0].reason[:160]}" if last else "-")
        shield = f"ON ({a.shadow_only_reason})" if a.shadow_only_mode else "OFF"
        if champ is None:
            head = f"Champion: NONE ({err})"
        else:
            head = (f"Champion: {champ.model_id}\n"
                    f"data cutoff {champ.data_cutoff_utc:%Y-%m-%d %H:%M}Z | sha256 "
                    f"{champ.sha256[:12]}.. | previous {champ.previous_champion_id or '-'}")
        return (f"{head}\nshadow_only_mode: {shield}\n"
                f"resolved shadow signals: {resolved}\nlast promotion audit: {last_line}")

    def _status(self) -> str:
        a = self.store.load_account()
        last = f"{a.last_processed_bar_utc:%Y-%m-%d %H:%M}Z" if a.last_processed_bar_utc else "-"
        return (
            f"AURA paper | mode {a.account_mode.value}\n"
            f"equity {a.equity:.2f} (mark {a.last_close_equity:.2f}) | DD {a.drawdown_pct():.2f}%"
            f" | consec losses {a.consecutive_losses}\n"
            f"state: {self._state_line()}\n"
            f"last bar: {last} | model: {a.model_id or '-'}"
        )

    def _positions(self) -> str:
        pos = self.store.load_open_positions()
        if not pos:
            return "flat (no open positions)"
        return "\n".join(
            f"{p.symbol} {'BUY' if p.direction == 1 else 'SELL'} {p.lots} @ {p.entry_price} | "
            f"SL {p.broker_hard_sl} TP {p.broker_hard_tp} | risk {p.risk_amount:.2f} | "
            f"time exit {p.vertical_exit_utc:%Y-%m-%d %H:%M}Z"
            for p in pos
        )


class TelegramNotifier:
    """Bot API client (``sendMessage`` / ``getUpdates``) restricted to one chat id."""

    enabled = True

    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        transport: Transport | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        if not token or not chat_id:
            raise ValueError("token and chat_id are required")
        self._token = token
        self.chat_id = str(chat_id)
        self._transport = transport or _urllib_transport
        self._timeout = timeout_s

    def __repr__(self) -> str:  # never leak the token
        return f"TelegramNotifier(chat_id={self.chat_id!r})"

    def _call(self, method: str, fields: Mapping[str, str]) -> Mapping[str, Any]:
        return self._transport(_API.format(token=self._token, method=method), fields,
                               self._timeout)

    def send(self, text: str) -> bool:
        try:
            resp = self._call("sendMessage", {"chat_id": self.chat_id, "text": text[:4000]})
        except Exception:
            return False  # alerting must never crash the trading loop
        return bool(resp.get("ok"))

    def poll_commands(self, controller: CommandController, store: SQLiteStateStore) -> int:
        """Fetch pending updates once and act on authorised commands.

        Each update's command effect and the offset advance commit in ONE SQLite transaction,
        so an interruption can never replay (or lose the ack of) a command. Replies are sent
        after the commit. Returns the number of commands handled.
        """
        last = store.last_telegram_update_id()
        offset = "0" if last is None else str(last + 1)
        try:
            resp = self._call("getUpdates", {"offset": offset, "timeout": "0"})
        except Exception:
            return 0
        updates = resp.get("result") if resp.get("ok") else None
        if not isinstance(updates, list):
            return 0
        handled = 0
        for upd in sorted((u for u in updates if isinstance(u, dict)
                           and isinstance(u.get("update_id"), int)),
                          key=lambda u: int(u["update_id"])):
            reply: str | None = None
            with store.telegram_update(int(upd["update_id"])) as tx:
                if tx is None:
                    continue  # already applied before a crash: never replay
                msg = upd.get("message") or upd.get("edited_message")
                if isinstance(msg, dict) and isinstance(msg.get("text"), str):
                    raw_chat, raw_from = msg.get("chat"), msg.get("from")
                    chat: dict[str, Any] = raw_chat if isinstance(raw_chat, dict) else {}
                    sender: dict[str, Any] = raw_from if isinstance(raw_from, dict) else {}
                    sent = msg.get("date")
                    sent_at = (datetime.fromtimestamp(sent, UTC)
                               if isinstance(sent, int) and not isinstance(sent, bool) else None)
                    reply = controller.handle(
                        str(msg["text"]), chat_id=chat.get("id"), chat_type=chat.get("type"),
                        from_id=sender.get("id"), sent_at_utc=sent_at, conn=tx,
                    )
            if reply is not None:
                handled += 1
                self.send(reply)
        return handled


def notifier_from_env(env: Mapping[str, str] | None = None) -> TelegramNotifier | NullNotifier:
    e = os.environ if env is None else env
    token = e.get(ENV_TOKEN, "").strip()
    chat = e.get(ENV_CHAT_ID, "").strip()
    if not token or not chat:
        return NullNotifier()
    return TelegramNotifier(token, chat)
