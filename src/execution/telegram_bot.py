"""Telegram notifier + command controller (stdlib ``urllib.request``; no framework, no LLM).

Configuration is environment-only: ``AURA_TELEGRAM_BOT_TOKEN`` and ``AURA_TELEGRAM_CHAT_ID``.
If either is missing, :func:`notifier_from_env` returns a :class:`NullNotifier` (dry / offline
mode: alerts are dropped, no command is ever read).

Security: an inbound update is acted on ONLY if its ``chat.id`` equals the configured chat id;
every other chat is ignored silently (no reply, no state change). The token is never logged.

Commands (handled by :class:`CommandController`, transport-independent and unit-testable):

* ``/status``    equity, drawdown %, mode, pause / kill / halt state, last bar, model id
* ``/positions`` open trade details, or ``flat``
* ``/pause``     ``manual_paused = True`` (open trades keep being managed to their exits)
* ``/resume``    clears ``manual_paused`` ONLY - it can never clear the permanent 8 %
                 ``halt_latched`` or an active ``/kill``
* ``/kill``      ``kill_switch_active = True``: no new entries; the next processed bar flattens
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

from src.execution.state import SQLiteStateStore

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
_OFFSET_KEY: Final[str] = "telegram_update_offset"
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
    """Maps an authorised chat message to a store mutation + reply text."""

    store: SQLiteStateStore
    authorized_chat_id: str

    def handle(self, chat_id: object, text: str) -> str | None:
        """Return the reply, or ``None`` if the message is ignored (wrong chat / not a command)."""
        if str(chat_id) != str(self.authorized_chat_id) or not self.authorized_chat_id:
            return None
        cmd = text.strip().split()[0].split("@")[0].lower() if text.strip() else ""
        handlers: dict[str, Callable[[], str]] = {
            "/status": self._status,
            "/positions": self._positions,
            "/pause": self._pause,
            "/resume": self._resume,
            "/kill": self._kill,
        }
        fn = handlers.get(cmd)
        if fn is None:
            return None if not cmd.startswith("/") else (
                "Unknown command. Use /status /positions /pause /resume /kill"
            )
        return fn()

    def _state_line(self) -> str:
        a = self.store.load_account()
        flags = []
        if a.halt_latched:
            flags.append("HALT_LATCHED(8% DD, permanent)")
        if a.kill_switch_active:
            flags.append("KILL_SWITCH")
        if a.manual_paused:
            flags.append("PAUSED")
        return ", ".join(flags) if flags else "ACTIVE"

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

    def _pause(self) -> str:
        self.store.set_manual_paused(True)
        return "PAUSED: no new entries. Open positions keep their broker SL/TP/time exits."

    def _resume(self) -> str:
        self.store.set_manual_paused(False)
        a = self.store.load_account()
        if a.halt_latched or a.kill_switch_active:
            return (
                "Manual pause cleared, but trading stays BLOCKED: "
                f"{self._state_line()}. /resume cannot override the 8% halt or /kill."
            )
        return "RESUMED: entries allowed (every firewall rule still applies)."

    def _kill(self) -> str:
        self.store.activate_kill_switch()
        return "KILL SWITCH ACTIVE: any open position is flattened on the next bar; no entries."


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
        """Fetch pending updates once, act on authorised commands; returns commands handled."""
        offset = store.kv_get(_OFFSET_KEY) or "0"
        try:
            resp = self._call("getUpdates", {"offset": offset, "timeout": "0"})
        except Exception:
            return 0
        handled = 0
        updates = resp.get("result") if resp.get("ok") else None
        if not isinstance(updates, list):
            return 0
        for upd in updates:
            if not isinstance(upd, dict):
                continue
            update_id = upd.get("update_id")
            msg = upd.get("message") or upd.get("edited_message")
            if isinstance(msg, dict):
                chat = msg.get("chat")
                chat_id = chat.get("id") if isinstance(chat, dict) else None
                text = msg.get("text")
                if isinstance(text, str):
                    reply = controller.handle(chat_id, text)
                    if reply is not None:
                        handled += 1
                        self.send(reply)
            if isinstance(update_id, int):
                store.kv_set(_OFFSET_KEY, str(update_id + 1))  # ack even ignored updates
        return handled


def notifier_from_env(env: Mapping[str, str] | None = None) -> TelegramNotifier | NullNotifier:
    e = os.environ if env is None else env
    token = e.get(ENV_TOKEN, "").strip()
    chat = e.get(ENV_CHAT_ID, "").strip()
    if not token or not chat:
        return NullNotifier()
    return TelegramNotifier(token, chat)
