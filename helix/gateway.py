"""Telegram gateway: talk to Helix from a Telegram chat (stdlib long polling).

Configure a bot token (from @BotFather) and run::

    helix gateway telegram

Token lookup order: ``--token`` flag, ``TELEGRAM_BOT_TOKEN`` / the configured
``gateway.telegram.token_env`` environment variable, then ``gateway.telegram.token``
in ``~/.helix/config.json``. Each chat keeps its own saved session
(``telegram_<chat_id>``), so conversations survive restarts.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from helix.providers.base import Message
from helix.sessions import SessionError, SessionStore

TELEGRAM_API = "https://api.telegram.org"
MAX_MESSAGE_CHARS = 4000


class TelegramError(Exception):
    """Raised when the Telegram Bot API returns an error."""


def _chunks(text: str, size: int = MAX_MESSAGE_CHARS) -> List[str]:
    text = text or ""
    if len(text) <= size:
        return [text] if text else []
    chunks: List[str] = []
    while text:
        cut = text.rfind("\n", 0, size)
        if cut <= 0:
            cut = size
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return chunks


class TelegramClient:
    """Tiny Bot API client using only urllib."""

    def __init__(self, token: str, base_url: str = TELEGRAM_API, timeout: float = 45.0):
        if not (token or "").strip():
            raise ValueError("Telegram bot token is empty")
        self.token = token.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def _call(
        self, method: str, payload: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None
    ) -> Any:
        url = f"{self.base_url}/bot{self.token}/{method}"
        data = json.dumps(payload or {}).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, method="POST", headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                body = json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise TelegramError(f"Telegram {method} failed: HTTP {exc.code}: {detail}")
        except urllib.error.URLError as exc:
            raise TelegramError(f"Telegram {method} network error: {exc.reason}")
        except json.JSONDecodeError:
            raise TelegramError(f"Telegram {method} returned invalid JSON")
        if not isinstance(body, dict) or not body.get("ok"):
            description = body.get("description") if isinstance(body, dict) else str(body)[:200]
            raise TelegramError(f"Telegram {method} error: {description}")
        return body.get("result")

    def get_updates(
        self, offset: int = 0, timeout: int = 25, allowed_updates: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {"timeout": int(timeout)}
        if offset:
            payload["offset"] = int(offset)
        if allowed_updates:
            payload["allowed_updates"] = allowed_updates
        result = self._call("getUpdates", payload, timeout=int(timeout) + 15)
        return [update for update in (result or []) if isinstance(update, dict)]

    def send_message(self, chat_id: int, text: str) -> None:
        for chunk in _chunks(text):
            self._call(
                "sendMessage",
                {"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True},
            )


Responder = Callable[[int, str], str]


def run_telegram(
    client: Any,
    respond: Responder,
    *,
    poll_timeout: int = 25,
    max_iterations: Optional[int] = None,
    stop_event: Optional[threading.Event] = None,
    error_stream=None,
) -> None:
    """Long-poll Telegram updates and dispatch each text message to *respond*."""
    error_stream = error_stream or sys.stderr
    offset = 0
    iterations = 0
    while True:
        if stop_event is not None and stop_event.is_set():
            break
        try:
            updates = client.get_updates(offset, timeout=poll_timeout)
        except KeyboardInterrupt:
            break
        except TelegramError as exc:
            print(f"gateway: {exc}", file=error_stream)
            time.sleep(2)
            updates = []
        for update in updates:
            try:
                offset = max(offset, int(update.get("update_id", 0)) + 1)
            except (TypeError, ValueError):
                pass
            message = update.get("message") or update.get("edited_message") or {}
            if not isinstance(message, dict):
                continue
            chat = message.get("chat") or {}
            chat_id = chat.get("id") if isinstance(chat, dict) else None
            text = (message.get("text") or message.get("caption") or "").strip()
            if chat_id is None or not text:
                continue
            try:
                reply = respond(int(chat_id), text)
            except Exception as exc:  # keep the gateway alive on handler errors
                reply = f"Helix hit an error: {type(exc).__name__}: {exc}"
            if reply:
                try:
                    client.send_message(int(chat_id), reply)
                except TelegramError as exc:
                    print(f"gateway: {exc}", file=error_stream)
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            break


HELP_TEXT = (
    "Helix Telegram gateway\n"
    "Send any message to talk to Helix with workspace tools enabled.\n"
    "/new — start a fresh conversation\n"
    "/help — show this message"
)


class ChatResponder:
    """Per-chat conversation handler backed by the session store."""

    def __init__(
        self,
        agent_factory: Callable[[], Any],
        store: SessionStore,
        session_prefix: str = "telegram_",
    ) -> None:
        self.agent_factory = agent_factory
        self.store = store
        self.session_prefix = session_prefix

    def session_name(self, chat_id: int) -> str:
        return f"{self.session_prefix}{chat_id}"

    def __call__(self, chat_id: int, text: str) -> str:
        command = text.split()[0].lower() if text.startswith("/") else ""
        if command in ("/start", "/help"):
            return HELP_TEXT
        if command in ("/new", "/reset"):
            name = self.session_name(chat_id)
            if self.store.exists(name):
                try:
                    self.store.delete(name)
                except SessionError:
                    pass
            return "Started a fresh conversation."
        if command == "/id":
            return f"chat id: {chat_id}"

        agent, resolved = self.agent_factory()
        name = self.session_name(chat_id)
        history: List[Message] = []
        if self.store.exists(name):
            try:
                history = self.store.load(name)["messages"]
            except SessionError:
                history = []
        messages = agent.run(text, history=history)
        try:
            self.store.save(
                name,
                messages,
                meta={
                    "provider": resolved.provider,
                    "model": resolved.model,
                    "chat_id": chat_id,
                },
            )
        except SessionError:
            pass
        for message in reversed(messages):
            if message.role == "assistant" and message.content.strip():
                return message.content.strip()
        return "(no answer)"
