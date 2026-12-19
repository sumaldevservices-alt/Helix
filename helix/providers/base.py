"""Common provider interface and message / turn types for Helix."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class ProviderError(Exception):
    """Raised when a provider request fails or returns an unexpected payload."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageData:
    """A base64-encoded image attachment for a user message."""

    media_type: str
    data: str


@dataclass
class Message:
    """Provider-agnostic conversation message."""

    role: str  # "user" or "assistant"
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    images: List[ImageData] = field(default_factory=list)


@dataclass
class Turn:
    """One assistant response."""

    text: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"  # end_turn | tool_use | max_tokens
    usage: Dict[str, Any] = field(default_factory=dict)
    raw: Optional[Dict[str, Any]] = None


class BaseProvider:
    name = "base"

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str = "",
        timeout: float = 120.0,
        max_tokens: int = 2048,
        temperature: Optional[float] = 0.7,
        retries: int = 3,
        retry_backoff: float = 0.5,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = (base_url or "").rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.retries = max(1, int(retries))
        self.retry_backoff = max(0.0, float(retry_backoff))

    def complete(
        self,
        messages: List[Message],
        system: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> Turn:
        raise NotImplementedError

    def stream(
        self,
        messages: List[Message],
        system: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> Turn:
        """Return a Turn, calling ``on_text(delta)`` as text arrives.

        The default implementation falls back to one non-streaming request and
        emits the finished text as a single delta; providers override this with
        real server-sent-event streaming.
        """
        turn = self.complete(messages, system=system, tools=tools, max_tokens=max_tokens)
        if turn.text and on_text is not None:
            on_text(turn.text)
        return turn

    def _stream_sse(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        on_event: Callable[[Dict[str, Any]], None],
    ) -> None:
        """POST a streaming request, decode server-sent events, call *on_event*."""
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                **headers,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                pending: List[str] = []

                def dispatch() -> None:
                    if not pending:
                        return
                    raw = "\n".join(pending)
                    pending.clear()
                    if raw.strip() == "[DONE]":
                        return
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError:
                        raise ProviderError(
                            f"{self.name} returned an invalid stream event: {raw[:200]}"
                        )
                    if isinstance(event, dict):
                        on_event(event)

                for raw_line in response:
                    line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                    if not line:
                        dispatch()
                        continue
                    if line.startswith(":"):
                        continue  # SSE comment / keep-alive
                    if line.startswith("data:"):
                        pending.append(line[5:].lstrip())
                dispatch()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise ProviderError(
                f"{self.name} API error {exc.code}: {detail}", status=exc.code
            )
        except urllib.error.URLError as exc:
            raise ProviderError(f"{self.name} network error: {exc.reason}")

    def _post_json(
        self, url: str, headers: Dict[str, str], payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """POST JSON, retrying on network errors, 429 and 5xx with backoff."""
        attempt = 0
        while True:
            try:
                return self._request_json(url, headers, payload)
            except ProviderError as exc:
                attempt += 1
                status = exc.status
                retryable = status is None or status == 429 or status >= 500
                if not retryable or attempt >= self.retries:
                    raise
                if self.retry_backoff:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))

    def _request_json(
        self, url: str, headers: Dict[str, str], payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", **headers},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise ProviderError(
                f"{self.name} API error {exc.code}: {detail}", status=exc.code
            )
        except urllib.error.URLError as exc:
            raise ProviderError(f"{self.name} network error: {exc.reason}")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            raise ProviderError(f"{self.name} returned invalid JSON: {body[:300]}")
        if not isinstance(parsed, dict):
            raise ProviderError(f"{self.name} returned an unexpected payload")
        error = parsed.get("error")
        if error:
            if isinstance(error, dict):
                message = error.get("message") or json.dumps(error)[:300]
            else:
                message = str(error)
            raise ProviderError(f"{self.name} API error: {str(message)[:300]}")
        return parsed
