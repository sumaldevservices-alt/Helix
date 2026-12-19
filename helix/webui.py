"""Local web UI for Helix: a zero-dependency chat interface served by http.server.

Run ``helix web`` and open http://127.0.0.1:8765. The page, styles and scripts are
embedded in this module (no CDN, no build step); responses stream to the browser
over Server-Sent Events while the agent works, with tool calls shown inline.
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from helix import __version__
from helix.config import helix_home
from helix.providers.base import Message
from helix.sessions import SessionError, SessionStore
from helix.skills import discover

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 2 * 1024 * 1024
SESSION_PREFIX = "web_"

#: Inline Helix double-helix mark (no external asset, works offline).
_LOGO_MARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" aria-hidden="true">'
    '<defs><linearGradient id="hx-gold" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#FFE066"/><stop offset=".5" stop-color="#FFD700"/>'
    '<stop offset="1" stop-color="#CD7F32"/></linearGradient>'
    '<linearGradient id="hx-amber" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#FFBF00"/><stop offset="1" stop-color="#B8732A"/>'
    "</linearGradient></defs>"
    '<g fill="none" stroke="url(#hx-gold)" stroke-width="26" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="256,112 284,124 308,136 324,148 330,160 324,172 308,184 284,196 256,208 228,220 '
    '204,232 188,244 182,256 188,268 204,280 228,292 256,304 284,316 308,328 324,340 330,352 324,364 '
    '308,376 284,388 256,400"/>'
    '<polyline points="256,112 228,124 204,136 188,148 182,160 188,172 204,184 228,196 256,208 284,220 '
    '308,232 324,244 330,256 324,268 308,280 284,292 256,304 228,316 204,328 188,340 182,352 188,364 '
    '204,376 228,388 256,400"/></g>'
    '<g stroke="url(#hx-amber)" stroke-width="14" stroke-linecap="round">'
    '<line x1="189" y1="147" x2="323" y2="147"/><line x1="233" y1="198" x2="279" y2="198"/>'
    '<line x1="182" y1="256" x2="330" y2="256"/><line x1="233" y1="314" x2="279" y2="314"/>'
    '<line x1="189" y1="365" x2="323" y2="365"/></g>'
    '<g fill="#FFF3B0"><circle cx="256" cy="112" r="10"/><circle cx="256" cy="400" r="10"/></g>'
    "</svg>"
)
_LOGO_MARK_DATA = "data:image/svg+xml," + urllib.parse.quote(_LOGO_MARK_SVG, safe="")


def _update_payload() -> Optional[Dict[str, Any]]:
    """Update status for the browser UI, or None when the check has not finished."""
    try:
        from helix import update_check

        info = update_check.current_result()
        if not info:
            return None
        return {
            "available": bool(info.get("available")),
            "behind": info.get("behind"),
            "current": info.get("current") or "",
            "latest": info.get("latest") or "",
            "latest_version": info.get("latest_version") or "",
            "notice": update_check.notice_text(info),
        }
    except Exception:
        return None


class WebError(Exception):
    """Raised for invalid web UI requests."""


def _sse(payload: Dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"


def _serialize_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """Message dicts shaped for the browser (tool calls paired by id on the client)."""
    out: List[Dict[str, Any]] = []
    for message in messages:
        out.append(
            {
                "role": message.role,
                "content": message.content or "",
                "tool_calls": [
                    {"id": call.id, "name": call.name, "arguments": call.arguments}
                    for call in message.tool_calls
                ],
                "tool_results": [
                    {
                        "tool_call_id": result.get("tool_call_id", ""),
                        "name": result.get("name", ""),
                        "content": str(result.get("content") or ""),
                        "is_error": bool(result.get("is_error")),
                    }
                    for result in message.tool_results
                ],
            }
        )
    return out


class WebApp:
    """State shared by the HTTP handler: agent factory, session store, workspace."""

    def __init__(
        self,
        agent_factory: Callable[[], Tuple[Any, Any]],
        store: SessionStore,
        workspace: Path,
        settings: Any,
    ) -> None:
        self.agent_factory = agent_factory
        self.store = store
        self.workspace = Path(workspace)
        self.settings = settings
        self._state_lock = threading.Lock()
        self._state_cache: Optional[Dict[str, Any]] = None
        self._save_lock = threading.Lock()

    # -- metadata -----------------------------------------------------------
    def state(self, refresh: bool = False) -> Dict[str, Any]:
        with self._state_lock:
            if self._state_cache is not None and not refresh:
                return self._state_cache
        try:
            agent, resolved = self.agent_factory()
        except Exception as exc:  # configuration problem: still render the page
            payload = {
                "version": __version__,
                "error": str(exc),
                "provider": getattr(self.settings, "provider", ""),
                "model": getattr(self.settings, "model", "") or "",
                "workspace": str(self.workspace),
                "sessions": self.store.list(),
                "tools": [],
                "skills": [],
                "stream": bool(getattr(self.settings, "stream", True)),
                "allow_shell": bool(getattr(self.settings, "allow_shell", False)),
                "update": _update_payload(),
            }
            with self._state_lock:
                self._state_cache = payload
            return payload
        tools = []
        for name in agent.registry.names():
            tool = agent.registry.get(name)
            tools.append(
                {
                    "name": name,
                    "description": tool.description if tool else "",
                    "needs_approval": bool(tool and tool.needs_approval),
                }
            )
        try:
            skills = [skill.name for skill in discover(self.workspace, helix_home())]
        except Exception:
            skills = []
        payload = {
            "version": __version__,
            "profile": os.getenv("HELIX_PROFILE") or "default",
            "provider": resolved.provider,
            "model": resolved.model,
            "workspace": str(self.workspace),
            "sessions": self.store.list(),
            "tools": tools,
            "skills": skills,
            "stream": bool(getattr(self.settings, "stream", True)),
            "allow_shell": bool(getattr(self.settings, "allow_shell", False)),
            "update": _update_payload(),
        }
        with self._state_lock:
            self._state_cache = payload
        return payload

    # -- sessions -----------------------------------------------------------
    def list_sessions(self) -> List[Dict[str, Any]]:
        return self.store.list()

    def load_session(self, name: str) -> Dict[str, Any]:
        try:
            data = self.store.load(name)
        except SessionError as exc:
            raise WebError(str(exc))
        return {
            "name": data.get("name", name),
            "saved_at": data.get("saved_at"),
            "meta": data.get("meta") or {},
            "messages": _serialize_messages(data["messages"]),
        }

    def delete_session(self, name: str) -> bool:
        try:
            return self.store.delete(name)
        except SessionError as exc:
            raise WebError(str(exc))

    # -- chat ---------------------------------------------------------------
    def _session_name(self, requested: Optional[str]) -> str:
        if not requested:
            return f"{SESSION_PREFIX}{secrets.token_hex(4)}"
        requested = str(requested).strip()
        try:
            self.store._path(requested)
        except SessionError as exc:
            raise WebError(str(exc))
        return requested

    def chat(self, message: str, session: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        """Yield SSE event dicts for one user message."""
        message = (message or "").strip()
        if not message:
            yield {"type": "error", "message": "message is empty"}
            return
        try:
            name = self._session_name(session)
        except WebError as exc:
            yield {"type": "error", "message": str(exc)}
            return
        try:
            agent, resolved = self.agent_factory()
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return

        history: List[Message] = []
        if self.store.exists(name):
            try:
                history = self.store.load(name)["messages"]
            except SessionError:
                history = []

        yield {
            "type": "start",
            "session": name,
            "provider": resolved.provider,
            "model": resolved.model,
            "messages": len(history),
        }

        events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        started = time.monotonic()
        stats = {"tool_calls": 0, "errors": 0}
        tool_starts: Dict[str, float] = {}

        def on_text(text: str) -> None:
            if text:
                events.put({"type": "token", "text": text})

        def on_tool_call(call) -> None:
            stats["tool_calls"] += 1
            tool_starts[call.id or call.name] = time.monotonic()
            events.put(
                {
                    "type": "tool_call",
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.arguments,
                }
            )

        def on_tool_result(call, content: str, is_error: bool) -> None:
            duration = time.monotonic() - tool_starts.pop(call.id or call.name, time.monotonic())
            if is_error:
                stats["errors"] += 1
            events.put(
                {
                    "type": "tool_result",
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.arguments,
                    "content": content,
                    "is_error": bool(is_error),
                    "duration": round(duration, 2),
                }
            )

        agent.on_text = on_text
        agent.on_text_delta = on_text if getattr(self.settings, "stream", True) else None
        agent.on_tool_call = on_tool_call
        agent.on_tool_result = on_tool_result
        agent.on_stream_start = None
        agent.on_stream_end = None

        def worker() -> None:
            try:
                messages = agent.run(message, history=history)
            except Exception as exc:  # keep the browser informed, never hang
                events.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                events.put(None)
                return
            new_messages = messages[len(history):]
            failed = any(
                item.role == "assistant"
                and item.content.startswith("[provider error]")
                for item in new_messages
            )
            try:
                with self._save_lock:
                    self.store.save(
                        name,
                        messages,
                        meta={"provider": resolved.provider, "model": resolved.model},
                    )
            except SessionError as exc:
                events.put({"type": "error", "message": f"could not save session: {exc}"})
                events.put(None)
                return
            events.put(
                {
                    "type": "done",
                    "session": name,
                    "messages": len(messages),
                    "tool_calls": stats["tool_calls"],
                    "errors": stats["errors"],
                    "elapsed": round(time.monotonic() - started, 2),
                    "failed": failed,
                }
            )
            events.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        while True:
            event = events.get()
            if event is None:
                break
            yield event


def _origin_ok(headers) -> bool:
    origin = headers.get("Origin")
    if not origin:
        return True
    host = headers.get("Host", "")
    parsed = urllib.parse.urlsplit(origin)
    return parsed.netloc == host


def make_handler(app: WebApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"HelixWeb/{__version__}"

        def log_message(self, format, *args):  # noqa: A002 - keep the terminal quiet
            return

        # -- helpers --------------------------------------------------------
        def _send(
            self,
            status: int,
            body: bytes,
            content_type: str,
            close: bool = True,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(
                status,
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _path(self) -> str:
            return urllib.parse.urlsplit(self.path).path

        def _session_from_path(self) -> str:
            raw = self._path()[len("/api/sessions/"):]
            return urllib.parse.unquote(raw).strip("/")

        # -- routes ---------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            path = self._path()
            if path in ("/", "/index.html"):
                body = (
                    WEB_HTML.replace("{{VERSION}}", __version__)
                    .replace("{{LOGO_MARK}}", _LOGO_MARK_SVG)
                    .replace("{{LOGO_MARK_DATA}}", _LOGO_MARK_DATA)
                ).encode("utf-8")
                self._send(200, body, "text/html; charset=utf-8")
                return
            if path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
                return
            if path == "/api/state":
                self._json(200, app.state(refresh=True))
                return
            if path.startswith("/api/sessions/"):
                name = self._session_from_path()
                if not name:
                    self._json(400, {"error": "missing session name"})
                    return
                try:
                    self._json(200, app.load_session(name))
                except WebError as exc:
                    self._json(404, {"error": str(exc)})
                return
            self._json(404, {"error": "not found"})

        def do_DELETE(self) -> None:  # noqa: N802
            if not _origin_ok(self.headers):
                self._json(403, {"error": "cross-origin request blocked"})
                return
            if self._path().startswith("/api/sessions/"):
                name = self._session_from_path()
                try:
                    app.delete_session(name)
                except WebError as exc:
                    self._json(404, {"error": str(exc)})
                    return
                self._json(200, {"ok": True, "deleted": name})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self._path() != "/api/chat":
                self._json(404, {"error": "not found"})
                return
            if not _origin_ok(self.headers):
                self._json(403, {"error": "cross-origin request blocked"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self._json(400, {"error": "invalid request body size"})
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "request body must be valid JSON"})
                return
            if not isinstance(payload, dict):
                self._json(400, {"error": "request body must be a JSON object"})
                return
            message = str(payload.get("message") or "")
            session = payload.get("session")
            if session is not None:
                session = str(session)
            if not message.strip():
                self._json(400, {"error": "message is empty"})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            try:
                for event in app.chat(message, session):
                    self.wfile.write(_sse(event))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # browser stopped reading; the agent still saves the session

    return Handler


def create_server(app: WebApp, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
    """Create (but do not start) the threaded HTTP server."""
    server = ThreadingHTTPServer((host, int(port)), make_handler(app))
    server.daemon_threads = True
    return server


def serve(
    app: WebApp,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
    on_ready: Optional[Callable[[str], None]] = None,
) -> None:
    """Serve the web UI until interrupted (Ctrl+C)."""
    server = create_server(app, host, port)
    actual_host, actual_port = server.server_address[0], server.server_address[1]
    url = f"http://{actual_host}:{actual_port}/"
    if on_ready is not None:
        on_ready(url)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


WEB_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Helix — web UI</title>
<link rel="icon" href="{{LOGO_MARK_DATA}}">
<style>
:root {
  --bg: #0c0a07;
  --bg-2: #12100b;
  --panel: #17140e;
  --panel-2: #1d1912;
  --line: rgba(205, 127, 50, .28);
  --line-strong: rgba(255, 191, 0, .45);
  --gold: #FFD700;
  --amber: #FFBF00;
  --bronze: #CD7F32;
  --text: #FFF8DC;
  --muted: #a39c93;
  --faint: #6f6961;
  --green: #3DD68C;
  --red: #F87171;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Inter, sans-serif;
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0;
  background:
    radial-gradient(1100px 520px at 82% -8%, rgba(255, 191, 0, .09), transparent 60%),
    radial-gradient(900px 480px at -5% 110%, rgba(205, 127, 50, .10), transparent 55%),
    var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 15px;
  line-height: 1.55;
}
::selection { background: rgba(255, 191, 0, .28); }
* { scrollbar-width: thin; scrollbar-color: rgba(205, 127, 50, .45) transparent; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
  background: rgba(205, 127, 50, .38); border-radius: 8px;
  border: 2px solid transparent; background-clip: padding-box;
}
::-webkit-scrollbar-thumb:hover { background: rgba(255, 191, 0, .55); border: 2px solid transparent; background-clip: padding-box; }
button, textarea { font: inherit; color: inherit; }
.app { display: flex; height: 100vh; overflow: hidden; }

/* Sidebar */
.sidebar {
  width: 274px; flex: 0 0 274px; display: flex; flex-direction: column;
  background: linear-gradient(180deg, var(--panel), var(--bg-2));
  border-right: 1px solid var(--line);
}
.brand { display: flex; align-items: center; gap: 10px; padding: 18px 16px 14px; }
.brand-mark {
  width: 36px; height: 36px; border-radius: 10px; display: grid; place-items: center;
  background: linear-gradient(145deg, rgba(255, 215, 0, .22), rgba(205, 127, 50, .10));
  border: 1px solid var(--line-strong);
  box-shadow: 0 0 22px rgba(255, 191, 0, .12) inset;
}
.brand-mark svg { width: 30px; height: 30px; display: block; }
.brand-text b {
  display: block; letter-spacing: .14em; font-size: 13px; font-weight: 800;
  background: linear-gradient(90deg, var(--gold), var(--amber), var(--bronze));
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.brand-text span { font-size: 11px; color: var(--muted); }
.new-chat {
  margin: 4px 14px 10px; padding: 10px 12px; border-radius: 10px; cursor: pointer;
  background: linear-gradient(180deg, rgba(255, 191, 0, .16), rgba(205, 127, 50, .08));
  border: 1px solid var(--line-strong); color: var(--gold); font-weight: 650;
  display: flex; align-items: center; justify-content: center; gap: 8px;
  transition: transform .12s ease, box-shadow .12s ease;
}
.new-chat:hover { transform: translateY(-1px); box-shadow: 0 6px 22px rgba(255, 191, 0, .10); }
.side-label {
  padding: 8px 18px 6px; font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--faint);
}
.sessions { flex: 1; overflow-y: auto; padding: 0 10px 10px; }
.session-item {
  display: flex; align-items: center; gap: 8px; padding: 9px 10px; border-radius: 9px;
  cursor: pointer; color: var(--muted); border: 1px solid transparent;
}
.session-item:hover { background: rgba(255, 191, 0, .06); color: var(--text); }
.session-item.active { background: rgba(255, 191, 0, .10); border-color: var(--line); color: var(--text); }
.session-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 13.5px; }
.session-count { font-size: 11px; color: var(--faint); }
.session-del {
  border: 0; background: transparent; color: var(--faint); cursor: pointer; padding: 2px 4px;
  border-radius: 6px; opacity: 0; font-size: 13px;
}
.session-item:hover .session-del { opacity: 1; }
.session-del:hover { color: var(--red); background: rgba(248, 113, 113, .10); }
.side-empty { padding: 8px 10px; color: var(--faint); font-size: 12.5px; }
.side-foot { border-top: 1px solid var(--line); padding: 12px 16px; font-size: 12px; color: var(--muted); }
.side-foot .row { display: flex; justify-content: space-between; gap: 10px; padding: 2px 0; }
.side-foot .row span:last-child { color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 150px; }
.side-foot .row span.warn { color: var(--amber); font-weight: 650; }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--green); margin-right: 6px; box-shadow: 0 0 8px rgba(61, 214, 140, .7); }

/* Main */
.main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
.topbar {
  display: flex; align-items: center; gap: 12px; padding: 13px 22px;
  border-bottom: 1px solid var(--line); background: rgba(18, 16, 11, .72); backdrop-filter: blur(8px);
}
.menu-btn { display: none; border: 1px solid var(--line); background: transparent; border-radius: 8px; padding: 5px 9px; cursor: pointer; color: var(--gold); }
.topbar-title { flex: 1; font-weight: 650; font-size: 14px; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.topbar-title small { color: var(--faint); font-weight: 500; }
.model-pill {
  font-size: 12px; color: var(--muted); border: 1px solid var(--line); border-radius: 999px;
  padding: 4px 12px; white-space: nowrap; background: rgba(255, 191, 0, .04);
}
.banner {
  margin: 14px 22px 0; padding: 10px 14px; border-radius: 10px; border: 1px solid rgba(248, 113, 113, .4);
  background: rgba(248, 113, 113, .08); color: #ffd9d9; font-size: 13px; display: none;
}
.banner.show { display: block; }
.banner.info {
  border-color: var(--line-strong); background: rgba(255, 191, 0, .08); color: #ffe9a8;
}
.scroll { flex: 1; overflow-y: auto; scroll-behavior: smooth; }
.transcript { max-width: 860px; margin: 0 auto; padding: 26px 22px 34px; }

/* Empty state */
.empty { max-width: 720px; margin: 6vh auto 0; text-align: center; padding: 0 22px; }
.empty-glyph {
  width: 74px; height: 74px; margin: 0 auto 18px; border-radius: 20px; display: grid; place-items: center;
  border: 1px solid var(--line-strong);
  background: linear-gradient(145deg, rgba(255, 215, 0, .16), rgba(205, 127, 50, .07));
  box-shadow: 0 0 50px rgba(255, 191, 0, .12);
}
.empty-glyph svg { width: 56px; height: 56px; display: block; }
.empty h1 {
  margin: 0 0 8px; font-size: 30px; letter-spacing: -.01em;
  background: linear-gradient(90deg, var(--gold), var(--amber) 55%, var(--bronze));
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.empty p { margin: 0 auto 22px; color: var(--muted); max-width: 480px; }
.chips { display: flex; flex-wrap: wrap; gap: 10px; justify-content: center; }
.chip {
  border: 1px solid var(--line); background: rgba(23, 20, 14, .8); color: var(--text);
  border-radius: 999px; padding: 8px 15px; cursor: pointer; font-size: 13px; transition: all .12s ease;
}
.chip:hover { border-color: var(--line-strong); color: var(--gold); background: rgba(255, 191, 0, .07); }

/* Messages */
.msg { margin-bottom: 22px; }
.msg.user { display: flex; justify-content: flex-end; }
.msg.user .bubble {
  max-width: 82%; background: linear-gradient(180deg, rgba(255, 191, 0, .13), rgba(205, 127, 50, .07));
  border: 1px solid var(--line); border-radius: 14px 14px 4px 14px; padding: 10px 15px; white-space: pre-wrap;
  word-break: break-word;
}
.msg.assistant .who {
  display: flex; align-items: center; gap: 8px; margin-bottom: 8px; color: var(--amber);
  font-weight: 700; font-size: 13px; letter-spacing: .04em;
}
.msg.assistant .who::before {
  content: ""; width: 16px; height: 16px; flex: 0 0 16px; display: inline-block;
  background: url("{{LOGO_MARK_DATA}}") center / contain no-repeat;
}
.msg.assistant .who small { color: var(--faint); font-weight: 500; letter-spacing: 0; }
.msg.assistant .body { position: relative; }
.msg.assistant .body.streaming::after {
  content: "▍"; color: var(--amber); margin-left: 2px; animation: blink 1s steps(2) infinite;
}
@keyframes blink { 50% { opacity: 0; } }
.msg.assistant .foot { margin-top: 10px; color: var(--faint); font-size: 12px; }
.msg.error .body { color: #ffd9d9; border: 1px solid rgba(248, 113, 113, .35); background: rgba(248, 113, 113, .07); border-radius: 10px; padding: 10px 13px; }

/* Markdown */
.md > :first-child { margin-top: 0; }
.md > :last-child { margin-bottom: 0; }
.md p { margin: 0 0 10px; }
.md h1, .md h2, .md h3 { margin: 18px 0 8px; line-height: 1.3; color: var(--gold); }
.md h1 { font-size: 21px; } .md h2 { font-size: 18px; } .md h3 { font-size: 16px; }
.md ul, .md ol { margin: 4px 0 12px; padding-left: 22px; }
.md li { margin: 3px 0; }
.md code {
  font-family: var(--mono); font-size: 13px; background: rgba(255, 191, 0, .09);
  border: 1px solid rgba(205, 127, 50, .22); border-radius: 5px; padding: 1px 5px; color: #ffe9a8;
}
.md pre {
  margin: 10px 0 14px; padding: 13px 15px; border-radius: 10px; overflow-x: auto;
  background: #0a0906; border: 1px solid var(--line);
}
.md pre code { background: transparent; border: 0; padding: 0; color: #f3ead0; font-size: 13px; line-height: 1.55; }
.md blockquote { margin: 10px 0; padding: 6px 14px; border-left: 3px solid var(--bronze); color: var(--muted); background: rgba(205, 127, 50, .05); border-radius: 0 8px 8px 0; }
.md a { color: var(--amber); }

/* Tool rows */
.tools { margin: 4px 0 12px; display: flex; flex-direction: column; gap: 5px; }
.tool {
  border: 1px solid var(--line); border-radius: 9px; background: rgba(23, 20, 14, .72);
  font-size: 13px; overflow: hidden;
}
.tool-head { display: flex; align-items: center; gap: 8px; padding: 7px 11px; cursor: pointer; }
.tool-head .verb { font-weight: 650; color: var(--text); }
.tool-head .detail { color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; font-family: var(--mono); font-size: 12px; }
.tool-head .dur { color: var(--faint); font-size: 11.5px; }
.tool-head .status { width: 14px; text-align: center; }
.tool.pending .status { color: var(--amber); animation: spin 1s linear infinite; display: inline-block; }
@keyframes spin { to { transform: rotate(360deg); } }
.tool.error { border-color: rgba(248, 113, 113, .4); }
.tool.error .status, .tool.error .tag { color: var(--red); }
.tool .tag { font-size: 11.5px; color: var(--red); }
.tool-pre {
  display: none; margin: 0; padding: 10px 12px; border-top: 1px dashed var(--line);
  font-family: var(--mono); font-size: 12px; color: #d8cfba; white-space: pre-wrap; max-height: 220px; overflow: auto;
}
.tool.open .tool-pre { display: block; }

/* Composer */
.composer-wrap { border-top: 1px solid var(--line); background: rgba(18, 16, 11, .82); backdrop-filter: blur(8px); }
.composer { max-width: 860px; margin: 0 auto; padding: 14px 22px 16px; }
.input-box {
  display: flex; align-items: flex-end; gap: 10px; border: 1px solid var(--line); border-radius: 14px;
  background: var(--panel); padding: 8px 8px 8px 14px; transition: border-color .12s ease, box-shadow .12s ease;
}
.input-box:focus-within { border-color: var(--line-strong); box-shadow: 0 0 0 3px rgba(255, 191, 0, .08); }
textarea#prompt {
  flex: 1; resize: none; border: 0; outline: 0; background: transparent; padding: 8px 0;
  max-height: 190px; min-height: 24px; line-height: 1.5; color: var(--text);
}
textarea#prompt::placeholder { color: var(--faint); }
.send-btn {
  width: 38px; height: 38px; border-radius: 11px; border: 1px solid var(--line-strong); cursor: pointer;
  background: linear-gradient(180deg, rgba(255, 215, 0, .28), rgba(205, 127, 50, .16)); color: #1a1405;
  font-weight: 800; font-size: 16px; display: grid; place-items: center; transition: transform .12s ease, opacity .12s;
}
.send-btn:hover { transform: translateY(-1px); }
.send-btn:disabled { opacity: .45; cursor: default; transform: none; }
.send-btn.stop { color: var(--red); background: rgba(248, 113, 113, .12); border-color: rgba(248, 113, 113, .4); }
.hint { margin: 8px 2px 0; font-size: 11.5px; color: var(--faint); display: flex; justify-content: space-between; gap: 10px; }

@media (max-width: 820px) {
  .sidebar { position: fixed; inset: 0 auto 0 0; z-index: 30; transform: translateX(-102%); transition: transform .18s ease; }
  .sidebar.open { transform: none; box-shadow: 14px 0 40px rgba(0, 0, 0, .55); }
  .menu-btn { display: inline-block; }
  .model-pill { display: none; }
  .msg.user .bubble { max-width: 92%; }
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="brand">
      <div class="brand-mark">{{LOGO_MARK}}</div>
      <div class="brand-text"><b>HELIX AGENT</b><span>web ui · v{{VERSION}}</span></div>
    </div>
    <button class="new-chat" id="newChat" title="Start a new conversation">+ New chat</button>
    <div class="side-label">Sessions</div>
    <div class="sessions" id="sessions"></div>
    <div class="side-foot">
      <div class="row"><span><i class="dot"></i>Model</span><span id="footModel">—</span></div>
      <div class="row"><span>Workspace</span><span id="footWorkspace">—</span></div>
      <div class="row"><span>Tools</span><span id="footTools">—</span></div>
      <div class="row"><span>Update</span><span id="footUpdateVal">—</span></div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <button class="menu-btn" id="menuBtn">☰</button>
      <div class="topbar-title" id="topTitle">New conversation <small id="topSession"></small></div>
      <div class="model-pill" id="modelPill">—</div>
    </header>
    <div class="banner" id="banner"></div>
    <div class="banner info" id="updateBanner"></div>
    <div class="scroll" id="scroll">
      <div class="empty" id="empty">
        <div class="empty-glyph">{{LOGO_MARK}}</div>
        <h1>What are we building?</h1>
        <p>Helix can read and edit your workspace, search the web, delegate side tasks to sub-agents, run MCP tools and keep sessions saved locally.</p>
        <div class="chips">
          <button class="chip" data-prompt="Summarise this project: list the main files and what each one does.">Summarise this project</button>
          <button class="chip" data-prompt="Search the web for the latest Python release and summarise the highlights.">Search the web</button>
          <button class="chip" data-prompt="Create a file notes/todo.md with a short checklist for the next release.">Write a file</button>
          <button class="chip" data-prompt="Review the code in this workspace for likely bugs and suggest fixes.">Review the code</button>
        </div>
      </div>
      <div class="transcript" id="transcript"></div>
    </div>
    <div class="composer-wrap">
      <div class="composer">
        <div class="input-box">
          <textarea id="prompt" rows="1" placeholder="Message Helix…  (Enter to send · Shift+Enter for a new line)"></textarea>
          <button class="send-btn" id="send" title="Send">➜</button>
        </div>
        <div class="hint">
          <span id="hintLeft">Streaming answers · tools shown inline</span>
          <span>Local only · 127.0.0.1</span>
        </div>
      </div>
    </div>
  </main>
</div>

<script>
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const transcript = $("transcript"), empty = $("empty"), scroll = $("scroll");
  const promptEl = $("prompt"), sendBtn = $("send"), banner = $("banner");
  let currentSession = localStorage.getItem("helix.web.session") || null;
  let streaming = false, abortCtl = null, state = null;
  const toolMeta = {
    read_file: ["📖", "Read", "path"], write_file: ["✍️", "Write", "path"], append_file: ["✍️", "Append", "path"],
    replace_in_file: ["✏️", "Edit", "path"], list_dir: ["📁", "List", "path"], search_files: ["🔎", "Search", "pattern"],
    fetch_url: ["🌐", "Fetch", "url"], web_search: ["🔎", "Web search", "query"], run_command: ["💻", "Run", "command"],
    load_skill: ["📚", "Load skill", "name"], list_skills: ["📚", "List skills", ""], remember: ["🧠", "Remember", "text"],
    remember_user: ["🧠", "Remember user", "text"], delegate_task: ["🤝", "Delegate", "task"],
  };

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  }
  function inline(s) {
    return s
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>")
      .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  }
  function renderMarkdown(src) {
    const text = String(src == null ? "" : src).replace(/\r\n/g, "\n");
    const parts = text.split(/```/);
    let html = "";
    parts.forEach((part, index) => {
      if (index % 2 === 1) {
        const nl = part.indexOf("\n");
        const lang = nl >= 0 ? part.slice(0, nl).trim() : "";
        const code = nl >= 0 ? part.slice(nl + 1) : part;
        html += '<pre><code' + (lang ? ' data-lang="' + esc(lang) + '"' : "") + ">" + esc(code.replace(/\n$/, "")) + "</code></pre>";
        return;
      }
      const lines = part.split("\n");
      let out = "", listType = null;
      const closeList = () => { if (listType) { out += "</" + listType + ">"; listType = null; } };
      for (const raw of lines) {
        const line = raw.replace(/\s+$/, "");
        if (!line.trim()) { closeList(); continue; }
        let m;
        if ((m = line.match(/^(#{1,3})\s+(.*)$/))) { closeList(); out += "<h" + m[1].length + ">" + inline(esc(m[2])) + "</h" + m[1].length + ">"; continue; }
        if ((m = line.match(/^\s*[-*]\s+(.*)$/))) { if (listType !== "ul") { closeList(); out += "<ul>"; listType = "ul"; } out += "<li>" + inline(esc(m[1])) + "</li>"; continue; }
        if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) { if (listType !== "ol") { closeList(); out += "<ol>"; listType = "ol"; } out += "<li>" + inline(esc(m[1])) + "</li>"; continue; }
        if ((m = line.match(/^>\s?(.*)$/))) { closeList(); out += "<blockquote>" + inline(esc(m[1])) + "</blockquote>"; continue; }
        closeList();
        out += "<p>" + inline(esc(line)) + "</p>";
      }
      closeList();
      html += out;
    });
    return '<div class="md">' + html + "</div>";
  }

  function toast(text) { banner.textContent = text; banner.classList.add("show"); }
  function clearToast() { banner.classList.remove("show"); }
  function scrollBottom(force) {
    const near = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 180;
    if (force || near) scroll.scrollTop = scroll.scrollHeight;
  }
  function showEmpty(show) { empty.style.display = show ? "" : "none"; }

  function persistSession(name) {
    currentSession = name || null;
    if (name) localStorage.setItem("helix.web.session", name);
    else localStorage.removeItem("helix.web.session");
    $("topSession").textContent = name ? "· " + name : "";
    $("topTitle").firstChild.nodeValue = name ? "Session " : "New conversation ";
    document.querySelectorAll(".session-item").forEach((el) => el.classList.toggle("active", el.dataset.name === name));
  }

  async function refreshSessions() {
    try {
      const res = await fetch("/api/state");
      state = await res.json();
      applyState(state);
    } catch (err) { toast("Could not reach Helix server: " + err); }
  }

  function applyState(s) {
    $("footModel").textContent = (s.provider || "?") + " · " + (s.model || "?");
  $("modelPill").textContent = (s.provider || "?") + " · " + (s.model || "not configured");
  if (s.profile && s.profile !== "default") {
    $("modelPill").textContent += " · " + s.profile;
  }
  $("footWorkspace").textContent = s.workspace || "—";
  $("footWorkspace").title = s.workspace || "";
  $("footTools").textContent = (s.tools || []).length + " tools";
  $("topTitle").firstChild.nodeValue = currentSession ? "Session " : "New conversation ";
  $("topSession").textContent = currentSession ? "· " + currentSession : "";
  const up = s.update || null;
  const upVal = $("footUpdateVal"), upBannerBox = $("updateBanner");
  if (up && up.available) {
    upVal.textContent = up.behind ? ("⚠ " + up.behind + " behind") : "⚠ available";
    upVal.classList.add("warn");
    upVal.title = (up.notice || "Update available") + " — run: helix update";
    upBannerBox.textContent = "⚠ " + (up.notice ? up.notice.replace(/^⚠\s*/, "") : "update available — run helix update");
    upBannerBox.classList.add("show");
  } else if (up) {
    upVal.textContent = "up to date";
    upVal.classList.remove("warn");
    upVal.title = up.current ? ("local " + up.current) : "";
    upBannerBox.classList.remove("show");
  } else {
    upVal.textContent = "—";
    upVal.classList.remove("warn");
    upBannerBox.classList.remove("show");
  }
  if (s.error) toast("Configuration: " + s.error + " — run `helix setup` in a terminal.");
  else clearToast();
  renderSessions(s.sessions || []);
  }

  function renderSessions(sessions) {
    const box = $("sessions");
    box.innerHTML = "";
    if (!sessions.length) {
      const d = document.createElement("div");
      d.className = "side-empty";
      d.textContent = "No saved sessions yet.";
      box.appendChild(d);
      return;
    }
    for (const s of sessions) {
      const item = document.createElement("div");
      item.className = "session-item" + (s.name === currentSession ? " active" : "");
      item.dataset.name = s.name;
      item.innerHTML = '<span class="session-name"></span><span class="session-count">' + (s.messages || 0) + '</span><button class="session-del" title="Delete session">✕</button>';
      item.querySelector(".session-name").textContent = s.name;
      item.querySelector(".session-name").title = s.name + (s.model ? " · " + s.model : "");
      item.addEventListener("click", () => openSession(s.name));
      item.querySelector(".session-del").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        if (!confirm("Delete session " + s.name + "?")) return;
        await fetch("/api/sessions/" + encodeURIComponent(s.name), { method: "DELETE" });
        if (currentSession === s.name) startNewChat();
        refreshSessions();
      });
      box.appendChild(item);
    }
  }

  function addUserMessage(text) {
    showEmpty(false);
    const wrap = document.createElement("div");
    wrap.className = "msg user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
    transcript.appendChild(wrap);
    scrollBottom(true);
  }

  function createTurn(label) {
    showEmpty(false);
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";
    const who = document.createElement("div");
    who.className = "who";
    who.innerHTML = "Helix" + (label ? " <small>" + esc(label) + "</small>" : "");
    const tools = document.createElement("div");
    tools.className = "tools";
    const body = document.createElement("div");
    body.className = "body streaming";
    const foot = document.createElement("div");
    foot.className = "foot";
    wrap.appendChild(who); wrap.appendChild(tools); wrap.appendChild(body); wrap.appendChild(foot);
    transcript.appendChild(wrap);
    scrollBottom(true);
    return { wrap, who, tools, body, foot, raw: "", toolEls: {}, pendingRender: false, label };
  }

  function scheduleRender(turn) {
    if (turn.pendingRender) return;
    turn.pendingRender = true;
    requestAnimationFrame(() => {
      turn.pendingRender = false;
      turn.body.innerHTML = renderMarkdown(turn.raw);
      scrollBottom(false);
    });
  }

  function finishTurn(turn, ev) {
    turn.body.classList.remove("streaming");
    if (turn.raw) turn.body.innerHTML = renderMarkdown(turn.raw);
    turn.foot.textContent = [
      (ev.elapsed != null ? ev.elapsed.toFixed(1) + "s" : ""),
      ev.tool_calls ? ev.tool_calls + " tool call" + (ev.tool_calls === 1 ? "" : "s") : "",
      ev.errors ? ev.errors + " error" + (ev.errors === 1 ? "" : "s") : "",
    ].filter(Boolean).join(" · ");
  }

  function toolDetail(name, args) {
    const meta = toolMeta[name];
    args = args || {};
    if (meta) {
      if (meta[2] && args[meta[2]] != null) {
        const v = String(args[meta[2]]);
        return v.length > 64 ? v.slice(0, 64) + "…" : v;
      }
      if (name.startsWith("mcp_")) return ""; 
    }
    try { const s = JSON.stringify(args); return s === "{}" ? "" : (s.length > 64 ? s.slice(0, 64) + "…" : s); } catch (e) { return ""; }
  }

  function toolRow(turn, ev) {
    const meta = toolMeta[ev.name] || (ev.name.startsWith("mcp_") ? ["🔌", "MCP", ""] : ["●", (ev.name || "tool").replace(/_/g, " "), ""]);
    let el = turn.toolEls[ev.id || ev.name];
    if (!el) {
      el = document.createElement("div");
      el.className = "tool pending";
      el.innerHTML = '<div class="tool-head"><span class="status">◌</span><span class="verb"></span><span class="detail"></span><span class="dur"></span><span class="tag"></span></div><pre class="tool-pre"></pre>';
      el.querySelector(".verb").textContent = meta[1];
      el.querySelector(".detail").textContent = toolDetail(ev.name, ev.arguments);
      el.querySelector(".tool-head").addEventListener("click", () => el.classList.toggle("open"));
      turn.toolEls[ev.id || ev.name] = el;
      turn.tools.appendChild(el);
    }
    return el;
  }

  async function send(text) {
    text = (text || "").trim();
    if (!text || streaming) return;
    clearToast();
    addUserMessage(text);
    promptEl.value = ""; autoGrow();
    setStreaming(true);
    const turn = createTurn();
    const ctx = { turn, first: true };
    abortCtl = new AbortController();
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session: currentSession }),
        signal: abortCtl.signal,
      });
      if (!res.ok || !res.body) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || ("HTTP " + res.status));
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const frame = buffer.slice(0, cut); buffer = buffer.slice(cut + 2);
          for (const line of frame.split("\n")) {
            if (!line.startsWith("data:")) continue;
            let ev; try { ev = JSON.parse(line.slice(5).trim()); } catch (e) { continue; }
            handleEvent(ctx, ev);
          }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        turn.wrap.classList.add("error");
        turn.body.classList.remove("streaming");
        turn.body.innerHTML = "<p><strong>Error:</strong> " + esc(err.message || String(err)) + "</p>";
      } else {
        turn.body.classList.remove("streaming");
        turn.foot.textContent = "stopped";
      }
    } finally {
      setStreaming(false);
      refreshSessions();
      promptEl.focus();
    }
  }

  function handleEvent(ctx, ev) {
    const turn = ctx.turn;
    if (ev.type === "start") {
      if (ev.session && ev.session !== currentSession) persistSession(ev.session);
      turn.who.innerHTML = "Helix <small>" + esc((ev.provider || "") + " · " + (ev.model || "")) + "</small>";
    } else if (ev.type === "token") {
      turn.raw += ev.text || "";
      scheduleRender(turn);
    } else if (ev.type === "tool_call") {
      toolRow(turn, ev);
      scrollBottom(false);
    } else if (ev.type === "tool_result") {
      const el = toolRow(turn, ev);
      el.classList.remove("pending");
      if (ev.is_error) el.classList.add("error");
      el.querySelector(".status").textContent = ev.is_error ? "✗" : (toolMeta[ev.name] ? toolMeta[ev.name][0] : "✓");
      el.querySelector(".detail").textContent = toolDetail(ev.name, ev.arguments);
      el.querySelector(".dur").textContent = ev.duration >= 0.1 ? Number(ev.duration).toFixed(1) + "s" : "";
      el.querySelector(".tag").textContent = ev.is_error ? "[error]" : "";
      el.querySelector(".tool-pre").textContent = String(ev.content || "").slice(0, 4000);
      scrollBottom(false);
    } else if (ev.type === "error") {
      turn.wrap.classList.add("error");
      turn.body.classList.remove("streaming");
      turn.body.innerHTML = "<p><strong>Error:</strong> " + esc(ev.message || "request failed") + "</p>";
    } else if (ev.type === "done") {
      finishTurn(turn, ev);
    }
  }

  function renderHistory(messages) {
    transcript.innerHTML = "";
    const toolEls = {};
    for (const m of messages || []) {
      if (m.role === "user") {
        if (m.content) addUserMessage(m.content);
        for (const r of m.tool_results || []) {
          const el = toolEls[r.tool_call_id];
          if (!el) continue;
          el.classList.remove("pending");
          if (r.is_error) el.classList.add("error");
          el.querySelector(".status").textContent = r.is_error ? "✗" : (toolMeta[r.name] ? toolMeta[r.name][0] : "✓");
          el.querySelector(".tag").textContent = r.is_error ? "[error]" : "";
          el.querySelector(".tool-pre").textContent = String(r.content || "").slice(0, 4000);
        }
      } else if (m.role === "assistant") {
        if (!m.content && !(m.tool_calls || []).length) continue;
        const turn = createTurn();
        for (const c of m.tool_calls || []) {
          const el = toolRow(turn, { id: c.id, name: c.name, arguments: c.arguments });
          el.classList.remove("pending");
          el.querySelector(".status").textContent = "◌";
          toolEls[c.id] = el;
        }
        if (m.content) { turn.raw = m.content; turn.body.innerHTML = renderMarkdown(m.content); }
        turn.body.classList.remove("streaming");
      }
    }
    scrollBottom(true);
  }

  async function openSession(name) {
    if (streaming) return;
    try {
      const res = await fetch("/api/sessions/" + encodeURIComponent(name));
      if (!res.ok) throw new Error("session not found");
      const data = await res.json();
      persistSession(name);
      renderHistory(data.messages);
      $("sidebar").classList.remove("open");
    } catch (err) { toast("Could not load session: " + err.message); refreshSessions(); }
  }

  function startNewChat() {
    if (streaming) return;
    persistSession(null);
    transcript.innerHTML = "";
    showEmpty(true);
    promptEl.focus();
    document.querySelectorAll(".session-item").forEach((el) => el.classList.remove("active"));
  }

  function setStreaming(on) {
    streaming = on;
    sendBtn.disabled = on && false;
    sendBtn.classList.toggle("stop", on);
    sendBtn.textContent = on ? "■" : "➜";
    sendBtn.title = on ? "Stop" : "Send";
    promptEl.disabled = false;
  }

  function autoGrow() {
    promptEl.style.height = "auto";
    promptEl.style.height = Math.min(promptEl.scrollHeight, 190) + "px";
  }

  sendBtn.addEventListener("click", () => {
    if (streaming) { if (abortCtl) abortCtl.abort(); return; }
    send(promptEl.value);
  });
  promptEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); send(promptEl.value); }
  });
  promptEl.addEventListener("input", autoGrow);
  $("newChat").addEventListener("click", () => { startNewChat(); $("sidebar").classList.remove("open"); });
  $("menuBtn").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => send(chip.dataset.prompt)));
  document.addEventListener("click", (ev) => {
    const sb = $("sidebar");
    if (sb.classList.contains("open") && !sb.contains(ev.target) && ev.target.id !== "menuBtn") sb.classList.remove("open");
  });

  async function boot() {
    await refreshSessions();
    if (currentSession) {
      const res = await fetch("/api/sessions/" + encodeURIComponent(currentSession));
      if (res.ok) {
        const data = await res.json();
        persistSession(currentSession);
        renderHistory(data.messages);
        promptEl.focus();
        return;
      }
      persistSession(null);
    }
    showEmpty(true);
    promptEl.focus();
  }
  boot();
})();
</script>
</body>
</html>
"""
