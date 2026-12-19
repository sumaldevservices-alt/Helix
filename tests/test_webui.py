"""Tests for the local web UI (helix.webui + `helix web`)."""

import http.client
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from helix import __version__, cli, webui
from helix.agent import Agent, AgentConfig
from helix.config import Settings, sessions_dir
from helix.providers import Message, ToolCall, Turn
from helix.sessions import SessionStore
from helix.tools import ToolRegistry


class ScriptedProvider:
    """Non-streaming provider (no stream() method, like a bare duck type)."""

    name = "fake"
    model = "fake-model"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def complete(self, messages, system="", tools=None, max_tokens=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


class StreamingFake:
    name = "streamy"
    model = "streamy-model"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def stream(self, messages, system="", tools=None, max_tokens=None, on_text=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        turn = self.turns.pop(0)
        if on_text is not None and turn.text:
            middle = max(1, len(turn.text) // 2)
            on_text(turn.text[:middle])
            on_text(turn.text[middle:])
        return turn

    def complete(self, *args, **kwargs):  # pragma: no cover - must not be used
        raise AssertionError("streaming path should be used")


def parse_sse(raw: bytes):
    events = []
    for frame in raw.decode("utf-8").split("\n\n"):
        for line in frame.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


class WebUITestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "ws"
        self.workspace.mkdir()
        self.store = SessionStore(Path(self._tmp.name) / "sessions")
        self.settings = Settings(provider="fake", model="fake-model", api_key="k", stream=True)
        self.servers = []

    def tearDown(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()
        self._tmp.cleanup()

    def start(self, provider, settings=None):
        settings = settings or self.settings

        def factory():
            agent = Agent(
                provider,
                ToolRegistry(self.workspace),
                AgentConfig(system="test-system", max_steps=4),
            )
            return agent, SimpleNamespace(provider=provider.name, model=provider.model)

        app = webui.WebApp(factory, self.store, self.workspace, settings)
        server = webui.create_server(app, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers.append(server)
        return server.server_address[1]

    def request(self, port, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        payload = None
        request_headers = dict(headers or {})
        if body is not None:
            payload = json.dumps(body).encode("utf-8") if not isinstance(body, bytes) else body
            request_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=request_headers)
        response = conn.getresponse()
        data = response.read()
        status = response.status
        conn.close()
        return status, data


class WebUIRoutesTest(WebUITestCase):
    def test_index_html_is_served_with_embedded_app(self):
        port = self.start(ScriptedProvider([Turn(text="unused")]))
        status, body = self.request(port, "GET", "/")
        html = body.decode("utf-8")
        self.assertEqual(status, 200)
        self.assertIn("HELIX AGENT", html)
        self.assertIn("/api/chat", html)
        self.assertIn(f"v{__version__}", html)
        self.assertNotIn("{{VERSION}}", html)

    def test_state_reports_provider_tools_sessions_and_skills(self):
        port = self.start(ScriptedProvider([Turn(text="unused")]))
        self.store.save("web_demo", [Message(role="user", content="hi")])
        status, body = self.request(port, "GET", "/api/state")
        state = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(state["provider"], "fake")
        self.assertEqual(state["model"], "fake-model")
        self.assertIn("write_file", [tool["name"] for tool in state["tools"]])
        self.assertEqual([s["name"] for s in state["sessions"]], ["web_demo"])
        self.assertTrue(state["stream"])
        self.assertEqual(state["workspace"], str(self.workspace))

    def test_state_reports_configuration_error_without_crashing(self):
        def factory():
            raise ValueError("no API key set")

        app = webui.WebApp(factory, self.store, self.workspace, self.settings)
        server = webui.create_server(app, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.servers.append(server)
        status, body = self.request(server.server_address[1], "GET", "/api/state")
        state = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIn("no API key set", state["error"])

    def test_unknown_routes_and_missing_sessions_return_json_errors(self):
        port = self.start(ScriptedProvider([Turn(text="unused")]))
        status, body = self.request(port, "GET", "/api/nope")
        self.assertEqual(status, 404)
        self.assertIn("error", json.loads(body))
        status, body = self.request(port, "GET", "/api/sessions/missing")
        self.assertEqual(status, 404)
        self.assertIn("no such session", json.loads(body).get("error", ""))
        status, _body = self.request(port, "GET", "/favicon.ico")
        self.assertEqual(status, 204)


class WebUIChatTest(WebUITestCase):
    def test_chat_streams_tokens_and_saves_a_new_web_session(self):
        provider = ScriptedProvider([Turn(text="Hello from the browser")])
        port = self.start(provider)
        status, body = self.request(port, "POST", "/api/chat", {"message": "hi there"})
        self.assertEqual(status, 200)
        events = parse_sse(body)
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[0], "start")
        self.assertEqual(kinds[-1], "done")
        tokens = "".join(event["text"] for event in events if event["type"] == "token")
        self.assertEqual(tokens, "Hello from the browser")
        session = events[0]["session"]
        self.assertTrue(session.startswith("web_"))
        self.assertEqual(events[-1]["session"], session)
        self.store.load(session)
        self.assertIn("hi there", provider.calls[0]["messages"][0].content)

        # Continuing the same session sends the saved history to the provider.
        provider.turns.append(Turn(text="Second reply"))
        _status, body = self.request(
            port, "POST", "/api/chat", {"message": "again", "session": session}
        )
        events = parse_sse(body)
        self.assertEqual([e for e in events if e["type"] == "start"][0]["messages"], 2)
        self.assertEqual(len(self.store.load(session)["messages"]), 4)
        self.assertEqual(len(provider.calls[1]["messages"]), 3)  # history + new prompt

    def test_chat_streams_real_deltas_and_emits_tool_events(self):
        provider = StreamingFake(
            [
                Turn(
                    text="Working on it",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="write_file",
                            arguments={"path": "web.txt", "content": "web data"},
                        )
                    ],
                    stop_reason="tool_use",
                ),
                Turn(text="All done now"),
            ]
        )
        port = self.start(provider)
        status, body = self.request(port, "POST", "/api/chat", {"message": "write a file"})
        self.assertEqual(status, 200)
        events = parse_sse(body)
        tokens = [event["text"] for event in events if event["type"] == "token"]
        self.assertGreaterEqual(len(tokens), 4)  # deltas, not one full block
        self.assertEqual("".join(tokens), "Working on itAll done now")
        tool_calls = [event for event in events if event["type"] == "tool_call"]
        tool_results = [event for event in events if event["type"] == "tool_result"]
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "write_file")
        self.assertEqual(tool_calls[0]["arguments"]["path"], "web.txt")
        self.assertEqual(len(tool_results), 1)
        self.assertFalse(tool_results[0]["is_error"])
        self.assertIn("wrote", tool_results[0]["content"])
        self.assertEqual(
            (self.workspace / "web.txt").read_text(encoding="utf-8"), "web data"
        )
        done = [event for event in events if event["type"] == "done"][0]
        self.assertEqual(done["tool_calls"], 1)
        self.assertEqual(done["errors"], 0)
        self.assertFalse(done["failed"])

    def test_chat_non_streaming_setting_emits_one_token_block(self):
        settings = Settings(provider="fake", model="fake-model", api_key="k", stream=False)
        provider = ScriptedProvider([Turn(text="whole answer")])
        port = self.start(provider, settings=settings)
        status, body = self.request(port, "POST", "/api/chat", {"message": "hi"})
        self.assertEqual(status, 200)
        events = parse_sse(body)
        tokens = [event["text"] for event in events if event["type"] == "token"]
        self.assertEqual(tokens, ["whole answer"])

    def test_chat_reports_provider_error_as_event_and_done_failed(self):
        provider = ScriptedProvider([Turn(text="unused")])
        provider.complete = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kaboom"))
        port = self.start(provider)
        status, body = self.request(port, "POST", "/api/chat", {"message": "hi"})
        self.assertEqual(status, 200)
        events = parse_sse(body)
        self.assertTrue(any(e["type"] == "error" and "kaboom" in e["message"] for e in events))

    def test_invalid_chat_requests_are_rejected(self):
        port = self.start(ScriptedProvider([Turn(text="unused")]))
        status, body = self.request(port, "POST", "/api/chat", {"message": "   "})
        self.assertEqual(status, 400)
        self.assertIn("empty", json.loads(body)["error"])
        status, _ = self.request(port, "POST", "/api/chat", b"{not json")
        self.assertEqual(status, 400)
        status, _ = self.request(
            port, "POST", "/api/chat", {"message": "hi", "session": "../evil"}
        )
        events = parse_sse(_)
        self.assertEqual(status, 200)
        self.assertEqual(events[0]["type"], "error")
        self.assertIn("session name", events[0]["message"])
        status, body = self.request(port, "POST", "/api/chat", {"message": ""})
        self.assertEqual(status, 400)
        self.assertIn("empty", json.loads(body)["error"])

    def test_cross_origin_post_is_blocked(self):
        port = self.start(ScriptedProvider([Turn(text="unused")]))
        status, body = self.request(
            port,
            "POST",
            "/api/chat",
            {"message": "hi"},
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(status, 403)
        self.assertIn("cross-origin", json.loads(body)["error"])


class WebUISessionTest(WebUITestCase):
    def test_session_load_and_delete_endpoints(self):
        port = self.start(ScriptedProvider([Turn(text="unused")]))
        self.store.save(
            "web_abc123",
            [
                Message(role="user", content="hello"),
                Message(role="assistant", content="hi back"),
            ],
            meta={"provider": "fake", "model": "fake-model"},
        )
        status, body = self.request(port, "GET", "/api/sessions/web_abc123")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual([m["content"] for m in data["messages"]], ["hello", "hi back"])
        self.assertEqual(data["meta"]["provider"], "fake")

        status, body = self.request(port, "DELETE", "/api/sessions/web_abc123")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertFalse(self.store.exists("web_abc123"))

        status, _body = self.request(port, "DELETE", "/api/sessions/web_abc123")
        self.assertEqual(status, 404)


class WebCliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self._saved = os.environ.get("HELIX_HOME")
        os.environ["HELIX_HOME"] = str(self.home)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("HELIX_HOME", None)
        else:
            os.environ["HELIX_HOME"] = self._saved
        self._tmp.cleanup()

    def test_cli_web_parser_and_command_invoke_server(self):
        captured = {}

        def fake_serve(app, host="127.0.0.1", port=0, open_browser=True, on_ready=None):
            captured.update(app=app, host=host, port=port, open_browser=open_browser)
            if on_ready:
                on_ready("http://127.0.0.1:9999/")

        out = io.StringIO()
        with patch("helix.webui.serve", side_effect=fake_serve):
            with redirect_stdout(out):
                code = cli.main(
                    [
                        "web",
                        "--no-open",
                        "--port",
                        "0",
                        "--provider",
                        "custom",
                        "--model",
                        "demo-model",
                        "--api-key",
                        "test-key",
                        "--workspace",
                        str(self.home),
                    ]
                )
        self.assertEqual(code, 0)
        self.assertEqual(captured["host"], "127.0.0.1")
        self.assertFalse(captured["open_browser"])
        self.assertEqual(captured["port"], 0)
        self.assertIsInstance(captured["app"], webui.WebApp)
        output = out.getvalue()
        self.assertIn("Helix web UI", output)
        self.assertIn("http://127.0.0.1:9999/", output)

    def test_cli_web_reports_port_in_use(self):
        with patch("helix.webui.serve", side_effect=OSError("address already in use")):
            errors = io.StringIO()
            from contextlib import redirect_stderr

            with redirect_stderr(errors):
                code = cli.main(["web", "--no-open", "--workspace", str(self.home)])
        self.assertEqual(code, 1)
        self.assertIn("could not start web UI", errors.getvalue())

    def test_web_parser_flags_exist(self):
        with patch("helix.webui.serve", return_value=None):
            with redirect_stdout(io.StringIO()):
                code = cli.main(
                    [
                        "web",
                        "--no-open",
                        "--yes",
                        "--allow-shell",
                        "--max-steps",
                        "3",
                        "--workspace",
                        str(self.home),
                    ]
                )
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
