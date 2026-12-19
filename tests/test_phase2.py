"""Tests for streaming, sub-agents, MCP, session search, gateway and new tools."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from helix import cli, ui
from helix.agent import Agent, AgentConfig, compact_history
from helix.config import Settings, load_settings, save_settings, sessions_dir
from helix.gateway import ChatResponder, TelegramClient, TelegramError, run_telegram
from helix.mcp import MCPError, register_mcp_tools
from helix.providers import (
    AnthropicProvider,
    GeminiProvider,
    Message,
    OpenAICompatProvider,
    ProviderError,
    ToolCall,
    Turn,
)
from helix.providers.base import BaseProvider
from helix.sessions import SessionStore
from helix.subagents import register_delegate_tool, run_subagent
from helix.tools import ToolRegistry, fs, web


class FakeProvider:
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


def _sse_response(lines):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def __iter__(self):
            return iter(lines)

    return Response()


class StreamingOpenAI(OpenAICompatProvider):
    def __init__(self, events):
        super().__init__(model="m", api_key="key", base_url="http://x/v1")
        self.events = events
        self.requests = []

    def _stream_sse(self, url, headers, payload, on_event):
        self.requests.append((url, headers, payload))
        for event in self.events:
            on_event(event)


class StreamingAnthropic(AnthropicProvider):
    def __init__(self, events):
        super().__init__(model="claude", api_key="akey", base_url="http://x")
        self.events = events
        self.requests = []

    def _stream_sse(self, url, headers, payload, on_event):
        self.requests.append((url, headers, payload))
        for event in self.events:
            on_event(event)


class StreamingGemini(GeminiProvider):
    def __init__(self, events):
        super().__init__(model="gemini", api_key="gkey")
        self.events = events
        self.requests = []

    def _stream_sse(self, url, headers, payload, on_event):
        self.requests.append((url, {}, payload))
        for event in self.events:
            on_event(event)


class StreamingProvider:
    """Duck-typed provider with a real stream() method (no complete())."""

    name = "streamy"
    model = "m"

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def stream(self, messages, system="", tools=None, max_tokens=None, on_text=None):
        self.seen.append({"messages": list(messages), "tools": tools})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if on_text is not None and turn.text:
            middle = max(1, len(turn.text) // 2)
            on_text(turn.text[:middle])
            on_text(turn.text[middle:])
        return turn


class StreamingProvidersTest(unittest.TestCase):
    def test_openai_stream_over_real_http_sse(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        received = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                received["payload"] = json.loads(self.rfile.read(length).decode("utf-8"))
                received["accept"] = self.headers.get("Accept")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in [
                    {"choices": [{"delta": {"content": "Hi "}}]},
                    {"choices": [{"delta": {"content": "there"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                ]:
                    self.wfile.write(
                        b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n"
                    )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, *_args):
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            provider = OpenAICompatProvider(
                model="test-model",
                api_key="test-key",
                base_url=f"http://127.0.0.1:{port}/v1",
            )
            deltas = []
            turn = provider.stream(
                [Message(role="user", content="hi")], on_text=deltas.append
            )
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(deltas, ["Hi ", "there"])
        self.assertEqual(turn.text, "Hi there")
        self.assertEqual(turn.stop_reason, "end_turn")
        self.assertTrue(received["payload"]["stream"])
        self.assertEqual(received["accept"], "text/event-stream")

    def test_openai_stream_http_error_raises_provider_error(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                body = b'{"error": "bad key"}'
                self.send_response(401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            provider = OpenAICompatProvider(
                model="m", api_key="k", base_url=f"http://127.0.0.1:{server.server_address[1]}/v1"
            )
            with self.assertRaises(ProviderError) as caught:
                provider.stream([Message(role="user", content="hi")])
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(caught.exception.status, 401)

    def test_sse_parser_decodes_events_and_ignores_comments_and_done(self):
        provider = BaseProvider(model="m")
        body = [
            b"event: message\n",
            b"data: {\"a\": 1}\n",
            b"\n",
            b": keep-alive\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        seen = []
        with patch(
            "helix.providers.base.urllib.request.urlopen",
            return_value=_sse_response(body),
        ):
            provider._stream_sse("http://x", {}, {}, seen.append)
        self.assertEqual(seen, [{"a": 1}])

    def test_openai_stream_accumulates_text_and_split_tool_call(self):
        events = [
            {"choices": [{"delta": {"content": "hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "read", "arguments": "{\"pa"},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "name": "_file",
                                        "arguments": "th\": \"a.txt\"}",
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        provider = StreamingOpenAI(events)
        deltas = []
        turn = provider.stream(
            [Message(role="user", content="hi")],
            system="s",
            tools=[{"name": "read_file", "description": "d", "parameters": {}}],
            on_text=deltas.append,
        )
        self.assertEqual(deltas, ["hel", "lo"])
        self.assertEqual(turn.text, "hello")
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(len(turn.tool_calls), 1)
        call = turn.tool_calls[0]
        self.assertEqual((call.id, call.name, call.arguments), ("call_1", "read_file", {"path": "a.txt"}))
        self.assertTrue(provider.requests[0][2]["stream"])

    def test_anthropic_stream_parses_text_and_tool_input_deltas(self):
        events = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "read"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ing"}},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": "{\"path\":"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": " \"a.txt\"}"},
            },
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 4}},
        ]
        provider = StreamingAnthropic(events)
        deltas = []
        turn = provider.stream([Message(role="user", content="hi")], on_text=deltas.append)
        self.assertEqual(deltas, ["read", "ing"])
        self.assertEqual(turn.text, "reading")
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.tool_calls[0].id, "toolu_1")
        self.assertEqual(turn.tool_calls[0].arguments, {"path": "a.txt"})
        self.assertEqual(turn.usage.get("input_tokens"), 3)
        self.assertTrue(provider.requests[0][2]["stream"])

    def test_gemini_stream_parses_text_function_call_and_usage(self):
        events = [
            {"candidates": [{"content": {"parts": [{"text": "one "}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "two"}]}}]},
            {
                "candidates": [
                    {
                        "content": {"parts": [{"functionCall": {"name": "read_file", "args": {"path": "b"}}}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"totalTokenCount": 9},
            },
        ]
        provider = StreamingGemini(events)
        deltas = []
        turn = provider.stream([Message(role="user", content="hi")], on_text=deltas.append)
        self.assertEqual(deltas, ["one ", "two"])
        self.assertEqual(turn.text, "one two")
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.tool_calls[0].name, "read_file")
        self.assertEqual(turn.tool_calls[0].arguments, {"path": "b"})
        self.assertEqual(turn.usage.get("totalTokenCount"), 9)
        self.assertIn("streamGenerateContent", provider.requests[0][0])
        self.assertIn("alt=sse", provider.requests[0][0])

    def test_agent_uses_streaming_callbacks_instead_of_on_text(self):
        provider = StreamingProvider([Turn(text="hello world")])
        registry = ToolRegistry(Path(tempfile.mkdtemp()))
        deltas, starts, ends, texts = [], [], [], []
        agent = Agent(
            provider,
            registry,
            AgentConfig(max_steps=2),
            on_text=texts.append,
            on_text_delta=deltas.append,
            on_stream_start=lambda: starts.append(True),
            on_stream_end=ends.append,
        )
        messages = agent.run("hi")
        self.assertEqual(deltas, ["hello", " world"])
        self.assertEqual(len(starts), 1)
        self.assertEqual(ends, ["hello world"])
        self.assertEqual(texts, [])
        self.assertEqual(messages[-1].content, "hello world")

    def test_agent_reports_stream_provider_error(self):
        provider = StreamingProvider([ProviderError("stream down")])
        registry = ToolRegistry(Path(tempfile.mkdtemp()))
        texts = []
        agent = Agent(
            provider,
            registry,
            AgentConfig(max_steps=2),
            on_text=texts.append,
            on_text_delta=lambda _delta: None,
        )
        messages = agent.run("hi")
        self.assertIn("provider error", messages[-1].content)
        self.assertIn("stream down", messages[-1].content)
        self.assertEqual(len(texts), 1)

    def test_stream_printer_frames_output_and_falls_back(self):
        stream_printer = ui.StreamPrinter(ui.Theme(enabled=False))
        output = io.StringIO()
        with redirect_stdout(output):
            stream_printer.start()
            stream_printer.on_delta("live ")
            stream_printer.on_delta("text")
            stream_printer.finish("live text")
        rendered = output.getvalue()
        self.assertIn("live text", rendered)
        self.assertIn("Helix", rendered)
        self.assertEqual(rendered.count("─" * 40), 2)

        fallback = io.StringIO()
        with redirect_stdout(fallback):
            stream_printer.start()
            stream_printer.finish("late answer")
        self.assertIn("late answer", fallback.getvalue())


class CompactionTest(unittest.TestCase):
    def test_compaction_summarizes_old_messages_and_keeps_recent(self):
        provider = FakeProvider([Turn(text="SUMMARY")])
        messages = [
            Message(role="user", content="one"),
            Message(role="assistant", content="two"),
            Message(role="user", content="three"),
            Message(role="assistant", content="four"),
            Message(role="user", content="five"),
            Message(role="assistant", content="six"),
        ]
        compacted = compact_history(provider, messages, keep_recent=4)
        self.assertEqual(len(compacted), 6)
        self.assertIn("SUMMARY", compacted[0].content)
        self.assertEqual(compacted[0].role, "user")
        self.assertEqual(compacted[1].role, "assistant")
        self.assertEqual([m.content for m in compacted[2:]], ["three", "four", "five", "six"])
        prompt = provider.calls[0]["messages"][0].content
        self.assertIn("one", prompt)
        self.assertIn("two", prompt)

    def test_compaction_is_noop_for_short_history_or_empty_summary(self):
        provider = FakeProvider([Turn(text="")])
        short = [Message(role="user", content="hi")]
        self.assertEqual(compact_history(provider, short, keep_recent=4), short)
        self.assertEqual(provider.calls, [])
        longer = [Message(role="user", content=str(i)) for i in range(6)]
        self.assertEqual(compact_history(provider, longer, keep_recent=2), longer)


class SessionSearchTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self._tmp.name) / "sessions")

    def tearDown(self):
        self._tmp.cleanup()

    def test_search_matches_content_and_tool_results_with_snippets(self):
        self.store.save(
            "deploy-notes",
            [
                Message(role="user", content="how do we deploy the kubernetes cluster?"),
                Message(
                    role="user",
                    tool_results=[{"tool_call_id": "c1", "name": "run_command", "content": "kubectl apply -f prod.yaml"}],
                ),
                Message(role="assistant", content="Applied to production."),
            ],
            meta={"provider": "p", "model": "m"},
        )
        self.store.save("fruit", [Message(role="user", content="banana bread recipe")])

        hits = self.store.search("kubernetes")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["session"], "deploy-notes")
        self.assertEqual(hits[0]["message_index"], 0)
        self.assertIn("kubernetes", hits[0]["snippet"])
        self.assertEqual(hits[0]["provider"], "p")

        tool_hits = self.store.search("kubectl apply")
        self.assertTrue(any(hit["role"] == "tool" for hit in tool_hits))

        self.assertEqual(self.store.search("not-there-anywhere"), [])
        self.assertEqual(self.store.search("   "), [])

    def test_phrase_matches_rank_above_single_term_matches(self):
        self.store.save(
            "a",
            [
                Message(role="user", content="alpha beta gamma"),
                Message(role="assistant", content="alpha only here"),
            ],
        )
        hits = self.store.search("alpha beta")
        self.assertEqual(hits[0]["message_index"], 0)
        self.assertGreater(hits[0]["score"], hits[1]["score"])


class NewToolsTest(unittest.TestCase):
    def test_replace_in_file_edits_and_rejects_ambiguous_matches(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            (workspace / "a.txt").write_text("hello world hello", encoding="utf-8")
            self.assertEqual(fs.replace_in_file(workspace, "a.txt", "world", "there"), "replaced 1 occurrence(s) in a.txt")
            self.assertEqual((workspace / "a.txt").read_text(encoding="utf-8"), "hello there hello")
            with self.assertRaises(fs.ToolError):
                fs.replace_in_file(workspace, "a.txt", "hello", "x")
            self.assertEqual(fs.replace_in_file(workspace, "a.txt", "hello", "x", replace_all=True), "replaced 2 occurrence(s) in a.txt")
            self.assertEqual((workspace / "a.txt").read_text(encoding="utf-8"), "x there x")

            registry = ToolRegistry(workspace)
            content, is_error = registry.call(
                "replace_in_file", {"path": "a.txt", "old": "there", "new": "here"}
            )
            self.assertFalse(is_error)
            self.assertIn("replaced 1", content)
            self.assertEqual((workspace / "a.txt").read_text(encoding="utf-8"), "x here x")

    def test_web_search_parses_duckduckgo_results(self):
        html = (
            '<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&amp;rut=x">Example <b>Title</b></a>'
            '<a class="result__snippet" href="#">Useful <b>snippet</b> text</a>'
            '<a class="result__a" href="https://direct.example.org">Second</a>'
        )
        results = web.parse_results(html)
        self.assertEqual(results[0], {"title": "Example Title", "url": "https://example.com/page", "snippet": "Useful snippet text"})
        self.assertEqual(results[1]["url"], "https://direct.example.org")
        registry_names = ToolRegistry(Path(tempfile.mkdtemp())).names()
        self.assertIn("web_search", registry_names)


class SubagentTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_subagent_runs_isolated_tools_without_delegate_recursion(self):
        provider = FakeProvider(
            [
                Turn(
                    text="writing",
                    tool_calls=[ToolCall(id="c1", name="write_file", arguments={"path": "sub.txt", "content": "from sub"})],
                    stop_reason="tool_use",
                ),
                Turn(text="report: wrote sub.txt"),
            ]
        )
        report = run_subagent(provider, self.workspace, "write a file", context="ctx")
        self.assertEqual(report, "report: wrote sub.txt")
        self.assertEqual((self.workspace / "sub.txt").read_text(encoding="utf-8"), "from sub")
        tool_names = [tool["name"] for tool in provider.calls[0]["tools"]]
        self.assertNotIn("delegate_task", tool_names)
        self.assertIn("write_file", tool_names)
        self.assertIn("ctx", provider.calls[0]["messages"][0].content)

    def test_delegate_task_tool_is_registered_and_callable(self):
        provider = FakeProvider([Turn(text="done by worker")])
        registry = ToolRegistry(self.workspace)
        register_delegate_tool(registry, provider, self.workspace, max_steps=3)
        self.assertIn("delegate_task", registry.names())
        content, is_error = registry.call("delegate_task", {"task": "answer", "context": "c"})
        self.assertFalse(is_error)
        self.assertEqual(content, "done by worker")

    def test_empty_task_is_reported_as_error(self):
        provider = FakeProvider([])
        self.assertIn("[subagent error]", run_subagent(provider, self.workspace, "  "))


FAKE_MCP_SERVER = r'''
import json, sys
TOOLS = [{
    "name": "echo",
    "description": "Echo text back",
    "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
}]
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    method = message.get("method")
    if "id" not in message:
        continue
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {"name": "fake"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        args = message.get("params", {}).get("arguments", {})
        if args.get("text") == "fail":
            result = {"content": [{"type": "text", "text": "boom"}], "isError": True}
        else:
            result = {"content": [{"type": "text", "text": "echo:" + str(args.get("text", ""))}], "isError": False}
    else:
        result = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\n")
    sys.stdout.flush()
'''


class MCPTest(unittest.TestCase):
    def test_mcp_server_tools_are_registered_and_callable(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "fake_mcp.py"
            script.write_text(FAKE_MCP_SERVER, encoding="utf-8")
            registry = ToolRegistry(Path(folder))
            manager, errors = register_mcp_tools(
                registry,
                {"fake": {"command": sys.executable, "args": [str(script)]}},
                register_cleanup=False,
            )
            try:
                self.assertEqual(errors, [])
                self.assertIn("mcp_fake_echo", registry.names())
                content, is_error = registry.call("mcp_fake_echo", {"text": "hi"})
                self.assertFalse(is_error)
                self.assertEqual(content, "echo:hi")
                content, is_error = registry.call("mcp_fake_echo", {"text": "fail"})
                self.assertTrue(is_error)
                self.assertIn("boom", content)
            finally:
                manager.close()

    def test_bad_server_config_is_reported_not_raised(self):
        registry = ToolRegistry(Path(tempfile.mkdtemp()))
        manager, errors = register_mcp_tools(
            registry, {"broken": {"args": ["x"]}, "missing": "nope"}, register_cleanup=False
        )
        self.assertEqual(len(errors), 2)
        self.assertTrue(all("broken" in error or "missing" in error for error in errors))
        manager.close()

    def test_crashed_server_raises_mcp_error(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "crash.py"
            script.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
            registry = ToolRegistry(Path(folder))
            manager, errors = register_mcp_tools(
                registry,
                {"crash": {"command": sys.executable, "args": [str(script)]}},
                register_cleanup=False,
            )
            try:
                self.assertTrue(errors)
            finally:
                manager.close()


class FakeTelegramClient:
    def __init__(self, updates):
        self.updates = list(updates)
        self.sent = []
        self.offsets = []

    def get_updates(self, offset=0, timeout=25):
        self.offsets.append(offset)
        return self.updates if len(self.offsets) == 1 else []

    def send_message(self, chat_id, text):
        self.sent.append((chat_id, text))


class EchoAgent:
    def __init__(self):
        self.histories = []

    def run(self, prompt, history=None, images=None, max_steps=None):
        history = list(history or [])
        self.histories.append(history)
        return history + [
            Message(role="user", content=prompt),
            Message(role="assistant", content=f"echo {prompt}"),
        ]


class GatewayTest(unittest.TestCase):
    def test_run_telegram_dispatches_messages_and_advances_offset(self):
        updates = [
            {
                "update_id": 10,
                "message": {"chat": {"id": 5}, "text": "hi"},
            },
            {"update_id": 11, "message": {"chat": {"id": 5}, "text": ""}},
        ]
        client = FakeTelegramClient(updates)
        seen = []

        def respond(chat_id, text):
            seen.append((chat_id, text))
            return f"reply:{text}"

        run_telegram(client, respond, max_iterations=2)
        self.assertEqual(seen, [(5, "hi")])
        self.assertEqual(client.sent, [(5, "reply:hi")])
        self.assertEqual(client.offsets, [0, 12])

    def test_run_telegram_keeps_going_after_responder_error(self):
        updates = [{"update_id": 1, "message": {"chat": {"id": 7}, "text": "boom"}}]
        client = FakeTelegramClient(updates)

        def respond(chat_id, text):
            raise RuntimeError("handler broke")

        output = io.StringIO()
        with redirect_stderr(output):
            run_telegram(client, respond, max_iterations=1, error_stream=output)
        self.assertEqual(len(client.sent), 1)
        self.assertIn("handler broke", client.sent[0][1])

    def test_chat_responder_persists_sessions_and_handles_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SessionStore(Path(folder) / "sessions")
            agent = EchoAgent()
            resolved = SimpleNamespace(provider="p", model="m")
            responder = ChatResponder(lambda: (agent, resolved), store)

            self.assertIn("Helix Telegram gateway", responder(42, "/help"))
            self.assertEqual(responder(42, "first"), "echo first")
            self.assertTrue(store.exists("telegram_42"))
            self.assertEqual(len(store.load("telegram_42")["messages"]), 2)

            self.assertEqual(responder(42, "second"), "echo second")
            self.assertEqual(len(store.load("telegram_42")["messages"]), 4)
            self.assertEqual(len(agent.histories[-1]), 2)

            self.assertIn("fresh", responder(42, "/new"))
            self.assertFalse(store.exists("telegram_42"))
            self.assertEqual(responder(42, "third"), "echo third")
            self.assertEqual(len(store.load("telegram_42")["messages"]), 2)

    def test_telegram_client_requires_token_and_chunks_long_messages(self):
        with self.assertRaises(ValueError):
            TelegramClient("  ")
        from helix.gateway import _chunks

        chunks = _chunks("a" * 9000, size=4000)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(len(chunk) <= 4000 for chunk in chunks))

    def test_cmd_gateway_without_token_returns_usage_error(self):
        with tempfile.TemporaryDirectory() as folder:
            env = {key: os.environ.get(key) for key in ("HELIX_HOME", "TELEGRAM_BOT_TOKEN")}
            os.environ["HELIX_HOME"] = folder
            os.environ.pop("TELEGRAM_BOT_TOKEN", None)
            try:
                args = Mock(platform="telegram", workspace=folder, token=None, allow_shell=False)
                errors = io.StringIO()
                with patch("helix.cli._workspace", return_value=Path(folder)), redirect_stderr(errors):
                    self.assertEqual(cli.cmd_gateway(args), 2)
                self.assertIn("no Telegram bot token", errors.getvalue())
            finally:
                for key, value in env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value


class Phase2CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self._saved = {key: os.environ.get(key) for key in ("HELIX_HOME",)}

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmp.cleanup()

    def test_config_round_trips_stream_mcp_and_gateway(self):
        os.environ["HELIX_HOME"] = str(self.home)
        settings = Settings(
            provider="openai",
            model="gpt-4o-mini",
            api_key="k",
            stream=False,
            mcp_servers={"fs": {"command": "npx", "args": ["server"]}},
            gateway={"telegram": {"token_env": "TG_TOKEN"}},
        )
        save_settings(settings)
        loaded = load_settings()
        self.assertFalse(loaded.stream)
        self.assertEqual(loaded.mcp_servers, {"fs": {"command": "npx", "args": ["server"]}})
        self.assertEqual(loaded.gateway, {"telegram": {"token_env": "TG_TOKEN"}})

        self.assertEqual(cli._coerce("stream", "yes"), True)
        self.assertEqual(cli._coerce("gateway", '{"telegram": {}}'), {"telegram": {}})
        with self.assertRaises(ValueError):
            cli._coerce("gateway", "[1, 2]")

    def test_cli_mcp_add_list_remove(self):
        os.environ["HELIX_HOME"] = str(self.home)
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.cmd_mcp(SimpleNamespace(mcp_command="add", name="demo", command=["python3", "srv.py", "--flag"]))
        self.assertEqual(code, 0)
        loaded = load_settings()
        self.assertEqual(loaded.mcp_servers["demo"], {"command": "python3", "args": ["srv.py", "--flag"]})
        with redirect_stdout(io.StringIO()):
            code = cli.cmd_mcp(SimpleNamespace(mcp_command="add", name="demo", command=["python3"]))
        self.assertEqual(code, 2)
        with redirect_stdout(io.StringIO()):
            code = cli.cmd_mcp(SimpleNamespace(mcp_command="remove", name="demo", command=[]))
        self.assertEqual(code, 0)
        self.assertEqual(load_settings().mcp_servers, {})
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.cmd_mcp(SimpleNamespace(mcp_command="list", name=None, command=[])), 0)
        self.assertIn("No MCP servers configured", out.getvalue())

    def test_cli_search_prints_matching_session_hits(self):
        os.environ["HELIX_HOME"] = str(self.home)
        store = SessionStore(sessions_dir())
        store.save("work", [Message(role="user", content="remember the pineapple deadline")])
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.cmd_search(Mock(query=["pineapple"], limit=5, json=False))
        self.assertEqual(code, 0)
        self.assertIn("work", out.getvalue())
        self.assertIn("pineapple", out.getvalue())

        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.cmd_search(Mock(query=["pineapple"], limit=5, json=True))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())[0]["session"], "work")

    def test_help_lines_and_parser_expose_new_commands(self):
        self.assertIn("/search QUERY", " ".join(cli.HELP_LINES))
        self.assertIn("/compact", " ".join(cli.HELP_LINES))
        self.assertIn("/memory", " ".join(cli.HELP_LINES))
        self.assertIn("/search", cli.CHAT_COMMANDS)

        with patch("helix.cli.cmd_search", return_value=0) as search:
            cli.main(["search", "needle"])
        search.assert_called_once()
        with patch("helix.cli.cmd_mcp", return_value=0) as mcp:
            cli.main(["mcp", "list"])
        mcp.assert_called_once()
        with patch("helix.cli.cmd_gateway", return_value=0) as gateway:
            cli.main(["gateway", "telegram"])
        gateway.assert_called_once()


if __name__ == "__main__":
    unittest.main()
