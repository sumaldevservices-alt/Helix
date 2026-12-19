"""Tests for Helix: providers, tools, the agent loop, sessions and config."""

import io
import json
import os
import signal
import tempfile
import threading
import unittest
from concurrent.futures import ALL_COMPLETED, wait as wait_for_futures
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from helix import cli, ui
from helix.agent import Agent, AgentConfig
from helix.config import (
    ENV_MAP,
    Settings,
    load_settings,
    make_provider,
    mask_key,
    resolve,
)
from helix.images import load_image
from helix.jobs import JobError, JobRunner, JobStore, parse_interval, run_scheduler
from helix.memory import Memory
from helix.prompt import build_system
from helix.providers import (
    PRESETS,
    AnthropicProvider,
    GeminiProvider,
    ImageData,
    Message,
    OpenAICompatProvider,
    ProviderError,
    ToolCall,
    Turn,
    build_provider,
    normalize_provider,
)
from helix.sessions import SessionError, SessionStore
from helix.skill_library import SKILL_BUNDLES, SKILL_LIBRARY
from helix.skills import (
    approve_skill_draft,
    create_skill,
    discover,
    discard_skill_draft,
    install_library_skills,
    list_skill_drafts,
    read_skill_draft,
    save_skill_draft,
    validate_skill_text,
)
from helix.tools import ToolRegistry


class FakeProvider:
    """Return scripted turns (or raise scripted exceptions)."""

    name = "fake"
    model = "fake-model"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def complete(self, messages, system="", tools=None, max_tokens=None):
        self.calls.append(
            {"messages": list(messages), "system": system, "tools": tools}
        )
        if not self.turns:
            raise AssertionError("no scripted turn left")
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


class CapturingOpenAI(OpenAICompatProvider):
    def __init__(self, response):
        super().__init__(model="m", api_key="key", base_url="http://x/v1")
        self.response = response
        self.requests = []

    def _post_json(self, url, headers, payload):
        self.requests.append((url, headers, payload))
        return self.response


class CapturingAnthropic(AnthropicProvider):
    def __init__(self, response):
        super().__init__(model="claude", api_key="akey", base_url="http://x")
        self.response = response
        self.requests = []

    def _post_json(self, url, headers, payload):
        self.requests.append((url, headers, payload))
        return self.response


class CapturingGemini(GeminiProvider):
    def __init__(self, response):
        super().__init__(model="gemini-1.5-flash", api_key="gkey")
        self.response = response
        self.requests = []

    def _post_json(self, url, headers, payload):
        self.requests.append((url, headers, payload))
        return self.response


class TerminalUITest(unittest.TestCase):
    def test_slash_command_completions_only_match_command_prefixes(self):
        self.assertEqual(
            cli.ui.command_completions("/pro", cli.CHAT_COMMANDS), ["/provider"]
        )
        self.assertEqual(cli.ui.command_completions("/unknown", cli.CHAT_COMMANDS), [])
        self.assertEqual(cli.ui.command_completions("hello /pro", cli.CHAT_COMMANDS), [])

    def test_prompt_input_uses_readline_completion_and_session_history(self):
        class FakeReadline:
            def __init__(self):
                self.completer = lambda _text, _state: None
                self.delimiters = " default "
                self.auto_history = True
                self.line_buffer = "/pro"
                self.history = []

            def get_completer(self):
                return self.completer

            def set_completer(self, completer):
                self.completer = completer

            def get_line_buffer(self):
                return self.line_buffer

            def get_completer_delims(self):
                return self.delimiters

            def set_completer_delims(self, delimiters):
                self.delimiters = delimiters

            def get_auto_history(self):
                return self.auto_history

            def set_auto_history(self, enabled):
                self.auto_history = enabled

            def parse_and_bind(self, _binding):
                pass

            def add_history(self, value):
                self.history.append(value)

        readline = FakeReadline()
        original_completer = readline.completer

        def enter_prompt(_prompt):
            self.assertEqual(readline.completer("", 0), "/provider")
            return "/provider"

        with (
            patch.dict("sys.modules", {"readline": readline}),
            patch("builtins.input", side_effect=enter_prompt),
        ):
            answer = cli.ui.prompt_input("you › ", cli.CHAT_COMMANDS)

        self.assertEqual(answer, "/provider")
        self.assertEqual(readline.history, ["/provider"])
        self.assertIs(readline.completer, original_completer)
        self.assertEqual(readline.delimiters, " default ")
        self.assertTrue(readline.auto_history)

    def test_prompt_input_falls_back_without_readline(self):
        with (
            patch.dict("sys.modules", {"readline": None}),
            patch("builtins.input", return_value="hello") as read_input,
        ):
            self.assertEqual(cli.ui.prompt_input("you › ", cli.CHAT_COMMANDS), "hello")
        read_input.assert_called_once_with("you › ")

    def test_assistant_and_tool_output_are_visibly_grouped(self):
        output = io.StringIO()
        theme = cli.ui.Theme(enabled=False)
        with redirect_stdout(output):
            cli.ui.print_assistant("Hello **world**", animate=False, theme=theme)
            cli.ui.print_tool_call("read_file", {"path": "a.txt"}, theme, key="call-1")
            cli.ui.print_tool_result(
                "file contents", False, theme, "read_file",
                arguments={"path": "a.txt"}, key="call-1",
            )
            cli.ui.print_tool_call("run_command", {"command": "false"}, theme, key="call-2")
            cli.ui.print_tool_result(
                "exit code 1\nboom", True, theme, "run_command",
                arguments={"command": "false"}, key="call-2",
            )

        rendered = output.getvalue()
        self.assertIn("✦ Helix", rendered)
        self.assertIn("─" * 40, rendered)
        self.assertIn("Hello world", rendered)
        self.assertIn("📖 Read a.txt", rendered)
        self.assertIn("✗ Run false", rendered)
        self.assertIn("[exit code 1]", rendered)
        self.assertIn("boom", rendered)
        self.assertNotIn("**", rendered)


class OpenAICompatTest(unittest.TestCase):
    def test_request_shape_and_tool_call_parsing(self):
        response = {
            "choices": [
                {
                    "message": {
                        "content": "let me read that",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": "a.txt"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"total_tokens": 10},
        }
        provider = CapturingOpenAI(response)
        messages = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                content="checking",
                tool_calls=[
                    ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {
                        "tool_call_id": "c1",
                        "name": "read_file",
                        "content": "hello",
                        "is_error": False,
                    }
                ],
            ),
        ]
        turn = provider.complete(
            messages,
            system="be nice",
            tools=[
                {
                    "name": "read_file",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.text, "let me read that")
        self.assertEqual(len(turn.tool_calls), 1)
        call = turn.tool_calls[0]
        self.assertEqual(call.id, "call_1")
        self.assertEqual(call.name, "read_file")
        self.assertEqual(call.arguments, {"path": "a.txt"})

        url, headers, payload = provider.requests[0]
        self.assertEqual(url, "http://x/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer key")
        self.assertEqual(
            [m["role"] for m in payload["messages"]],
            ["system", "user", "assistant", "tool"],
        )
        self.assertEqual(
            payload["messages"][2]["tool_calls"][0]["function"]["name"], "read_file"
        )
        self.assertEqual(payload["messages"][3]["tool_call_id"], "c1")
        self.assertEqual(payload["tools"][0]["function"]["name"], "read_file")

    def test_image_is_encoded_as_data_url(self):
        provider = CapturingOpenAI(
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )
        provider.complete(
            [
                Message(
                    role="user",
                    content="describe this",
                    images=[ImageData("image/png", "aGVsbG8=")],
                )
            ]
        )
        content = provider.requests[0][2]["messages"][0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "describe this"})
        self.assertEqual(
            content[1]["image_url"]["url"], "data:image/png;base64,aGVsbG8="
        )


class AnthropicTest(unittest.TestCase):
    def test_request_shape_and_parse(self):
        response = {
            "content": [
                {"type": "text", "text": "reading"},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "a.txt"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 5, "output_tokens": 7},
        }
        provider = CapturingAnthropic(response)
        messages = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="toolu_1", name="read_file", arguments={"path": "a.txt"})
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {
                        "tool_call_id": "toolu_1",
                        "name": "read_file",
                        "content": "hello",
                        "is_error": False,
                    }
                ],
            ),
        ]
        turn = provider.complete(
            messages,
            system="sys",
            tools=[
                {
                    "name": "read_file",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.tool_calls[0].id, "toolu_1")
        self.assertEqual(turn.tool_calls[0].arguments, {"path": "a.txt"})
        url, headers, payload = provider.requests[0]
        self.assertEqual(url, "http://x/v1/messages")
        self.assertEqual(headers["x-api-key"], "akey")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(payload["system"], "sys")
        self.assertEqual(payload["tools"][0]["input_schema"]["type"], "object")
        last = payload["messages"][-1]
        self.assertEqual(last["role"], "user")
        self.assertEqual(last["content"][0]["type"], "tool_result")
        self.assertEqual(last["content"][0]["tool_use_id"], "toolu_1")

    def test_image_uses_base64_source_block(self):
        provider = CapturingAnthropic(
            {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        provider.complete(
            [
                Message(
                    role="user",
                    content="what is this?",
                    images=[ImageData("image/jpeg", "abc")],
                )
            ]
        )
        image = provider.requests[0][2]["messages"][0]["content"][1]
        self.assertEqual(image["type"], "image")
        self.assertEqual(
            image["source"],
            {"type": "base64", "media_type": "image/jpeg", "data": "abc"},
        )


class GeminiTest(unittest.TestCase):
    def test_request_shape_and_parse(self):
        response = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "looking"},
                            {
                                "functionCall": {
                                    "name": "read_file",
                                    "args": {"path": "a.txt"},
                                }
                            },
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"totalTokenCount": 12},
        }
        provider = CapturingGemini(response)
        messages = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="g1", name="read_file", arguments={"path": "a.txt"})
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {
                        "tool_call_id": "g1",
                        "name": "read_file",
                        "content": "hello",
                        "is_error": False,
                    }
                ],
            ),
        ]
        turn = provider.complete(
            messages,
            system="sys",
            tools=[
                {
                    "name": "read_file",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.text, "looking")
        self.assertEqual(turn.tool_calls[0].name, "read_file")
        self.assertEqual(turn.tool_calls[0].arguments, {"path": "a.txt"})

        url, headers, payload = provider.requests[0]
        self.assertIn("gemini-1.5-flash:generateContent", url)
        self.assertIn("key=gkey", url)
        self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "sys")
        self.assertEqual(
            payload["tools"][0]["functionDeclarations"][0]["name"], "read_file"
        )
        self.assertEqual(
            [c["role"] for c in payload["contents"]], ["user", "model", "user"]
        )
        last = payload["contents"][-1]
        self.assertEqual(last["parts"][0]["functionResponse"]["name"], "read_file")
        self.assertEqual(
            last["parts"][0]["functionResponse"]["response"], {"result": "hello"}
        )

    def test_image_uses_inline_data_part(self):
        provider = CapturingGemini(
            {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
        )
        provider.complete(
            [
                Message(
                    role="user",
                    content="describe it",
                    images=[ImageData("image/webp", "abc")],
                )
            ]
        )
        image = provider.requests[0][2]["contents"][0]["parts"][1]
        self.assertEqual(
            image, {"inlineData": {"mimeType": "image/webp", "data": "abc"}}
        )


class ImageInputTest(unittest.TestCase):
    def test_load_image_encodes_supported_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo.PNG"
            path.write_bytes(b"png-data")
            image = load_image(str(path))
        self.assertEqual(image.media_type, "image/png")
        self.assertEqual(image.data, "cG5nLWRhdGE=")

    def test_load_image_rejects_unsupported_file_type(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo.bmp"
            path.write_bytes(b"image")
            with self.assertRaisesRegex(ValueError, "unsupported image type"):
                load_image(str(path))


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name).resolve()
        self.registry = ToolRegistry(self.workspace)

    def tearDown(self):
        self._tmp.cleanup()

    def test_write_read_list_search(self):
        content, error = self.registry.call(
            "write_file", {"path": "notes/hello.txt", "content": "abc"}
        )
        self.assertFalse(error)
        self.assertIn("wrote 3 characters", content)

        content, error = self.registry.call("read_file", {"path": "notes/hello.txt"})
        self.assertFalse(error)
        self.assertEqual(content, "abc")

        content, error = self.registry.call(
            "append_file", {"path": "notes/hello.txt", "content": "def"}
        )
        self.assertFalse(error)
        content, error = self.registry.call("read_file", {"path": "notes/hello.txt"})
        self.assertEqual(content, "abcdef")

        content, error = self.registry.call("list_dir", {"path": "notes"})
        self.assertFalse(error)
        self.assertIn("hello.txt", content)

        content, error = self.registry.call("search_files", {"pattern": "**/*.txt"})
        self.assertFalse(error)
        self.assertIn("notes/hello.txt", content)

    def test_paths_are_sandboxed(self):
        content, error = self.registry.call("read_file", {"path": "../outside.txt"})
        self.assertTrue(error)
        self.assertIn("outside the workspace", content)

        content, error = self.registry.call(
            "write_file", {"path": "/etc/helix-test", "content": "x"}
        )
        self.assertTrue(error)

    def test_unknown_tool_and_missing_file(self):
        content, error = self.registry.call("nope", {})
        self.assertTrue(error)
        self.assertIn("unknown tool", content)
        content, error = self.registry.call("read_file", {"path": "missing.txt"})
        self.assertTrue(error)
        self.assertIn("file not found", content)

    def test_shell_is_opt_in(self):
        self.assertNotIn("run_command", self.registry.names())
        registry = ToolRegistry(self.workspace, allow_shell=True)
        self.assertIn("run_command", registry.names())
        self.assertTrue(registry.get("run_command").needs_approval)

    @unittest.skipIf(os.name == "nt", "POSIX shell commands")
    def test_run_command(self):
        registry = ToolRegistry(self.workspace, allow_shell=True)
        content, error = registry.call(
            "run_command", {"command": "echo hi", "timeout": 10}
        )
        self.assertFalse(error)
        self.assertIn("hi", content)
        content, error = registry.call(
            "run_command", {"command": "exit 4", "timeout": 10}
        )
        self.assertFalse(error)
        self.assertIn("exit code 4", content)


class AgentTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name).resolve()
        self.registry = ToolRegistry(self.workspace)

    def tearDown(self):
        self._tmp.cleanup()

    def test_tool_call_loop_writes_file(self):
        provider = FakeProvider(
            [
                Turn(
                    text="writing the file",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="write_file",
                            arguments={"path": "out.txt", "content": "hi"},
                        )
                    ],
                    stop_reason="tool_use",
                ),
                Turn(text="done"),
            ]
        )
        agent = Agent(provider, self.registry, AgentConfig(system="s", max_steps=4))
        messages = agent.run("write hi to out.txt")
        self.assertEqual(
            [m.role for m in messages], ["user", "assistant", "user", "assistant"]
        )
        results = messages[2].tool_results
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["tool_call_id"], "c1")
        self.assertFalse(results[0]["is_error"])
        self.assertEqual(
            (self.workspace / "out.txt").read_text(encoding="utf-8"), "hi"
        )
        self.assertEqual(messages[-1].content, "done")
        self.assertEqual(len(provider.calls), 2)

    def test_images_are_attached_to_the_user_message(self):
        provider = FakeProvider([Turn(text="I see an image")])
        agent = Agent(provider, self.registry, AgentConfig(max_steps=2))
        image = ImageData("image/png", "cG5n")

        messages = agent.run("describe it", images=[image])

        self.assertEqual(messages[0].images, [image])
        self.assertEqual(provider.calls[0]["messages"][0].images, [image])

    @unittest.skipIf(os.name == "nt", "POSIX shell commands")
    def test_shell_needs_approval(self):
        registry = ToolRegistry(self.workspace, allow_shell=True)
        turns = [
            Turn(
                text="",
                tool_calls=[
                    ToolCall(id="c1", name="run_command", arguments={"command": "echo hi"})
                ],
                stop_reason="tool_use",
            ),
            Turn(text="ok"),
        ]
        declined = []
        agent = Agent(
            FakeProvider(turns),
            registry,
            AgentConfig(max_steps=3),
            ask_approval=lambda question: declined.append(question) or False,
        )
        messages = agent.run("run echo")
        results = messages[2].tool_results
        self.assertTrue(results[0]["is_error"])
        self.assertIn("declined", results[0]["content"])
        self.assertEqual(len(declined), 1)

        auto = Agent(
            FakeProvider(turns),
            registry,
            AgentConfig(max_steps=3, auto_approve=True),
        )
        messages = auto.run("run echo")
        results = messages[2].tool_results
        self.assertFalse(results[0]["is_error"])
        self.assertIn("hi", results[0]["content"])

    def test_provider_error_is_reported(self):
        provider = FakeProvider([ProviderError("boom")])
        seen = []
        agent = Agent(
            provider, self.registry, AgentConfig(max_steps=2), on_text=seen.append
        )
        messages = agent.run("hi")
        self.assertEqual(messages[-1].role, "assistant")
        self.assertIn("provider error", messages[-1].content)
        self.assertIn("boom", messages[-1].content)
        self.assertEqual(seen, [messages[-1].content])


class SessionsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self._tmp.name) / "sessions")

    def tearDown(self):
        self._tmp.cleanup()

    def test_save_load_list_delete(self):
        messages = [
            Message(
                role="user",
                content="hi",
                images=[ImageData("image/png", "cG5n")],
            ),
            Message(
                role="assistant",
                content="calling",
                tool_calls=[
                    ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {
                        "tool_call_id": "c1",
                        "name": "read_file",
                        "content": "x",
                        "is_error": False,
                    }
                ],
            ),
            Message(role="assistant", content="done"),
        ]
        self.store.save("demo", messages, meta={"provider": "fake", "model": "m"})
        loaded = self.store.load("demo")
        self.assertEqual(loaded["meta"]["provider"], "fake")
        self.assertEqual(len(loaded["messages"]), 4)
        self.assertEqual(loaded["messages"][0].images[0].media_type, "image/png")
        self.assertEqual(loaded["messages"][0].images[0].data, "cG5n")
        self.assertEqual(
            loaded["messages"][1].tool_calls[0].arguments, {"path": "a.txt"}
        )
        self.assertEqual(loaded["messages"][2].tool_results[0]["tool_call_id"], "c1")
        rows = self.store.list()
        self.assertEqual([row["name"] for row in rows], ["demo"])
        self.assertEqual(rows[0]["messages"], 4)
        exported = json.loads(self.store.export_text("demo"))
        self.assertEqual(exported["name"], "demo")

        with self.assertRaises(SessionError):
            self.store.load("missing")
        with self.assertRaises(SessionError):
            self.store.load("../evil")
        self.store.delete("demo")
        self.assertFalse(self.store.exists("demo"))
        with self.assertRaises(SessionError):
            self.store.delete("demo")


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._saved_env = {
            name: os.environ.get(name)
            for name in (
                "HELIX_HOME",
                "HELIX_PROVIDER",
                "HELIX_MODEL",
                "HELIX_API_KEY",
                "HELIX_BASE_URL",
                "HELIX_ALLOW_SHELL",
                "ANTHROPIC_API_KEY",
            )
        }
        os.environ["HELIX_HOME"] = self._tmp.name
        for name in ("HELIX_PROVIDER", "HELIX_MODEL", "HELIX_API_KEY",
                     "HELIX_BASE_URL", "HELIX_ALLOW_SHELL", "ANTHROPIC_API_KEY"):
            os.environ.pop(name, None)

    def tearDown(self):
        for name, value in self._saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._tmp.cleanup()

    def test_env_and_provider_resolution(self):
        os.environ["HELIX_PROVIDER"] = "claude"
        os.environ["HELIX_ALLOW_SHELL"] = "yes"
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test"
        settings = load_settings()
        self.assertEqual(settings.provider, "anthropic")
        self.assertTrue(settings.allow_shell)

        resolved = resolve(settings)
        self.assertEqual(resolved.provider, "anthropic")
        self.assertEqual(resolved.model, PRESETS["anthropic"]["model"])
        self.assertEqual(resolved.api_key, "sk-ant-test")
        self.assertEqual(resolved.api_key_source, "env:ANTHROPIC_API_KEY")
        self.assertEqual(resolved.base_url, "https://api.anthropic.com")

        provider = make_provider(resolved, settings)
        self.assertIsInstance(provider, AnthropicProvider)

    def test_provider_types_and_aliases(self):
        self.assertEqual(normalize_provider("Google"), "gemini")
        self.assertEqual(normalize_provider("chatgpt"), "openai")

        settings = Settings(provider="gemini", model="gemini-1.5-flash", api_key="g")
        resolved = resolve(settings)
        self.assertIsInstance(make_provider(resolved, settings), GeminiProvider)

        settings = Settings(
            provider="openrouter", model="openai/gpt-4o-mini", api_key="o"
        )
        resolved = resolve(settings)
        provider = make_provider(resolved, settings)
        self.assertIsInstance(provider, OpenAICompatProvider)
        self.assertEqual(provider.base_url, PRESETS["openrouter"]["base_url"])
        self.assertEqual(provider.name, "openrouter")

        with self.assertRaises(ValueError):
            build_provider("nope", "m")
        with self.assertRaises(ValueError):
            resolve(Settings(provider="custom", model=None))

    def test_mask_key(self):
        self.assertEqual(mask_key(""), "(not set)")
        self.assertEqual(mask_key("abcdef"), "••••••")
        self.assertEqual(mask_key("sk-ant-1234567890"), "sk-a…7890")


class SetupCommandTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name) / "home"
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        env_names = {"HELIX_HOME", *ENV_MAP.keys()}
        env_names.update(preset.get("env", "") for preset in PRESETS.values())
        env_names.discard("")
        self._saved_env = {name: os.environ.get(name) for name in env_names}
        for name in env_names:
            os.environ.pop(name, None)
        os.environ["HELIX_HOME"] = str(self.home)

    def tearDown(self):
        for name, value in self._saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._tmp.cleanup()

    def run_setup(self, provider, answers, api_key=""):
        output = io.StringIO()
        errors = io.StringIO()
        stdin = Mock()
        stdin.isatty.return_value = True
        with (
            patch("helix.cli.sys.stdin", stdin),
            patch("builtins.input", side_effect=answers),
            patch("helix.cli.getpass.getpass", return_value=api_key),
            patch("helix.cli.make_provider", return_value=provider),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.cmd_setup(Mock(workspace=str(self.workspace)))
        return result, output.getvalue(), errors.getvalue()

    def test_setup_verifies_then_saves_key_safely_and_discovers_local_state(self):
        skills = self.home / "skills" / "code-review"
        skills.mkdir(parents=True)
        (skills / "SKILL.md").write_text(
            '---\nname: code-review\ndescription: "Review code"\n---\n',
            encoding="utf-8",
        )
        (self.home / "MEMORY.md").write_text("private memory text", encoding="utf-8")
        provider = Mock()
        provider.complete.return_value = Turn(text="pong")

        result, output, errors = self.run_setup(
            provider, ["anthropic", "claude-test"], api_key="setup-secret"
        )

        self.assertEqual(result, 0, errors)
        self.assertTrue((self.home / "config.json").is_file())
        saved = json.loads((self.home / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["provider"], "anthropic")
        self.assertEqual(saved["model"], "claude-test")
        self.assertEqual(saved["api_key"], "setup-secret")
        if os.name == "posix":
            self.assertEqual((self.home / "config.json").stat().st_mode & 0o777, 0o600)
        self.assertIn("code-review", output)
        self.assertIn("MEMORY.md: available", output)
        self.assertIn("USER.md: not created yet", output)
        self.assertNotIn("private memory text", output)
        self.assertNotIn("setup-secret", output + errors)
        provider.complete.assert_called_once()

    def test_failed_connection_does_not_save_or_print_credentials(self):
        provider = Mock()
        provider.complete.side_effect = ProviderError("invalid key setup-secret", status=401)

        result, output, errors = self.run_setup(
            provider, ["anthropic", "claude-test"], api_key="setup-secret"
        )

        self.assertEqual(result, 1)
        self.assertFalse((self.home / "config.json").exists())
        self.assertNotIn("setup-secret", output + errors)
        self.assertIn("HTTP 401", errors)

    def test_setup_requires_a_terminal(self):
        stdin = io.StringIO("")
        output = io.StringIO()
        errors = io.StringIO()
        with patch("helix.cli.sys.stdin", stdin), redirect_stdout(output), redirect_stderr(errors):
            result = cli.cmd_setup(Mock(workspace=str(self.workspace)))
        self.assertEqual(result, 2)
        self.assertIn("interactive terminal", errors.getvalue())


class SkillLibraryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        self.home = Path(self._tmp.name) / "home"

    def tearDown(self):
        self._tmp.cleanup()

    def test_catalog_entries_are_valid_and_bundles_reference_known_skills(self):
        self.assertGreaterEqual(len(SKILL_LIBRARY), 5)
        for name, template in SKILL_LIBRARY.items():
            parsed_name, description, body = validate_skill_text(
                template.to_skill_md(), expected_name=name
            )
            self.assertEqual(parsed_name, name)
            self.assertEqual(description, template.description)
            self.assertTrue(body)
            self.assertTrue(template.prerequisites)
        for bundle in SKILL_BUNDLES.values():
            self.assertTrue(bundle["skills"])
            self.assertTrue(set(bundle["skills"]).issubset(SKILL_LIBRARY))

    def test_install_single_skill_and_selected_bundle(self):
        single = install_library_skills(["code-review"], self.workspace, self.home)
        bundle_names = list(SKILL_BUNDLES["research"]["skills"])
        bundled = install_library_skills(bundle_names, self.workspace, self.home)

        self.assertEqual(len(single), 1)
        self.assertEqual(len(bundled), len(bundle_names))
        installed = {skill.name: skill for skill in discover(self.workspace, self.home)}
        self.assertEqual(set(installed), {"code-review", *bundle_names})
        for name in ["code-review", *bundle_names]:
            parsed_name, _description, body = validate_skill_text(
                installed[name].path.read_text(encoding="utf-8"), expected_name=name
            )
            self.assertEqual(parsed_name, name)
            self.assertTrue(body)

    def test_install_does_not_replace_a_local_skill(self):
        local_folder = self.workspace / ".claude" / "skills" / "code-review"
        local_folder.mkdir(parents=True)
        path = local_folder / "SKILL.md"
        original = "local skill instructions"
        path.write_text(original, encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "already exists locally"):
            install_library_skills(["code-review"], self.workspace, self.home)

        self.assertEqual(path.read_text(encoding="utf-8"), original)
        self.assertFalse((self.workspace / ".helix" / "skills").exists())

    def test_cli_browses_inspects_installs_and_lists_library_skills(self):
        def run_command(command, name=None, bundle=None):
            output = io.StringIO()
            errors = io.StringIO()
            args = Mock(
                workspace=str(self.workspace),
                skills_command=command,
                bundle=bundle,
                description="",
            )
            args.name = name
            with (
                patch("helix.cli.helix_home", return_value=self.home),
                redirect_stdout(output),
                redirect_stderr(errors),
            ):
                result = cli.cmd_skills(args)
            return result, output.getvalue(), errors.getvalue()

        result, catalog, _errors = run_command("catalog")
        self.assertEqual(result, 0)
        self.assertIn("web-research", catalog)
        self.assertIn("prerequisites:", catalog)
        self.assertIn("starter", catalog)

        result, detail, _errors = run_command("catalog", name="web-research")
        self.assertEqual(result, 0)
        self.assertIn("authoritative web sources", detail)
        self.assertIn("Install with: helix skills install web-research", detail)

        result, installed, errors = run_command("install", bundle="research")
        self.assertEqual(result, 0, errors)
        self.assertIn("web-research", installed)
        self.assertIn("decision-brief", installed)

        result, listing, _errors = run_command("list")
        self.assertEqual(result, 0)
        self.assertIn("web-research", listing)
        self.assertIn("decision-brief", listing)

    def test_validator_rejects_malformed_skill_documents(self):
        with self.assertRaisesRegex(ValueError, "begin with YAML"):
            validate_skill_text("# missing front matter")
        with self.assertRaisesRegex(ValueError, "description"):
            validate_skill_text("---\nname: sample\n---\nInstructions")
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_skill_text(
                "---\nname: other\ndescription: sample\n---\nInstructions",
                expected_name="sample",
            )


class SkillsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "ws"
        self.workspace.mkdir()
        self.home = Path(self._tmp.name) / "home"

    def tearDown(self):
        self._tmp.cleanup()

    def test_discover_and_load_skill(self):
        skill_dir = self.workspace / ".claude" / "skills" / "secure-code-review"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: secure-code-review\n"
            'description: "Use when reviewing code for security bugs"\n---\n\n'
            "# Secure code review\n\n## Do not\n- skip authz\n",
            encoding="utf-8",
        )
        skills = discover(self.workspace, self.home)
        self.assertEqual([s.name for s in skills], ["secure-code-review"])
        self.assertEqual(
            skills[0].description, "Use when reviewing code for security bugs"
        )
        self.assertIn("skip authz", skills[0].body)

        registry = ToolRegistry(self.workspace, skills=skills)
        self.assertIn("load_skill", registry.names())
        content, error = registry.call("load_skill", {"name": "secure-code-review"})
        self.assertFalse(error)
        self.assertIn("skip authz", content)
        content, error = registry.call("load_skill", {"name": "nope"})
        self.assertTrue(error)
        self.assertIn("available", content)

    def test_create_skill_and_duplicate(self):
        folder = self.workspace / ".helix" / "skills" / "my-skill"
        path = create_skill(folder, "my-skill", "Use when testing")
        self.assertTrue(path.exists())
        self.assertIn("Use when testing", path.read_text(encoding="utf-8"))
        skills = discover(self.workspace, self.home)
        self.assertEqual(skills[0].name, "my-skill")
        with self.assertRaises(ValueError):
            create_skill(folder, "my-skill", "again")


class SkillLearningTest(unittest.TestCase):
    SKILL_TEXT = (
        "---\nname: reusable-workflow\n"
        'description: "Use when following a repeatable workspace workflow"\n'
        "---\n\n# Reusable workflow\n\n"
        "## Process\n1. Inspect the relevant files.\n2. Verify the result.\n"
    )

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        self.home = Path(self._tmp.name) / "home"

    def tearDown(self):
        self._tmp.cleanup()

    def successful_messages(self):
        return [
            Message(
                role="user",
                content="task-private-prompt",
                images=[ImageData("image/png", "private-image-base64")],
            ),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall("c1", "read_file", {"path": "/private/project/key.txt"}),
                    ToolCall("c2", "write_file", {"content": "private-tool-argument"}),
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {"tool_call_id": "c1", "content": "private-tool-output", "is_error": False},
                    {"tool_call_id": "c2", "content": "private-tool-output", "is_error": False},
                ],
            ),
            Message(role="assistant", content="task-private-final-response"),
        ]

    def test_suggestion_only_sends_tool_names_not_task_content_or_images(self):
        provider = FakeProvider([Turn(text=self.SKILL_TEXT)])

        suggestion = cli._skill_suggestion(provider, self.successful_messages())

        self.assertEqual(suggestion, self.SKILL_TEXT)
        sent = provider.calls[0]["messages"]
        self.assertEqual(len(sent), 1)
        self.assertIn("read_file", sent[0].content)
        self.assertIn("write_file", sent[0].content)
        for private_value in (
            "task-private-prompt",
            "private-image-base64",
            "/private/project/key.txt",
            "private-tool-argument",
            "private-tool-output",
            "task-private-final-response",
        ):
            self.assertNotIn(private_value, sent[0].content)
        self.assertEqual(sent[0].images, [])

    def test_failed_tools_and_provider_errors_do_not_generate_suggestions(self):
        messages = self.successful_messages()
        messages[2].tool_results[0]["is_error"] = True
        provider = FakeProvider([])
        self.assertIsNone(cli._skill_suggestion(provider, messages))
        self.assertEqual(provider.calls, [])

        messages = self.successful_messages()
        messages[2].tool_results[0].update(
            name="run_command", content="exit code 7\nfailed"
        )
        messages[1].tool_calls[0].name = "run_command"
        provider = FakeProvider([])
        self.assertIsNone(cli._skill_suggestion(provider, messages))
        self.assertEqual(provider.calls, [])

        messages = self.successful_messages()
        messages[-1].content = "[provider error] unavailable"
        provider = FakeProvider([])
        self.assertIsNone(cli._skill_suggestion(provider, messages))
        self.assertEqual(provider.calls, [])

    def test_offer_saves_an_inactive_draft_only_after_confirmation(self):
        provider = FakeProvider([Turn(text=self.SKILL_TEXT)])
        agent = Agent(provider, ToolRegistry(self.workspace), AgentConfig())
        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            patch("builtins.input", return_value="yes"),
            redirect_stdout(output),
        ):
            cli._offer_skill_suggestion(agent, self.successful_messages())

        self.assertEqual(list_skill_drafts(self.home), ["reusable-workflow"])
        self.assertEqual(discover(self.workspace, self.home), [])
        self.assertIn("helix skills approve reusable-workflow", output.getvalue())

    def test_declining_a_suggestion_does_not_save_a_draft(self):
        provider = FakeProvider([Turn(text=self.SKILL_TEXT)])
        agent = Agent(provider, ToolRegistry(self.workspace), AgentConfig())
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            patch("builtins.input", return_value="no"),
            redirect_stdout(io.StringIO()),
        ):
            cli._offer_skill_suggestion(agent, self.successful_messages())
        self.assertEqual(list_skill_drafts(self.home), [])
        self.assertEqual(discover(self.workspace, self.home), [])

    def test_drafts_validate_review_and_require_explicit_replace(self):
        draft = save_skill_draft(self.SKILL_TEXT, self.home)
        self.assertEqual(list_skill_drafts(self.home), ["reusable-workflow"])
        self.assertEqual(read_skill_draft("reusable-workflow", self.home), self.SKILL_TEXT)
        if os.name == "posix":
            self.assertEqual(draft.stat().st_mode & 0o777, 0o600)

        active = approve_skill_draft("reusable-workflow", self.workspace, self.home)
        original = active.read_text(encoding="utf-8")
        self.assertEqual(discover(self.workspace, self.home)[0].name, "reusable-workflow")
        self.assertEqual(list_skill_drafts(self.home), [])

        replacement = self.SKILL_TEXT.replace("Inspect the relevant files.", "Map the relevant workflow.")
        save_skill_draft(replacement, self.home)
        with self.assertRaisesRegex(ValueError, "pass --replace"):
            approve_skill_draft("reusable-workflow", self.workspace, self.home)
        self.assertEqual(active.read_text(encoding="utf-8"), original)

        replaced = approve_skill_draft(
            "reusable-workflow", self.workspace, self.home, replace=True
        )
        self.assertEqual(replaced, active)
        self.assertIn("Map the relevant workflow.", active.read_text(encoding="utf-8"))
        self.assertEqual(list_skill_drafts(self.home), [])

    def test_draft_validation_rejects_bad_or_credential_bearing_content(self):
        with self.assertRaisesRegex(ValueError, "front matter"):
            save_skill_draft("not a skill", self.home)
        secret_skill = self.SKILL_TEXT.replace(
            "Inspect the relevant files.", "api_key: abcdefghijklmnop"
        )
        with self.assertRaisesRegex(ValueError, "credential"):
            save_skill_draft(secret_skill, self.home)
        traversal_skill = self.SKILL_TEXT.replace("reusable-workflow", "..")
        with self.assertRaisesRegex(ValueError, "skill name"):
            save_skill_draft(traversal_skill, self.home)
        self.assertEqual(list_skill_drafts(self.home), [])

        save_skill_draft(self.SKILL_TEXT, self.home)
        discard_skill_draft("reusable-workflow", self.home)
        self.assertEqual(list_skill_drafts(self.home), [])

    def test_cli_reviews_and_approves_a_draft(self):
        save_skill_draft(self.SKILL_TEXT, self.home)
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main(
                ["skills", "drafts", "reusable-workflow", "--workspace", str(self.workspace)]
            )
        self.assertEqual(result, 0, errors.getvalue())
        self.assertIn("# Reusable workflow", output.getvalue())

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main(
                ["skills", "approve", "reusable-workflow", "--workspace", str(self.workspace)]
            )
        self.assertEqual(result, 0, errors.getvalue())
        self.assertIn("Activated approved skill", output.getvalue())
        self.assertEqual(discover(self.workspace, self.home)[0].name, "reusable-workflow")

        replacement = self.SKILL_TEXT.replace("Inspect the relevant files.", "Map the relevant workflow.")
        save_skill_draft(replacement, self.home)
        active_path = self.workspace / ".helix" / "skills" / "reusable-workflow" / "SKILL.md"
        original = active_path.read_text(encoding="utf-8")
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stderr(errors),
        ):
            result = cli.main(
                ["skills", "approve", "reusable-workflow", "--workspace", str(self.workspace)]
            )
        self.assertEqual(result, 1)
        self.assertIn("pass --replace", errors.getvalue())
        self.assertEqual(active_path.read_text(encoding="utf-8"), original)

        with patch("helix.cli.helix_home", return_value=self.home), redirect_stdout(io.StringIO()):
            result = cli.main(
                ["skills", "approve", "reusable-workflow", "--replace", "--workspace", str(self.workspace)]
            )
        self.assertEqual(result, 0)
        self.assertIn("Map the relevant workflow.", active_path.read_text(encoding="utf-8"))


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "ws"
        self.workspace.mkdir()
        self.home = Path(self._tmp.name) / "home"
        self.memory = Memory(self.home)

    def tearDown(self):
        self._tmp.cleanup()

    def test_remember_and_prompt(self):
        self.assertEqual(self.memory.prompt(), "")
        self.memory.remember("deploys use systemd on the VPS")
        self.memory.remember_user("prefers FastAPI and Python 3.12")
        prompt = self.memory.prompt()
        self.assertIn("MEMORY", prompt)
        self.assertIn("deploys use systemd", prompt)
        self.assertIn("USER PROFILE", prompt)
        self.assertIn("prefers FastAPI", prompt)
        self.assertIn("remember_user", prompt)

    def test_context_files_and_build_system(self):
        (self.workspace / "AGENTS.md").write_text(
            "Run tests with pytest.", encoding="utf-8"
        )
        registry = ToolRegistry(self.workspace, memory=self.memory)
        self.assertIn("remember", registry.names())
        content, error = registry.call("remember", {"text": "tests use pytest"})
        self.assertFalse(error)
        self.assertIn("MEMORY.md", content)

        system = build_system("base system", self.workspace, self.memory, [])
        self.assertIn("base system", system)
        self.assertIn("Run tests with pytest.", system)
        self.assertIn("tests use pytest", system)


class JobsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name) / "home"
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        self.store = JobStore(self.home)

    def tearDown(self):
        self._tmp.cleanup()

    def test_interval_parser_and_persistent_job_controls(self):
        self.assertEqual(parse_interval("30s"), 30)
        self.assertEqual(parse_interval("15m"), 900)
        self.assertEqual(parse_interval("2h"), 7200)
        self.assertEqual(parse_interval("1d"), 86400)
        with self.assertRaisesRegex(JobError, "interval"):
            parse_interval("soon")
        with self.assertRaisesRegex(JobError, "at least"):
            parse_interval("0m")

        created = self.store.add_job(
            "daily-check", "Check the workspace", 3600, self.workspace
        )
        restored = JobStore(self.home)
        self.assertEqual(restored.list_jobs()[0]["prompt"], "Check the workspace")
        self.assertEqual(restored.list_jobs()[0]["every_seconds"], 3600)
        self.assertTrue(created["enabled"])

        restored.set_enabled("daily-check", False)
        self.assertFalse(restored.get_job("daily-check")["enabled"])
        restored.set_enabled("daily-check", True)
        claim = restored._claim_run("daily-check", force=True)
        run_id = claim["run_id"]
        self.assertEqual(restored.request_cancel("daily-check"), run_id)
        self.assertTrue(restored.cancel_requested("daily-check", run_id))
        restored.finish_run("daily-check", run_id, "cancelled", "stopped")
        history = restored.history("daily-check")
        self.assertEqual(history[0]["status"], "cancelled")
        self.assertEqual(history[0]["output"], "stopped")

        restored.remove_job("daily-check")
        self.assertEqual(restored.list_jobs(), [])
        self.assertEqual(len(restored.history("daily-check")), 1)

    def test_one_time_job_is_persisted_runs_due_once_and_disables(self):
        run_at = "2099-05-06T07:08:09+00:00"
        job = self.store.add_one_time_job(
            "one-shot", "Run a single check", run_at, self.workspace
        )
        restored = JobStore(self.home)
        saved = restored.get_job("one-shot")
        self.assertTrue(saved["one_time"])
        self.assertEqual(saved["one_time_at"], run_at)
        self.assertEqual(saved["next_run_at"], job["next_run_at"])
        self.assertTrue(saved["enabled"])

        with self.assertRaisesRegex(JobError, "timezone"):
            self.store.add_one_time_job(
                "no-timezone", "Run once", "2099-05-06T07:08:09", self.workspace
            )

        with patch("helix.jobs.time.time", return_value=job["next_run_at"] - 1):
            self.assertIsNone(self.store._claim_run("one-shot", force=False))
        with patch("helix.jobs.time.time", return_value=job["next_run_at"] + 1):
            claim = self.store._claim_run("one-shot", force=False)
        self.assertIsNotNone(claim)
        self.assertEqual(claim["job"]["next_run_at"], job["next_run_at"])
        self.store.finish_run("one-shot", claim["run_id"], "failed", "first attempt failed")

        completed = restored.get_job("one-shot")
        self.assertFalse(completed["enabled"])
        self.assertEqual(completed["last_status"], "failed")
        self.assertIsNone(completed["next_retry_at"])
        with patch("helix.jobs.time.time", return_value=job["next_run_at"] + 3600):
            self.assertIsNone(restored._claim_run("one-shot", force=False))
        with self.assertRaisesRegex(JobError, "already run"):
            restored._claim_run("one-shot", force=True)
        with self.assertRaisesRegex(JobError, "already run"):
            restored.set_enabled("one-shot", True)

        interrupted = self.store.add_one_time_job(
            "interrupted-once", "Run once", run_at, self.workspace
        )
        self.assertIsNotNone(self.store._claim_run("interrupted-once", force=True))
        with patch("helix.jobs.time.time", return_value=interrupted["next_run_at"] + 3600):
            self.store.recover_stale_runs()
        recovered = self.store.get_job("interrupted-once")
        self.assertFalse(recovered["enabled"])
        self.assertEqual(recovered["last_status"], "interrupted")
        self.assertIsNone(recovered["active_run_id"])

    def test_edit_job_preserves_omitted_values_and_recalculates_interval(self):
        alternate_workspace = Path(self._tmp.name) / "alternate"
        alternate_workspace.mkdir()
        created = self.store.add_job(
            "editable", "Original prompt", 3600, self.workspace,
            max_retries=2, retry_backoff_seconds=120, timeout_seconds=300,
        )
        self.store.set_enabled("editable", False)

        with patch("helix.jobs.time.time", return_value=100000):
            edited = self.store.edit_job(
                "editable", prompt="  Updated prompt  ", every_seconds=7200,
                workspace=alternate_workspace, max_retries=3,
                retry_backoff_seconds=300, timeout_seconds=600,
            )

        self.assertEqual(edited["prompt"], "Updated prompt")
        self.assertEqual(edited["every_seconds"], 7200)
        self.assertEqual(edited["workspace"], str(alternate_workspace.resolve()))
        self.assertEqual(edited["max_retries"], 3)
        self.assertEqual(edited["retry_backoff_seconds"], 300)
        self.assertEqual(edited["timeout_seconds"], 600)
        self.assertEqual(edited["next_run_at"], 107200)
        self.assertFalse(edited["enabled"])

        with patch("helix.jobs.time.time", return_value=200000):
            prompt_only = self.store.edit_job("editable", prompt="Prompt only")
        self.assertEqual(prompt_only["prompt"], "Prompt only")
        self.assertEqual(prompt_only["every_seconds"], 7200)
        self.assertEqual(prompt_only["workspace"], str(alternate_workspace.resolve()))
        self.assertEqual(prompt_only["max_retries"], 3)
        self.assertEqual(prompt_only["retry_backoff_seconds"], 300)
        self.assertEqual(prompt_only["timeout_seconds"], 600)
        self.assertEqual(prompt_only["next_run_at"], 107200)
        self.assertEqual(prompt_only["created_at"], created["created_at"])
        self.assertFalse(prompt_only["enabled"])

    def test_edit_job_rejects_active_runs_and_invalid_values(self):
        self.store.add_job("busy", "Prompt", 3600, self.workspace)
        self.store._claim_run("busy", force=True)
        with self.assertRaisesRegex(JobError, "while it is running"):
            self.store.edit_job("busy", prompt="Changed")

        self.store.finish_run(
            "busy", self.store.get_job("busy")["active_run_id"], "succeeded", "done"
        )
        original = self.store.get_job("busy")
        with self.assertRaisesRegex(JobError, "retry count"):
            self.store.edit_job("busy", max_retries=11)
        self.assertEqual(self.store.get_job("busy"), original)

    def test_job_timeout_is_persisted_and_validated(self):
        created = self.store.add_job(
            "bounded", "Check the workspace", 3600, self.workspace,
            timeout_seconds=parse_interval("2m"),
        )
        self.assertEqual(created["timeout_seconds"], 120)
        self.assertEqual(JobStore(self.home).get_job("bounded")["timeout_seconds"], 120)

        unlimited = self.store.add_job(
            "unlimited", "Check the workspace", 3600, self.workspace
        )
        self.assertIsNone(unlimited["timeout_seconds"])
        with self.assertRaisesRegex(JobError, "between 1 second and 30 days"):
            self.store.add_job(
                "too-short", "Prompt", 60, self.workspace, timeout_seconds=0
            )
        with self.assertRaisesRegex(JobError, "between 1 second and 30 days"):
            self.store.add_job(
                "too-long", "Prompt", 60, self.workspace,
                timeout_seconds=30 * 86400 + 1,
            )

    def test_job_schedule_export_import_round_trips_definitions_only(self):
        self.store.add_job(
            "weekly-review", "Review the workspace", parse_interval("1d"),
            self.workspace, max_retries=2,
            retry_backoff_seconds=parse_interval("30s"),
            timeout_seconds=parse_interval("5m"),
        )
        self.store.set_enabled("weekly-review", False)
        run = self.store._claim_run("weekly-review", force=True)
        self.store.finish_run("weekly-review", run["run_id"], "succeeded", "old output")

        exported = self.store.export_definitions()
        self.assertEqual(exported["format"], "helix-job-schedules")
        self.assertEqual(exported["version"], 1)
        self.assertEqual(
            exported["jobs"][0],
            {
                "name": "weekly-review",
                "prompt": "Review the workspace",
                "workspace": str(self.workspace.resolve()),
                "one_time": False,
                "every": "1d",
                "at": None,
                "max_retries": 2,
                "retry_backoff": "30s",
                "timeout": "5m",
                "enabled": False,
            },
        )

        imported_store = JobStore(Path(self._tmp.name) / "destination")
        imported = imported_store.import_definitions(exported)
        self.assertEqual(len(imported), 1)
        job = imported_store.get_job("weekly-review")
        self.assertFalse(job["enabled"])
        self.assertEqual(job["every_seconds"], 86400)
        self.assertEqual(job["max_retries"], 2)
        self.assertEqual(job["retry_backoff_seconds"], 30)
        self.assertEqual(job["timeout_seconds"], 300)
        self.assertIsNone(job["last_status"])
        self.assertEqual(imported_store.history("weekly-review"), [])

    def test_schedule_import_validates_fields_and_never_overwrites(self):
        template = {
            "format": "helix-job-schedules",
            "version": 1,
            "jobs": [
                {
                    "name": "safe-job",
                    "prompt": "Run a check",
                    "workspace": str(self.workspace),
                    "every": "1h",
                    "max_retries": 0,
                    "retry_backoff": "1m",
                    "timeout": None,
                    "enabled": True,
                }
            ],
        }
        invalid_values = (
            ("name", "not a valid name", "job name"),
            ("every", "0m", "at least one second"),
            ("prompt", "   ", "non-empty prompt"),
            ("workspace", str(self.workspace / "missing"), "not a directory"),
        )
        for field, value, message in invalid_values:
            with self.subTest(field=field):
                payload = json.loads(json.dumps(template))
                payload["jobs"][0][field] = value
                with self.assertRaisesRegex(JobError, message):
                    self.store.import_definitions(payload)
        self.assertEqual(self.store.list_jobs(), [])

        self.store.add_job("existing", "Keep this prompt", 3600, self.workspace)
        payload = json.loads(json.dumps(template))
        payload["jobs"].extend(
            [
                {
                    **payload["jobs"][0],
                    "name": "new-job",
                },
                {
                    **payload["jobs"][0],
                    "name": "existing",
                    "prompt": "Do not replace this",
                },
            ]
        )
        with self.assertRaisesRegex(JobError, "already exist and were not changed"):
            self.store.import_definitions(payload)
        self.assertEqual(self.store.get_job("existing")["prompt"], "Keep this prompt")
        with self.assertRaisesRegex(JobError, "no scheduled job"):
            self.store.get_job("new-job")

    def test_failed_attempts_retry_with_persistent_relationships(self):
        self.store.add_job(
            "retryable", "Check the workspace", 3600, self.workspace,
            max_retries=2, retry_backoff_seconds=5,
        )
        with patch("helix.jobs.time.time", return_value=1000.0):
            first = self.store._claim_run("retryable", force=True)
            self.store.finish_run("retryable", first["run_id"], "failed", "first failure")
        job = JobStore(self.home).get_job("retryable")
        self.assertEqual(job["next_retry_at"], 1005.0)
        self.assertEqual(job["retry_attempt"], 2)

        with patch("helix.jobs.time.time", return_value=1004.0):
            self.assertIsNone(JobStore(self.home)._claim_run("retryable", force=False))
        with patch("helix.jobs.time.time", return_value=1005.0):
            second = JobStore(self.home)._claim_run("retryable", force=False)
            self.assertEqual(second["run_id"], second["job"]["active_run_id"])
            self.assertEqual(second["job"]["active_attempt"], 2)
            self.store.finish_run("retryable", second["run_id"], "failed", "second failure")
        with patch("helix.jobs.time.time", return_value=1010.0):
            third = self.store._claim_run("retryable", force=False)
            self.assertEqual(third["job"]["active_attempt"], 3)
            self.store.finish_run("retryable", third["run_id"], "failed", "third failure")

        job = self.store.get_job("retryable")
        self.assertIsNone(job["next_retry_at"])
        self.assertIsNone(job["retry_attempt"])
        attempts = {run["run_id"]: run for run in self.store.history("retryable")}
        self.assertEqual(attempts[first["run_id"]]["attempt"], 1)
        self.assertIsNone(attempts[first["run_id"]]["retry_of"])
        self.assertEqual(attempts[second["run_id"]]["retry_of"], first["run_id"])
        self.assertEqual(attempts[third["run_id"]]["retry_of"], second["run_id"])
        self.assertEqual(attempts[first["run_id"]]["output"], "first failure")
        self.assertEqual(attempts[second["run_id"]]["status"], "failed")
        self.assertEqual(attempts[third["run_id"]]["output"], "third failure")

    def test_successful_retry_clears_pending_retry_and_returns_to_schedule(self):
        self.store.add_job(
            "recoverable", "Check the workspace", 3600, self.workspace,
            max_retries=1, retry_backoff_seconds=3,
        )
        with patch("helix.jobs.time.time", return_value=2000.0):
            first = self.store._claim_run("recoverable", force=True)
            self.store.finish_run("recoverable", first["run_id"], "failed", "temporary failure")
        with patch("helix.jobs.time.time", return_value=2003.0):
            retry = self.store._claim_run("recoverable", force=False)
            self.store.finish_run("recoverable", retry["run_id"], "succeeded", "recovered")

        job = self.store.get_job("recoverable")
        self.assertIsNone(job["next_retry_at"])
        self.assertEqual(job["next_run_at"], 5600.0)
        attempts = {run["run_id"]: run for run in self.store.history("recoverable")}
        self.assertEqual(attempts[retry["run_id"]]["retry_of"], first["run_id"])
        self.assertEqual(attempts[retry["run_id"]]["output"], "recovered")

    def test_retry_policy_limits_are_enforced(self):
        with self.assertRaisesRegex(JobError, "between 0 and 10"):
            self.store.add_job(
                "too-many", "Prompt", 60, self.workspace, max_retries=11
            )
        with self.assertRaisesRegex(JobError, "between 1 second and 30 days"):
            self.store.add_job(
                "too-long", "Prompt", 60, self.workspace,
                max_retries=1, retry_backoff_seconds=30 * 86400 + 1,
            )

    def test_scheduler_rejects_worker_limits_outside_supported_range(self):
        with self.assertRaisesRegex(JobError, "worker limit must be between 1 and 32"):
            run_scheduler(self.store, workers=33)

    def test_scheduler_runs_jobs_concurrently_with_isolated_controls(self):
        for name in ("alpha", "beta", "gamma"):
            self.store.add_job(name, f"Run {name}", 3600, self.workspace)
            with self.store._locked():
                job = self.store._read_job_unlocked(name)
                job["next_run_at"] = 0
                self.store._write_job_unlocked(job)

        state_lock = threading.Lock()
        current_workers = 0
        maximum_workers = 0
        started = []
        both_started = threading.Event()
        let_beta_finish = threading.Event()

        def fake_run_due(_runner, name):
            nonlocal current_workers, maximum_workers
            claim = self.store._claim_run(name, force=False)
            if claim is None:
                return None
            run_id = claim["run_id"]
            with state_lock:
                started.append(name)
                current_workers += 1
                maximum_workers = max(maximum_workers, current_workers)
                if current_workers == 2:
                    both_started.set()
            try:
                while True:
                    if self.store.cancel_requested(name, run_id):
                        status, output = "cancelled", "cancel requested"
                        break
                    if name == "beta" and let_beta_finish.is_set():
                        status, output = "succeeded", "finished while paused"
                        break
                    let_beta_finish.wait(0.01)
                return self.store.finish_run(name, run_id, status, output)
            finally:
                with state_lock:
                    current_workers -= 1

        def coordinate_workers(futures, timeout, **_kwargs):
            if not both_started.wait(timeout=2):
                raise KeyboardInterrupt
            self.store.request_cancel("alpha")
            self.store.set_enabled("beta", False)
            self.store.remove_job("gamma")
            let_beta_finish.set()
            done, pending = wait_for_futures(
                futures, timeout=2, return_when=ALL_COMPLETED
            )
            if pending:
                raise KeyboardInterrupt
            return done, pending

        with (
            patch.object(JobRunner, "run_due", fake_run_due),
            patch("helix.jobs.wait", side_effect=coordinate_workers),
            patch("helix.jobs.time.sleep", side_effect=KeyboardInterrupt),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(KeyboardInterrupt):
                run_scheduler(self.store, poll_interval=0.1, workers=2)

        self.assertEqual(set(started), {"alpha", "beta"})
        self.assertEqual(maximum_workers, 2)
        self.assertEqual(self.store.history("alpha")[0]["status"], "cancelled")
        self.assertEqual(self.store.history("beta")[0]["status"], "succeeded")
        self.assertEqual(self.store.history("gamma"), [])
        self.assertFalse(self.store.get_job("beta")["enabled"])
        with self.assertRaisesRegex(JobError, "no scheduled job"):
            self.store.get_job("gamma")

    def test_runner_records_success_and_tool_failure(self):
        payloads = [
            {
                "ok": True,
                "messages": [{"role": "assistant", "content": "All done."}],
            },
            {
                "ok": True,
                "messages": [
                    {
                        "role": "user",
                        "tool_results": [
                            {"name": "read_file", "content": "missing", "is_error": True}
                        ],
                    },
                    {"role": "assistant", "content": "Could not finish."},
                ],
            },
        ]
        commands = []

        class FinishedWorker:
            def __init__(self, command, **kwargs):
                commands.append(command)
                self.pid = os.getpid()
                self.returncode = 0
                kwargs["stdout"].write(json.dumps(payloads.pop(0)).encode("utf-8"))
                kwargs["stdout"].flush()

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                return self.returncode

        self.store.add_job("good", "Run good task", 3600, self.workspace)
        self.store.add_job("bad", "Run failing task", 3600, self.workspace)
        with patch("helix.jobs.subprocess.Popen", side_effect=FinishedWorker):
            good = JobRunner(self.store).run_now("good")
            bad = JobRunner(self.store).run_now("bad")

        self.assertEqual(good["status"], "succeeded")
        self.assertEqual(good["output"], "All done.")
        self.assertEqual(bad["status"], "failed")
        self.assertEqual(bad["output"], "Could not finish.")
        self.assertIn("--json", commands[0])
        self.assertIn("--workspace", commands[0])
        self.assertEqual(self.store.history("good")[0]["output"], "All done.")

    def test_runner_honors_a_per_job_cancel_request(self):
        self.store.add_job("active", "Long task", 3600, self.workspace)
        store = self.store

        class WaitingWorker:
            def __init__(self, _command, **_kwargs):
                self.pid = os.getpid()
                self.returncode = None
                self.requested = False

            def poll(self):
                if not self.requested:
                    self.requested = True
                    store.request_cancel("active")
                return self.returncode

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return self.returncode

        with (
            patch("helix.jobs.subprocess.Popen", side_effect=WaitingWorker),
            patch.object(
                JobRunner, "_terminate", staticmethod(lambda process: process.terminate())
            ),
        ):
            run = JobRunner(self.store).run_now("active")

        self.assertEqual(run["status"], "cancelled")
        self.assertEqual(self.store.get_job("active")["active_run_id"], None)

    def test_runner_marks_timed_out_runs_and_keeps_captured_output(self):
        self.store.add_job(
            "limited", "Long task", 3600, self.workspace,
            max_retries=1, timeout_seconds=1,
        )
        store = self.store

        class WaitingWorker:
            def __init__(self, _command, **kwargs):
                self.pid = 12345
                self.returncode = None
                kwargs["stdout"].write(b"partial captured output")
                kwargs["stdout"].flush()

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -signal.SIGTERM

            def wait(self, timeout=None):
                return self.returncode

        with (
            patch("helix.jobs.subprocess.Popen", side_effect=WaitingWorker),
            patch.object(
                JobRunner, "_terminate", staticmethod(lambda process: process.terminate())
            ),
            patch("helix.jobs.time.monotonic", side_effect=[10.0, 12.0]),
        ):
            run = JobRunner(self.store).run_now("limited")

        self.assertEqual(run["status"], "timed_out")
        self.assertIn("partial captured output", run["output"])
        self.assertIn("Job timed out after 1s", run["output"])
        self.assertEqual(self.store.history("limited")[0]["status"], "timed_out")
        self.assertIsNone(self.store.get_job("limited")["active_run_id"])
        self.assertIsNone(self.store.get_job("limited")["next_retry_at"])

    def test_scheduler_continues_to_another_job_after_timeout(self):
        for name in ("limited", "other"):
            self.store.add_job(
                name, f"Run {name}", 3600, self.workspace,
                timeout_seconds=1 if name == "limited" else None,
            )
            with self.store._locked():
                job = self.store._read_job_unlocked(name)
                job["next_run_at"] = 0
                self.store._write_job_unlocked(job)
        dispatched = []

        def finish_job(_runner, name):
            claim = self.store._claim_run(name, force=False)
            run = self.store.finish_run(
                name, claim["run_id"],
                "timed_out" if name == "limited" else "succeeded", name,
            )
            dispatched.append(name)
            if name == "other":
                raise KeyboardInterrupt
            return run

        with (
            patch.object(JobRunner, "run_due", finish_job),
            redirect_stdout(io.StringIO()),
            self.assertRaises(KeyboardInterrupt),
        ):
            run_scheduler(self.store, poll_interval=0.1, workers=1)

        self.assertEqual(dispatched, ["limited", "other"])
        self.assertEqual(self.store.history("limited")[0]["status"], "timed_out")
        self.assertEqual(self.store.history("other")[0]["status"], "succeeded")

    @unittest.skipUnless(os.name == "posix", "POSIX process groups are required")
    def test_termination_kills_remaining_process_group_after_leader_exits(self):
        process = Mock()
        process.pid = 12345
        process.wait.return_value = 0
        with (
            patch("helix.jobs.os.killpg") as killpg,
            patch.object(JobRunner, "_process_group_exists", return_value=True),
            patch("helix.jobs.PROCESS_TERMINATE_GRACE_SECONDS", 0),
        ):
            JobRunner._terminate(process)

        self.assertEqual(
            [call.args for call in killpg.call_args_list],
            [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)],
        )

    def test_scheduler_cli_accepts_worker_limit(self):
        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            patch("helix.cli.run_scheduler", side_effect=KeyboardInterrupt) as scheduler,
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["scheduler", "--workers", "3"]), 0)
        self.assertEqual(scheduler.call_args.args[1:], (2.0, 3))
        self.assertIn("scheduler stopped", output.getvalue())

    def test_cli_creates_lists_pauses_runs_and_removes_jobs(self):
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main(
                [
                    "jobs", "add", "weekly", "--every", "1d", "--prompt", "Review files",
                    "--workspace", str(self.workspace), "--retries", "2",
                    "--retry-backoff", "30s", "--timeout", "5m",
                ]
            )
        self.assertEqual(result, 0, errors.getvalue())
        self.assertIn("Up to 2 retries", output.getvalue())
        self.assertIn("Maximum run duration: 5m", output.getvalue())
        self.assertIn("Keep it running with `helix scheduler`", output.getvalue())
        self.assertEqual(JobStore(self.home).get_job("weekly")["max_retries"], 2)
        self.assertEqual(JobStore(self.home).get_job("weekly")["timeout_seconds"], 300)

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            result = cli.main(["jobs", "list"])
        self.assertEqual(result, 0)
        self.assertIn("weekly", output.getvalue())
        self.assertIn("1d", output.getvalue())
        self.assertIn("TIMEOUT", output.getvalue())
        self.assertIn("5m", output.getvalue())
        self.assertIn("regular schedule at", output.getvalue())

        retry_store = JobStore(self.home)
        failed_attempt = retry_store._claim_run("weekly", force=True)
        retry_store.finish_run(
            "weekly", failed_attempt["run_id"], "failed", "synthetic failure"
        )
        output = io.StringIO()
        with patch("helix.cli.helix_home", return_value=self.home), redirect_stdout(output):
            self.assertEqual(cli.main(["jobs", "list"]), 0)
        self.assertIn("retry attempt 2 at", output.getvalue())

        output = io.StringIO()
        with patch("helix.cli.helix_home", return_value=self.home), redirect_stdout(output):
            self.assertEqual(cli.main(["jobs", "history", "weekly"]), 0)
        self.assertIn("attempt 1", output.getvalue())
        self.assertIn("synthetic failure", output.getvalue())

        with patch("helix.cli.helix_home", return_value=self.home), redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["jobs", "pause", "weekly"]), 0)
            self.assertFalse(JobStore(self.home).get_job("weekly")["enabled"])
            self.assertEqual(cli.main(["jobs", "resume", "weekly"]), 0)
            self.assertTrue(JobStore(self.home).get_job("weekly")["enabled"])
            self.assertEqual(cli.main(["jobs", "remove", "weekly"]), 0)
        self.assertEqual(JobStore(self.home).list_jobs(), [])

    def test_cli_edits_jobs_and_reports_resulting_settings(self):
        alternate_workspace = Path(self._tmp.name) / "alternate-workspace"
        alternate_workspace.mkdir()
        self.store.add_job(
            "editable", "Original prompt", 3600, self.workspace,
            max_retries=1, retry_backoff_seconds=120, timeout_seconds=300,
        )
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            patch("helix.jobs.time.time", return_value=100000),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main([
                "jobs", "edit", "editable", "--prompt", "Updated prompt",
                "--every", "2h", "--workspace", str(alternate_workspace),
                "--retries", "3", "--retry-backoff", "5m", "--timeout", "30m",
                "--paused",
            ])
        self.assertEqual(result, 0, errors.getvalue())

        job = JobStore(self.home).get_job("editable")
        self.assertEqual(job["prompt"], "Updated prompt")
        self.assertEqual(job["every_seconds"], 7200)
        self.assertEqual(job["workspace"], str(alternate_workspace.resolve()))
        self.assertEqual(job["max_retries"], 3)
        self.assertEqual(job["retry_backoff_seconds"], 300)
        self.assertEqual(job["timeout_seconds"], 1800)
        self.assertEqual(job["next_run_at"], 107200)
        self.assertFalse(job["enabled"])
        rendered = output.getvalue()
        for expected in (
            "Updated job editable:", "prompt: Updated prompt", "interval: 2h",
            str(alternate_workspace.resolve()), "retries: 3; backoff: 5m",
            "timeout: 30m", "state: paused", "next run:",
        ):
            self.assertIn(expected, rendered)

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            self.assertEqual(
                cli.main(["jobs", "edit", "editable", "--prompt", "Prompt only"]), 0
            )
        unchanged = JobStore(self.home).get_job("editable")
        self.assertEqual(unchanged["prompt"], "Prompt only")
        self.assertEqual(unchanged["every_seconds"], 7200)
        self.assertEqual(unchanged["max_retries"], 3)
        self.assertEqual(unchanged["retry_backoff_seconds"], 300)
        self.assertEqual(unchanged["timeout_seconds"], 1800)
        self.assertFalse(unchanged["enabled"])

        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "edit", "editable"]), 2)
        self.assertIn("usage: helix jobs edit", errors.getvalue())

    def test_cli_adds_and_reports_one_time_job_due_and_completion(self):
        run_at = "2099-05-06T07:08:09+00:00"
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main([
                "jobs", "add-once", "one-shot", "--at", run_at,
                "--prompt", "Run a single check", "--workspace", str(self.workspace),
            ])
        self.assertEqual(result, 0, errors.getvalue())
        self.assertIn("Scheduled one-time job one-shot", output.getvalue())
        self.assertIn("2099-05-06T07:08:09+00:00", output.getvalue())
        job = JobStore(self.home).get_job("one-shot")
        self.assertTrue(job["one_time"])
        self.assertEqual(job["workspace"], str(self.workspace.resolve()))

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["jobs", "list"]), 0)
        self.assertIn("one-shot", output.getvalue())
        self.assertIn("once", output.getvalue())
        self.assertIn("one-time due at", output.getvalue())
        self.assertIn("never", output.getvalue())

        with patch("helix.jobs.time.time", return_value=job["next_run_at"] + 1):
            claim = JobStore(self.home)._claim_run("one-shot", force=False)
        self.assertIsNotNone(claim)
        JobStore(self.home).finish_run("one-shot", claim["run_id"], "succeeded", "finished")

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["jobs", "list"]), 0)
        self.assertIn("done", output.getvalue())
        self.assertIn("completed succeeded; due at", output.getvalue())
        self.assertIn("succeeded", output.getvalue())

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["jobs", "history", "one-shot"]), 0)
        self.assertIn("succeeded", output.getvalue())

        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stderr(errors),
        ):
            result = cli.main([
                "jobs", "add-once", "invalid-date", "--at", "2099-05-06T07:08:09",
                "--prompt", "Run once",
            ])
        self.assertEqual(result, 2)
        self.assertIn("timezone", errors.getvalue())

    def test_cli_exports_and_imports_schedules_without_overwriting(self):
        self.store.add_job(
            "portable", "Review the workspace", 3600, self.workspace,
            max_retries=1, retry_backoff_seconds=30, timeout_seconds=120,
        )
        bundle = Path(self._tmp.name) / "job-schedules.json"
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "export", str(bundle)]), 0, errors.getvalue())
        exported = json.loads(bundle.read_text(encoding="utf-8"))
        self.assertEqual(exported["jobs"][0]["timeout"], "2m")
        if os.name == "posix":
            self.assertEqual(bundle.stat().st_mode & 0o777, 0o600)
        original_export = bundle.read_bytes()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "export", str(bundle)]), 1)
        self.assertIn("File exists", errors.getvalue())
        self.assertEqual(bundle.read_bytes(), original_export)

        destination = Path(self._tmp.name) / "destination"
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=destination),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "import", str(bundle)]), 0, errors.getvalue())
        imported_store = JobStore(destination)
        self.assertEqual(imported_store.get_job("portable")["prompt"], "Review the workspace")

        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=destination),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "import", str(bundle)]), 1)
        self.assertIn("already exist", errors.getvalue())
        self.assertEqual(imported_store.get_job("portable")["prompt"], "Review the workspace")


class RetryTest(unittest.TestCase):
    def test_retries_429_then_succeeds(self):
        class Flaky(OpenAICompatProvider):
            def __init__(self):
                super().__init__(
                    model="m", api_key="k", base_url="http://x/v1", retry_backoff=0
                )
                self.attempts = 0

            def _request_json(self, url, headers, payload):
                self.attempts += 1
                if self.attempts < 3:
                    raise ProviderError("busy", status=429)
                return {
                    "choices": [
                        {"message": {"content": "ok"}, "finish_reason": "stop"}
                    ]
                }

        provider = Flaky()
        data = provider._post_json("http://x/v1/chat/completions", {}, {})
        self.assertEqual(provider.attempts, 3)
        self.assertEqual(data["choices"][0]["message"]["content"], "ok")

    def test_400_is_not_retried(self):
        class Bad(OpenAICompatProvider):
            def __init__(self):
                super().__init__(
                    model="m", api_key="k", base_url="http://x/v1", retry_backoff=0
                )
                self.attempts = 0

            def _request_json(self, url, headers, payload):
                self.attempts += 1
                raise ProviderError("bad request", status=400)

        provider = Bad()
        with self.assertRaises(ProviderError):
            provider._post_json("http://x/v1/chat/completions", {}, {})
        self.assertEqual(provider.attempts, 1)


class BareCommandTest(unittest.TestCase):
    def test_bare_command_starts_setup_before_first_configuration(self):
        output = io.StringIO()
        with (
            patch("helix.cli.config_path", return_value=Path("/missing/helix-config.json")),
            patch("helix.cli.cmd_setup", return_value=0) as setup,
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main([]), 0)
        setup.assert_called_once()

    def test_bare_command_starts_chat_after_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            config.touch()
            with (
                patch("helix.cli.config_path", return_value=config),
                patch("helix.cli.cmd_chat", return_value=0) as chat,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.main([]), 0)
        chat.assert_called_once()


class HermesStyleUITest(unittest.TestCase):
    def test_markdown_rendering_strips_markers_and_formats_blocks(self):
        theme = cli.ui.Theme(enabled=False)
        rendered = "\n".join(
            cli.ui.render_markdown(
                "# Title\n\n- one **two** `three`\n\n```python\nx = 1\n```\n", 60, theme
            )
        )
        self.assertIn("Title", rendered)
        self.assertIn("• one two three", rendered)
        self.assertNotIn("**", rendered)
        self.assertNotIn("`", rendered)
        self.assertIn("│ x = 1", rendered)

    def test_file_mentions_attach_workspace_content(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            (workspace / "notes.txt").write_text("secret notes", encoding="utf-8")
            expanded = cli._expand_file_mentions("read @notes.txt please", workspace)
            self.assertIn("Attached file: notes.txt", expanded)
            self.assertIn("secret notes", expanded)
            self.assertEqual(
                cli._expand_file_mentions("mail me@example.com", workspace),
                "mail me@example.com",
            )

    def test_welcome_renders_panel_with_tools_skills_and_aligned_borders(self):
        output = io.StringIO()
        with (
            redirect_stdout(output),
            patch("helix.ui.terminal_width", return_value=100),
        ):
            cli.ui.welcome(
                "anthropic", "claude-sonnet-4", Path("/tmp/demo"), None,
                ["read_file", "write_file", "fetch_url"], ["code-review"],
                "1.0.0", cli.ui.Theme(enabled=False),
            )
        rendered = output.getvalue()
        self.assertIn("Helix Agent v1.0.0 · stable", rendered)
        self.assertIn("✦", rendered)
        self.assertIn("read_file", rendered)
        self.assertIn("code-review", rendered)
        box_rows = [
            line for line in rendered.splitlines()
            if line.startswith(("╭", "│", "╰"))
        ]
        self.assertGreater(len(box_rows), 5)
        self.assertEqual(len({len(line) for line in box_rows}), 1)

    def test_update_without_installer_checkout_reports_error(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            errors = io.StringIO()
            with (
                patch("helix.cli.helix_home", return_value=Path(folder)),
                patch("helix.update_check.repo_root", return_value=Path(folder)),
                redirect_stdout(output),
                redirect_stderr(errors),
            ):
                result = cli.cmd_update(Mock(branch=None))
        self.assertEqual(result, 1)
        self.assertIn("no installer-managed", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
"""Tests for Helix: providers, tools, the agent loop, sessions and config."""

import io
import json
import os
import signal
import tempfile
import threading
import unittest
from concurrent.futures import ALL_COMPLETED, wait as wait_for_futures
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from helix import cli
from helix.agent import Agent, AgentConfig
from helix.config import (
    ENV_MAP,
    Settings,
    load_settings,
    make_provider,
    mask_key,
    resolve,
)
from helix.images import load_image
from helix.jobs import JobError, JobRunner, JobStore, parse_interval, run_scheduler
from helix.memory import Memory
from helix.prompt import build_system
from helix.providers import (
    PRESETS,
    AnthropicProvider,
    GeminiProvider,
    ImageData,
    Message,
    OpenAICompatProvider,
    ProviderError,
    ToolCall,
    Turn,
    build_provider,
    normalize_provider,
)
from helix.sessions import SessionError, SessionStore
from helix.skill_library import SKILL_BUNDLES, SKILL_LIBRARY
from helix.skills import (
    approve_skill_draft,
    create_skill,
    discover,
    discard_skill_draft,
    install_library_skills,
    list_skill_drafts,
    read_skill_draft,
    save_skill_draft,
    validate_skill_text,
)
from helix.tools import ToolRegistry


class FakeProvider:
    """Return scripted turns (or raise scripted exceptions)."""

    name = "fake"
    model = "fake-model"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def complete(self, messages, system="", tools=None, max_tokens=None):
        self.calls.append(
            {"messages": list(messages), "system": system, "tools": tools}
        )
        if not self.turns:
            raise AssertionError("no scripted turn left")
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


class CapturingOpenAI(OpenAICompatProvider):
    def __init__(self, response):
        super().__init__(model="m", api_key="key", base_url="http://x/v1")
        self.response = response
        self.requests = []

    def _post_json(self, url, headers, payload):
        self.requests.append((url, headers, payload))
        return self.response


class CapturingAnthropic(AnthropicProvider):
    def __init__(self, response):
        super().__init__(model="claude", api_key="akey", base_url="http://x")
        self.response = response
        self.requests = []

    def _post_json(self, url, headers, payload):
        self.requests.append((url, headers, payload))
        return self.response


class CapturingGemini(GeminiProvider):
    def __init__(self, response):
        super().__init__(model="gemini-1.5-flash", api_key="gkey")
        self.response = response
        self.requests = []

    def _post_json(self, url, headers, payload):
        self.requests.append((url, headers, payload))
        return self.response


class TerminalUITest(unittest.TestCase):
    def test_slash_command_completions_only_match_command_prefixes(self):
        self.assertEqual(
            cli.ui.command_completions("/pro", cli.CHAT_COMMANDS), ["/provider"]
        )
        self.assertEqual(cli.ui.command_completions("/unknown", cli.CHAT_COMMANDS), [])
        self.assertEqual(cli.ui.command_completions("hello /pro", cli.CHAT_COMMANDS), [])

    def test_prompt_input_uses_readline_completion_and_session_history(self):
        class FakeReadline:
            def __init__(self):
                self.completer = lambda _text, _state: None
                self.delimiters = " default "
                self.auto_history = True
                self.line_buffer = "/pro"
                self.history = []

            def get_completer(self):
                return self.completer

            def set_completer(self, completer):
                self.completer = completer

            def get_line_buffer(self):
                return self.line_buffer

            def get_completer_delims(self):
                return self.delimiters

            def set_completer_delims(self, delimiters):
                self.delimiters = delimiters

            def get_auto_history(self):
                return self.auto_history

            def set_auto_history(self, enabled):
                self.auto_history = enabled

            def parse_and_bind(self, _binding):
                pass

            def add_history(self, value):
                self.history.append(value)

        readline = FakeReadline()
        original_completer = readline.completer

        def enter_prompt(_prompt):
            self.assertEqual(readline.completer("", 0), "/provider")
            return "/provider"

        with (
            patch.dict("sys.modules", {"readline": readline}),
            patch("builtins.input", side_effect=enter_prompt),
        ):
            answer = cli.ui.prompt_input("you › ", cli.CHAT_COMMANDS)

        self.assertEqual(answer, "/provider")
        self.assertEqual(readline.history, ["/provider"])
        self.assertIs(readline.completer, original_completer)
        self.assertEqual(readline.delimiters, " default ")
        self.assertTrue(readline.auto_history)

    def test_prompt_input_falls_back_without_readline(self):
        with (
            patch.dict("sys.modules", {"readline": None}),
            patch("builtins.input", return_value="hello") as read_input,
        ):
            self.assertEqual(cli.ui.prompt_input("you › ", cli.CHAT_COMMANDS), "hello")
        read_input.assert_called_once_with("you › ")

    def test_assistant_and_tool_output_are_visibly_grouped(self):
        output = io.StringIO()
        theme = cli.ui.Theme(enabled=False)
        with redirect_stdout(output):
            cli.ui.print_assistant("Hello **world**", animate=False, theme=theme)
            cli.ui.print_tool_call("read_file", {"path": "a.txt"}, theme, key="call-1")
            cli.ui.print_tool_result(
                "file contents", False, theme, "read_file",
                arguments={"path": "a.txt"}, key="call-1",
            )
            cli.ui.print_tool_call("run_command", {"command": "false"}, theme, key="call-2")
            cli.ui.print_tool_result(
                "exit code 1\nboom", True, theme, "run_command",
                arguments={"command": "false"}, key="call-2",
            )

        rendered = output.getvalue()
        self.assertIn("✦ Helix", rendered)
        self.assertIn("─" * 40, rendered)
        self.assertIn("Hello world", rendered)
        self.assertIn("📖 Read a.txt", rendered)
        self.assertIn("✗ Run false", rendered)
        self.assertIn("[exit code 1]", rendered)
        self.assertIn("boom", rendered)
        self.assertNotIn("**", rendered)


class OpenAICompatTest(unittest.TestCase):
    def test_request_shape_and_tool_call_parsing(self):
        response = {
            "choices": [
                {
                    "message": {
                        "content": "let me read that",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": "a.txt"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"total_tokens": 10},
        }
        provider = CapturingOpenAI(response)
        messages = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                content="checking",
                tool_calls=[
                    ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {
                        "tool_call_id": "c1",
                        "name": "read_file",
                        "content": "hello",
                        "is_error": False,
                    }
                ],
            ),
        ]
        turn = provider.complete(
            messages,
            system="be nice",
            tools=[
                {
                    "name": "read_file",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.text, "let me read that")
        self.assertEqual(len(turn.tool_calls), 1)
        call = turn.tool_calls[0]
        self.assertEqual(call.id, "call_1")
        self.assertEqual(call.name, "read_file")
        self.assertEqual(call.arguments, {"path": "a.txt"})

        url, headers, payload = provider.requests[0]
        self.assertEqual(url, "http://x/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer key")
        self.assertEqual(
            [m["role"] for m in payload["messages"]],
            ["system", "user", "assistant", "tool"],
        )
        self.assertEqual(
            payload["messages"][2]["tool_calls"][0]["function"]["name"], "read_file"
        )
        self.assertEqual(payload["messages"][3]["tool_call_id"], "c1")
        self.assertEqual(payload["tools"][0]["function"]["name"], "read_file")

    def test_image_is_encoded_as_data_url(self):
        provider = CapturingOpenAI(
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )
        provider.complete(
            [
                Message(
                    role="user",
                    content="describe this",
                    images=[ImageData("image/png", "aGVsbG8=")],
                )
            ]
        )
        content = provider.requests[0][2]["messages"][0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "describe this"})
        self.assertEqual(
            content[1]["image_url"]["url"], "data:image/png;base64,aGVsbG8="
        )


class AnthropicTest(unittest.TestCase):
    def test_request_shape_and_parse(self):
        response = {
            "content": [
                {"type": "text", "text": "reading"},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "a.txt"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 5, "output_tokens": 7},
        }
        provider = CapturingAnthropic(response)
        messages = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="toolu_1", name="read_file", arguments={"path": "a.txt"})
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {
                        "tool_call_id": "toolu_1",
                        "name": "read_file",
                        "content": "hello",
                        "is_error": False,
                    }
                ],
            ),
        ]
        turn = provider.complete(
            messages,
            system="sys",
            tools=[
                {
                    "name": "read_file",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.tool_calls[0].id, "toolu_1")
        self.assertEqual(turn.tool_calls[0].arguments, {"path": "a.txt"})
        url, headers, payload = provider.requests[0]
        self.assertEqual(url, "http://x/v1/messages")
        self.assertEqual(headers["x-api-key"], "akey")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(payload["system"], "sys")
        self.assertEqual(payload["tools"][0]["input_schema"]["type"], "object")
        last = payload["messages"][-1]
        self.assertEqual(last["role"], "user")
        self.assertEqual(last["content"][0]["type"], "tool_result")
        self.assertEqual(last["content"][0]["tool_use_id"], "toolu_1")

    def test_image_uses_base64_source_block(self):
        provider = CapturingAnthropic(
            {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
        provider.complete(
            [
                Message(
                    role="user",
                    content="what is this?",
                    images=[ImageData("image/jpeg", "abc")],
                )
            ]
        )
        image = provider.requests[0][2]["messages"][0]["content"][1]
        self.assertEqual(image["type"], "image")
        self.assertEqual(
            image["source"],
            {"type": "base64", "media_type": "image/jpeg", "data": "abc"},
        )


class GeminiTest(unittest.TestCase):
    def test_request_shape_and_parse(self):
        response = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "looking"},
                            {
                                "functionCall": {
                                    "name": "read_file",
                                    "args": {"path": "a.txt"},
                                }
                            },
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"totalTokenCount": 12},
        }
        provider = CapturingGemini(response)
        messages = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="g1", name="read_file", arguments={"path": "a.txt"})
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {
                        "tool_call_id": "g1",
                        "name": "read_file",
                        "content": "hello",
                        "is_error": False,
                    }
                ],
            ),
        ]
        turn = provider.complete(
            messages,
            system="sys",
            tools=[
                {
                    "name": "read_file",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.text, "looking")
        self.assertEqual(turn.tool_calls[0].name, "read_file")
        self.assertEqual(turn.tool_calls[0].arguments, {"path": "a.txt"})

        url, headers, payload = provider.requests[0]
        self.assertIn("gemini-1.5-flash:generateContent", url)
        self.assertIn("key=gkey", url)
        self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "sys")
        self.assertEqual(
            payload["tools"][0]["functionDeclarations"][0]["name"], "read_file"
        )
        self.assertEqual(
            [c["role"] for c in payload["contents"]], ["user", "model", "user"]
        )
        last = payload["contents"][-1]
        self.assertEqual(last["parts"][0]["functionResponse"]["name"], "read_file")
        self.assertEqual(
            last["parts"][0]["functionResponse"]["response"], {"result": "hello"}
        )

    def test_image_uses_inline_data_part(self):
        provider = CapturingGemini(
            {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
        )
        provider.complete(
            [
                Message(
                    role="user",
                    content="describe it",
                    images=[ImageData("image/webp", "abc")],
                )
            ]
        )
        image = provider.requests[0][2]["contents"][0]["parts"][1]
        self.assertEqual(
            image, {"inlineData": {"mimeType": "image/webp", "data": "abc"}}
        )


class ImageInputTest(unittest.TestCase):
    def test_load_image_encodes_supported_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo.PNG"
            path.write_bytes(b"png-data")
            image = load_image(str(path))
        self.assertEqual(image.media_type, "image/png")
        self.assertEqual(image.data, "cG5nLWRhdGE=")

    def test_load_image_rejects_unsupported_file_type(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo.bmp"
            path.write_bytes(b"image")
            with self.assertRaisesRegex(ValueError, "unsupported image type"):
                load_image(str(path))


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name).resolve()
        self.registry = ToolRegistry(self.workspace)

    def tearDown(self):
        self._tmp.cleanup()

    def test_write_read_list_search(self):
        content, error = self.registry.call(
            "write_file", {"path": "notes/hello.txt", "content": "abc"}
        )
        self.assertFalse(error)
        self.assertIn("wrote 3 characters", content)

        content, error = self.registry.call("read_file", {"path": "notes/hello.txt"})
        self.assertFalse(error)
        self.assertEqual(content, "abc")

        content, error = self.registry.call(
            "append_file", {"path": "notes/hello.txt", "content": "def"}
        )
        self.assertFalse(error)
        content, error = self.registry.call("read_file", {"path": "notes/hello.txt"})
        self.assertEqual(content, "abcdef")

        content, error = self.registry.call("list_dir", {"path": "notes"})
        self.assertFalse(error)
        self.assertIn("hello.txt", content)

        content, error = self.registry.call("search_files", {"pattern": "**/*.txt"})
        self.assertFalse(error)
        self.assertIn("notes/hello.txt", content)

    def test_paths_are_sandboxed(self):
        content, error = self.registry.call("read_file", {"path": "../outside.txt"})
        self.assertTrue(error)
        self.assertIn("outside the workspace", content)

        content, error = self.registry.call(
            "write_file", {"path": "/etc/helix-test", "content": "x"}
        )
        self.assertTrue(error)

    def test_unknown_tool_and_missing_file(self):
        content, error = self.registry.call("nope", {})
        self.assertTrue(error)
        self.assertIn("unknown tool", content)
        content, error = self.registry.call("read_file", {"path": "missing.txt"})
        self.assertTrue(error)
        self.assertIn("file not found", content)

    def test_shell_is_opt_in(self):
        self.assertNotIn("run_command", self.registry.names())
        registry = ToolRegistry(self.workspace, allow_shell=True)
        self.assertIn("run_command", registry.names())
        self.assertTrue(registry.get("run_command").needs_approval)

    @unittest.skipIf(os.name == "nt", "POSIX shell commands")
    def test_run_command(self):
        registry = ToolRegistry(self.workspace, allow_shell=True)
        content, error = registry.call(
            "run_command", {"command": "echo hi", "timeout": 10}
        )
        self.assertFalse(error)
        self.assertIn("hi", content)
        content, error = registry.call(
            "run_command", {"command": "exit 4", "timeout": 10}
        )
        self.assertFalse(error)
        self.assertIn("exit code 4", content)


class AgentTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name).resolve()
        self.registry = ToolRegistry(self.workspace)

    def tearDown(self):
        self._tmp.cleanup()

    def test_tool_call_loop_writes_file(self):
        provider = FakeProvider(
            [
                Turn(
                    text="writing the file",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="write_file",
                            arguments={"path": "out.txt", "content": "hi"},
                        )
                    ],
                    stop_reason="tool_use",
                ),
                Turn(text="done"),
            ]
        )
        agent = Agent(provider, self.registry, AgentConfig(system="s", max_steps=4))
        messages = agent.run("write hi to out.txt")
        self.assertEqual(
            [m.role for m in messages], ["user", "assistant", "user", "assistant"]
        )
        results = messages[2].tool_results
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["tool_call_id"], "c1")
        self.assertFalse(results[0]["is_error"])
        self.assertEqual(
            (self.workspace / "out.txt").read_text(encoding="utf-8"), "hi"
        )
        self.assertEqual(messages[-1].content, "done")
        self.assertEqual(len(provider.calls), 2)

    def test_images_are_attached_to_the_user_message(self):
        provider = FakeProvider([Turn(text="I see an image")])
        agent = Agent(provider, self.registry, AgentConfig(max_steps=2))
        image = ImageData("image/png", "cG5n")

        messages = agent.run("describe it", images=[image])

        self.assertEqual(messages[0].images, [image])
        self.assertEqual(provider.calls[0]["messages"][0].images, [image])

    @unittest.skipIf(os.name == "nt", "POSIX shell commands")
    def test_shell_needs_approval(self):
        registry = ToolRegistry(self.workspace, allow_shell=True)
        turns = [
            Turn(
                text="",
                tool_calls=[
                    ToolCall(id="c1", name="run_command", arguments={"command": "echo hi"})
                ],
                stop_reason="tool_use",
            ),
            Turn(text="ok"),
        ]
        declined = []
        agent = Agent(
            FakeProvider(turns),
            registry,
            AgentConfig(max_steps=3),
            ask_approval=lambda question: declined.append(question) or False,
        )
        messages = agent.run("run echo")
        results = messages[2].tool_results
        self.assertTrue(results[0]["is_error"])
        self.assertIn("declined", results[0]["content"])
        self.assertEqual(len(declined), 1)

        auto = Agent(
            FakeProvider(turns),
            registry,
            AgentConfig(max_steps=3, auto_approve=True),
        )
        messages = auto.run("run echo")
        results = messages[2].tool_results
        self.assertFalse(results[0]["is_error"])
        self.assertIn("hi", results[0]["content"])

    def test_provider_error_is_reported(self):
        provider = FakeProvider([ProviderError("boom")])
        seen = []
        agent = Agent(
            provider, self.registry, AgentConfig(max_steps=2), on_text=seen.append
        )
        messages = agent.run("hi")
        self.assertEqual(messages[-1].role, "assistant")
        self.assertIn("provider error", messages[-1].content)
        self.assertIn("boom", messages[-1].content)
        self.assertEqual(seen, [messages[-1].content])


class SessionsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self._tmp.name) / "sessions")

    def tearDown(self):
        self._tmp.cleanup()

    def test_save_load_list_delete(self):
        messages = [
            Message(
                role="user",
                content="hi",
                images=[ImageData("image/png", "cG5n")],
            ),
            Message(
                role="assistant",
                content="calling",
                tool_calls=[
                    ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {
                        "tool_call_id": "c1",
                        "name": "read_file",
                        "content": "x",
                        "is_error": False,
                    }
                ],
            ),
            Message(role="assistant", content="done"),
        ]
        self.store.save("demo", messages, meta={"provider": "fake", "model": "m"})
        loaded = self.store.load("demo")
        self.assertEqual(loaded["meta"]["provider"], "fake")
        self.assertEqual(len(loaded["messages"]), 4)
        self.assertEqual(loaded["messages"][0].images[0].media_type, "image/png")
        self.assertEqual(loaded["messages"][0].images[0].data, "cG5n")
        self.assertEqual(
            loaded["messages"][1].tool_calls[0].arguments, {"path": "a.txt"}
        )
        self.assertEqual(loaded["messages"][2].tool_results[0]["tool_call_id"], "c1")
        rows = self.store.list()
        self.assertEqual([row["name"] for row in rows], ["demo"])
        self.assertEqual(rows[0]["messages"], 4)
        exported = json.loads(self.store.export_text("demo"))
        self.assertEqual(exported["name"], "demo")

        with self.assertRaises(SessionError):
            self.store.load("missing")
        with self.assertRaises(SessionError):
            self.store.load("../evil")
        self.store.delete("demo")
        self.assertFalse(self.store.exists("demo"))
        with self.assertRaises(SessionError):
            self.store.delete("demo")


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._saved_env = {
            name: os.environ.get(name)
            for name in (
                "HELIX_HOME",
                "HELIX_PROVIDER",
                "HELIX_MODEL",
                "HELIX_API_KEY",
                "HELIX_BASE_URL",
                "HELIX_ALLOW_SHELL",
                "ANTHROPIC_API_KEY",
            )
        }
        os.environ["HELIX_HOME"] = self._tmp.name
        for name in ("HELIX_PROVIDER", "HELIX_MODEL", "HELIX_API_KEY",
                     "HELIX_BASE_URL", "HELIX_ALLOW_SHELL", "ANTHROPIC_API_KEY"):
            os.environ.pop(name, None)

    def tearDown(self):
        for name, value in self._saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._tmp.cleanup()

    def test_env_and_provider_resolution(self):
        os.environ["HELIX_PROVIDER"] = "claude"
        os.environ["HELIX_ALLOW_SHELL"] = "yes"
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test"
        settings = load_settings()
        self.assertEqual(settings.provider, "anthropic")
        self.assertTrue(settings.allow_shell)

        resolved = resolve(settings)
        self.assertEqual(resolved.provider, "anthropic")
        self.assertEqual(resolved.model, PRESETS["anthropic"]["model"])
        self.assertEqual(resolved.api_key, "sk-ant-test")
        self.assertEqual(resolved.api_key_source, "env:ANTHROPIC_API_KEY")
        self.assertEqual(resolved.base_url, "https://api.anthropic.com")

        provider = make_provider(resolved, settings)
        self.assertIsInstance(provider, AnthropicProvider)

    def test_provider_types_and_aliases(self):
        self.assertEqual(normalize_provider("Google"), "gemini")
        self.assertEqual(normalize_provider("chatgpt"), "openai")

        settings = Settings(provider="gemini", model="gemini-1.5-flash", api_key="g")
        resolved = resolve(settings)
        self.assertIsInstance(make_provider(resolved, settings), GeminiProvider)

        settings = Settings(
            provider="openrouter", model="openai/gpt-4o-mini", api_key="o"
        )
        resolved = resolve(settings)
        provider = make_provider(resolved, settings)
        self.assertIsInstance(provider, OpenAICompatProvider)
        self.assertEqual(provider.base_url, PRESETS["openrouter"]["base_url"])
        self.assertEqual(provider.name, "openrouter")

        with self.assertRaises(ValueError):
            build_provider("nope", "m")
        with self.assertRaises(ValueError):
            resolve(Settings(provider="custom", model=None))

    def test_mask_key(self):
        self.assertEqual(mask_key(""), "(not set)")
        self.assertEqual(mask_key("abcdef"), "••••••")
        self.assertEqual(mask_key("sk-ant-1234567890"), "sk-a…7890")


class SetupCommandTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name) / "home"
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        env_names = {"HELIX_HOME", *ENV_MAP.keys()}
        env_names.update(preset.get("env", "") for preset in PRESETS.values())
        env_names.discard("")
        self._saved_env = {name: os.environ.get(name) for name in env_names}
        for name in env_names:
            os.environ.pop(name, None)
        os.environ["HELIX_HOME"] = str(self.home)

    def tearDown(self):
        for name, value in self._saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._tmp.cleanup()

    def run_setup(self, provider, answers, api_key=""):
        output = io.StringIO()
        errors = io.StringIO()
        stdin = Mock()
        stdin.isatty.return_value = True
        with (
            patch("helix.cli.sys.stdin", stdin),
            patch("builtins.input", side_effect=answers),
            patch("helix.cli.getpass.getpass", return_value=api_key),
            patch("helix.cli.make_provider", return_value=provider),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.cmd_setup(Mock(workspace=str(self.workspace)))
        return result, output.getvalue(), errors.getvalue()

    def test_setup_verifies_then_saves_key_safely_and_discovers_local_state(self):
        skills = self.home / "skills" / "code-review"
        skills.mkdir(parents=True)
        (skills / "SKILL.md").write_text(
            '---\nname: code-review\ndescription: "Review code"\n---\n',
            encoding="utf-8",
        )
        (self.home / "MEMORY.md").write_text("private memory text", encoding="utf-8")
        provider = Mock()
        provider.complete.return_value = Turn(text="pong")

        result, output, errors = self.run_setup(
            provider, ["anthropic", "claude-test"], api_key="setup-secret"
        )

        self.assertEqual(result, 0, errors)
        self.assertTrue((self.home / "config.json").is_file())
        saved = json.loads((self.home / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["provider"], "anthropic")
        self.assertEqual(saved["model"], "claude-test")
        self.assertEqual(saved["api_key"], "setup-secret")
        if os.name == "posix":
            self.assertEqual((self.home / "config.json").stat().st_mode & 0o777, 0o600)
        self.assertIn("code-review", output)
        self.assertIn("MEMORY.md: available", output)
        self.assertIn("USER.md: not created yet", output)
        self.assertNotIn("private memory text", output)
        self.assertNotIn("setup-secret", output + errors)
        provider.complete.assert_called_once()

    def test_failed_connection_does_not_save_or_print_credentials(self):
        provider = Mock()
        provider.complete.side_effect = ProviderError("invalid key setup-secret", status=401)

        result, output, errors = self.run_setup(
            provider, ["anthropic", "claude-test"], api_key="setup-secret"
        )

        self.assertEqual(result, 1)
        self.assertFalse((self.home / "config.json").exists())
        self.assertNotIn("setup-secret", output + errors)
        self.assertIn("HTTP 401", errors)

    def test_setup_requires_a_terminal(self):
        stdin = io.StringIO("")
        output = io.StringIO()
        errors = io.StringIO()
        with patch("helix.cli.sys.stdin", stdin), redirect_stdout(output), redirect_stderr(errors):
            result = cli.cmd_setup(Mock(workspace=str(self.workspace)))
        self.assertEqual(result, 2)
        self.assertIn("interactive terminal", errors.getvalue())


class SkillLibraryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        self.home = Path(self._tmp.name) / "home"

    def tearDown(self):
        self._tmp.cleanup()

    def test_catalog_entries_are_valid_and_bundles_reference_known_skills(self):
        self.assertGreaterEqual(len(SKILL_LIBRARY), 5)
        for name, template in SKILL_LIBRARY.items():
            parsed_name, description, body = validate_skill_text(
                template.to_skill_md(), expected_name=name
            )
            self.assertEqual(parsed_name, name)
            self.assertEqual(description, template.description)
            self.assertTrue(body)
            self.assertTrue(template.prerequisites)
        for bundle in SKILL_BUNDLES.values():
            self.assertTrue(bundle["skills"])
            self.assertTrue(set(bundle["skills"]).issubset(SKILL_LIBRARY))

    def test_install_single_skill_and_selected_bundle(self):
        single = install_library_skills(["code-review"], self.workspace, self.home)
        bundle_names = list(SKILL_BUNDLES["research"]["skills"])
        bundled = install_library_skills(bundle_names, self.workspace, self.home)

        self.assertEqual(len(single), 1)
        self.assertEqual(len(bundled), len(bundle_names))
        installed = {skill.name: skill for skill in discover(self.workspace, self.home)}
        self.assertEqual(set(installed), {"code-review", *bundle_names})
        for name in ["code-review", *bundle_names]:
            parsed_name, _description, body = validate_skill_text(
                installed[name].path.read_text(encoding="utf-8"), expected_name=name
            )
            self.assertEqual(parsed_name, name)
            self.assertTrue(body)

    def test_install_does_not_replace_a_local_skill(self):
        local_folder = self.workspace / ".claude" / "skills" / "code-review"
        local_folder.mkdir(parents=True)
        path = local_folder / "SKILL.md"
        original = "local skill instructions"
        path.write_text(original, encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "already exists locally"):
            install_library_skills(["code-review"], self.workspace, self.home)

        self.assertEqual(path.read_text(encoding="utf-8"), original)
        self.assertFalse((self.workspace / ".helix" / "skills").exists())

    def test_cli_browses_inspects_installs_and_lists_library_skills(self):
        def run_command(command, name=None, bundle=None):
            output = io.StringIO()
            errors = io.StringIO()
            args = Mock(
                workspace=str(self.workspace),
                skills_command=command,
                bundle=bundle,
                description="",
            )
            args.name = name
            with (
                patch("helix.cli.helix_home", return_value=self.home),
                redirect_stdout(output),
                redirect_stderr(errors),
            ):
                result = cli.cmd_skills(args)
            return result, output.getvalue(), errors.getvalue()

        result, catalog, _errors = run_command("catalog")
        self.assertEqual(result, 0)
        self.assertIn("web-research", catalog)
        self.assertIn("prerequisites:", catalog)
        self.assertIn("starter", catalog)

        result, detail, _errors = run_command("catalog", name="web-research")
        self.assertEqual(result, 0)
        self.assertIn("authoritative web sources", detail)
        self.assertIn("Install with: helix skills install web-research", detail)

        result, installed, errors = run_command("install", bundle="research")
        self.assertEqual(result, 0, errors)
        self.assertIn("web-research", installed)
        self.assertIn("decision-brief", installed)

        result, listing, _errors = run_command("list")
        self.assertEqual(result, 0)
        self.assertIn("web-research", listing)
        self.assertIn("decision-brief", listing)

    def test_validator_rejects_malformed_skill_documents(self):
        with self.assertRaisesRegex(ValueError, "begin with YAML"):
            validate_skill_text("# missing front matter")
        with self.assertRaisesRegex(ValueError, "description"):
            validate_skill_text("---\nname: sample\n---\nInstructions")
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_skill_text(
                "---\nname: other\ndescription: sample\n---\nInstructions",
                expected_name="sample",
            )


class SkillsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "ws"
        self.workspace.mkdir()
        self.home = Path(self._tmp.name) / "home"

    def tearDown(self):
        self._tmp.cleanup()

    def test_discover_and_load_skill(self):
        skill_dir = self.workspace / ".claude" / "skills" / "secure-code-review"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: secure-code-review\n"
            'description: "Use when reviewing code for security bugs"\n---\n\n'
            "# Secure code review\n\n## Do not\n- skip authz\n",
            encoding="utf-8",
        )
        skills = discover(self.workspace, self.home)
        self.assertEqual([s.name for s in skills], ["secure-code-review"])
        self.assertEqual(
            skills[0].description, "Use when reviewing code for security bugs"
        )
        self.assertIn("skip authz", skills[0].body)

        registry = ToolRegistry(self.workspace, skills=skills)
        self.assertIn("load_skill", registry.names())
        content, error = registry.call("load_skill", {"name": "secure-code-review"})
        self.assertFalse(error)
        self.assertIn("skip authz", content)
        content, error = registry.call("load_skill", {"name": "nope"})
        self.assertTrue(error)
        self.assertIn("available", content)

    def test_create_skill_and_duplicate(self):
        folder = self.workspace / ".helix" / "skills" / "my-skill"
        path = create_skill(folder, "my-skill", "Use when testing")
        self.assertTrue(path.exists())
        self.assertIn("Use when testing", path.read_text(encoding="utf-8"))
        skills = discover(self.workspace, self.home)
        self.assertEqual(skills[0].name, "my-skill")
        with self.assertRaises(ValueError):
            create_skill(folder, "my-skill", "again")


class SkillLearningTest(unittest.TestCase):
    SKILL_TEXT = (
        "---\nname: reusable-workflow\n"
        'description: "Use when following a repeatable workspace workflow"\n'
        "---\n\n# Reusable workflow\n\n"
        "## Process\n1. Inspect the relevant files.\n2. Verify the result.\n"
    )

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        self.home = Path(self._tmp.name) / "home"

    def tearDown(self):
        self._tmp.cleanup()

    def successful_messages(self):
        return [
            Message(
                role="user",
                content="task-private-prompt",
                images=[ImageData("image/png", "private-image-base64")],
            ),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall("c1", "read_file", {"path": "/private/project/key.txt"}),
                    ToolCall("c2", "write_file", {"content": "private-tool-argument"}),
                ],
            ),
            Message(
                role="user",
                tool_results=[
                    {"tool_call_id": "c1", "content": "private-tool-output", "is_error": False},
                    {"tool_call_id": "c2", "content": "private-tool-output", "is_error": False},
                ],
            ),
            Message(role="assistant", content="task-private-final-response"),
        ]

    def test_suggestion_only_sends_tool_names_not_task_content_or_images(self):
        provider = FakeProvider([Turn(text=self.SKILL_TEXT)])

        suggestion = cli._skill_suggestion(provider, self.successful_messages())

        self.assertEqual(suggestion, self.SKILL_TEXT)
        sent = provider.calls[0]["messages"]
        self.assertEqual(len(sent), 1)
        self.assertIn("read_file", sent[0].content)
        self.assertIn("write_file", sent[0].content)
        for private_value in (
            "task-private-prompt",
            "private-image-base64",
            "/private/project/key.txt",
            "private-tool-argument",
            "private-tool-output",
            "task-private-final-response",
        ):
            self.assertNotIn(private_value, sent[0].content)
        self.assertEqual(sent[0].images, [])

    def test_failed_tools_and_provider_errors_do_not_generate_suggestions(self):
        messages = self.successful_messages()
        messages[2].tool_results[0]["is_error"] = True
        provider = FakeProvider([])
        self.assertIsNone(cli._skill_suggestion(provider, messages))
        self.assertEqual(provider.calls, [])

        messages = self.successful_messages()
        messages[2].tool_results[0].update(
            name="run_command", content="exit code 7\nfailed"
        )
        messages[1].tool_calls[0].name = "run_command"
        provider = FakeProvider([])
        self.assertIsNone(cli._skill_suggestion(provider, messages))
        self.assertEqual(provider.calls, [])

        messages = self.successful_messages()
        messages[-1].content = "[provider error] unavailable"
        provider = FakeProvider([])
        self.assertIsNone(cli._skill_suggestion(provider, messages))
        self.assertEqual(provider.calls, [])

    def test_offer_saves_an_inactive_draft_only_after_confirmation(self):
        provider = FakeProvider([Turn(text=self.SKILL_TEXT)])
        agent = Agent(provider, ToolRegistry(self.workspace), AgentConfig())
        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            patch("builtins.input", return_value="yes"),
            redirect_stdout(output),
        ):
            cli._offer_skill_suggestion(agent, self.successful_messages())

        self.assertEqual(list_skill_drafts(self.home), ["reusable-workflow"])
        self.assertEqual(discover(self.workspace, self.home), [])
        self.assertIn("helix skills approve reusable-workflow", output.getvalue())

    def test_declining_a_suggestion_does_not_save_a_draft(self):
        provider = FakeProvider([Turn(text=self.SKILL_TEXT)])
        agent = Agent(provider, ToolRegistry(self.workspace), AgentConfig())
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            patch("builtins.input", return_value="no"),
            redirect_stdout(io.StringIO()),
        ):
            cli._offer_skill_suggestion(agent, self.successful_messages())
        self.assertEqual(list_skill_drafts(self.home), [])
        self.assertEqual(discover(self.workspace, self.home), [])

    def test_drafts_validate_review_and_require_explicit_replace(self):
        draft = save_skill_draft(self.SKILL_TEXT, self.home)
        self.assertEqual(list_skill_drafts(self.home), ["reusable-workflow"])
        self.assertEqual(read_skill_draft("reusable-workflow", self.home), self.SKILL_TEXT)
        if os.name == "posix":
            self.assertEqual(draft.stat().st_mode & 0o777, 0o600)

        active = approve_skill_draft("reusable-workflow", self.workspace, self.home)
        original = active.read_text(encoding="utf-8")
        self.assertEqual(discover(self.workspace, self.home)[0].name, "reusable-workflow")
        self.assertEqual(list_skill_drafts(self.home), [])

        replacement = self.SKILL_TEXT.replace("Inspect the relevant files.", "Map the relevant workflow.")
        save_skill_draft(replacement, self.home)
        with self.assertRaisesRegex(ValueError, "pass --replace"):
            approve_skill_draft("reusable-workflow", self.workspace, self.home)
        self.assertEqual(active.read_text(encoding="utf-8"), original)

        replaced = approve_skill_draft(
            "reusable-workflow", self.workspace, self.home, replace=True
        )
        self.assertEqual(replaced, active)
        self.assertIn("Map the relevant workflow.", active.read_text(encoding="utf-8"))
        self.assertEqual(list_skill_drafts(self.home), [])

    def test_draft_validation_rejects_bad_or_credential_bearing_content(self):
        with self.assertRaisesRegex(ValueError, "front matter"):
            save_skill_draft("not a skill", self.home)
        secret_skill = self.SKILL_TEXT.replace(
            "Inspect the relevant files.", "api_key: abcdefghijklmnop"
        )
        with self.assertRaisesRegex(ValueError, "credential"):
            save_skill_draft(secret_skill, self.home)
        traversal_skill = self.SKILL_TEXT.replace("reusable-workflow", "..")
        with self.assertRaisesRegex(ValueError, "skill name"):
            save_skill_draft(traversal_skill, self.home)
        self.assertEqual(list_skill_drafts(self.home), [])

        save_skill_draft(self.SKILL_TEXT, self.home)
        discard_skill_draft("reusable-workflow", self.home)
        self.assertEqual(list_skill_drafts(self.home), [])

    def test_cli_reviews_and_approves_a_draft(self):
        save_skill_draft(self.SKILL_TEXT, self.home)
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main(
                ["skills", "drafts", "reusable-workflow", "--workspace", str(self.workspace)]
            )
        self.assertEqual(result, 0, errors.getvalue())
        self.assertIn("# Reusable workflow", output.getvalue())

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main(
                ["skills", "approve", "reusable-workflow", "--workspace", str(self.workspace)]
            )
        self.assertEqual(result, 0, errors.getvalue())
        self.assertIn("Activated approved skill", output.getvalue())
        self.assertEqual(discover(self.workspace, self.home)[0].name, "reusable-workflow")

        replacement = self.SKILL_TEXT.replace("Inspect the relevant files.", "Map the relevant workflow.")
        save_skill_draft(replacement, self.home)
        active_path = self.workspace / ".helix" / "skills" / "reusable-workflow" / "SKILL.md"
        original = active_path.read_text(encoding="utf-8")
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stderr(errors),
        ):
            result = cli.main(
                ["skills", "approve", "reusable-workflow", "--workspace", str(self.workspace)]
            )
        self.assertEqual(result, 1)
        self.assertIn("pass --replace", errors.getvalue())
        self.assertEqual(active_path.read_text(encoding="utf-8"), original)

        with patch("helix.cli.helix_home", return_value=self.home), redirect_stdout(io.StringIO()):
            result = cli.main(
                ["skills", "approve", "reusable-workflow", "--replace", "--workspace", str(self.workspace)]
            )
        self.assertEqual(result, 0)
        self.assertIn("Map the relevant workflow.", active_path.read_text(encoding="utf-8"))


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "ws"
        self.workspace.mkdir()
        self.home = Path(self._tmp.name) / "home"
        self.memory = Memory(self.home)

    def tearDown(self):
        self._tmp.cleanup()

    def test_remember_and_prompt(self):
        self.assertEqual(self.memory.prompt(), "")
        self.memory.remember("deploys use systemd on the VPS")
        self.memory.remember_user("prefers FastAPI and Python 3.12")
        prompt = self.memory.prompt()
        self.assertIn("MEMORY", prompt)
        self.assertIn("deploys use systemd", prompt)
        self.assertIn("USER PROFILE", prompt)
        self.assertIn("prefers FastAPI", prompt)
        self.assertIn("remember_user", prompt)

    def test_context_files_and_build_system(self):
        (self.workspace / "AGENTS.md").write_text(
            "Run tests with pytest.", encoding="utf-8"
        )
        registry = ToolRegistry(self.workspace, memory=self.memory)
        self.assertIn("remember", registry.names())
        content, error = registry.call("remember", {"text": "tests use pytest"})
        self.assertFalse(error)
        self.assertIn("MEMORY.md", content)

        system = build_system("base system", self.workspace, self.memory, [])
        self.assertIn("base system", system)
        self.assertIn("Run tests with pytest.", system)
        self.assertIn("tests use pytest", system)


class JobsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name) / "home"
        self.workspace = Path(self._tmp.name) / "workspace"
        self.workspace.mkdir()
        self.store = JobStore(self.home)

    def tearDown(self):
        self._tmp.cleanup()

    def test_interval_parser_and_persistent_job_controls(self):
        self.assertEqual(parse_interval("30s"), 30)
        self.assertEqual(parse_interval("15m"), 900)
        self.assertEqual(parse_interval("2h"), 7200)
        self.assertEqual(parse_interval("1d"), 86400)
        with self.assertRaisesRegex(JobError, "interval"):
            parse_interval("soon")
        with self.assertRaisesRegex(JobError, "at least"):
            parse_interval("0m")

        created = self.store.add_job(
            "daily-check", "Check the workspace", 3600, self.workspace
        )
        restored = JobStore(self.home)
        self.assertEqual(restored.list_jobs()[0]["prompt"], "Check the workspace")
        self.assertEqual(restored.list_jobs()[0]["every_seconds"], 3600)
        self.assertTrue(created["enabled"])

        restored.set_enabled("daily-check", False)
        self.assertFalse(restored.get_job("daily-check")["enabled"])
        restored.set_enabled("daily-check", True)
        claim = restored._claim_run("daily-check", force=True)
        run_id = claim["run_id"]
        self.assertEqual(restored.request_cancel("daily-check"), run_id)
        self.assertTrue(restored.cancel_requested("daily-check", run_id))
        restored.finish_run("daily-check", run_id, "cancelled", "stopped")
        history = restored.history("daily-check")
        self.assertEqual(history[0]["status"], "cancelled")
        self.assertEqual(history[0]["output"], "stopped")

        restored.remove_job("daily-check")
        self.assertEqual(restored.list_jobs(), [])
        self.assertEqual(len(restored.history("daily-check")), 1)

    def test_one_time_job_is_persisted_runs_due_once_and_disables(self):
        run_at = "2099-05-06T07:08:09+00:00"
        job = self.store.add_one_time_job(
            "one-shot", "Run a single check", run_at, self.workspace
        )
        restored = JobStore(self.home)
        saved = restored.get_job("one-shot")
        self.assertTrue(saved["one_time"])
        self.assertEqual(saved["one_time_at"], run_at)
        self.assertEqual(saved["next_run_at"], job["next_run_at"])
        self.assertTrue(saved["enabled"])

        with self.assertRaisesRegex(JobError, "timezone"):
            self.store.add_one_time_job(
                "no-timezone", "Run once", "2099-05-06T07:08:09", self.workspace
            )

        with patch("helix.jobs.time.time", return_value=job["next_run_at"] - 1):
            self.assertIsNone(self.store._claim_run("one-shot", force=False))
        with patch("helix.jobs.time.time", return_value=job["next_run_at"] + 1):
            claim = self.store._claim_run("one-shot", force=False)
        self.assertIsNotNone(claim)
        self.assertEqual(claim["job"]["next_run_at"], job["next_run_at"])
        self.store.finish_run("one-shot", claim["run_id"], "failed", "first attempt failed")

        completed = restored.get_job("one-shot")
        self.assertFalse(completed["enabled"])
        self.assertEqual(completed["last_status"], "failed")
        self.assertIsNone(completed["next_retry_at"])
        with patch("helix.jobs.time.time", return_value=job["next_run_at"] + 3600):
            self.assertIsNone(restored._claim_run("one-shot", force=False))
        with self.assertRaisesRegex(JobError, "already run"):
            restored._claim_run("one-shot", force=True)
        with self.assertRaisesRegex(JobError, "already run"):
            restored.set_enabled("one-shot", True)

        interrupted = self.store.add_one_time_job(
            "interrupted-once", "Run once", run_at, self.workspace
        )
        self.assertIsNotNone(self.store._claim_run("interrupted-once", force=True))
        with patch("helix.jobs.time.time", return_value=interrupted["next_run_at"] + 3600):
            self.store.recover_stale_runs()
        recovered = self.store.get_job("interrupted-once")
        self.assertFalse(recovered["enabled"])
        self.assertEqual(recovered["last_status"], "interrupted")
        self.assertIsNone(recovered["active_run_id"])

    def test_edit_job_preserves_omitted_values_and_recalculates_interval(self):
        alternate_workspace = Path(self._tmp.name) / "alternate"
        alternate_workspace.mkdir()
        created = self.store.add_job(
            "editable", "Original prompt", 3600, self.workspace,
            max_retries=2, retry_backoff_seconds=120, timeout_seconds=300,
        )
        self.store.set_enabled("editable", False)

        with patch("helix.jobs.time.time", return_value=100000):
            edited = self.store.edit_job(
                "editable", prompt="  Updated prompt  ", every_seconds=7200,
                workspace=alternate_workspace, max_retries=3,
                retry_backoff_seconds=300, timeout_seconds=600,
            )

        self.assertEqual(edited["prompt"], "Updated prompt")
        self.assertEqual(edited["every_seconds"], 7200)
        self.assertEqual(edited["workspace"], str(alternate_workspace.resolve()))
        self.assertEqual(edited["max_retries"], 3)
        self.assertEqual(edited["retry_backoff_seconds"], 300)
        self.assertEqual(edited["timeout_seconds"], 600)
        self.assertEqual(edited["next_run_at"], 107200)
        self.assertFalse(edited["enabled"])

        with patch("helix.jobs.time.time", return_value=200000):
            prompt_only = self.store.edit_job("editable", prompt="Prompt only")
        self.assertEqual(prompt_only["prompt"], "Prompt only")
        self.assertEqual(prompt_only["every_seconds"], 7200)
        self.assertEqual(prompt_only["workspace"], str(alternate_workspace.resolve()))
        self.assertEqual(prompt_only["max_retries"], 3)
        self.assertEqual(prompt_only["retry_backoff_seconds"], 300)
        self.assertEqual(prompt_only["timeout_seconds"], 600)
        self.assertEqual(prompt_only["next_run_at"], 107200)
        self.assertEqual(prompt_only["created_at"], created["created_at"])
        self.assertFalse(prompt_only["enabled"])

    def test_edit_job_rejects_active_runs_and_invalid_values(self):
        self.store.add_job("busy", "Prompt", 3600, self.workspace)
        self.store._claim_run("busy", force=True)
        with self.assertRaisesRegex(JobError, "while it is running"):
            self.store.edit_job("busy", prompt="Changed")

        self.store.finish_run(
            "busy", self.store.get_job("busy")["active_run_id"], "succeeded", "done"
        )
        original = self.store.get_job("busy")
        with self.assertRaisesRegex(JobError, "retry count"):
            self.store.edit_job("busy", max_retries=11)
        self.assertEqual(self.store.get_job("busy"), original)

    def test_job_timeout_is_persisted_and_validated(self):
        created = self.store.add_job(
            "bounded", "Check the workspace", 3600, self.workspace,
            timeout_seconds=parse_interval("2m"),
        )
        self.assertEqual(created["timeout_seconds"], 120)
        self.assertEqual(JobStore(self.home).get_job("bounded")["timeout_seconds"], 120)

        unlimited = self.store.add_job(
            "unlimited", "Check the workspace", 3600, self.workspace
        )
        self.assertIsNone(unlimited["timeout_seconds"])
        with self.assertRaisesRegex(JobError, "between 1 second and 30 days"):
            self.store.add_job(
                "too-short", "Prompt", 60, self.workspace, timeout_seconds=0
            )
        with self.assertRaisesRegex(JobError, "between 1 second and 30 days"):
            self.store.add_job(
                "too-long", "Prompt", 60, self.workspace,
                timeout_seconds=30 * 86400 + 1,
            )

    def test_job_schedule_export_import_round_trips_definitions_only(self):
        self.store.add_job(
            "weekly-review", "Review the workspace", parse_interval("1d"),
            self.workspace, max_retries=2,
            retry_backoff_seconds=parse_interval("30s"),
            timeout_seconds=parse_interval("5m"),
        )
        self.store.set_enabled("weekly-review", False)
        run = self.store._claim_run("weekly-review", force=True)
        self.store.finish_run("weekly-review", run["run_id"], "succeeded", "old output")

        exported = self.store.export_definitions()
        self.assertEqual(exported["format"], "helix-job-schedules")
        self.assertEqual(exported["version"], 1)
        self.assertEqual(
            exported["jobs"][0],
            {
                "name": "weekly-review",
                "prompt": "Review the workspace",
                "workspace": str(self.workspace.resolve()),
                "one_time": False,
                "every": "1d",
                "at": None,
                "max_retries": 2,
                "retry_backoff": "30s",
                "timeout": "5m",
                "enabled": False,
            },
        )

        imported_store = JobStore(Path(self._tmp.name) / "destination")
        imported = imported_store.import_definitions(exported)
        self.assertEqual(len(imported), 1)
        job = imported_store.get_job("weekly-review")
        self.assertFalse(job["enabled"])
        self.assertEqual(job["every_seconds"], 86400)
        self.assertEqual(job["max_retries"], 2)
        self.assertEqual(job["retry_backoff_seconds"], 30)
        self.assertEqual(job["timeout_seconds"], 300)
        self.assertIsNone(job["last_status"])
        self.assertEqual(imported_store.history("weekly-review"), [])

    def test_schedule_import_validates_fields_and_never_overwrites(self):
        template = {
            "format": "helix-job-schedules",
            "version": 1,
            "jobs": [
                {
                    "name": "safe-job",
                    "prompt": "Run a check",
                    "workspace": str(self.workspace),
                    "every": "1h",
                    "max_retries": 0,
                    "retry_backoff": "1m",
                    "timeout": None,
                    "enabled": True,
                }
            ],
        }
        invalid_values = (
            ("name", "not a valid name", "job name"),
            ("every", "0m", "at least one second"),
            ("prompt", "   ", "non-empty prompt"),
            ("workspace", str(self.workspace / "missing"), "not a directory"),
        )
        for field, value, message in invalid_values:
            with self.subTest(field=field):
                payload = json.loads(json.dumps(template))
                payload["jobs"][0][field] = value
                with self.assertRaisesRegex(JobError, message):
                    self.store.import_definitions(payload)
        self.assertEqual(self.store.list_jobs(), [])

        self.store.add_job("existing", "Keep this prompt", 3600, self.workspace)
        payload = json.loads(json.dumps(template))
        payload["jobs"].extend(
            [
                {
                    **payload["jobs"][0],
                    "name": "new-job",
                },
                {
                    **payload["jobs"][0],
                    "name": "existing",
                    "prompt": "Do not replace this",
                },
            ]
        )
        with self.assertRaisesRegex(JobError, "already exist and were not changed"):
            self.store.import_definitions(payload)
        self.assertEqual(self.store.get_job("existing")["prompt"], "Keep this prompt")
        with self.assertRaisesRegex(JobError, "no scheduled job"):
            self.store.get_job("new-job")

    def test_failed_attempts_retry_with_persistent_relationships(self):
        self.store.add_job(
            "retryable", "Check the workspace", 3600, self.workspace,
            max_retries=2, retry_backoff_seconds=5,
        )
        with patch("helix.jobs.time.time", return_value=1000.0):
            first = self.store._claim_run("retryable", force=True)
            self.store.finish_run("retryable", first["run_id"], "failed", "first failure")
        job = JobStore(self.home).get_job("retryable")
        self.assertEqual(job["next_retry_at"], 1005.0)
        self.assertEqual(job["retry_attempt"], 2)

        with patch("helix.jobs.time.time", return_value=1004.0):
            self.assertIsNone(JobStore(self.home)._claim_run("retryable", force=False))
        with patch("helix.jobs.time.time", return_value=1005.0):
            second = JobStore(self.home)._claim_run("retryable", force=False)
            self.assertEqual(second["run_id"], second["job"]["active_run_id"])
            self.assertEqual(second["job"]["active_attempt"], 2)
            self.store.finish_run("retryable", second["run_id"], "failed", "second failure")
        with patch("helix.jobs.time.time", return_value=1010.0):
            third = self.store._claim_run("retryable", force=False)
            self.assertEqual(third["job"]["active_attempt"], 3)
            self.store.finish_run("retryable", third["run_id"], "failed", "third failure")

        job = self.store.get_job("retryable")
        self.assertIsNone(job["next_retry_at"])
        self.assertIsNone(job["retry_attempt"])
        attempts = {run["run_id"]: run for run in self.store.history("retryable")}
        self.assertEqual(attempts[first["run_id"]]["attempt"], 1)
        self.assertIsNone(attempts[first["run_id"]]["retry_of"])
        self.assertEqual(attempts[second["run_id"]]["retry_of"], first["run_id"])
        self.assertEqual(attempts[third["run_id"]]["retry_of"], second["run_id"])
        self.assertEqual(attempts[first["run_id"]]["output"], "first failure")
        self.assertEqual(attempts[second["run_id"]]["status"], "failed")
        self.assertEqual(attempts[third["run_id"]]["output"], "third failure")

    def test_successful_retry_clears_pending_retry_and_returns_to_schedule(self):
        self.store.add_job(
            "recoverable", "Check the workspace", 3600, self.workspace,
            max_retries=1, retry_backoff_seconds=3,
        )
        with patch("helix.jobs.time.time", return_value=2000.0):
            first = self.store._claim_run("recoverable", force=True)
            self.store.finish_run("recoverable", first["run_id"], "failed", "temporary failure")
        with patch("helix.jobs.time.time", return_value=2003.0):
            retry = self.store._claim_run("recoverable", force=False)
            self.store.finish_run("recoverable", retry["run_id"], "succeeded", "recovered")

        job = self.store.get_job("recoverable")
        self.assertIsNone(job["next_retry_at"])
        self.assertEqual(job["next_run_at"], 5600.0)
        attempts = {run["run_id"]: run for run in self.store.history("recoverable")}
        self.assertEqual(attempts[retry["run_id"]]["retry_of"], first["run_id"])
        self.assertEqual(attempts[retry["run_id"]]["output"], "recovered")

    def test_retry_policy_limits_are_enforced(self):
        with self.assertRaisesRegex(JobError, "between 0 and 10"):
            self.store.add_job(
                "too-many", "Prompt", 60, self.workspace, max_retries=11
            )
        with self.assertRaisesRegex(JobError, "between 1 second and 30 days"):
            self.store.add_job(
                "too-long", "Prompt", 60, self.workspace,
                max_retries=1, retry_backoff_seconds=30 * 86400 + 1,
            )

    def test_scheduler_rejects_worker_limits_outside_supported_range(self):
        with self.assertRaisesRegex(JobError, "worker limit must be between 1 and 32"):
            run_scheduler(self.store, workers=33)

    def test_scheduler_runs_jobs_concurrently_with_isolated_controls(self):
        for name in ("alpha", "beta", "gamma"):
            self.store.add_job(name, f"Run {name}", 3600, self.workspace)
            with self.store._locked():
                job = self.store._read_job_unlocked(name)
                job["next_run_at"] = 0
                self.store._write_job_unlocked(job)

        state_lock = threading.Lock()
        current_workers = 0
        maximum_workers = 0
        started = []
        both_started = threading.Event()
        let_beta_finish = threading.Event()

        def fake_run_due(_runner, name):
            nonlocal current_workers, maximum_workers
            claim = self.store._claim_run(name, force=False)
            if claim is None:
                return None
            run_id = claim["run_id"]
            with state_lock:
                started.append(name)
                current_workers += 1
                maximum_workers = max(maximum_workers, current_workers)
                if current_workers == 2:
                    both_started.set()
            try:
                while True:
                    if self.store.cancel_requested(name, run_id):
                        status, output = "cancelled", "cancel requested"
                        break
                    if name == "beta" and let_beta_finish.is_set():
                        status, output = "succeeded", "finished while paused"
                        break
                    let_beta_finish.wait(0.01)
                return self.store.finish_run(name, run_id, status, output)
            finally:
                with state_lock:
                    current_workers -= 1

        def coordinate_workers(futures, timeout, **_kwargs):
            if not both_started.wait(timeout=2):
                raise KeyboardInterrupt
            self.store.request_cancel("alpha")
            self.store.set_enabled("beta", False)
            self.store.remove_job("gamma")
            let_beta_finish.set()
            done, pending = wait_for_futures(
                futures, timeout=2, return_when=ALL_COMPLETED
            )
            if pending:
                raise KeyboardInterrupt
            return done, pending

        with (
            patch.object(JobRunner, "run_due", fake_run_due),
            patch("helix.jobs.wait", side_effect=coordinate_workers),
            patch("helix.jobs.time.sleep", side_effect=KeyboardInterrupt),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(KeyboardInterrupt):
                run_scheduler(self.store, poll_interval=0.1, workers=2)

        self.assertEqual(set(started), {"alpha", "beta"})
        self.assertEqual(maximum_workers, 2)
        self.assertEqual(self.store.history("alpha")[0]["status"], "cancelled")
        self.assertEqual(self.store.history("beta")[0]["status"], "succeeded")
        self.assertEqual(self.store.history("gamma"), [])
        self.assertFalse(self.store.get_job("beta")["enabled"])
        with self.assertRaisesRegex(JobError, "no scheduled job"):
            self.store.get_job("gamma")

    def test_runner_records_success_and_tool_failure(self):
        payloads = [
            {
                "ok": True,
                "messages": [{"role": "assistant", "content": "All done."}],
            },
            {
                "ok": True,
                "messages": [
                    {
                        "role": "user",
                        "tool_results": [
                            {"name": "read_file", "content": "missing", "is_error": True}
                        ],
                    },
                    {"role": "assistant", "content": "Could not finish."},
                ],
            },
        ]
        commands = []

        class FinishedWorker:
            def __init__(self, command, **kwargs):
                commands.append(command)
                self.pid = os.getpid()
                self.returncode = 0
                kwargs["stdout"].write(json.dumps(payloads.pop(0)).encode("utf-8"))
                kwargs["stdout"].flush()

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                return self.returncode

        self.store.add_job("good", "Run good task", 3600, self.workspace)
        self.store.add_job("bad", "Run failing task", 3600, self.workspace)
        with patch("helix.jobs.subprocess.Popen", side_effect=FinishedWorker):
            good = JobRunner(self.store).run_now("good")
            bad = JobRunner(self.store).run_now("bad")

        self.assertEqual(good["status"], "succeeded")
        self.assertEqual(good["output"], "All done.")
        self.assertEqual(bad["status"], "failed")
        self.assertEqual(bad["output"], "Could not finish.")
        self.assertIn("--json", commands[0])
        self.assertIn("--workspace", commands[0])
        self.assertEqual(self.store.history("good")[0]["output"], "All done.")

    def test_runner_honors_a_per_job_cancel_request(self):
        self.store.add_job("active", "Long task", 3600, self.workspace)
        store = self.store

        class WaitingWorker:
            def __init__(self, _command, **_kwargs):
                self.pid = os.getpid()
                self.returncode = None
                self.requested = False

            def poll(self):
                if not self.requested:
                    self.requested = True
                    store.request_cancel("active")
                return self.returncode

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return self.returncode

        with (
            patch("helix.jobs.subprocess.Popen", side_effect=WaitingWorker),
            patch.object(
                JobRunner, "_terminate", staticmethod(lambda process: process.terminate())
            ),
        ):
            run = JobRunner(self.store).run_now("active")

        self.assertEqual(run["status"], "cancelled")
        self.assertEqual(self.store.get_job("active")["active_run_id"], None)

    def test_runner_marks_timed_out_runs_and_keeps_captured_output(self):
        self.store.add_job(
            "limited", "Long task", 3600, self.workspace,
            max_retries=1, timeout_seconds=1,
        )
        store = self.store

        class WaitingWorker:
            def __init__(self, _command, **kwargs):
                self.pid = 12345
                self.returncode = None
                kwargs["stdout"].write(b"partial captured output")
                kwargs["stdout"].flush()

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -signal.SIGTERM

            def wait(self, timeout=None):
                return self.returncode

        with (
            patch("helix.jobs.subprocess.Popen", side_effect=WaitingWorker),
            patch.object(
                JobRunner, "_terminate", staticmethod(lambda process: process.terminate())
            ),
            patch("helix.jobs.time.monotonic", side_effect=[10.0, 12.0]),
        ):
            run = JobRunner(self.store).run_now("limited")

        self.assertEqual(run["status"], "timed_out")
        self.assertIn("partial captured output", run["output"])
        self.assertIn("Job timed out after 1s", run["output"])
        self.assertEqual(self.store.history("limited")[0]["status"], "timed_out")
        self.assertIsNone(self.store.get_job("limited")["active_run_id"])
        self.assertIsNone(self.store.get_job("limited")["next_retry_at"])

    def test_scheduler_continues_to_another_job_after_timeout(self):
        for name in ("limited", "other"):
            self.store.add_job(
                name, f"Run {name}", 3600, self.workspace,
                timeout_seconds=1 if name == "limited" else None,
            )
            with self.store._locked():
                job = self.store._read_job_unlocked(name)
                job["next_run_at"] = 0
                self.store._write_job_unlocked(job)
        dispatched = []

        def finish_job(_runner, name):
            claim = self.store._claim_run(name, force=False)
            run = self.store.finish_run(
                name, claim["run_id"],
                "timed_out" if name == "limited" else "succeeded", name,
            )
            dispatched.append(name)
            if name == "other":
                raise KeyboardInterrupt
            return run

        with (
            patch.object(JobRunner, "run_due", finish_job),
            redirect_stdout(io.StringIO()),
            self.assertRaises(KeyboardInterrupt),
        ):
            run_scheduler(self.store, poll_interval=0.1, workers=1)

        self.assertEqual(dispatched, ["limited", "other"])
        self.assertEqual(self.store.history("limited")[0]["status"], "timed_out")
        self.assertEqual(self.store.history("other")[0]["status"], "succeeded")

    @unittest.skipUnless(os.name == "posix", "POSIX process groups are required")
    def test_termination_kills_remaining_process_group_after_leader_exits(self):
        process = Mock()
        process.pid = 12345
        process.wait.return_value = 0
        with (
            patch("helix.jobs.os.killpg") as killpg,
            patch.object(JobRunner, "_process_group_exists", return_value=True),
            patch("helix.jobs.PROCESS_TERMINATE_GRACE_SECONDS", 0),
        ):
            JobRunner._terminate(process)

        self.assertEqual(
            [call.args for call in killpg.call_args_list],
            [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)],
        )

    def test_scheduler_cli_accepts_worker_limit(self):
        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            patch("helix.cli.run_scheduler", side_effect=KeyboardInterrupt) as scheduler,
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["scheduler", "--workers", "3"]), 0)
        self.assertEqual(scheduler.call_args.args[1:], (2.0, 3))
        self.assertIn("scheduler stopped", output.getvalue())

    def test_cli_creates_lists_pauses_runs_and_removes_jobs(self):
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main(
                [
                    "jobs", "add", "weekly", "--every", "1d", "--prompt", "Review files",
                    "--workspace", str(self.workspace), "--retries", "2",
                    "--retry-backoff", "30s", "--timeout", "5m",
                ]
            )
        self.assertEqual(result, 0, errors.getvalue())
        self.assertIn("Up to 2 retries", output.getvalue())
        self.assertIn("Maximum run duration: 5m", output.getvalue())
        self.assertIn("Keep it running with `helix scheduler`", output.getvalue())
        self.assertEqual(JobStore(self.home).get_job("weekly")["max_retries"], 2)
        self.assertEqual(JobStore(self.home).get_job("weekly")["timeout_seconds"], 300)

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            result = cli.main(["jobs", "list"])
        self.assertEqual(result, 0)
        self.assertIn("weekly", output.getvalue())
        self.assertIn("1d", output.getvalue())
        self.assertIn("TIMEOUT", output.getvalue())
        self.assertIn("5m", output.getvalue())
        self.assertIn("regular schedule at", output.getvalue())

        retry_store = JobStore(self.home)
        failed_attempt = retry_store._claim_run("weekly", force=True)
        retry_store.finish_run(
            "weekly", failed_attempt["run_id"], "failed", "synthetic failure"
        )
        output = io.StringIO()
        with patch("helix.cli.helix_home", return_value=self.home), redirect_stdout(output):
            self.assertEqual(cli.main(["jobs", "list"]), 0)
        self.assertIn("retry attempt 2 at", output.getvalue())

        output = io.StringIO()
        with patch("helix.cli.helix_home", return_value=self.home), redirect_stdout(output):
            self.assertEqual(cli.main(["jobs", "history", "weekly"]), 0)
        self.assertIn("attempt 1", output.getvalue())
        self.assertIn("synthetic failure", output.getvalue())

        with patch("helix.cli.helix_home", return_value=self.home), redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["jobs", "pause", "weekly"]), 0)
            self.assertFalse(JobStore(self.home).get_job("weekly")["enabled"])
            self.assertEqual(cli.main(["jobs", "resume", "weekly"]), 0)
            self.assertTrue(JobStore(self.home).get_job("weekly")["enabled"])
            self.assertEqual(cli.main(["jobs", "remove", "weekly"]), 0)
        self.assertEqual(JobStore(self.home).list_jobs(), [])

    def test_cli_edits_jobs_and_reports_resulting_settings(self):
        alternate_workspace = Path(self._tmp.name) / "alternate-workspace"
        alternate_workspace.mkdir()
        self.store.add_job(
            "editable", "Original prompt", 3600, self.workspace,
            max_retries=1, retry_backoff_seconds=120, timeout_seconds=300,
        )
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            patch("helix.jobs.time.time", return_value=100000),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main([
                "jobs", "edit", "editable", "--prompt", "Updated prompt",
                "--every", "2h", "--workspace", str(alternate_workspace),
                "--retries", "3", "--retry-backoff", "5m", "--timeout", "30m",
                "--paused",
            ])
        self.assertEqual(result, 0, errors.getvalue())

        job = JobStore(self.home).get_job("editable")
        self.assertEqual(job["prompt"], "Updated prompt")
        self.assertEqual(job["every_seconds"], 7200)
        self.assertEqual(job["workspace"], str(alternate_workspace.resolve()))
        self.assertEqual(job["max_retries"], 3)
        self.assertEqual(job["retry_backoff_seconds"], 300)
        self.assertEqual(job["timeout_seconds"], 1800)
        self.assertEqual(job["next_run_at"], 107200)
        self.assertFalse(job["enabled"])
        rendered = output.getvalue()
        for expected in (
            "Updated job editable:", "prompt: Updated prompt", "interval: 2h",
            str(alternate_workspace.resolve()), "retries: 3; backoff: 5m",
            "timeout: 30m", "state: paused", "next run:",
        ):
            self.assertIn(expected, rendered)

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            self.assertEqual(
                cli.main(["jobs", "edit", "editable", "--prompt", "Prompt only"]), 0
            )
        unchanged = JobStore(self.home).get_job("editable")
        self.assertEqual(unchanged["prompt"], "Prompt only")
        self.assertEqual(unchanged["every_seconds"], 7200)
        self.assertEqual(unchanged["max_retries"], 3)
        self.assertEqual(unchanged["retry_backoff_seconds"], 300)
        self.assertEqual(unchanged["timeout_seconds"], 1800)
        self.assertFalse(unchanged["enabled"])

        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "edit", "editable"]), 2)
        self.assertIn("usage: helix jobs edit", errors.getvalue())

    def test_cli_adds_and_reports_one_time_job_due_and_completion(self):
        run_at = "2099-05-06T07:08:09+00:00"
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            result = cli.main([
                "jobs", "add-once", "one-shot", "--at", run_at,
                "--prompt", "Run a single check", "--workspace", str(self.workspace),
            ])
        self.assertEqual(result, 0, errors.getvalue())
        self.assertIn("Scheduled one-time job one-shot", output.getvalue())
        self.assertIn("2099-05-06T07:08:09+00:00", output.getvalue())
        job = JobStore(self.home).get_job("one-shot")
        self.assertTrue(job["one_time"])
        self.assertEqual(job["workspace"], str(self.workspace.resolve()))

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["jobs", "list"]), 0)
        self.assertIn("one-shot", output.getvalue())
        self.assertIn("once", output.getvalue())
        self.assertIn("one-time due at", output.getvalue())
        self.assertIn("never", output.getvalue())

        with patch("helix.jobs.time.time", return_value=job["next_run_at"] + 1):
            claim = JobStore(self.home)._claim_run("one-shot", force=False)
        self.assertIsNotNone(claim)
        JobStore(self.home).finish_run("one-shot", claim["run_id"], "succeeded", "finished")

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["jobs", "list"]), 0)
        self.assertIn("done", output.getvalue())
        self.assertIn("completed succeeded; due at", output.getvalue())
        self.assertIn("succeeded", output.getvalue())

        output = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["jobs", "history", "one-shot"]), 0)
        self.assertIn("succeeded", output.getvalue())

        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stderr(errors),
        ):
            result = cli.main([
                "jobs", "add-once", "invalid-date", "--at", "2099-05-06T07:08:09",
                "--prompt", "Run once",
            ])
        self.assertEqual(result, 2)
        self.assertIn("timezone", errors.getvalue())

    def test_cli_exports_and_imports_schedules_without_overwriting(self):
        self.store.add_job(
            "portable", "Review the workspace", 3600, self.workspace,
            max_retries=1, retry_backoff_seconds=30, timeout_seconds=120,
        )
        bundle = Path(self._tmp.name) / "job-schedules.json"
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "export", str(bundle)]), 0, errors.getvalue())
        exported = json.loads(bundle.read_text(encoding="utf-8"))
        self.assertEqual(exported["jobs"][0]["timeout"], "2m")
        if os.name == "posix":
            self.assertEqual(bundle.stat().st_mode & 0o777, 0o600)
        original_export = bundle.read_bytes()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=self.home),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "export", str(bundle)]), 1)
        self.assertIn("File exists", errors.getvalue())
        self.assertEqual(bundle.read_bytes(), original_export)

        destination = Path(self._tmp.name) / "destination"
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=destination),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "import", str(bundle)]), 0, errors.getvalue())
        imported_store = JobStore(destination)
        self.assertEqual(imported_store.get_job("portable")["prompt"], "Review the workspace")

        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch("helix.cli.helix_home", return_value=destination),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            self.assertEqual(cli.main(["jobs", "import", str(bundle)]), 1)
        self.assertIn("already exist", errors.getvalue())
        self.assertEqual(imported_store.get_job("portable")["prompt"], "Review the workspace")


class RetryTest(unittest.TestCase):
    def test_retries_429_then_succeeds(self):
        class Flaky(OpenAICompatProvider):
            def __init__(self):
                super().__init__(
                    model="m", api_key="k", base_url="http://x/v1", retry_backoff=0
                )
                self.attempts = 0

            def _request_json(self, url, headers, payload):
                self.attempts += 1
                if self.attempts < 3:
                    raise ProviderError("busy", status=429)
                return {
                    "choices": [
                        {"message": {"content": "ok"}, "finish_reason": "stop"}
                    ]
                }

        provider = Flaky()
        data = provider._post_json("http://x/v1/chat/completions", {}, {})
        self.assertEqual(provider.attempts, 3)
        self.assertEqual(data["choices"][0]["message"]["content"], "ok")

    def test_400_is_not_retried(self):
        class Bad(OpenAICompatProvider):
            def __init__(self):
                super().__init__(
                    model="m", api_key="k", base_url="http://x/v1", retry_backoff=0
                )
                self.attempts = 0

            def _request_json(self, url, headers, payload):
                self.attempts += 1
                raise ProviderError("bad request", status=400)

        provider = Bad()
        with self.assertRaises(ProviderError):
            provider._post_json("http://x/v1/chat/completions", {}, {})
        self.assertEqual(provider.attempts, 1)


class BareCommandTest(unittest.TestCase):
    def test_bare_command_starts_setup_before_first_configuration(self):
        output = io.StringIO()
        with (
            patch("helix.cli.config_path", return_value=Path("/missing/helix-config.json")),
            patch("helix.cli.cmd_setup", return_value=0) as setup,
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main([]), 0)
        setup.assert_called_once()

    def test_bare_command_starts_chat_after_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            config.touch()
            with (
                patch("helix.cli.config_path", return_value=config),
                patch("helix.cli.cmd_chat", return_value=0) as chat,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.main([]), 0)
        chat.assert_called_once()


class HermesStyleUITest(unittest.TestCase):
    def test_markdown_rendering_strips_markers_and_formats_blocks(self):
        theme = cli.ui.Theme(enabled=False)
        rendered = "\n".join(
            cli.ui.render_markdown(
                "# Title\n\n- one **two** `three`\n\n```python\nx = 1\n```\n", 60, theme
            )
        )
        self.assertIn("Title", rendered)
        self.assertIn("• one two three", rendered)
        self.assertNotIn("**", rendered)
        self.assertNotIn("`", rendered)
        self.assertIn("│ x = 1", rendered)

    def test_file_mentions_attach_workspace_content(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            (workspace / "notes.txt").write_text("secret notes", encoding="utf-8")
            expanded = cli._expand_file_mentions("read @notes.txt please", workspace)
            self.assertIn("Attached file: notes.txt", expanded)
            self.assertIn("secret notes", expanded)
            self.assertEqual(
                cli._expand_file_mentions("mail me@example.com", workspace),
                "mail me@example.com",
            )

    def test_welcome_renders_panel_with_tools_skills_and_aligned_borders(self):
        output = io.StringIO()
        with (
            redirect_stdout(output),
            patch("helix.ui.terminal_width", return_value=100),
        ):
            cli.ui.welcome(
                "anthropic", "claude-sonnet-4", Path("/tmp/demo"), None,
                ["read_file", "write_file", "fetch_url"], ["code-review"],
                "1.0.0", cli.ui.Theme(enabled=False),
            )
        rendered = output.getvalue()
        self.assertIn("Helix Agent v1.0.0 · stable", rendered)
        self.assertIn("✦", rendered)
        self.assertIn("read_file", rendered)
        self.assertIn("code-review", rendered)
        box_rows = [
            line for line in rendered.splitlines()
            if line.startswith(("╭", "│", "╰"))
        ]
        self.assertGreater(len(box_rows), 5)
        self.assertEqual(len({len(line) for line in box_rows}), 1)

    def test_update_without_installer_checkout_reports_error(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            errors = io.StringIO()
            with (
                patch("helix.cli.helix_home", return_value=Path(folder)),
                patch("helix.update_check.repo_root", return_value=Path(folder)),
                redirect_stdout(output),
                redirect_stderr(errors),
            ):
                result = cli.cmd_update(Mock(branch=None))
        self.assertEqual(result, 1)
        self.assertIn("no installer-managed", errors.getvalue())


if __name__ == "__main__":
    unittest.main()


class StatusLineTest(unittest.TestCase):
    def test_status_line_renders_metrics(self):
        line = ui.status_line(
            "custom",
            "kimi-k3.1-pro",
            83_400,
            1_000_000,
            42,
            1500.0,
            tokens_per_second=24.0,
            tool_calls=4,
            theme=ui.Theme(enabled=False),
        )
        self.assertIn("kimi-k3.1-pro", line)
        self.assertIn("83.4K/1M", line)
        self.assertIn("8%", line)
        self.assertIn("live 25m", line)
        self.assertIn("24 t/s", line)

    def test_input_hint_mentions_interfaces(self):
        hint = ui.input_hint(ui.Theme(enabled=False))
        self.assertIn("/ commands", hint)
        self.assertIn("@ files", hint)
        self.assertIn("! shell", hint)
