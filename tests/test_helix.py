"""Tests for Helix: providers, tools, the agent loop, sessions and config."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from helix.agent import Agent, AgentConfig
from helix.config import (
    Settings,
    load_settings,
    make_provider,
    mask_key,
    resolve,
)
from helix.memory import Memory
from helix.prompt import build_system
from helix.providers import (
    PRESETS,
    AnthropicProvider,
    GeminiProvider,
    Message,
    OpenAICompatProvider,
    ProviderError,
    ToolCall,
    Turn,
    build_provider,
    normalize_provider,
)
from helix.sessions import SessionError, SessionStore
from helix.skills import create_skill, discover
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
            Message(role="user", content="hi"),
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


if __name__ == "__main__":
    unittest.main()
