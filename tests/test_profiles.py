"""Tests for named profiles and parallel sub-agent batches."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from helix import config
from helix.subagents import (
    MAX_PARALLEL_SUBAGENTS,
    register_delegate_tool,
    run_subagents_parallel,
)
from helix.tools import ToolRegistry


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self._saved = os.environ.get("HELIX_PROFILE")

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("HELIX_PROFILE", None)
        else:
            os.environ["HELIX_PROFILE"] = self._saved
        self._tmp.cleanup()

    def test_default_profile_uses_root_home(self):
        os.environ.pop("HELIX_PROFILE", None)
        with patch.dict(os.environ, {"HELIX_HOME": str(self.home)}):
            self.assertEqual(config.helix_home(), self.home)

    def test_named_profile_gets_its_own_directory(self):
        with patch.dict(
            os.environ, {"HELIX_HOME": str(self.home), "HELIX_PROFILE": "work"}
        ):
            self.assertEqual(config.helix_home(), self.home / "profiles" / "work")
            self.assertEqual(
                config.config_path(), self.home / "profiles" / "work" / "config.json"
            )

    def test_default_name_is_not_nested(self):
        with patch.dict(
            os.environ, {"HELIX_HOME": str(self.home), "HELIX_PROFILE": "default"}
        ):
            self.assertEqual(config.helix_home(), self.home)


class FakeProvider:
    """Provider that returns the prompt text, so batch reports are checkable."""

    name = "fake"
    model = "fake-model"

    def __init__(self):
        self.seen = []

    def complete(self, messages, system="", tools=None, max_tokens=None):
        from helix.providers.base import Turn

        prompt = messages[-1].content or ""
        self.seen.append(prompt)
        return Turn(text=prompt)


class ParallelSubagentsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_runs_each_task_and_labels_reports(self):
        provider = FakeProvider()
        out = run_subagents_parallel(
            provider,
            self.workspace,
            [{"task": "first"}, {"task": "second"}, "third"],
        )
        self.assertIn("### Batch 1", out)
        self.assertIn("### Batch 2", out)
        self.assertIn("### Batch 3", out)
        self.assertIn("Task: first", out)
        self.assertIn("Task: third", out)
        self.assertEqual(len(provider.seen), 3)

    def test_caps_batch_size(self):
        provider = FakeProvider()
        tasks = [{"task": f"task {n}"} for n in range(MAX_PARALLEL_SUBAGENTS + 3)]
        out = run_subagents_parallel(provider, self.workspace, tasks)
        self.assertEqual(len(provider.seen), MAX_PARALLEL_SUBAGENTS)
        self.assertNotIn(f"task {MAX_PARALLEL_SUBAGENTS}", out)

    def test_empty_tasks_report_error(self):
        out = run_subagents_parallel(FakeProvider(), self.workspace, [])
        self.assertIn("[subagent error]", out)

    def test_registers_both_delegate_tools(self):
        registry = ToolRegistry(self.workspace)
        register_delegate_tool(registry, FakeProvider(), self.workspace)
        names = set(registry.names())
        self.assertIn("delegate_task", names)
        self.assertIn("delegate_many", names)


if __name__ == "__main__":
    unittest.main()
