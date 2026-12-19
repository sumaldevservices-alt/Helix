"""Tests for the agent-facing job tools (schedule_job / list_jobs)."""

import tempfile
import unittest
from pathlib import Path

from helix.jobs import JobStore
from helix.job_tools import register_job_tools
from helix.tools import ToolRegistry


class JobToolsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self.store = JobStore(self.home)
        self.registry = ToolRegistry(self.home)
        register_job_tools(self.registry, self.store)

    def tearDown(self):
        self._tmp.cleanup()

    def test_tools_are_registered(self):
        self.assertIn("schedule_job", self.registry.names())
        self.assertIn("list_jobs", self.registry.names())
        self.assertTrue(self.registry.get("schedule_job").needs_approval)
        self.assertFalse(self.registry.get("list_jobs").needs_approval)

    def test_schedule_and_list_round_trip(self):
        content, is_error = self.registry.call(
            "schedule_job",
            {"name": "demo", "prompt": "say hi", "every_seconds": 3600},
        )
        self.assertFalse(is_error)
        self.assertIn("scheduled job demo", content)
        content, is_error = self.registry.call("list_jobs", {})
        self.assertFalse(is_error)
        self.assertIn("demo", content)
        self.assertIn("last_status=None", content)

    def test_short_interval_is_rejected(self):
        content, is_error = self.registry.call(
            "schedule_job", {"name": "fast", "prompt": "x", "every_seconds": 5}
        )
        self.assertTrue(is_error)
        self.assertIn("every_seconds must be at least 60", content)
        self.assertEqual(self.store.list_jobs(), [])

    def test_duplicate_name_is_reported(self):
        self.registry.call(
            "schedule_job", {"name": "dup", "prompt": "x", "every_seconds": 60}
        )
        content, is_error = self.registry.call(
            "schedule_job", {"name": "dup", "prompt": "y", "every_seconds": 60}
        )
        self.assertTrue(is_error)
        self.assertIn("already exists", content)

    def test_empty_list(self):
        content, _ = self.registry.call("list_jobs", {})
        self.assertEqual(content, "no scheduled jobs")


if __name__ == "__main__":
    unittest.main()
