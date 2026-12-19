"""Tests for the non-blocking GitHub update check and the welcome notice."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from helix import cli, ui, webui
from helix import update_check


class UpdateCheckTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "repo"
        self.home = Path(self._tmp.name) / "home"
        (self.root / ".git").mkdir(parents=True)
        self.home.mkdir()
        update_check.reset()
        self.env = patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("HELIX_UPDATE_CHECK", None)
        os.environ.pop("HELIX_BRANCH", None)
        os.environ.pop("HELIX_UPDATE_REPO", None)

    def tearDown(self):
        self.env.stop()
        update_check.reset()
        self._tmp.cleanup()

    def _local(self, sha="a" * 40):
        def fake_git(_root, *arguments):
            joined = " ".join(arguments)
            if joined.startswith("rev-parse --abbrev-ref"):
                return "main"
            if joined == "rev-parse --short=7 HEAD":
                return sha[:7]
            if joined == "rev-parse HEAD":
                return sha
            return None

        return patch("helix.update_check._git", side_effect=fake_git)

    def test_git_checkout_reports_commits_behind_and_caches(self):
        calls = []

        def fake_json(url, timeout):
            calls.append(url)
            self.assertIn("/compare/" + "a" * 40 + "...main", url)
            return {"ahead_by": 3, "commits": [{}, {}, {"sha": "b" * 40}]}

        with self._local(), patch("helix.update_check._fetch_json", side_effect=fake_json):
            first = update_check.check_for_update(root=self.root, home=self.home)
        self.assertTrue(first["available"])
        self.assertEqual(first["behind"], 3)
        self.assertEqual(first["latest"], "b" * 40)
        self.assertEqual(first["current"], "aaaaaaa")
        self.assertTrue((self.home / "update-check.json").exists())

        with self._local(), patch("helix.update_check._fetch_json", side_effect=fake_json):
            second = update_check.check_for_update(root=self.root, home=self.home)
        self.assertEqual(len(calls), 1, "fresh cache must skip the network")
        self.assertTrue(second["available"])

    def test_git_checkout_up_to_date(self):
        payload = {"ahead_by": 0, "commits": []}
        with (
            self._local(),
            patch("helix.update_check._fetch_json", return_value=payload),
        ):
            result = update_check.check_for_update(root=self.root, home=self.home)
        self.assertFalse(result["available"])
        self.assertEqual(result["behind"], 0)
        self.assertEqual(update_check.notice_text(result), "")

    def test_compare_api_failure_falls_back_to_branch_tip(self):
        calls = []

        def fake_json(url, timeout):
            calls.append(url)
            if "/compare/" in url:
                raise ValueError("rate limited")
            return {"sha": "c" * 40}

        with self._local(), patch("helix.update_check._fetch_json", side_effect=fake_json):
            result = update_check.check_for_update(root=self.root, home=self.home)
        self.assertTrue(result["available"])
        self.assertIsNone(result["behind"])
        self.assertEqual(result["latest"], "c" * 40)
        self.assertTrue(any("/commits/main" in url for url in calls))

    def test_non_git_install_compares_versions(self):
        plain = Path(self._tmp.name) / "archive"
        plain.mkdir()
        source = '__version__ = "9.9.9"\n'
        with patch("helix.update_check._fetch_text", return_value=source):
            result = update_check.check_for_update(root=plain, home=self.home)
        self.assertTrue(result["available"])
        self.assertEqual(result["latest_version"], "9.9.9")
        self.assertEqual(result["current"], "")
        with patch("helix.update_check._fetch_text", return_value=f"__version__ = \"{update_check.__version__}\"\n"):
            same = update_check.check_for_update(force=True, root=plain, home=self.home)
        self.assertFalse(same["available"])

    def test_offline_failure_is_cached_and_silent(self):
        calls = []

        def boom(url, timeout):
            calls.append(url)
            raise OSError("network down")

        with self._local(), patch("helix.update_check._fetch_json", side_effect=boom):
            first = update_check.check_for_update(root=self.root, home=self.home)
        self.assertFalse(first["available"])
        self.assertEqual(first["reason"], "unavailable")
        self.assertGreaterEqual(len(calls), 1)
        seen = len(calls)
        with self._local(), patch("helix.update_check._fetch_json", side_effect=boom):
            second = update_check.check_for_update(root=self.root, home=self.home)
        self.assertEqual(len(calls), seen, "failures are cached briefly")
        self.assertEqual(second["reason"], "unavailable")

    def test_env_flag_disables_the_check(self):
        os.environ["HELIX_UPDATE_CHECK"] = "0"
        with patch("helix.update_check._fetch_json") as fetch:
            result = update_check.check_for_update(root=self.root, home=self.home)
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "disabled")
        fetch.assert_not_called()

    def test_notice_text_variants(self):
        self.assertEqual(update_check.notice_text(None), "")
        self.assertEqual(update_check.notice_text({"available": False}), "")
        self.assertEqual(
            update_check.notice_text({"available": True, "behind": 1}),
            "⚠ 1 commit behind — run helix update",
        )
        self.assertEqual(
            update_check.notice_text({"available": True, "behind": 5}),
            "⚠ 5 commits behind — run helix update",
        )
        self.assertEqual(
            update_check.notice_text({"available": True}),
            "⚠ update available — run helix update",
        )

    def test_local_commit_reads_git_only_when_present(self):
        plain = Path(self._tmp.name) / "nogit"
        plain.mkdir()
        self.assertEqual(update_check.local_commit(plain), "")
        with self._local("d" * 40):
            self.assertEqual(update_check.local_commit(self.root), "ddddddd")


class WelcomeUpdateNoticeTest(unittest.TestCase):
    def test_welcome_shows_commit_header_and_update_notice(self):
        output = io.StringIO()
        with redirect_stdout(output), patch("helix.ui.terminal_width", return_value=110):
            ui.welcome(
                "anthropic",
                "claude-sonnet-4",
                Path("/tmp/demo"),
                "demo-session",
                ["read_file", "write_file"],
                ["code-review"],
                "1.3.0",
                ui.Theme(enabled=False),
                commit="abc1234",
                release="2026.12.19",
                update={"available": True, "behind": 3},
            )
        rendered = output.getvalue()
        self.assertIn("Helix Agent v1.3.0 (2026.12.19) · stable · local abc1234", rendered)
        self.assertIn("⚠ 3 commits behind — run helix update", rendered)
        box_rows = [
            line for line in rendered.splitlines()
            if line.startswith(("╭", "│", "╰"))
        ]
        self.assertEqual(len({len(line) for line in box_rows}), 1)

    def test_welcome_hides_notice_when_up_to_date(self):
        output = io.StringIO()
        with redirect_stdout(output), patch("helix.ui.terminal_width", return_value=110):
            ui.welcome(
                "anthropic",
                "claude-sonnet-4",
                Path("/tmp/demo"),
                None,
                ["read_file"],
                [],
                "1.3.0",
                ui.Theme(enabled=False),
                update={"available": False},
            )
        self.assertNotIn("⚠", output.getvalue())

    def test_long_title_is_truncated_to_keep_box_aligned(self):
        output = io.StringIO()
        with redirect_stdout(output), patch("helix.ui.terminal_width", return_value=60):
            ui.welcome(
                "custom",
                "model",
                Path("/tmp/demo"),
                None,
                ["read_file"],
                [],
                "1.3.0",
                ui.Theme(enabled=False),
                commit="abcdef0",
                release="2026.12.19",
            )
        box_rows = [
            line for line in output.getvalue().splitlines()
            if line.startswith(("╭", "│", "╰"))
        ]
        self.assertEqual(len({len(line) for line in box_rows}), 1)

    def test_webui_update_payload_uses_prefetched_result(self):
        update_check.reset()
        fake = {
            "available": True,
            "behind": 2,
            "current": "abc1234",
            "latest": "def5678",
            "latest_version": "",
        }
        with patch.object(update_check, "current_result", return_value=fake):
            payload = webui._update_payload()
        self.assertTrue(payload["available"])
        self.assertEqual(payload["behind"], 2)
        self.assertIn("2 commits behind", payload["notice"])
        with patch.object(update_check, "current_result", return_value=None):
            self.assertIsNone(webui._update_payload())


if __name__ == "__main__":
    unittest.main()
