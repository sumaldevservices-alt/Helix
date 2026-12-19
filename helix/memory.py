"""Persistent memory for Helix: MEMORY.md, USER.md and project context files.

Everything lives under ``~/.helix`` (override with ``HELIX_HOME``):

- ``MEMORY.md`` — durable notes the agent saves about its own findings
- ``USER.md`` — durable facts about the person it is helping
- project context files in the workspace: ``HELIX.md``, ``AGENTS.md`` and
  ``.helix/context.md``
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List

MAX_FILE_CHARS = 4000
CONTEXT_NAMES = ("HELIX.md", "AGENTS.md", ".helix/context.md")


def _read(path: Path, limit: int = MAX_FILE_CHARS) -> str:
    try:
        if not path.is_file():
            return ""
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if len(text) > limit:
        return text[:limit] + "\n…(truncated)"
    return text


def context_files(workspace: Path) -> str:
    """Read the project context files from *workspace* into one prompt block."""
    blocks: List[str] = []
    for name in CONTEXT_NAMES:
        text = _read(workspace / name)
        if text:
            blocks.append(f"{name}:\n{text}")
    if not blocks:
        return ""
    return "PROJECT CONTEXT\n" + "\n\n".join(blocks)


class Memory:
    """Long-term notes stored in ``~/.helix/MEMORY.md`` and ``~/.helix/USER.md``."""

    def __init__(self, home: Path):
        self.home = Path(home)

    @property
    def memory_path(self) -> Path:
        return self.home / "MEMORY.md"

    @property
    def user_path(self) -> Path:
        return self.home / "USER.md"

    def prompt(self) -> str:
        blocks: List[str] = []
        notes = _read(self.memory_path)
        if notes:
            blocks.append(f"MEMORY (notes you saved):\n{notes}")
        profile = _read(self.user_path)
        if profile:
            blocks.append(f"USER PROFILE (who you are helping):\n{profile}")
        if not blocks:
            return ""
        return (
            "\n\n".join(blocks)
            + "\n\nUse the remember / remember_user tools to save new notes worth "
            "keeping for future sessions."
        )

    def remember(self, text: str) -> str:
        """Append an agent note to MEMORY.md."""
        return self._append(self.memory_path, text)

    def remember_user(self, text: str) -> str:
        """Append a fact about the user to USER.md."""
        return self._append(self.user_path, text)

    def _append(self, path: Path, text: str) -> str:
        text = " ".join((text or "").split())
        if not text:
            raise ValueError("nothing to remember")
        if len(text) > 500:
            text = text[:500] + "…"
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"- [{stamp}] {text}\n")
        return f"remembered in {path.name}: {text}"
