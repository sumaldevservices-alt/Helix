"""Agent Skills (agentskills.io compatible) discovery for Helix.

A skill is a folder with a ``SKILL.md`` file that starts with a small
front-matter block::

    ---
    name: secure-code-review
    description: "Use when reviewing code for security vulnerabilities..."
    ---

Helix looks for skills in:

- ``<workspace>/.helix/skills/<name>/SKILL.md``
- ``<workspace>/.claude/skills/<name>/SKILL.md`` (DevSkills install location)
- ``~/.helix/skills/<name>/SKILL.md``

The model sees a compact catalogue (name + description) in its system prompt and
calls the ``load_skill`` tool to read the full instructions when a task matches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MAX_SKILL_CHARS = 20000


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path
    body: str

    def summary(self) -> str:
        return f"{self.name} — {self.description}"


def _parse_front_matter(text: str) -> Tuple[str, str]:
    description = ""
    body = text
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for index in range(1, min(len(lines), 60)):
            line = lines[index]
            if line.strip() == "---":
                body = "\n".join(lines[index + 1:]).strip()
                break
            if line.strip().lower().startswith("description:"):
                value = line.split(":", 1)[1].strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                description = value
    if not description:
        for line in body.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                description = stripped
                break
    return description, body


def skill_roots(workspace: Path, home: Optional[Path] = None) -> List[Path]:
    roots = [workspace / ".helix" / "skills", workspace / ".claude" / "skills"]
    if home is not None:
        roots.append(home / "skills")
    return roots


def discover(workspace: Path, home: Optional[Path] = None) -> List[Skill]:
    """Return every skill found in the workspace and home skill folders."""
    found = {}
    for root in skill_roots(workspace, home):
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            path = folder / "SKILL.md"
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            name = folder.name
            if not NAME_RE.match(name):
                continue
            description, body = _parse_front_matter(text)
            found[name] = Skill(
                name=name,
                description=description or "(no description)",
                path=path,
                body=body[:MAX_SKILL_CHARS],
            )
    return [found[name] for name in sorted(found)]


def catalog_prompt(skills: List[Skill]) -> str:
    """Return the compact skill catalogue injected into the system prompt."""
    if not skills:
        return ""
    lines = [
        "SKILLS",
        "You can load any of these skill instructions with the load_skill tool when a task matches:",
    ]
    for skill in skills:
        lines.append(f"- {skill.name}: {skill.description[:160]}")
    lines.append(
        "Only load a skill when it clearly applies, then follow its process and \"do not\" rules."
    )
    return "\n".join(lines)


def create_skill(folder: Path, name: str, description: str) -> Path:
    """Create a new ``SKILL.md`` template inside *folder* and return its path."""
    if not NAME_RE.match(name):
        raise ValueError("skill name must be 1-64 characters: A-Z, a-z, 0-9, _, ., -")
    path = folder / "SKILL.md"
    if path.exists():
        raise ValueError(f"skill already exists: {path}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "examples").mkdir(exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: \"{description}\"\n---\n\n"
        f"# {name}\n\n"
        "## When to use\n- <describe when this skill applies>\n\n"
        "## Process\n1. <step>\n2. <step>\n\n"
        "## Do not\n- <the mistake agents usually make here>\n",
        encoding="utf-8",
    )
    return path
