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

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from helix.skill_library import SKILL_LIBRARY

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MAX_SKILL_CHARS = 20000
SECRET_VALUE_RE = re.compile(
    r"(?i)\b(?:api[_ -]?key|access[_ -]?token|refresh[_ -]?token|"
    r"password|passwd|client_secret|authorization)\s*[:=]\s*"
    r"[\"']?[A-Za-z0-9._/+=-]{8,}|"
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16})\b|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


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


def validate_skill_text(text: str, expected_name: Optional[str] = None) -> Tuple[str, str, str]:
    """Validate Agent Skills front matter and return name, description and body."""
    lines = (text or "").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("SKILL.md must begin with YAML front matter")

    closing = next(
        (index for index, line in enumerate(lines[1:60], 1) if line.strip() == "---"),
        None,
    )
    if closing is None:
        raise ValueError("SKILL.md front matter is missing its closing ---")

    metadata = {}
    for line in lines[1:closing]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            raise ValueError("invalid SKILL.md front matter line")
        key, raw_value = line.split(":", 1)
        key = key.strip().lower()
        if key in metadata:
            raise ValueError(f"duplicate {key} field in SKILL.md front matter")
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            if value[0] == '"':
                try:
                    value = json.loads(value)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid quoted {key} field in SKILL.md") from exc
            else:
                value = value[1:-1].replace("''", "'")
        metadata[key] = value

    name = metadata.get("name", "")
    description = metadata.get("description", "")
    body = "\n".join(lines[closing + 1:]).strip()
    if not NAME_RE.fullmatch(name):
        raise ValueError("SKILL.md name must be 1-64 characters: A-Z, a-z, 0-9, _, ., -")
    if expected_name is not None and name != expected_name:
        raise ValueError(f"SKILL.md name {name!r} does not match catalog name {expected_name!r}")
    if not description or len(description) > 1024:
        raise ValueError("SKILL.md description must contain 1-1024 characters")
    if not body:
        raise ValueError("SKILL.md must include skill instructions after the front matter")
    return name, description, body


def install_library_skills(
    names: List[str], workspace: Path, home: Optional[Path] = None
) -> List[Path]:
    """Validate and install built-in skills in the workspace skills directory."""
    selected = list(dict.fromkeys(names))
    if not selected:
        raise ValueError("choose at least one built-in skill")
    unknown = [name for name in selected if name not in SKILL_LIBRARY]
    if unknown:
        raise ValueError(f"unknown built-in skill: {', '.join(unknown)}")

    templates = [SKILL_LIBRARY[name] for name in selected]
    contents = []
    for template in templates:
        content = template.to_skill_md()
        validate_skill_text(content, expected_name=template.name)
        contents.append(content)

    installed = {skill.name: skill for skill in discover(workspace, home)}
    conflicts = [
        f"{name} ({installed[name].path})"
        for name in selected
        if name in installed
    ]
    if conflicts:
        raise ValueError(
            "skill already exists locally or in Helix home: " + ", ".join(conflicts)
        )

    root = workspace / ".helix" / "skills"
    root.mkdir(parents=True, exist_ok=True)
    for template in templates:
        if (root / template.name).exists():
            raise ValueError(f"skill directory already exists: {root / template.name}")

    written: List[Path] = []
    try:
        for template, content in zip(templates, contents):
            folder = root / template.name
            folder.mkdir()
            path = folder / "SKILL.md"
            try:
                with path.open("x", encoding="utf-8") as skill_file:
                    skill_file.write(content)
            except Exception:
                try:
                    path.unlink()
                except OSError:
                    pass
                try:
                    folder.rmdir()
                except OSError:
                    pass
                raise
            written.append(path)
    except Exception:
        for path in reversed(written):
            try:
                path.unlink()
                path.parent.rmdir()
            except OSError:
                pass
        raise
    return written




def _validated_draft(text: str, expected_name: Optional[str] = None) -> Tuple[str, str, str]:
    if len(text) > MAX_SKILL_CHARS + 2048:
        raise ValueError(f"SKILL.md exceeds the {MAX_SKILL_CHARS}-character instruction limit")
    parsed = validate_skill_text(text, expected_name=expected_name)
    if SECRET_VALUE_RE.search(text):
        raise ValueError("SKILL.md appears to contain a credential or private key")
    return parsed


def _draft_folder(name: str, home: Path) -> Path:
    if name in (".", "..") or not NAME_RE.fullmatch(name):
        raise ValueError("skill name must be 1-64 characters: A-Z, a-z, 0-9, _, ., -")
    return home / "skill-drafts" / name


def save_skill_draft(text: str, home: Path) -> Path:
    """Validate and store a proposed skill without activating it."""
    name, _description, _body = _validated_draft(text)
    folder = _draft_folder(name, home)
    folder.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder.parent.chmod(0o700)
    folder.mkdir(mode=0o700)
    path = folder / "SKILL.md"
    try:
        with path.open("x", encoding="utf-8") as skill_file:
            skill_file.write(text.rstrip() + "\n")
        if os.name == "posix":
            path.chmod(0o600)
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        try:
            folder.rmdir()
        except OSError:
            pass
        raise
    return path


def list_skill_drafts(home: Path) -> List[str]:
    """List draft folder names; callers validate contents when reviewing."""
    root = home / "skill-drafts"
    if not root.is_dir():
        return []
    return sorted(
        folder.name
        for folder in root.iterdir()
        if folder.is_dir()
        and NAME_RE.fullmatch(folder.name)
        and (folder / "SKILL.md").is_file()
    )


def read_skill_draft(name: str, home: Path) -> str:
    path = _draft_folder(name, home) / "SKILL.md"
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"no readable skill draft named {name!r}") from exc
    _validated_draft(text, expected_name=name)
    return text


def discard_skill_draft(name: str, home: Path) -> Path:
    """Remove a draft, leaving active skills untouched."""
    folder = _draft_folder(name, home)
    path = folder / "SKILL.md"
    if not path.is_file():
        raise ValueError(f"no skill draft named {name!r}")
    path.unlink()
    try:
        folder.rmdir()
    except OSError:
        pass
    return path


def approve_skill_draft(
    name: str,
    workspace: Path,
    home: Path,
    *,
    replace: bool = False,
) -> Path:
    """Activate a validated draft; replacing a discovered skill is opt-in."""
    text = read_skill_draft(name, home)
    existing = next(
        (skill for skill in discover(workspace, home) if skill.name == name), None
    )
    if existing is not None and not replace:
        raise ValueError(
            f"skill already exists at {existing.path}; pass --replace to replace it"
        )

    if existing is not None:
        target = existing.path
    else:
        target = workspace / ".helix" / "skills" / name / "SKILL.md"
        if target.exists():
            raise ValueError(f"skill path already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=".SKILL.md.",
            delete=False,
        ) as temp_file:
            temporary = Path(temp_file.name)
            temp_file.write(text.rstrip() + "\n")
        if os.name == "posix":
            temporary.chmod(0o600)
        if existing is not None:
            os.replace(temporary, target)
        else:
            os.link(temporary, target)
            temporary.unlink()
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    draft_path = _draft_folder(name, home) / "SKILL.md"
    draft_path.unlink()
    try:
        draft_path.parent.rmdir()
    except OSError:
        pass
    return target
