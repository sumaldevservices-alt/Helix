"""Workspace file tools: read, write, append, list and search."""

from __future__ import annotations

from pathlib import Path


class ToolError(Exception):
    """A tool failed with a message the model can read and react to."""


def safe_path(workspace: Path, raw: str) -> Path:
    candidate = (workspace / (raw or ".")).resolve()
    try:
        candidate.relative_to(workspace)
    except ValueError:
        raise ToolError(f"path is outside the workspace: {raw!r}")
    return candidate


def read_file(workspace: Path, path: str, max_chars: int = 20000) -> str:
    target = safe_path(workspace, path)
    if not target.exists():
        raise ToolError(f"file not found: {path}")
    if target.is_dir():
        raise ToolError(f"is a directory: {path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + (
            f"\n\n[truncated: {len(text) - max_chars} more characters]"
        )
    return text


def write_file(workspace: Path, path: str, content: str) -> str:
    target = safe_path(workspace, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} characters to {path}"


def append_file(workspace: Path, path: str, content: str) -> str:
    target = safe_path(workspace, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as f:
        f.write(content)
    return f"appended {len(content)} characters to {path}"


def replace_in_file(
    workspace: Path,
    path: str,
    old: str,
    new: str,
    replace_all: bool = False,
) -> str:
    """Replace an exact snippet in a workspace file (like a patch)."""
    if not old:
        raise ToolError("old text must not be empty")
    target = safe_path(workspace, path)
    if not target.exists():
        raise ToolError(f"file not found: {path}")
    if target.is_dir():
        raise ToolError(f"is a directory: {path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    count = text.count(old)
    if count == 0:
        raise ToolError(f"text not found in {path}: {old[:80]!r}")
    if count > 1 and not replace_all:
        raise ToolError(
            f"text occurs {count} times in {path}; pass replace_all=true or a longer match"
        )
    updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    target.write_text(updated, encoding="utf-8")
    replaced = count if replace_all else 1
    return f"replaced {replaced} occurrence(s) in {path}"


def list_dir(workspace: Path, path: str = ".") -> str:
    target = safe_path(workspace, path)
    if target.is_file():
        return target.name
    if not target.exists():
        raise ToolError(f"no such directory: {path}")
    entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    lines = []
    for entry in entries[:200]:
        if entry.is_dir():
            lines.append(f"{entry.name}/")
        else:
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            lines.append(f"{entry.name}  ({size:,} bytes)")
    if not lines:
        return "(empty directory)"
    if len(entries) > 200:
        lines.append(f"… and {len(entries) - 200} more")
    return "\n".join(lines)


def search_files(workspace: Path, pattern: str, max_results: int = 200) -> str:
    pattern = pattern or "*"
    matches = []
    for candidate in workspace.rglob(pattern):
        try:
            rel = candidate.relative_to(workspace)
        except ValueError:
            continue
        if any(part.startswith(".") for part in rel.parts):
            continue
        matches.append(str(rel) + ("/" if candidate.is_dir() else ""))
        if len(matches) >= max_results:
            break
    matches.sort()
    if not matches:
        return f"no files matched {pattern!r}"
    return "\n".join(matches)
