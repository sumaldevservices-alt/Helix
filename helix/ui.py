"""Terminal UI for Helix: a gold, Hermes-inspired terminal experience.

Everything here uses only ANSI escape codes (no third-party dependencies) and
degrades gracefully when output is not a TTY or ``NO_COLOR`` is set.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
ITALIC = "\033[3m"


def _rgb(hex_color: str) -> Tuple[int, int, int]:
    value = hex_color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _fg(hex_color: str) -> str:
    red, green, blue = _rgb(hex_color)
    return f"\033[38;2;{red};{green};{blue}m"


# Hermes-inspired warm gold palette.
GOLD = _fg("#FFD700")
AMBER = _fg("#FFBF00")
BRONZE = _fg("#CD7F32")
DARKGOLD = _fg("#B8860B")
TEXT = _fg("#FFF8DC")
MUTED = _fg("#8B8682")
FAINT = _fg("#5C5854")
GREEN = _fg("#3DD68C")
RED = _fg("#F87171")
YELLOW = _fg("#FFBF00")

# Backwards-compatible names used by older code and scripts.
VIOLET = AMBER
LILAC = GOLD
CYAN = AMBER
PINK = BRONZE
ACCENT = AMBER
GRADIENT = [GOLD, AMBER, BRONZE, DARKGOLD]

BRAND = "Helix"
BRAND_GLYPH = "✦"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", str(text))


def visible_len(text: str) -> int:
    return len(strip_ansi(text))


def terminal_width(fallback: int = 90) -> int:
    try:
        return shutil.get_terminal_size((fallback, 24)).columns
    except OSError:
        return fallback


def _color_enabled(stream=None) -> bool:
    stream = stream or sys.stdout
    if os.getenv("NO_COLOR") or os.getenv("HELIX_NO_COLOR"):
        return False
    try:
        return bool(stream.isatty())
    except Exception:
        return False


class Theme:
    def __init__(self, enabled: Optional[bool] = None):
        self.enabled = _color_enabled() if enabled is None else bool(enabled)

    def paint(self, color: str, text: str, bold: bool = False, dim: bool = False) -> str:
        if not self.enabled:
            return text
        prefix = (BOLD if bold else "") + (DIM if dim else "") + color
        return f"{prefix}{text}{RESET}"

    def bold(self, text: str) -> str:
        return f"{BOLD}{text}{RESET}" if self.enabled else text

    def dim(self, text: str) -> str:
        return f"{DIM}{text}{RESET}" if self.enabled else text

    def gradient(self, text: str, offset: int = 0) -> str:
        if not self.enabled:
            return text
        out = []
        for index, char in enumerate(text):
            color = GRADIENT[(index + offset) % len(GRADIENT)]
            out.append(f"{color}{char}")
        return "".join(out) + RESET


def command_completions(line: str, commands) -> list:
    """Return slash-command completions for the current prompt line."""
    if not line.startswith("/") or any(char.isspace() for char in line):
        return []
    return sorted(command for command in set(commands) if command.startswith(line))


def prompt_input(prompt: str, commands=()) -> str:
    """Read a chat line with optional readline history and slash completion."""
    if not commands:
        return input(prompt)
    try:
        import readline
    except ImportError:
        return input(prompt)

    get_completer = getattr(readline, "get_completer", None)
    set_completer = getattr(readline, "set_completer", None)
    get_buffer = getattr(readline, "get_line_buffer", None)
    if not all(callable(function) for function in (get_completer, set_completer, get_buffer)):
        return input(prompt)

    old_completer = get_completer()
    get_delims = getattr(readline, "get_completer_delims", None)
    set_delims = getattr(readline, "set_completer_delims", None)
    old_delims = get_delims() if callable(get_delims) else None
    auto_history = getattr(readline, "get_auto_history", None)
    set_auto_history = getattr(readline, "set_auto_history", None)
    old_auto_history = auto_history() if callable(auto_history) else None

    def complete(_text, state):
        matches = command_completions(get_buffer(), commands)
        return matches[state] if state < len(matches) else None

    try:
        set_completer(complete)
        if callable(set_delims):
            set_delims(" \t\n")
        parse_and_bind = getattr(readline, "parse_and_bind", None)
        if callable(parse_and_bind):
            parse_and_bind("tab: complete")
        if callable(set_auto_history):
            set_auto_history(False)
        value = input(prompt)
        if value and callable(getattr(readline, "add_history", None)):
            readline.add_history(value)
        return value
    finally:
        set_completer(old_completer)
        if callable(set_delims) and old_delims is not None:
            set_delims(old_delims)
        if callable(set_auto_history) and old_auto_history is not None:
            set_auto_history(old_auto_history)


# ── Artwork ─────────────────────────────────────────────────────────────────

LOGO_ART = [
    "██╗  ██╗███████╗██╗     ██╗██╗  ██╗   █████╗  ██████╗ ███████╗███╗   ██╗████████╗",
    "██║  ██║██╔════╝██║     ██║╚██╗██╔╝  ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝",
    "███████║█████╗  ██║     ██║ ╚███╔╝   ███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║   ",
    "██╔══██║██╔══╝  ██║     ██║ ██╔██╗   ██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║   ",
    "██║  ██║███████╗███████╗██║██╔╝ ██╗  ██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║   ",
    "╚═╝  ╚═╝╚══════╝╚══════╝╚═╝╚═╝  ╚═╝  ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝   ",
]
LOGO_SMALL = [
    "██╗  ██╗███████╗██╗     ██╗██╗  ██╗",
    "██║  ██║██╔════╝██║     ██║╚██╗██╔╝",
    "███████║█████╗  ██║     ██║ ╚███╔╝ ",
    "██╔══██║██╔══╝  ██║     ██║ ██╔██╗ ",
    "██║  ██║███████╗███████╗██║██╔╝ ██╗",
    "╚═╝  ╚═╝╚══════╝╚══════╝╚═╝╚═╝  ╚═╝",
]
LOGO_GRADIENT = [GOLD, GOLD, AMBER, AMBER, BRONZE, BRONZE]

# Hero art: an original braille double helix (two strands crossing with rungs).
HERO_ART = [
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣀⠠⠤⢀⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⣀⡤⠖⠒⠚⠛⠒⠒⠒⠒⠒⠒⠚⠛⠒⠒⠦⣄⡀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⢠⣾⣋⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣈⣻⣦⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠙⠳⠤⣀⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⡠⠴⠛⠁⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠉⠒⠒⠶⠖⣒⣒⡒⠶⠖⠒⠊⠉⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⢀⣀⠤⠄⠒⠂⠉⠁⠀⠉⠁⠒⠂⠤⢄⣀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⢀⣤⠖⠋⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠓⢦⣄⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠈⠿⢦⣤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⢤⣤⠾⠏⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠈⠉⠒⠂⠤⢄⣀⠀⠀⠀⠀⢀⣀⠤⠄⠒⠊⠉⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣀⠠⠤⠙⠛⠙⠛⠡⠤⢀⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠀⣀⡤⠴⠶⠭⠥⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠤⠭⠵⠶⠤⣄⡀⠀⠀⠀⠀",
    "⠀⠀⠀⠀⠘⠛⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠘⠛⠀⠀⠀⠀",
]
HERO_GRADIENT = [BRONZE, BRONZE, AMBER, AMBER, GOLD, GOLD, GOLD, GOLD,
                 AMBER, AMBER, BRONZE, BRONZE]


def banner(theme: Optional[Theme] = None, animate: bool = True,
           frames: int = 16, delay: float = 0.035) -> None:
    """Print the Helix block logo (or a compact wordmark on narrow terminals)."""
    theme = theme or Theme()
    cols = terminal_width()
    print()
    if cols >= 84:
        for row, color in zip(LOGO_ART, LOGO_GRADIENT):
            print(theme.paint(color, row))
        print(theme.paint(MUTED, f"  {BRAND_GLYPH} multi-provider AI agent · tools · sessions"))
    elif cols >= 44:
        for row, color in zip(LOGO_SMALL, LOGO_GRADIENT):
            print(theme.paint(color, row))
        print(theme.paint(MUTED, f"  {BRAND_GLYPH} multi-provider AI agent"))
    else:
        print(theme.paint(GOLD, f"  {BRAND_GLYPH} HELIX", bold=True))
    print()


def _shorten_path(path: str, limit: int = 48) -> str:
    home = os.path.expanduser("~")
    text = str(path)
    if text == home or text.startswith(home + os.sep):
        text = "~" + text[len(home):]
    if len(text) > limit:
        text = "…" + text[-(limit - 1):]
    return text


def _clip_plain(text: str, width: int) -> str:
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return "…"
    return text[: width - 1] + "…"


_TOOL_GROUPS = (
    ("files", ("read_file", "write_file", "append_file", "replace_in_file", "list_dir", "search_files")),
    ("web", ("web_search", "fetch_url")),
    ("shell", ("run_command",)),
    ("skills", ("load_skill", "list_skills")),
    ("memory", ("remember", "remember_user")),
    ("agents", ("delegate_task",)),
)


def _tool_group_lines(tools: Sequence[str], width: int, theme: Theme) -> List[str]:
    grouped: List[Tuple[str, List[str]]] = []
    known = set()
    for label, members in _TOOL_GROUPS:
        present = [name for name in members if name in tools]
        if present:
            grouped.append((label, present))
            known.update(present)
    others = [name for name in tools if name not in known]
    if others:
        grouped.append(("other", others))

    lines: List[str] = []
    for label, names in grouped:
        prefix = f"{label}: "
        budget = max(12, width - len(prefix))
        row: List[str] = []
        used = 0
        first = True
        for name in names:
            extra = len(name) + (2 if row else 0)
            if used + extra > budget and row:
                lines.append(_group_row(prefix if first else " " * len(prefix), row, label, theme, first))
                first = False
                row, used = [name], len(name)
            else:
                row.append(name)
                used += extra
        if row:
            lines.append(_group_row(prefix if first else " " * len(prefix), row, label, theme, first))
    return lines


def _group_row(prefix: str, names: List[str], label: str, theme: Theme, first: bool) -> str:
    head = (
        theme.paint(DARKGOLD, label) + theme.paint(MUTED, ": ")
        if first
        else " " * len(prefix)
    )
    body = theme.paint(TEXT, ", ".join(names))
    return head + body


def _box(title: str, content: List[str], theme: Theme, width: int) -> List[str]:
    """Wrap pre-styled content rows in a bronze rounded panel."""
    width = max(36, width)
    inner = width - 4
    if title:
        max_title = max(4, width - 9)
        if len(title) > max_title:
            title = title[: max_title - 1] + "…"
        fill = max(0, width - len(title) - 5)
        top = (
            theme.paint(BRONZE, "╭─ ")
            + theme.paint(GOLD, title, bold=True)
            + theme.paint(BRONZE, " " + "─" * fill + "╮")
        )
    else:
        top = theme.paint(BRONZE, "╭" + "─" * (width - 2) + "╮")
    lines = [top]
    for row in content:
        pad = max(0, inner - visible_len(row))
        lines.append(
            theme.paint(BRONZE, "│")
            + " "
            + row
            + " " * pad
            + " "
            + theme.paint(BRONZE, "│")
        )
    lines.append(theme.paint(BRONZE, "╰" + "─" * (width - 2) + "╯"))
    return lines


def panel(title: str, content: Sequence[str], theme: Optional[Theme] = None,
          width: Optional[int] = None) -> None:
    """Print a bronze rounded panel (used by setup and other summaries)."""
    theme = theme or Theme()
    if width is None:
        width = max(44, min(terminal_width() - 2, 100))
    for line in _box(title, list(content), theme, width):
        print(line)


def welcome(
    provider: str,
    model: str,
    workspace,
    session: Optional[str],
    tools: Sequence[str],
    skills: Sequence[str] = (),
    version: str = "",
    theme: Optional[Theme] = None,
    commit: str = "",
    release: str = "",
    update: Optional[dict] = None,
) -> None:
    """Print the Hermes-style welcome screen: logo, hero art and info panel."""
    theme = theme or Theme()
    cols = terminal_width()
    banner(theme)

    width = max(44, min(cols - 2, 110))
    inner = width - 4
    two_col = cols >= 78
    gap = 2
    max_left = max(22, inner - gap - 34) if two_col else inner

    model_short = _clip_plain((model or "").split("/")[-1] or str(model or ""), max_left)
    left: List[str] = []
    if two_col:
        left.append("")
        for color, row in zip(HERO_GRADIENT, HERO_ART):
            left.append(theme.paint(color, row))
        left.append("")
    left.append(theme.paint(AMBER, model_short, bold=True) + theme.paint(DARKGOLD, f" · {provider}"))
    cwd = _clip_plain(_shorten_path(str(workspace)), max_left)
    left.append(theme.paint(MUTED, cwd))
    if session:
        left.append(theme.paint(MUTED, _clip_plain(f"Session: {session}", max_left)))

    left_width = max((visible_len(line) for line in left), default=0) if two_col else 0
    left_width = min(left_width, max_left)
    right_width = max(24, inner - left_width - gap) if two_col else inner

    right: List[str] = [theme.paint(AMBER, "Available Tools", bold=True)]
    right.extend(_tool_group_lines(list(tools), right_width, theme))
    right.append("")
    right.append(theme.paint(AMBER, "Available Skills", bold=True))
    if skills:
        packed: List[str] = []
        row: List[str] = []
        used = 0
        for name in list(skills):
            extra = len(name) + (2 if row else 0)
            if used + extra > right_width and row:
                packed.append(theme.paint(TEXT, ", ".join(row)))
                row, used = [name], len(name)
            else:
                row.append(name)
                used += extra
        if row:
            packed.append(theme.paint(TEXT, ", ".join(row)))
        right.extend(packed)
    else:
        right.append(theme.paint(MUTED, "No skills installed"))
    right.append("")
    tool_count = len(list(tools))
    skill_count = len(list(skills))
    summary = (
        f"{tool_count} tool{'s' if tool_count != 1 else ''} · "
        f"{skill_count} skill{'s' if skill_count != 1 else ''} · /help for commands"
    )
    right.append(theme.paint(DARKGOLD, _clip_plain(summary, right_width)))

    notice = ""
    if update and update.get("available"):
        behind = update.get("behind")
        if isinstance(behind, int) and not isinstance(behind, bool):
            notice = (
                f"⚠ {behind} commit{'s' if behind != 1 else ''} behind — run helix update"
            )
        else:
            notice = "⚠ update available — run helix update"

    if two_col:
        rows = max(len(left), len(right))
        content: List[str] = []
        for index in range(rows):
            left_row = left[index] if index < len(left) else ""
            right_row = right[index] if index < len(right) else ""
            pad = max(0, left_width + gap - visible_len(left_row))
            content.append(left_row + " " * pad + right_row)
    else:
        content = left + [""] + right
    if notice:
        content.append("")
        content.append(theme.paint(YELLOW, notice, bold=True))

    title = "Helix Agent"
    if version:
        title = f"Helix Agent v{version}"
        if release:
            title += f" ({release})"
        title += " · stable"
        if commit:
            title += f" · local {commit}"
    for line in _box(title, content, theme, width):
        print(line)
    print()
    print(theme.paint(
        MUTED,
        "  Type a prompt to begin · Tab completes commands · ↑/↓ recalls · Ctrl+C cancels",
    ))
    print()


# ── Status helpers ──────────────────────────────────────────────────────────

def info(text: str, theme: Optional[Theme] = None) -> None:
    theme = theme or Theme()
    print(f"{theme.paint(AMBER, '●')} {text}")


def warn(text: str, theme: Optional[Theme] = None) -> None:
    theme = theme or Theme()
    print(f"{theme.paint(YELLOW, '▲')} {text}")


def error(text: str, theme: Optional[Theme] = None) -> None:
    theme = theme or Theme()
    print(f"{theme.paint(RED, '✗')} {text}", file=sys.stderr)


def _print(text: str) -> None:
    print(text)


# ── Spinner ─────────────────────────────────────────────────────────────────

class Spinner:
    """Braille spinner with elapsed-time display; context manager friendly."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str = "Working", theme: Optional[Theme] = None):
        self.theme = theme or Theme()
        self.label = label
        self.enabled = self.theme.enabled
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        index = 0
        started = time.monotonic()
        while not self._stop.is_set():
            frame = self.FRAMES[index % len(self.FRAMES)]
            elapsed = time.monotonic() - started
            sys.stdout.write(
                f"\r\033[2K{AMBER}{frame} {RESET}{TEXT}{self.label}{RESET}"
                f"{DIM}{MUTED} · {elapsed:.1f}s{RESET}"
            )
            sys.stdout.flush()
            index += 1
            self._stop.wait(0.08)
        sys.stdout.write("\r\033[2K")
        sys.stdout.flush()

    def stop(self, message: str = "") -> None:
        if self.enabled:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
        if message:
            print(self.theme.paint(GREEN, f"✓ {message}"))


    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_exc):
        self.stop()
        return False


def typewriter(text: str, theme: Optional[Theme] = None, speed: float = 0.004) -> None:
    """Legacy compatibility helper; answers are now rendered instantly."""
    theme = theme or Theme()
    if not theme.enabled or len(text) > 4000 or speed <= 0:
        print(text)
        return
    for start in range(0, len(text), 4):
        sys.stdout.write(text[start:start + 4])
        sys.stdout.flush()
        time.sleep(speed)
    sys.stdout.write("\n")
    sys.stdout.flush()


# ── Markdown rendering ──────────────────────────────────────────────────────

_INLINE_RE = re.compile(
    r"(\*\*[^*\n]+\*\*|`[^`\n]+`|(?<!\*)\*[^*\n]+\*(?!\*)|\[[^\]\n]+\]\([^)\s]+\))"
)


def _inline_segments(line: str) -> List[Tuple[str, str]]:
    segments: List[Tuple[str, str]] = []
    position = 0
    for match in _INLINE_RE.finditer(line):
        if match.start() > position:
            segments.append((line[position:match.start()], "text"))
        token = match.group(0)
        if token.startswith("**"):
            segments.append((token[2:-2], "bold"))
        elif token.startswith("`"):
            segments.append((token[1:-1], "code"))
        elif token.startswith("["):
            label, _, target = token[1:-1].partition("](")
            segments.append((label, "text"))
            segments.append((f" ({target})", "muted"))
        else:
            segments.append((token[1:-1], "italic"))
        position = match.end()
    if position < len(line):
        segments.append((line[position:], "text"))
    return segments


def _render_segment(theme: Theme, kind: str, text: str) -> str:
    if kind == "bold":
        return theme.paint(TEXT, text, bold=True)
    if kind == "code":
        return theme.paint(AMBER, text)
    if kind == "muted":
        return theme.paint(MUTED, text)
    if kind == "italic":
        return theme.paint(MUTED, text, dim=True)
    return theme.paint(TEXT, text)


def _rstrip_segments(segments: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    while segments and segments[-1][0].isspace():
        segments.pop()
    if segments:
        text, kind = segments[-1]
        stripped = text.rstrip()
        if stripped != text:
            segments[-1] = (stripped, kind)
            if not stripped:
                segments.pop()
    return segments


def _wrap_segments(
    segments: List[Tuple[str, str]], width: int, indent: str = ""
) -> List[List[Tuple[str, str]]]:
    width = max(8, width)
    lines: List[List[Tuple[str, str]]] = []
    current: List[Tuple[str, str]] = []
    used = 0
    if indent:
        current.append((indent, "text"))
        used = len(indent)
    for text, kind in segments:
        for token in re.findall(r"\S+|\s+", text):
            if token.isspace():
                if used + len(token) > width:
                    lines.append(_rstrip_segments(current))
                    current, used = [], 0
                    if indent:
                        current.append((indent, "text"))
                        used = len(indent)
                else:
                    current.append((token, kind))
                    used += len(token)
                continue
            if used + len(token) > width and used > (len(indent) if indent else 0):
                lines.append(_rstrip_segments(current))
                current, used = [], 0
                if indent:
                    current.append((indent, "text"))
                    used = len(indent)
            while len(token) > max(1, width - used):
                take = max(1, width - used)
                current.append((token[:take], kind))
                lines.append(_rstrip_segments(current))
                token = token[take:]
                current, used = [], 0
                if indent:
                    current.append((indent, "text"))
                    used = len(indent)
            current.append((token, kind))
            used += len(token)
    if current or not lines:
        lines.append(_rstrip_segments(current))
    return lines


def render_markdown(text: str, width: int, theme: Optional[Theme] = None) -> List[str]:
    """Render a practical Markdown subset into ANSI-styled terminal lines."""
    theme = theme or Theme()
    width = max(20, width)
    out: List[str] = []
    code_lines: List[str] = []
    in_code = False

    def flush_code() -> None:
        if not code_lines:
            return
        budget = max(10, width - 2)
        for raw in code_lines:
            if not raw.strip():
                out.append("")
                continue
            for index in range(0, max(1, len(raw)), budget):
                out.append(
                    theme.paint(BRONZE, "│ ")
                    + theme.paint(TEXT, raw[index:index + budget])
                )
        code_lines.clear()

    for raw in text.replace("\r\n", "\n").expandtabs(4).split("\n"):
        stripped = raw.strip()
        if stripped.startswith("```"):
            if in_code:
                flush_code()
                in_code = False
            else:
                flush_code()
                in_code = True
            continue
        if in_code:
            code_lines.append(raw)
            continue
        if not stripped:
            out.append("")
            continue
        if re.fullmatch(r"(?:[-*_]\s*){3,}", stripped):
            out.append(theme.paint(FAINT, "─" * min(width, 40)))
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", raw)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip()
            if level == 1:
                out.append(theme.paint(GOLD, title, bold=True))
            elif level == 2:
                out.append(theme.paint(AMBER, title, bold=True))
            else:
                out.append(theme.paint(TEXT, title, bold=True))
            continue
        quote = re.match(r"^\s*>\s?(.*)$", raw)
        if quote:
            content = quote.group(1)
            for line in _wrap_segments(_inline_segments(content), width - 2, indent="│ "):
                out.append("".join(
                    theme.paint(FAINT if text.startswith("│ ") else MUTED, text, dim=True)
                    for text, _kind in line
                ))
            continue
        bullet = re.match(r"^(\s*)[-*+]\s+(.*)$", raw)
        if bullet:
            lead, content = bullet.group(1), bullet.group(2)
            indent = " " * len(lead) + "  "
            segments = _inline_segments(content)
            wrapped = _wrap_segments(segments, width, indent=indent)
            for index, line in enumerate(wrapped):
                prefix = lead + "• "
                if index == 0:
                    prefix = lead + theme.paint(AMBER, "•") + " "
                    first = line
                    if first and first[0][0] == indent:
                        first = first[1:]
                    rendered = prefix + "".join(
                        _render_segment(theme, kind, text) for text, kind in first
                    )
                else:
                    rendered = "".join(
                        _render_segment(theme, kind, text) for text, kind in line
                    )
                out.append(rendered)
            continue
        numbered = re.match(r"^(\s*\d+[.)]\s+)(.*)$", raw)
        if numbered:
            marker, content = numbered.group(1), numbered.group(2)
            segments = _inline_segments(content)
            wrapped = _wrap_segments(segments, width, indent=" " * len(marker))
            for index, line in enumerate(wrapped):
                if index == 0:
                    first = line
                    if first and first[0][0] == " " * len(marker):
                        first = first[1:]
                    out.append(
                        theme.paint(MUTED, marker)
                        + "".join(_render_segment(theme, kind, text) for text, kind in first)
                    )
                else:
                    out.append("".join(
                        _render_segment(theme, kind, text) for text, kind in line
                    ))
            continue
        for line in _wrap_segments(_inline_segments(raw), width):
            out.append("".join(
                _render_segment(theme, kind, text) for text, kind in line
            ))

    if in_code:
        flush_code()
    while out and out[-1] == "":
        out.pop()
    return out


# ── Transcript rendering ────────────────────────────────────────────────────

def print_user(text: str, theme: Optional[Theme] = None) -> None:
    """Echo a submitted prompt the way Hermes renders it in scrollback."""
    theme = theme or Theme()
    if not text:
        return
    print()
    lines = text.replace("\r\n", "\n").split("\n")
    print(theme.paint(AMBER, "❯ ", bold=True) + theme.paint(TEXT, lines[0], bold=True))
    for line in lines[1:]:
        print(theme.paint(AMBER, "  ") + theme.paint(TEXT, line))
    print(theme.paint(AMBER, "─" * 40))


def print_assistant(text: str, animate: bool = True,
                    theme: Optional[Theme] = None) -> None:
    theme = theme or Theme()
    if not text:
        return
    width = max(24, min(terminal_width() - 2, 100))
    print()
    print(theme.paint(AMBER, "─" * 40))
    print(theme.paint(AMBER, f"{BRAND_GLYPH} {BRAND}", bold=True))
    for line in render_markdown(text, width, theme):
        print(line)
    print(theme.paint(AMBER, "─" * 40))


class StreamPrinter:
    """Print a model answer live as tokens arrive, framed like a transcript turn."""

    def __init__(self, theme: Optional[Theme] = None) -> None:
        self.theme = theme or Theme()
        self.started = False
        self.text = ""
        self._at_line_start = True

    def start(self) -> None:
        self.started = False
        self.text = ""
        self._at_line_start = True

    def _open(self) -> None:
        if self.started:
            return
        print()
        print(self.theme.paint(AMBER, "─" * 40))
        print(self.theme.paint(AMBER, f"{BRAND_GLYPH} {BRAND}", bold=True))
        self.started = True

    def on_delta(self, delta: str) -> None:
        if not delta:
            return
        self._open()
        sys.stdout.write(self.theme.paint(TEXT, delta))
        sys.stdout.flush()
        self.text += delta
        self._at_line_start = delta.endswith("\n")

    def _display_rows(self, text: str, cols: int) -> int:
        rows = 0
        body = text[:-1] if text.endswith("\n") else text
        for line in body.split("\n"):
            rows += max(1, math.ceil(len(line) / max(1, cols)))
        return max(1, rows)

    def finish(self, turn_text: str = "") -> None:
        if not self.started:
            if turn_text:
                print_assistant(turn_text, animate=False, theme=self.theme)
            return
        text = self.text or turn_text or ""
        markdown = bool(re.search(
            r"```|`[^`\n]+`|\*\*[^*\n]+\*\*|^#{1,3} |^\s*[-*] |^\s*\d+[.)] ", text, re.M
        ))
        if self.theme.enabled and markdown:
            rows = self._display_rows(text, terminal_width())
            up = rows if text.endswith("\n") else rows - 1
            if up > 0:
                sys.stdout.write(f"\033[{up}A")
            sys.stdout.write("\033[J")
            sys.stdout.flush()
            width = max(24, min(terminal_width() - 2, 100))
            for line in render_markdown(text, width, self.theme):
                print(line)
        elif not self._at_line_start:
            sys.stdout.write("\n")
            sys.stdout.flush()
        print(self.theme.paint(AMBER, "─" * 40))


_TOOL_STARTED: Dict[str, List[float]] = {}

_TOOL_META = {
    "read_file": ("📖", "Read"),
    "write_file": ("✍️", "Write"),
    "append_file": ("✍️", "Append"),
    "list_dir": ("📁", "List"),
    "search_files": ("🔎", "Search"),
    "fetch_url": ("🌐", "Fetch"),
    "run_command": ("💻", "Run"),
    "load_skill": ("📚", "Load skill"),
    "list_skills": ("📚", "List skills"),
    "remember": ("🧠", "Remember"),
    "remember_user": ("🧠", "Remember user"),
    "delegate_task": ("🤝", "Delegate"),
    "web_search": ("🔎", "Web search"),
    "replace_in_file": ("✏️", "Edit"),
}


def _tool_detail(name: str, arguments: Optional[dict]) -> str:
    args = arguments or {}
    try:
        if name in ("read_file", "write_file", "append_file"):
            return str(args.get("path", ""))
        if name == "list_dir":
            return str(args.get("path") or ".")
        if name == "search_files":
            return str(args.get("pattern", ""))
        if name == "fetch_url":
            return str(args.get("url", ""))
        if name == "run_command":
            return " ".join(str(args.get("command", "")).split())[:60]
        if name == "load_skill":
            return str(args.get("name", ""))
        if name == "web_search":
            return " ".join(str(args.get("query", "")).split())[:60]
        if name == "replace_in_file":
            return str(args.get("path", ""))
        if name == "delegate_task":
            return " ".join(str(args.get("task", "")).split())[:60]
        if name in ("remember", "remember_user"):
            text = args.get("text") or args.get("note") or args.get("fact") or ""
            return " ".join(str(text).split())[:48]
        if args:
            import json
            return json.dumps(args, ensure_ascii=False)[:60]
    except Exception:
        return ""
    return ""


def print_tool_call(name: str, arguments: dict, theme: Optional[Theme] = None,
                    key: Optional[str] = None) -> None:
    """Record when a tool started; the completed row is printed on result."""
    _TOOL_STARTED.setdefault(key or name, []).append(time.monotonic())


def _pop_tool_duration(key: str) -> float:
    starts = _TOOL_STARTED.get(key)
    if starts:
        return max(0.0, time.monotonic() - starts.pop(0))
    return 0.0


def tool_row(
    name: str,
    arguments: Optional[dict],
    content: str,
    is_error: bool = False,
    duration: float = 0.0,
    theme: Optional[Theme] = None,
) -> str:
    """Render one completed tool call as a single compact row."""
    theme = theme or Theme()
    icon, verb = _TOOL_META.get(name, ("●", name.replace("_", " ").capitalize() if name else "Tool"))
    mark = theme.paint(RED, "✗") if is_error else icon
    row = f"  {mark} {theme.paint(TEXT, verb, bold=True)}"
    detail = _tool_detail(name, arguments)
    if detail:
        row += " " + theme.paint(TEXT, detail)
    if duration >= 0.1:
        row += "  " + theme.paint(MUTED, f"{duration:.1f}s")
    if is_error:
        suffix = "error"
        text = str(content or "").strip().splitlines()
        if text:
            first = text[0]
            if first.startswith("exit code "):
                suffix = first
            elif len(first) <= 48:
                suffix = first
        row += "  " + theme.paint(RED, f"[{suffix}]")
    return row


def print_tool_result(content: str, is_error: bool = False,
                      theme: Optional[Theme] = None, name: str = "",
                      arguments: Optional[dict] = None,
                      duration: Optional[float] = None,
                      key: Optional[str] = None) -> None:
    theme = theme or Theme()
    if duration is None:
        duration = _pop_tool_duration(key or name)
    print(tool_row(name, arguments, content, is_error, duration, theme))
    if is_error:
        lines = str(content).rstrip().splitlines()
        for line in lines[1:5]:
            print(theme.paint(RED, "    │ " + line[:160], dim=True))


def confirm(question: str) -> bool:
    theme = Theme()
    try:
        answer = input(theme.paint(YELLOW, f"? {question} [y/N] "))
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def print_help(rows: Sequence[str], theme: Optional[Theme] = None) -> None:
    """Render the slash-command table in a tidy two-column layout."""
    theme = theme or Theme()
    parsed = []
    for row in rows:
        parts = re.split(r"\s{2,}", row.strip(), maxsplit=1)
        command = parts[0]
        description = parts[1].strip() if len(parts) > 1 else ""
        parsed.append((command, description))
    width = max((len(command) for command, _ in parsed), default=10)
    print(theme.paint(AMBER, "Commands", bold=True))
    for command, description in parsed:
        print(
            "  "
            + theme.paint(GOLD, f"{command:<{width}}")
            + "  "
            + theme.paint(MUTED, description)
        )


def turn_footer(elapsed: float, tool_calls: int = 0, errors: int = 0,
                theme: Optional[Theme] = None) -> None:
    """``─ 3.4s · 2 tool calls · 7:02 AM`` closing each turn, Hermes style."""
    theme = theme or Theme()
    parts = [f"{elapsed:.1f}s"]
    if tool_calls:
        parts.append(f"{tool_calls} tool call{'s' if tool_calls != 1 else ''}")
    if errors:
        parts.append(f"{errors} error{'s' if errors != 1 else ''}")
    now = datetime.now()
    clock = now.strftime("%I:%M %p").lstrip("0")
    print(theme.paint(MUTED, "─ " + " · ".join(parts) + f" · {clock}"))


def status_line(
    provider: str,
    model: str,
    context_chars: int,
    context_limit: int,
    turn_count: int,
    elapsed_seconds: float,
    tokens_per_second: float = 0.0,
    tool_calls: int = 0,
    theme: Optional[Theme] = None,
) -> str:
    """One-line Hermes-style status: model · context bar · live time · clock.

    Rendered above the input prompt each turn; plain string so callers can
    test it without a TTY.
    """
    theme = theme or Theme()
    pct = (
        max(0.0, min(1.0, context_chars / float(context_limit)))
        if context_limit > 0
        else 0.0
    )
    filled = round(pct * 10)
    bar = "█" * filled + "░" * (10 - filled)
    used_k = context_chars / 1000.0
    limit_k = context_limit / 1000.0
    if limit_k >= 1000:
        limit_text = f"{limit_k / 1000:.0f}M"
    else:
        limit_text = f"{limit_k:.0f}K"
    used_text = f"{used_k:.1f}K" if used_k < 1000 else f"{used_k / 1000:.1f}M"
    minutes = int(elapsed_seconds // 60)
    seconds = int(elapsed_seconds % 60)
    session_clock = f"{minutes}m" if minutes else f"{seconds}s"
    now = datetime.now().strftime("%I:%M %p").lstrip("0")
    parts = [
        theme.paint(GOLD, BRAND_GLYPH, bold=True),
        theme.paint(TEXT, f"{(model or provider or 'helix').split('/')[-1]}", bold=True),
        theme.paint(MUTED, f"· {used_text}/{limit_text}"),
        theme.paint(AMBER if pct < 0.8 else YELLOW, f"[{bar}]"),
        theme.paint(MUTED, f"· {round(pct * 100)}%"),
        theme.paint(GREEN, "●"),
        theme.paint(MUTED, f"live {session_clock}"),
        theme.paint(MUTED, f"· ↑{tokens_per_second:.0f} t/s" if tokens_per_second else ""),
        theme.paint(MUTED, f"· {tool_calls} tool" + ("s" if tool_calls != 1 else "") if tool_calls else ""),
        theme.paint(MUTED, f"· {now}"),
    ]
    line = " ".join(part for part in parts if part.strip(" ·"))
    return line


def input_hint(theme: Optional[Theme] = None) -> str:
    """The faint ``/ commands · @ files · ! shell`` hint under the status line."""
    theme = theme or Theme()
    return theme.paint(
        FAINT, "  / commands · @ files · ! shell · Tab complete · Ctrl+C cancel"
    )


def streaming_status(provider: str, model: str, theme: Optional[Theme] = None) -> None:
    """Print a one-line animated progress bar; kept for compatibility."""
    theme = theme or Theme()
    if not theme.enabled:
        return
    blocks = "▏▎▍▌▋▊▉█"
    for index in range(len(blocks) * 3):
        glyph = blocks[index % len(blocks)]
        color = GRADIENT[index % len(GRADIENT)]
        bar = theme.paint(color, glyph * 24)
        sys.stdout.write(
            f"\r\033[2K{DIM}{provider} · {model}{RESET} {bar}"
        )
        sys.stdout.flush()
        time.sleep(0.03)
    sys.stdout.write("\r\033[2K")
    sys.stdout.flush()
