"""Terminal UI for Helix: colours, animated banner, spinner and typewriter."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Optional

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

VIOLET = "\033[38;2;168;85;247m"
LILAC = "\033[38;2;192;132;252m"
CYAN = "\033[38;2;34;211;238m"
PINK = "\033[38;2;236;72;153m"
GREEN = "\033[38;2;52;211;153m"
RED = "\033[38;2;248;113;113m"
YELLOW = "\033[38;2;250;204;21m"
MUTED = "\033[38;2;148;163;184m"

GRADIENT = [VIOLET, LILAC, PINK, CYAN]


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

    def paint(self, color: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"{color}{text}{RESET}"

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
            set_delims(" \\t\\n")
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


def _banner_lines():
    width = 46
    name = "H  E  L  I  X"
    tag = "multi-provider AI agent · tools · sessions"
    return [
        "╭" + "─" * width + "╮",
        "│" + " " * width + "│",
        "│" + name.center(width) + "│",
        "│" + tag.center(width) + "│",
        "│" + " " * width + "│",
        "╰" + "─" * width + "╯",
    ]


def banner(theme: Optional[Theme] = None, animate: bool = True,
           frames: int = 16, delay: float = 0.035) -> None:
    """Print the Helix banner, sweeping the gradient colours when interactive."""
    theme = theme or Theme()
    lines = _banner_lines()
    out = sys.stdout
    if not theme.enabled or not animate:
        for line in lines:
            out.write(theme.gradient(line) + "\n")
        out.flush()
        return
    for frame in range(frames):
        if frame:
            out.write(f"\033[{len(lines)}A")
        for line in lines:
            out.write("\033[2K" + theme.gradient(line, offset=frame * 2) + "\n")
        out.flush()
        time.sleep(delay)
    out.write(f"\033[{len(lines)}A")
    for line in lines:
        out.write("\033[2K" + theme.gradient(line) + "\n")
    out.flush()


def info(text: str, theme: Optional[Theme] = None) -> None:
    theme = theme or Theme()
    print(f"{theme.paint(CYAN, '◆')} {text}")


def warn(text: str, theme: Optional[Theme] = None) -> None:
    theme = theme or Theme()
    print(f"{theme.paint(YELLOW, '▲')} {text}")


def error(text: str, theme: Optional[Theme] = None) -> None:
    theme = theme or Theme()
    print(f"{theme.paint(RED, '✗')} {text}", file=sys.stderr)


def _print(text: str) -> None:
    print(text)


class Spinner:
    """Braille spinner with cycling colour; context manager friendly."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str = "thinking", theme: Optional[Theme] = None):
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
        while not self._stop.is_set():
            frame = self.FRAMES[index % len(self.FRAMES)]
            color = GRADIENT[index % len(GRADIENT)]
            dots = "." * (1 + (index // 3) % 3)
            sys.stdout.write(f"\r\033[2K{color}{frame} {self.label}{dots}{RESET}")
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
            print(self.theme.paint(CYAN, f"● {message}"))

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_exc):
        self.stop()
        return False


def typewriter(text: str, theme: Optional[Theme] = None, speed: float = 0.004) -> None:
    theme = theme or Theme()
    if not theme.enabled or len(text) > 4000:
        print(text)
        return
    for start in range(0, len(text), 4):
        sys.stdout.write(text[start:start + 4])
        sys.stdout.flush()
        time.sleep(speed)
    sys.stdout.write("\n")
    sys.stdout.flush()


def print_assistant(text: str, animate: bool = True,
                    theme: Optional[Theme] = None) -> None:
    theme = theme or Theme()
    if not text:
        return
    print()
    print(theme.gradient("╭─ ✧ HELIX"))
    if animate:
        typewriter(text, theme)
    else:
        print(text)
    print(theme.paint(MUTED, "╰─"))


def print_tool_call(name: str, arguments: dict, theme: Optional[Theme] = None) -> None:
    import json

    theme = theme or Theme()
    pretty = json.dumps(arguments, ensure_ascii=False)
    if len(pretty) > 220:
        pretty = pretty[:217] + "..."
    print(theme.paint(CYAN, f"  ┌─ tool · {name}"))
    print(theme.paint(MUTED, f"  │ {pretty}"))


def print_tool_result(content: str, is_error: bool = False,
                      theme: Optional[Theme] = None, name: str = "") -> None:
    theme = theme or Theme()
    status = theme.paint(RED, "✗ failed") if is_error else theme.paint(GREEN, "✓ complete")
    label = f" · {name}" if name else ""
    print(f"  {theme.paint(MUTED, '└─')} {status}{label}")
    lines = str(content).rstrip().splitlines() or ["(no output)"]
    for line in lines[:30]:
        print(theme.paint(MUTED, f"     │ {line[:200]}"))
    if len(lines) > 30:
        print(theme.paint(MUTED, f"     │ … {len(lines) - 30} more line(s)"))


def confirm(question: str) -> bool:
    theme = Theme()
    try:
        answer = input(theme.paint(YELLOW, f"? {question} [y/N] "))
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def streaming_status(provider: str, model: str, theme: Optional[Theme] = None) -> None:
    """Print a one-line animated progress bar under the spinner during requests."""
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
