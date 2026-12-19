"""Run shell commands inside the workspace (opt-in, approval gated)."""

from __future__ import annotations

import subprocess
from pathlib import Path

MAX_OUTPUT = 20000


def run_command(workspace: Path, command: str, timeout: int = 60) -> str:
    """Run *command* through the shell in *workspace* and return its output."""
    timeout = max(1, min(int(timeout), 600))
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"command timed out after {timeout}s"
    except OSError as exc:
        return f"could not start command: {exc}"
    output = (proc.stdout or "") + (proc.stderr or "")
    if len(output) > MAX_OUTPUT:
        output = output[:MAX_OUTPUT] + (
            f"\n[truncated: {len(output) - MAX_OUTPUT} more characters]"
        )
    if proc.returncode != 0:
        return f"exit code {proc.returncode}\n{output}".rstrip()
    return output.rstrip() or "exit code 0, no output"
