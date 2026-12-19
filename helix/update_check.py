"""Check GitHub for a newer Helix commit/version (non-blocking, cached, offline-safe).

The check is intentionally small and dependency-free:

* It compares the local git checkout (if there is one) with the tip of the
  configured branch on GitHub using the compare API, so it can say how many
  commits behind you are.
* Without git (archive/pip install) it compares ``__version__`` against the
  copy on the default branch.
* Results are cached in ``~/.helix/update-check.json`` for six hours (ten
  minutes for failures) so startup never waits on the network every time.
* Set ``HELIX_UPDATE_CHECK=0`` to disable it entirely.

Nothing is ever raised to callers: any network or parsing problem simply
returns an "unavailable" result.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from helix import __version__

GITHUB_REPO = os.getenv("HELIX_UPDATE_REPO", "sumaldevservices-alt/Helix")
CACHE_TTL = 6 * 3600
FAILURE_TTL = 10 * 60
DEFAULT_TIMEOUT = 2.5

_result: Optional[Dict[str, Any]] = None
_done = threading.Event()
_started = False
_lock = threading.Lock()


def repo_root() -> Path:
    """Directory that contains the running ``helix`` package."""
    return Path(__file__).resolve().parent.parent


def update_cache_path(home: Optional[Path] = None) -> Path:
    if home is not None:
        return Path(home) / "update-check.json"
    from helix.config import helix_home

    return helix_home() / "update-check.json"


def _git(root: Path, *arguments: str) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            timeout=4,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def local_commit(root: Optional[Path] = None) -> str:
    """Short commit hash of the checkout, or ``""`` when it is not a git repo."""
    root = Path(root) if root is not None else repo_root()
    if not (root / ".git").exists():
        return ""
    sha = _git(root, "rev-parse", "--short=7", "HEAD")
    return sha or ""


def _full_commit(root: Path) -> str:
    if not (root / ".git").exists():
        return ""
    return _git(root, "rev-parse", "HEAD") or ""


def _branch(root: Path, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    env = os.getenv("HELIX_BRANCH")
    if env:
        return env
    current = _git(root, "rev-parse", "--abbrev-ref", "HEAD") if (root / ".git").exists() else ""
    return current if current and current != "HEAD" else "main"


def _fetch_json(url: str, timeout: float) -> Dict[str, Any]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": f"Helix/{__version__}"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def _fetch_text(url: str, timeout: float) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": f"Helix/{__version__}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _version_tuple(text: str) -> Tuple[int, ...]:
    parts = re.findall(r"\d+", text or "")
    return tuple(int(part) for part in parts[:3]) if parts else ()


def _read_cache(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_cache(path: Path, identity: list, result: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        payload = {"identity": identity, "result": result}
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(tmp, path)
    except OSError:
        pass


def clear_cache(home: Optional[Path] = None) -> None:
    try:
        update_cache_path(home).unlink()
    except OSError:
        pass


def _base_result() -> Dict[str, Any]:
    return {
        "supported": True,
        "available": False,
        "behind": None,
        "current": "",
        "latest": "",
        "current_version": __version__,
        "latest_version": "",
        "url": f"https://github.com/{GITHUB_REPO}",
        "checked_at": 0,
        "reason": None,
    }


def check_for_update(
    force: bool = False,
    root: Optional[Path] = None,
    home: Optional[Path] = None,
    branch: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Return update status for this install. Never raises."""
    result = _base_result()
    root = Path(root) if root is not None else repo_root()
    branch_name = _branch(root, branch)
    result["current"] = local_commit(root)

    if str(os.getenv("HELIX_UPDATE_CHECK", "")).strip().lower() in ("0", "false", "no", "off"):
        result["reason"] = "disabled"
        return result

    cache_path = update_cache_path(home)
    identity = [str(root), branch_name, result["current"] or "", __version__]
    now = int(time.time())
    if not force:
        cached = _read_cache(cache_path)
        if cached and cached.get("identity") == identity and isinstance(cached.get("result"), dict):
            saved = cached["result"]
            age = now - int(saved.get("checked_at") or 0)
            ttl = FAILURE_TTL if saved.get("reason") else CACHE_TTL
            if 0 <= age < ttl:
                return saved

    result["checked_at"] = now
    api = os.getenv("HELIX_UPDATE_API", "https://api.github.com").rstrip("/")
    sha = _full_commit(root)
    try:
        if sha:
            try:
                payload = _fetch_json(
                    f"{api}/repos/{GITHUB_REPO}/compare/{sha}...{branch_name}", timeout
                )
                behind = payload.get("ahead_by")
                if isinstance(behind, int) and not isinstance(behind, bool):
                    commits = payload.get("commits") or []
                    latest = ""
                    if commits and isinstance(commits[-1], dict):
                        latest = str(commits[-1].get("sha") or "")
                    result.update(
                        behind=behind,
                        latest=latest,
                        available=behind > 0,
                    )
                else:
                    # API answered but without a count (rate limit, renamed ref, ...)
                    raise ValueError("no ahead_by")
            except Exception:
                tip = _fetch_json(f"{api}/repos/{GITHUB_REPO}/commits/{branch_name}", timeout)
                latest = str(tip.get("sha") or "")
                result.update(
                    latest=latest,
                    available=bool(latest) and not latest.startswith(sha),
                )
        else:
            text = _fetch_text(
                f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch_name}/helix/__init__.py",
                timeout,
            )
            match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
            remote_version = match.group(1) if match else ""
            result.update(
                latest_version=remote_version,
                available=bool(remote_version)
                and _version_tuple(remote_version) > _version_tuple(__version__),
            )
    except Exception as exc:  # offline, rate limited, DNS failure, ...
        result["reason"] = "unavailable"
        result["error"] = type(exc).__name__
        _write_cache(cache_path, identity, result)
        return result

    _write_cache(cache_path, identity, result)
    return result


def _run() -> None:
    global _result
    try:
        _result = check_for_update()
    except Exception:
        _result = None
    finally:
        _done.set()


def prefetch() -> None:
    """Start the check in a daemon thread so startup renders immediately."""
    global _started
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_run, name="helix-update-check", daemon=True).start()


def current_result() -> Optional[Dict[str, Any]]:
    """Return the prefetched result without starting a check or waiting."""
    return _result


def get_result(timeout: float = 0.6) -> Optional[Dict[str, Any]]:
    """Return the prefetched result, waiting at most *timeout* seconds for it."""
    prefetch()
    _done.wait(timeout)
    return _result


def reset() -> None:
    """Clear prefetch state (tests)."""
    global _result, _started
    with _lock:
        _result = None
        _started = False
        _done.clear()


def notice_text(update: Optional[Dict[str, Any]]) -> str:
    """Human line for the welcome panel / web UI, or ``""`` when up to date."""
    if not update or not update.get("available"):
        return ""
    behind = update.get("behind")
    if isinstance(behind, int) and not isinstance(behind, bool):
        unit = "commit" if behind == 1 else "commits"
        return f"⚠ {behind} {unit} behind — run helix update"
    return "⚠ update available — run helix update"
