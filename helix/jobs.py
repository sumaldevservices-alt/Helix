"""Persistent recurring agent jobs and their run history."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
INTERVAL_RE = re.compile(r"^(\d+)(s|m|h|d)$", re.IGNORECASE)
MAX_OUTPUT_CHARS = 100000
MAX_RETRIES = 10
MAX_RETRY_BACKOFF_SECONDS = 30 * 86400
MAX_JOB_TIMEOUT_SECONDS = 30 * 86400
JOB_EXPORT_FORMAT = "helix-job-schedules"
JOB_EXPORT_VERSION = 1
PROCESS_TERMINATE_GRACE_SECONDS = 5
PROCESS_KILL_WAIT_SECONDS = 5


class JobError(ValueError):
    """Raised for an invalid job request or persisted job state."""


def parse_interval(value: str) -> int:
    """Parse a positive interval such as 30s, 15m, 2h or 1d."""
    match = INTERVAL_RE.fullmatch((value or "").strip())
    if not match:
        raise JobError("interval must be a positive integer followed by s, m, h or d")
    amount = int(match.group(1))
    unit = match.group(2).lower()
    seconds = amount * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
    if seconds < 1:
        raise JobError("interval must be at least one second")
    return seconds


def parse_run_at(value: str) -> float:
    """Parse an ISO-8601 timestamp that includes an explicit timezone."""
    if not isinstance(value, str) or not value.strip():
        raise JobError("run time must be an ISO-8601 timestamp with a timezone")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        run_at = datetime.fromisoformat(text)
    except ValueError as exc:
        raise JobError("run time must be an ISO-8601 timestamp with a timezone") from exc
    if run_at.tzinfo is None or run_at.utcoffset() is None:
        raise JobError("run time must include a timezone, such as Z or +00:00")
    return run_at.timestamp()


def format_interval(seconds: int) -> str:
    for suffix, unit in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= unit and seconds % unit == 0:
            return f"{seconds // unit}{suffix}"
    return f"{seconds}s"


def validate_retry_settings(max_retries: int, backoff_seconds: int) -> Tuple[int, int]:
    try:
        max_retries = int(max_retries)
        backoff_seconds = int(backoff_seconds)
    except (TypeError, ValueError) as exc:
        raise JobError("retry count and backoff must be integers") from exc
    if not 0 <= max_retries <= MAX_RETRIES:
        raise JobError(f"retry count must be between 0 and {MAX_RETRIES}")
    if not 1 <= backoff_seconds <= MAX_RETRY_BACKOFF_SECONDS:
        raise JobError("retry backoff must be between 1 second and 30 days")
    return max_retries, backoff_seconds


def validate_job_timeout(timeout_seconds: Optional[int]) -> Optional[int]:
    if timeout_seconds is None:
        return None
    try:
        timeout_seconds = int(timeout_seconds)
    except (TypeError, ValueError) as exc:
        raise JobError("job timeout must be an integer number of seconds") from exc
    if not 1 <= timeout_seconds <= MAX_JOB_TIMEOUT_SECONDS:
        raise JobError("job timeout must be between 1 second and 30 days")
    return timeout_seconds


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        path.parent.chmod(0o700)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(path.parent),
            prefix=f".{path.name}.", delete=False,
        ) as temp_file:
            temporary = Path(temp_file.name)
            json.dump(payload, temp_file, indent=2, ensure_ascii=False)
            temp_file.write("\n")
        if os.name == "posix":
            temporary.chmod(0o600)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as state_file:
            payload = json.load(state_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise JobError(f"could not read job state {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise JobError(f"invalid job state in {path.name}")
    return payload


_LOCAL_LOCKS: Dict[str, Any] = {}
_LOCAL_LOCKS_GUARD = threading.Lock()


def _local_file_lock(path: Path):
    key = os.path.normcase(os.path.abspath(os.fspath(path)))
    with _LOCAL_LOCKS_GUARD:
        lock = _LOCAL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCAL_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _file_lock(path: Path, *, blocking: bool = True) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        path.parent.chmod(0o700)
    local_lock = _local_file_lock(path)
    if not local_lock.acquire(blocking=blocking):
        raise BlockingIOError(f"lock is already held: {path.name}")
    handle = None
    acquired = False
    try:
        handle = path.open("a+b")
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
            msvcrt.locking(handle.fileno(), mode, 1)
        else:
            import fcntl

            mode = fcntl.LOCK_EX
            if not blocking:
                mode |= fcntl.LOCK_NB
            fcntl.flock(handle.fileno(), mode)
        acquired = True
        yield
    finally:
        if handle is not None:
            if acquired:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
        local_lock.release()


def _valid_name(name: str) -> str:
    if not NAME_RE.fullmatch(name or ""):
        raise JobError("job name must be 1-64 characters: A-Z, a-z, 0-9, _ or -")
    return name


def _pid_is_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class JobStore:
    def __init__(self, home: Path):
        self.root = Path(home) / "jobs"
        self.definitions = self.root / "definitions"
        self.runs = self.root / "runs"
        self.lock_path = self.root / ".jobs.lock"
        self.scheduler_lock_path = self.root / ".scheduler.lock"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        with _file_lock(self.lock_path):
            yield

    @contextlib.contextmanager
    def scheduler_lock(self) -> Iterator[None]:
        lock = _file_lock(self.scheduler_lock_path, blocking=False)
        try:
            lock.__enter__()
        except OSError as exc:
            raise JobError("a Helix scheduler is already running") from exc
        try:
            yield
        finally:
            lock.__exit__(None, None, None)

    def _job_path(self, name: str) -> Path:
        return self.definitions / f"{_valid_name(name)}.json"

    def _run_directory(self, name: str) -> Path:
        return self.runs / _valid_name(name)

    def _run_path(self, name: str, run_id: str) -> Path:
        return self._run_directory(name) / f"{run_id}.json"

    def _output_path(self, name: str, run_id: str) -> Path:
        return self._run_directory(name) / f"{run_id}.output"

    def _cancel_path(self, name: str, run_id: str) -> Path:
        return self._run_directory(name) / f"{run_id}.cancel"

    def _read_job_unlocked(self, name: str) -> Dict[str, Any]:
        path = self._job_path(name)
        if not path.is_file():
            raise JobError(f"no scheduled job named {name!r}")
        job = _read_json(path)
        if job.get("name") != name:
            raise JobError(f"job state name does not match {name!r}")
        return job

    def _write_job_unlocked(self, job: Dict[str, Any]) -> None:
        _atomic_json(self._job_path(str(job["name"])), job)

    def add_job(
        self,
        name: str,
        prompt: str,
        every_seconds: int,
        workspace: Path,
        max_retries: int = 0,
        retry_backoff_seconds: int = 60,
        timeout_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        _valid_name(name)
        prompt = (prompt or "").strip()
        if not prompt:
            raise JobError("job prompt must not be empty")
        if int(every_seconds) < 1:
            raise JobError("interval must be at least one second")
        max_retries, retry_backoff_seconds = validate_retry_settings(
            max_retries, retry_backoff_seconds
        )
        timeout_seconds = validate_job_timeout(timeout_seconds)
        workspace = Path(workspace).expanduser().resolve()
        if not workspace.is_dir():
            raise JobError(f"workspace is not a directory: {workspace}")
        now = time.time()
        job = {
            "name": name,
            "prompt": prompt,
            "workspace": str(workspace),
            "every_seconds": int(every_seconds),
            "max_retries": max_retries,
            "retry_backoff_seconds": retry_backoff_seconds,
            "timeout_seconds": timeout_seconds,
            "one_time": False,
            "next_retry_at": None,
            "retry_attempt": None,
            "retry_of_run_id": None,
            "enabled": True,
            "created_at": _now_iso(),
            "next_run_at": now + int(every_seconds),
            "last_run_at": None,
            "last_status": None,
            "active_run_id": None,
            "active_pid": None,
            "active_started_at": None,
            "active_attempt": None,
        }
        with self._locked():
            path = self._job_path(name)
            if path.exists():
                raise JobError(f"job already exists: {name}")
            _atomic_json(path, job)
        return job

    def add_one_time_job(
        self, name: str, prompt: str, run_at: str, workspace: Path
    ) -> Dict[str, Any]:
        _valid_name(name)
        prompt = (prompt or "").strip()
        if not prompt:
            raise JobError("job prompt must not be empty")
        run_at_seconds = parse_run_at(run_at)
        workspace = Path(workspace).expanduser().resolve()
        if not workspace.is_dir():
            raise JobError(f"workspace is not a directory: {workspace}")
        job = {
            "name": name,
            "prompt": prompt,
            "workspace": str(workspace),
            "every_seconds": None,
            "max_retries": 0,
            "retry_backoff_seconds": 60,
            "timeout_seconds": None,
            "one_time": True,
            "one_time_at": run_at.strip(),
            "next_retry_at": None,
            "retry_attempt": None,
            "retry_of_run_id": None,
            "enabled": True,
            "created_at": _now_iso(),
            "next_run_at": run_at_seconds,
            "last_run_at": None,
            "last_status": None,
            "active_run_id": None,
            "active_pid": None,
            "active_started_at": None,
            "active_attempt": None,
        }
        with self._locked():
            path = self._job_path(name)
            if path.exists():
                raise JobError(f"job already exists: {name}")
            _atomic_json(path, job)
        return job

    def edit_job(
        self,
        name: str,
        *,
        prompt: Optional[str] = None,
        every_seconds: Optional[int] = None,
        workspace: Optional[Path] = None,
        max_retries: Optional[int] = None,
        retry_backoff_seconds: Optional[int] = None,
        timeout_seconds: Optional[int] = None,
        paused: bool = False,
    ) -> Dict[str, Any]:
        _valid_name(name)
        if prompt is not None:
            if not isinstance(prompt, str) or not prompt.strip():
                raise JobError("job prompt must not be empty")
            prompt = prompt.strip()
        if every_seconds is not None:
            try:
                every_seconds = int(every_seconds)
            except (TypeError, ValueError) as exc:
                raise JobError("interval must be an integer number of seconds") from exc
            if every_seconds < 1:
                raise JobError("interval must be at least one second")
        if workspace is not None:
            try:
                workspace = Path(workspace).expanduser().resolve()
            except (OSError, RuntimeError, ValueError) as exc:
                raise JobError(f"invalid workspace path: {exc}") from exc
            if not workspace.is_dir():
                raise JobError(f"workspace is not a directory: {workspace}")

        with self._locked():
            job = self._read_job_unlocked(name)
            if job.get("active_run_id"):
                raise JobError(f"cannot edit job {name!r} while it is running")
            if job.get("one_time") and every_seconds is not None:
                raise JobError("cannot change a one-time schedule with --every")

            retries, backoff = validate_retry_settings(
                job.get("max_retries", 0)
                if max_retries is None
                else max_retries,
                job.get("retry_backoff_seconds", 60)
                if retry_backoff_seconds is None
                else retry_backoff_seconds,
            )
            current_timeout = validate_job_timeout(job.get("timeout_seconds"))
            new_timeout = (
                validate_job_timeout(timeout_seconds)
                if timeout_seconds is not None
                else current_timeout
            )

            if prompt is not None:
                job["prompt"] = prompt
            if workspace is not None:
                job["workspace"] = str(workspace)
            if every_seconds is not None:
                job["every_seconds"] = every_seconds
                job["next_run_at"] = time.time() + every_seconds
            job["max_retries"] = retries
            job["retry_backoff_seconds"] = backoff
            job["timeout_seconds"] = new_timeout
            if paused:
                job["enabled"] = False
            job["updated_at"] = _now_iso()
            self._write_job_unlocked(job)
            return job

    def get_job(self, name: str) -> Dict[str, Any]:
        with self._locked():
            return self._read_job_unlocked(name)

    def list_jobs(self) -> List[Dict[str, Any]]:
        self.recover_stale_runs()
        with self._locked():
            if not self.definitions.is_dir():
                return []
            jobs = []
            for path in sorted(self.definitions.glob("*.json")):
                job = _read_json(path)
                if job.get("name") == path.stem:
                    jobs.append(job)
            return sorted(jobs, key=lambda job: job["name"].lower())

    def export_definitions(self) -> Dict[str, Any]:
        jobs = self.list_jobs()
        return {
            "format": JOB_EXPORT_FORMAT,
            "version": JOB_EXPORT_VERSION,
            "jobs": [
                {
                    "name": job["name"],
                    "prompt": job["prompt"],
                    "workspace": job["workspace"],
                    "one_time": bool(job.get("one_time", False)),
                    "every": (
                        None
                        if job.get("one_time")
                        else format_interval(int(job["every_seconds"]))
                    ),
                    "at": (
                        job.get("one_time_at")
                        or datetime.fromtimestamp(
                            float(job["next_run_at"]), timezone.utc
                        ).isoformat(timespec="seconds")
                        if job.get("one_time")
                        else None
                    ),
                    "max_retries": int(job.get("max_retries", 0)),
                    "retry_backoff": format_interval(
                        int(job.get("retry_backoff_seconds", 60))
                    ),
                    "timeout": (
                        format_interval(int(job["timeout_seconds"]))
                        if job.get("timeout_seconds") is not None
                        else None
                    ),
                    "enabled": bool(job.get("enabled", True)),
                }
                for job in jobs
            ],
        }

    def import_definitions(self, payload: Any) -> List[Dict[str, Any]]:
        if (
            not isinstance(payload, dict)
            or payload.get("format") != JOB_EXPORT_FORMAT
            or type(payload.get("version")) is not int
            or payload.get("version") != JOB_EXPORT_VERSION
        ):
            raise JobError("unsupported job schedule export format or version")
        definitions = payload.get("jobs")
        if not isinstance(definitions, list):
            raise JobError("job schedule export must contain a jobs list")

        prepared = []
        seen = set()
        for index, definition in enumerate(definitions, 1):
            if not isinstance(definition, dict):
                raise JobError(f"job {index} in export must be an object")
            name = definition.get("name")
            if not isinstance(name, str):
                raise JobError(f"job {index} in export must have a string name")
            _valid_name(name)
            if name in seen:
                raise JobError(f"duplicate job name in export: {name}")
            seen.add(name)

            prompt = definition.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise JobError(f"job {name!r} must have a non-empty prompt")
            every = definition.get("every")
            if not isinstance(every, str):
                raise JobError(f"job {name!r} must have an interval string")
            every_seconds = parse_interval(every)

            workspace_value = definition.get("workspace")
            if not isinstance(workspace_value, str) or not workspace_value.strip():
                raise JobError(f"job {name!r} must have a workspace path")
            try:
                workspace = Path(workspace_value).expanduser().resolve()
                workspace_is_dir = workspace.is_dir()
            except (OSError, RuntimeError, ValueError) as exc:
                raise JobError(f"invalid workspace path for job {name!r}: {exc}") from exc
            if not workspace_is_dir:
                raise JobError(f"workspace for job {name!r} is not a directory: {workspace}")

            max_retries = definition.get("max_retries", 0)
            if type(max_retries) is not int:
                raise JobError(f"max_retries for job {name!r} must be an integer")
            backoff = definition.get("retry_backoff", "1m")
            if not isinstance(backoff, str):
                raise JobError(f"retry_backoff for job {name!r} must be an interval string")
            max_retries, retry_backoff_seconds = validate_retry_settings(
                max_retries, parse_interval(backoff)
            )

            timeout = definition.get("timeout")
            if timeout is not None and not isinstance(timeout, str):
                raise JobError(f"timeout for job {name!r} must be an interval string or null")
            timeout_seconds = (
                validate_job_timeout(parse_interval(timeout)) if timeout is not None else None
            )
            enabled = definition.get("enabled", True)
            if not isinstance(enabled, bool):
                raise JobError(f"enabled for job {name!r} must be a boolean")

            prepared.append(
                {
                    "name": name,
                    "prompt": prompt.strip(),
                    "workspace": str(workspace),
                    "every_seconds": every_seconds,
                    "max_retries": max_retries,
                    "retry_backoff_seconds": retry_backoff_seconds,
                    "timeout_seconds": timeout_seconds,
                    "enabled": enabled,
                }
            )

        now = time.time()
        try:
            imported = [
                {
                    **definition,
                    "next_retry_at": None,
                    "retry_attempt": None,
                    "retry_of_run_id": None,
                    "created_at": _now_iso(),
                    "next_run_at": now + definition["every_seconds"],
                    "last_run_at": None,
                    "last_status": None,
                    "active_run_id": None,
                    "active_pid": None,
                    "active_started_at": None,
                    "active_attempt": None,
                }
                for definition in prepared
            ]
        except OverflowError as exc:
            raise JobError("job interval is too large to schedule") from exc
        with self._locked():
            conflicts = [
                job["name"] for job in imported if self._job_path(job["name"]).exists()
            ]
            if conflicts:
                names = ", ".join(conflicts)
                raise JobError(f"jobs already exist and were not changed: {names}")
            written = []
            try:
                for job in imported:
                    path = self._job_path(job["name"])
                    _atomic_json(path, job)
                    written.append(path)
            except BaseException:
                for path in written:
                    with contextlib.suppress(OSError):
                        path.unlink()
                raise
        return imported

    def set_enabled(self, name: str, enabled: bool) -> Dict[str, Any]:
        with self._locked():
            job = self._read_job_unlocked(name)
            if enabled and job.get("one_time") and job.get("last_run_at") is not None:
                raise JobError(f"one-time job {name!r} has already run")
            job["enabled"] = bool(enabled)
            job["updated_at"] = _now_iso()
            self._write_job_unlocked(job)
            return job

    def remove_job(self, name: str) -> None:
        with self._locked():
            job = self._read_job_unlocked(name)
            active_run_id = job.get("active_run_id")
            if active_run_id:
                cancel_path = self._cancel_path(name, str(active_run_id))
                cancel_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                cancel_path.write_text("cancel requested\n", encoding="utf-8")
            self._job_path(name).unlink()

    def request_cancel(self, name: str) -> str:
        with self._locked():
            job = self._read_job_unlocked(name)
            run_id = job.get("active_run_id")
            if not run_id:
                raise JobError(f"job {name!r} is not running")
            cancel_path = self._cancel_path(name, str(run_id))
            cancel_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            cancel_path.write_text("cancel requested\n", encoding="utf-8")
            return str(run_id)

    def _claim_run(self, name: str, *, force: bool) -> Optional[Dict[str, Any]]:
        with self._locked():
            job = self._read_job_unlocked(name)
            if job.get("active_run_id"):
                raise JobError(f"job {name!r} is already running")
            if job.get("one_time") and job.get("last_run_at") is not None:
                if force:
                    raise JobError(f"one-time job {name!r} has already run")
                return None
            now = time.time()
            if not force and not job.get("enabled"):
                return None

            retry_at = job.get("next_retry_at")
            is_retry = retry_at is not None
            if not force:
                due_at = float(retry_at) if is_retry else float(job.get("next_run_at", 0))
                if due_at > now:
                    return None

            run_id = uuid.uuid4().hex
            started_at = _now_iso()
            if is_retry:
                attempt = int(job.get("retry_attempt") or 2)
                retry_of = job.get("retry_of_run_id")
                job["next_retry_at"] = None
                job["retry_attempt"] = None
                job["retry_of_run_id"] = None
            else:
                attempt = 1
                retry_of = None
                if not job.get("one_time"):
                    job["next_run_at"] = now + int(job["every_seconds"])

            run = {
                "job": name,
                "run_id": run_id,
                "started_at": started_at,
                "finished_at": None,
                "status": "running",
                "output": "",
                "pid": None,
                "attempt": attempt,
                "retry_of": retry_of,
            }
            _atomic_json(self._run_path(name, run_id), run)
            job["active_run_id"] = run_id
            job["active_pid"] = None
            job["active_started_at"] = started_at
            job["active_attempt"] = attempt
            job["last_run_at"] = started_at
            job["last_status"] = "running"
            self._write_job_unlocked(job)
            return {"job": job, "run_id": run_id, "started_at": started_at}

    def set_active_pid(self, name: str, run_id: str, pid: int) -> None:
        with self._locked():
            run_path = self._run_path(name, run_id)
            run = _read_json(run_path)
            run["pid"] = int(pid)
            _atomic_json(run_path, run)
            try:
                job = self._read_job_unlocked(name)
            except JobError:
                return
            if job.get("active_run_id") == run_id:
                job["active_pid"] = int(pid)
                self._write_job_unlocked(job)

    def cancel_requested(self, name: str, run_id: str) -> bool:
        return self._cancel_path(name, run_id).exists()

    def finish_run(
        self, name: str, run_id: str, status: str, output: str
    ) -> Dict[str, Any]:
        output = output or ""
        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS] + "\n[output truncated]"
        with self._locked():
            run_path = self._run_path(name, run_id)
            run = _read_json(run_path)
            run.update({"finished_at": _now_iso(), "status": status, "output": output})
            _atomic_json(run_path, run)
            try:
                job = self._read_job_unlocked(name)
            except JobError:
                job = None
            if job is not None and job.get("active_run_id") == run_id:
                attempt = int(run.get("attempt") or 1)
                max_retries, backoff_seconds = validate_retry_settings(
                    job.get("max_retries", 0), job.get("retry_backoff_seconds", 60)
                )
                job["active_run_id"] = None
                job["active_pid"] = None
                job["active_started_at"] = None
                job["active_attempt"] = None
                job["last_status"] = status
                if job.get("one_time"):
                    job["enabled"] = False
                    job["next_retry_at"] = None
                    job["retry_attempt"] = None
                    job["retry_of_run_id"] = None
                elif status == "failed" and attempt <= max_retries:
                    job["next_retry_at"] = time.time() + backoff_seconds
                    job["retry_attempt"] = attempt + 1
                    job["retry_of_run_id"] = run_id
                else:
                    job["next_retry_at"] = None
                    job["retry_attempt"] = None
                    job["retry_of_run_id"] = None
                self._write_job_unlocked(job)
            for path in (self._output_path(name, run_id), self._cancel_path(name, run_id)):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            return run

    def history(self, name: str) -> List[Dict[str, Any]]:
        _valid_name(name)
        self.recover_stale_runs()
        folder = self._run_directory(name)
        if not folder.is_dir():
            return []
        rows = []
        for path in folder.glob("*.json"):
            try:
                run = _read_json(path)
            except JobError:
                continue
            if run.get("job") == name:
                rows.append(run)
        return sorted(rows, key=lambda run: run.get("started_at", ""), reverse=True)

    def recover_stale_runs(self) -> None:
        """Finalize abandoned run records after a scheduler or host restart."""
        if not self.runs.is_dir():
            return
        now = time.time()
        with self._locked():
            for path in self.runs.glob("*/*.json"):
                try:
                    run = _read_json(path)
                except JobError:
                    continue
                if run.get("status") != "running":
                    continue
                pid = run.get("pid")
                try:
                    started = datetime.fromisoformat(run["started_at"]).timestamp()
                except (KeyError, TypeError, ValueError):
                    started = 0
                if pid and _pid_is_alive(pid):
                    continue
                if not pid and now - started < 30:
                    continue
                name = str(run.get("job") or path.parent.name)
                output_path = self._output_path(name, str(run.get("run_id") or path.stem))
                output = ""
                try:
                    output = output_path.read_bytes().decode("utf-8", "replace")
                except OSError:
                    pass
                output = _assistant_output(output) or "Scheduler stopped while the job was running."
                run.update(
                    {
                        "finished_at": _now_iso(),
                        "status": "interrupted",
                        "output": output[:MAX_OUTPUT_CHARS] + (
                            "\n[output truncated]" if len(output) > MAX_OUTPUT_CHARS else ""
                        ),
                    }
                )
                _atomic_json(path, run)
                try:
                    job = self._read_job_unlocked(name)
                except JobError:
                    job = None
                if job is not None and job.get("active_run_id") == run.get("run_id"):
                    job["active_run_id"] = None
                    job["active_pid"] = None
                    job["active_started_at"] = None
                    job["active_attempt"] = None
                    job["last_status"] = "interrupted"
                    if job.get("one_time"):
                        job["enabled"] = False
                    job["next_retry_at"] = None
                    job["retry_attempt"] = None
                    job["retry_of_run_id"] = None
                    self._write_job_unlocked(job)
                try:
                    output_path.unlink()
                except FileNotFoundError:
                    pass
                try:
                    self._cancel_path(name, str(run.get("run_id") or path.stem)).unlink()
                except FileNotFoundError:
                    pass

            for job_path in self.definitions.glob("*.json"):
                try:
                    job = _read_json(job_path)
                except JobError:
                    continue
                run_id = job.get("active_run_id")
                if not run_id:
                    continue
                try:
                    run = _read_json(self._run_path(str(job.get("name") or job_path.stem), str(run_id)))
                except JobError:
                    continue
                if run.get("status") == "running":
                    continue
                attempt = int(run.get("attempt") or 1)
                try:
                    max_retries, backoff_seconds = validate_retry_settings(
                        job.get("max_retries", 0), job.get("retry_backoff_seconds", 60)
                    )
                except JobError:
                    max_retries, backoff_seconds = 0, 60
                job["active_run_id"] = None
                job["active_pid"] = None
                job["active_started_at"] = None
                job["active_attempt"] = None
                job["last_status"] = run.get("status")
                if job.get("one_time"):
                    job["enabled"] = False
                    job["next_retry_at"] = None
                    job["retry_attempt"] = None
                    job["retry_of_run_id"] = None
                elif run.get("status") == "failed" and attempt <= max_retries:
                    job["next_retry_at"] = now + backoff_seconds
                    job["retry_attempt"] = attempt + 1
                    job["retry_of_run_id"] = str(run_id)
                else:
                    job["next_retry_at"] = None
                    job["retry_attempt"] = None
                    job["retry_of_run_id"] = None
                self._write_job_unlocked(job)


class JobRunner:
    """Run one scheduled prompt through the normal configured Helix CLI."""

    def __init__(self, store: JobStore):
        self.store = store

    def run_now(self, name: str) -> Dict[str, Any]:
        result = self._run(name, force=True)
        if result is None:
            raise JobError(f"could not start job {name!r}")
        return result

    def run_due(self, name: str) -> Optional[Dict[str, Any]]:
        return self._run(name, force=False)

    def _run(self, name: str, *, force: bool) -> Optional[Dict[str, Any]]:
        claim = self.store._claim_run(name, force=force)
        if claim is None:
            return None
        job = claim["job"]
        run_id = claim["run_id"]
        log_path = self.store._output_path(name, run_id)
        process = None
        try:
            timeout_seconds = validate_job_timeout(job.get("timeout_seconds"))
            env = os.environ.copy()
            module_root = str(Path(__file__).resolve().parent.parent)
            existing_path = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = os.pathsep.join(
                part for part in (module_root, existing_path) if part
            )
            command = [
                sys.executable,
                "-m",
                "helix",
                "ask",
                "--json",
                "--workspace",
                str(job["workspace"]),
                "--",
                str(job["prompt"]),
            ]
            creationflags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                if os.name == "nt"
                else 0
            )
            timed_out = False
            with log_path.open("wb") as output_file:
                process = subprocess.Popen(
                    command,
                    cwd=str(job["workspace"]),
                    env=env,
                    stdout=output_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=(os.name == "posix"),
                    creationflags=creationflags,
                )
                started_at = time.monotonic()
                self.store.set_active_pid(name, run_id, process.pid)
                while process.poll() is None:
                    if self.store.cancel_requested(name, run_id):
                        self._terminate(process)
                        break
                    if (
                        timeout_seconds is not None
                        and time.monotonic() - started_at >= timeout_seconds
                    ):
                        timed_out = True
                        self._terminate(process)
                        break
                    time.sleep(0.2)
                return_code = process.wait()
            raw_output = log_path.read_bytes().decode("utf-8", "replace")
            if timed_out:
                status = "timed_out"
                output = _assistant_output(raw_output) or raw_output.strip()
                timeout_message = (
                    f"Job timed out after {format_interval(timeout_seconds)}."
                )
                output = f"{output}\n{timeout_message}" if output else timeout_message
            elif self.store.cancel_requested(name, run_id):
                status = "cancelled"
                output = _assistant_output(raw_output)
                output = (output + "\n" if output else "") + "Job cancelled by request."
            else:
                status, output = _classify_output(raw_output, return_code)
        except KeyboardInterrupt:
            if process is not None and process.poll() is None:
                self._terminate(process)
            raw_output = _read_output(log_path)
            output = _assistant_output(raw_output) or "Job interrupted before completion."
            self.store.finish_run(name, run_id, "interrupted", output)
            raise
        except Exception as exc:
            if process is not None and process.poll() is None:
                self._terminate(process)
            raw_output = _read_output(log_path)
            status, output = "failed", f"Could not run job: {exc}\n{raw_output}".strip()
        return self.store.finish_run(name, run_id, status, output)

    @staticmethod
    def _process_group_exists(process_group_id: int) -> bool:
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    process.terminate()
                except OSError:
                    pass

            deadline = time.monotonic() + PROCESS_TERMINATE_GRACE_SECONDS
            while time.monotonic() < deadline:
                process.poll()
                if not JobRunner._process_group_exists(process.pid):
                    break
                time.sleep(0.05)
            if JobRunner._process_group_exists(process.pid):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    try:
                        process.kill()
                    except OSError:
                        pass
        else:
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=PROCESS_KILL_WAIT_SECONDS,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.terminate()
                except OSError:
                    pass

        try:
            process.wait(timeout=PROCESS_KILL_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=PROCESS_KILL_WAIT_SECONDS)
            except subprocess.TimeoutExpired:
                pass


def _read_output(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8", "replace")
    except OSError:
        return ""


def _assistant_output(raw_output: str) -> str:
    try:
        payload = json.loads(raw_output)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    assistant_output = ""
    for message in payload.get("messages") or []:
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and message.get("content")
        ):
            assistant_output = str(message["content"])
    return assistant_output


def _classify_output(raw_output: str, return_code: int) -> Tuple[str, str]:
    try:
        payload = json.loads(raw_output)
    except json.JSONDecodeError:
        return "failed", raw_output.strip() or f"Agent exited with status {return_code}."
    if not isinstance(payload, dict):
        return "failed", raw_output.strip() or "Agent returned invalid output."

    messages = payload.get("messages") or []
    tool_failed = False
    assistant_output = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant" and message.get("content"):
            assistant_output = str(message["content"])
        for result in message.get("tool_results") or []:
            if not isinstance(result, dict):
                continue
            if result.get("is_error"):
                tool_failed = True
            if result.get("name") == "run_command":
                content = str(result.get("content") or "")
                if content.startswith(("command timed out", "could not start command")):
                    tool_failed = True
                elif content.startswith("exit code "):
                    try:
                        if int(content.split(None, 2)[2].split(",", 1)[0]) != 0:
                            tool_failed = True
                    except (IndexError, ValueError):
                        tool_failed = True
    if return_code != 0 or not payload.get("ok", False) or tool_failed:
        return "failed", assistant_output or raw_output.strip() or "Agent run failed."
    return "succeeded", assistant_output or "Agent completed without a final text response."


def _report_scheduler_result(future: Future, name: str) -> None:
    if future.cancelled():
        return
    try:
        run = future.result()
    except JobError:
        return
    except Exception as exc:
        print(f"scheduler worker for {name} failed: {exc}", file=sys.stderr, flush=True)
        return
    if run is not None:
        print(f"[{run['finished_at']}] {run['job']}: {run['status']}", flush=True)


def _cancel_active_workers(store: JobStore, active: Dict[Future, str]) -> None:
    pending = set(active)
    while pending:
        for future in tuple(pending):
            if future.done() or future.cancel():
                pending.discard(future)
                continue
            try:
                store.request_cancel(active[future])
            except JobError:
                # The worker may not have claimed the run yet, or removal may
                # already have requested cancellation. Check again as it starts.
                pass
        if pending:
            completed, _ = wait(
                pending, timeout=0.1, return_when=FIRST_COMPLETED
            )
            pending.difference_update(completed)


def run_scheduler(
    store: JobStore, poll_interval: float = 2.0, workers: int = 4
) -> None:
    if not 0.1 <= float(poll_interval) <= 60:
        raise JobError("scheduler poll interval must be between 0.1 and 60 seconds")
    try:
        workers = int(workers)
    except (TypeError, ValueError) as exc:
        raise JobError("scheduler worker limit must be an integer between 1 and 32") from exc
    if not 1 <= workers <= 32:
        raise JobError("scheduler worker limit must be between 1 and 32")

    store.recover_stale_runs()
    runner = JobRunner(store)
    with store.scheduler_lock():
        print(
            f"Helix scheduler running (polling every {poll_interval:g}s, "
            f"up to {workers} workers). Press Ctrl-C to stop.",
            flush=True,
        )
        executor = ThreadPoolExecutor(max_workers=workers)
        active: Dict[Future, str] = {}
        try:
            while True:
                completed = {future for future in active if future.done()}
                for future in completed:
                    name = active.pop(future)
                    _report_scheduler_result(future, name)

                now = time.time()
                slots = workers - len(active)
                active_names = set(active.values())
                if slots:
                    for job in store.list_jobs():
                        if slots <= 0:
                            break
                        name = str(job["name"])
                        if (
                            name in active_names
                            or not job.get("enabled")
                            or job.get("active_run_id")
                        ):
                            continue
                        retry_at = job.get("next_retry_at")
                        due_at = float(
                            retry_at if retry_at is not None else job.get("next_run_at", 0)
                        )
                        if due_at > now:
                            continue
                        active[executor.submit(runner.run_due, name)] = name
                        active_names.add(name)
                        slots -= 1

                if active:
                    completed, _ = wait(
                        tuple(active),
                        timeout=float(poll_interval),
                        return_when=FIRST_COMPLETED,
                    )
                    for future in completed:
                        name = active.pop(future)
                        _report_scheduler_result(future, name)
                else:
                    time.sleep(float(poll_interval))
        except KeyboardInterrupt:
            _cancel_active_workers(store, active)
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
