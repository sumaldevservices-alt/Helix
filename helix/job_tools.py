"""Add ``schedule_job`` and ``list_jobs`` tools so the agent can manage its own jobs.

Hermes parity: cronjob_manage is a deferred tool; Helix keeps it simple and
always-registered (read-only listing) with creation gated behind approval.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from helix.jobs import JobError, JobStore, validate_job_timeout
from helix.tools import Tool, ToolRegistry, fs

MAX_AGENT_JOBS = 20


def register_job_tools(registry: ToolRegistry, store: JobStore) -> None:
    """Add job-management tools to *registry*."""

    def schedule_job(
        name: str,
        prompt: str,
        every_seconds: int = 3600,
        max_retries: int = 0,
        timeout_seconds: int = 0,
    ) -> str:
        """Create a recurring agent job. ``every_seconds`` must be >= 60."""
        try:
            if int(every_seconds) < 60:
                raise JobError("every_seconds must be at least 60")
            timeout = int(timeout_seconds) if int(timeout_seconds) > 0 else None
            validate_job_timeout(timeout)
            job = store.add_job(
                name,
                prompt,
                int(every_seconds),
                workspace=Path.cwd(),
                max_retries=int(max_retries),
                timeout_seconds=timeout,
            )
        except JobError as exc:
            raise fs.ToolError(str(exc))
        except (TypeError, ValueError) as exc:
            raise fs.ToolError(f"bad number: {exc}")
        return (
            f"scheduled job {job['name']}: prompt={job['prompt']!r} "
            f"every={job['every_seconds']}s next_run_at={job['next_run_at']}"
        )

    def list_jobs() -> str:
        """List scheduled jobs with their next run time and last status."""
        try:
            jobs: List[Dict[str, Any]] = store.list_jobs()
        except JobError as exc:
            raise fs.ToolError(str(exc))
        if not jobs:
            return "no scheduled jobs"
        lines = []
        for job in jobs[:MAX_AGENT_JOBS]:
            lines.append(
                f"- {job.get('name')}: every {job.get('every_seconds')}s, "
                f"enabled={job.get('enabled')}, "
                f"last_status={job.get('last_status')}, "
                f"next_run_at={job.get('next_run_at')}"
            )
        return "\n".join(lines)

    registry.register(
        Tool(
            name="schedule_job",
            description=(
                "Create a recurring agent job that runs a prompt on an interval "
                "(minimum 60 seconds). Requires user approval."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Unique job name"},
                    "prompt": {"type": "string", "description": "Prompt to run"},
                    "every_seconds": {
                        "type": "integer",
                        "description": "Interval in seconds (>= 60)",
                    },
                    "max_retries": {
                        "type": "integer",
                        "description": "Retries on failure (default 0)",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Kill the run after this many seconds (0 = none)",
                    },
                },
                "required": ["name", "prompt"],
            },
            handler=schedule_job,
            needs_approval=True,
        )
    )
    registry.register(
        Tool(
            name="list_jobs",
            description="List the scheduled agent jobs and their status.",
            parameters={"type": "object", "properties": {}},
            handler=list_jobs,
        )
    )
