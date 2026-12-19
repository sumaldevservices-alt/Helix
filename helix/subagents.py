"""Sub-agents: delegate a focused task to an isolated worker loop.

A sub-agent gets a fresh conversation, its own toolbox (without ``delegate_task``
so it can never recurse) and the same workspace. Only its final report comes back
to the main agent, keeping the parent's context small.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from helix.agent import Agent, AgentConfig
from helix.memory import Memory
from helix.skills import discover
from helix.tools import Tool, ToolRegistry

DELEGATE_SYSTEM = (
    "You are a focused Helix sub-agent. Complete the delegated task using the tools "
    "available in the workspace. Work step by step, verify results, and do not ask "
    "questions. Finish with a concise report: what you found or changed, exact file "
    "paths, commands that mattered, and any errors or open points."
)

MAX_SUBAGENT_STEPS = 20
MAX_PARALLEL_SUBAGENTS = 4


def run_subagent(
    provider,
    workspace: Path,
    task: str,
    context: str = "",
    max_steps: int = 8,
    max_tokens: int = 2048,
    allow_shell: bool = False,
) -> str:
    """Run one isolated sub-agent turn and return its final text report."""
    task = (task or "").strip()
    if not task:
        return "[subagent error] task must not be empty"
    steps = max(1, min(int(max_steps or 8), MAX_SUBAGENT_STEPS))
    home = Path(os.path.expanduser(os.getenv("HELIX_HOME") or "~/.helix"))
    profile = (os.getenv("HELIX_PROFILE") or "").strip()
    if profile and profile != "default":
        home = home / "profiles" / profile
    workspace_path = Path(workspace)
    memory = Memory(home)
    skills = discover(workspace_path, home)
    registry = ToolRegistry(
        workspace_path, allow_shell=allow_shell, skills=skills, memory=memory
    )
    config = AgentConfig(
        system=DELEGATE_SYSTEM,
        max_steps=steps,
        max_tokens=max_tokens,
    )
    agent = Agent(provider, registry, config)
    prompt = f"Task: {task}"
    if context and context.strip():
        prompt += f"\n\nContext:\n{context.strip()}"
    messages = agent.run(prompt)
    last = messages[-1] if messages else None
    text = (last.content or "").strip() if last is not None else ""
    if not text:
        return "(sub-agent returned no text)"
    if text.startswith("[provider error]"):
        return f"[subagent error] {text}"
    return text


def run_subagents_parallel(
    provider,
    workspace: Path,
    items,
    *,
    max_steps: int = 8,
    max_tokens: int = 2048,
    allow_shell: bool = False,
) -> str:
    """Run up to ``MAX_PARALLEL_SUBAGENTS`` independent tasks at once."""
    normalized = []
    for item in items or []:
        if isinstance(item, str):
            normalized.append({"task": item, "context": ""})
        elif isinstance(item, dict) and (item.get("task") or "").strip():
            normalized.append(item)
    if not normalized:
        return "[subagent error] no tasks given"
    normalized = normalized[:MAX_PARALLEL_SUBAGENTS]
    with ThreadPoolExecutor(max_workers=len(normalized)) as pool:
        futures = [
            pool.submit(
                run_subagent,
                provider,
                workspace,
                item["task"],
                context=item.get("context", ""),
                max_steps=max_steps,
                max_tokens=max_tokens,
                allow_shell=allow_shell,
            )
            for item in normalized
        ]
    reports = []
    for n, future in enumerate(futures, 1):
        try:
            reports.append(f"### Batch {n}\n{future.result()}")
        except Exception as exc:  # one failure must not sink the batch
            reports.append(f"### Batch {n}\n[subagent error] {exc}")
    return "\n\n".join(reports)


def register_delegate_tool(
    registry: ToolRegistry,
    provider,
    workspace: Path,
    *,
    allow_shell: bool = False,
    max_steps: int = 8,
) -> Tool:
    """Add the ``delegate_task`` and ``delegate_many`` tools to *registry*."""
    registry_steps = max(1, min(int(max_steps or 8), MAX_SUBAGENT_STEPS))

    def delegate(task: str, context: str = "", max_steps: int = 0) -> str:
        steps = int(max_steps) if max_steps else int(registry_steps)
        return run_subagent(
            provider,
            workspace,
            task,
            context=context,
            max_steps=steps,
            allow_shell=allow_shell,
        )

    def delegate_many(tasks) -> str:
        if isinstance(tasks, str):
            try:
                tasks = json.loads(tasks)
            except json.JSONDecodeError:
                tasks = [tasks]
        return run_subagents_parallel(
            provider,
            workspace,
            tasks,
            max_steps=registry_steps,
            allow_shell=allow_shell,
        )

    tool = Tool(
        name="delegate_task",
        description=(
            "Delegate a self-contained side task to an isolated sub-agent with its own "
            "fresh context and workspace tools. Good for research, search, or small "
            "changes that would clutter this conversation. It cannot delegate further. "
            "Returns the sub-agent's final report."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear, self-contained task for the sub-agent",
                },
                "context": {
                    "type": "string",
                    "description": "Background the sub-agent needs (files, constraints, goal)",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Optional tool-step limit (1-20; default from config)",
                },
            },
            "required": ["task"],
        },
        handler=delegate,
    )
    registry.register(tool)
    registry.register(
        Tool(
            name="delegate_many",
            description=(
                "Run up to 4 independent sub-agent tasks in parallel, each isolated with "
                "its own fresh context. Use for broad research or unrelated side jobs that "
                "would clutter this conversation. Returns every sub-agent's report."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "description": "Independent tasks to run in parallel (max 4)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "task": {"type": "string", "description": "Self-contained task"},
                                "context": {
                                    "type": "string",
                                    "description": "Background the sub-agent needs",
                                },
                            },
                            "required": ["task"],
                        },
                    },
                },
                "required": ["tasks"],
            },
            handler=delegate_many,
        )
    )
    return tool
