"""Sub-agents: delegate a focused task to an isolated worker loop.

A sub-agent gets a fresh conversation, its own toolbox (without ``delegate_task``
so it can never recurse) and the same workspace. Only its final report comes back
to the main agent, keeping the parent's context small.
"""

from __future__ import annotations

from pathlib import Path

from helix.agent import Agent, AgentConfig
from helix.tools import Tool, ToolRegistry

DELEGATE_SYSTEM = (
    "You are a focused Helix sub-agent. Complete the delegated task using the tools "
    "available in the workspace. Work step by step, verify results, and do not ask "
    "questions. Finish with a concise report: what you found or changed, exact file "
    "paths, commands that mattered, and any errors or open points."
)

MAX_SUBAGENT_STEPS = 20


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
    registry = ToolRegistry(Path(workspace), allow_shell=allow_shell)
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


def register_delegate_tool(
    registry: ToolRegistry,
    provider,
    workspace: Path,
    *,
    allow_shell: bool = False,
    max_steps: int = 8,
) -> Tool:
    """Add the ``delegate_task`` tool to *registry*."""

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

    registry_steps = max(1, min(int(max_steps or 8), MAX_SUBAGENT_STEPS))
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
    return tool
