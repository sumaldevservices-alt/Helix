"""Tool specs and the workspace-sandboxed tool registry for Helix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from helix.tools import fs, shell, web


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., str]
    needs_approval: bool = False

    def spec(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


def _schema(properties: Dict[str, Any], required: Optional[List[str]] = None):
    schema: Dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


class ToolRegistry:
    """A small registry of tools that operate inside one workspace folder."""

    def __init__(
        self,
        workspace: Path,
        allow_shell: bool = False,
        skills: Optional[List[Any]] = None,
        memory: Optional[Any] = None,
    ):
        self.workspace = Path(workspace).resolve()
        self.tools: Dict[str, Tool] = {}
        self._register_defaults()
        self._register_skills(skills or [])
        self._register_memory(memory)
        if allow_shell:
            self.register(
                Tool(
                    name="run_command",
                    description=(
                        "Run a shell command in the workspace (opt-in). "
                        "Returns combined stdout/stderr and the exit code."
                    ),
                    parameters=_schema(
                        {
                            "command": {"type": "string", "description": "Shell command to run"},
                            "timeout": {
                                "type": "integer",
                                "description": "Timeout in seconds (default 60, max 600)",
                            },
                        },
                        ["command"],
                    ),
                    handler=lambda command, timeout=60: shell.run_command(
                        self.workspace, command, timeout
                    ),
                    needs_approval=True,
                )
            )

    def _register_defaults(self) -> None:
        workspace = self.workspace
        self.register(
            Tool(
                name="read_file",
                description="Read a UTF-8 text file inside the workspace.",
                parameters=_schema(
                    {
                        "path": {"type": "string", "description": "Path inside the workspace"},
                        "max_chars": {
                            "type": "integer",
                            "description": "Maximum characters to return (default 20000)",
                        },
                    },
                    ["path"],
                ),
                handler=lambda path, max_chars=20000: fs.read_file(
                    workspace, path, max_chars
                ),
            )
        )
        self.register(
            Tool(
                name="write_file",
                description="Create or overwrite a file inside the workspace.",
                parameters=_schema(
                    {
                        "path": {"type": "string", "description": "Path inside the workspace"},
                        "content": {"type": "string", "description": "Full file content"},
                    },
                    ["path", "content"],
                ),
                handler=lambda path, content: fs.write_file(workspace, path, content),
            )
        )
        self.register(
            Tool(
                name="append_file",
                description="Append text to the end of a file inside the workspace.",
                parameters=_schema(
                    {
                        "path": {"type": "string", "description": "Path inside the workspace"},
                        "content": {"type": "string", "description": "Text to append"},
                    },
                    ["path", "content"],
                ),
                handler=lambda path, content: fs.append_file(workspace, path, content),
            )
        )
        self.register(
            Tool(
                name="list_dir",
                description="List the files and folders in a workspace directory.",
                parameters=_schema(
                    {
                        "path": {
                            "type": "string",
                            "description": "Directory relative to the workspace (default .)",
                        }
                    }
                ),
                handler=lambda path=".": fs.list_dir(workspace, path),
            )
        )
        self.register(
            Tool(
                name="search_files",
                description="Find files in the workspace using a glob pattern like **/*.py.",
                parameters=_schema(
                    {
                        "pattern": {"type": "string", "description": "Glob pattern"},
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum results (default 200)",
                        },
                    },
                    ["pattern"],
                ),
                handler=lambda pattern, max_results=200: fs.search_files(
                    workspace, pattern, max_results
                ),
            )
        )
        self.register(
            Tool(
                name="replace_in_file",
                description=(
                    "Replace an exact text snippet inside a workspace file. "
                    "Use it to edit existing files; fails if the snippet is missing or ambiguous."
                ),
                parameters=_schema(
                    {
                        "path": {"type": "string", "description": "Path inside the workspace"},
                        "old": {"type": "string", "description": "Exact text to replace"},
                        "new": {"type": "string", "description": "Replacement text"},
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence (default false)",
                        },
                    },
                    ["path", "old", "new"],
                ),
                handler=lambda path, old, new, replace_all=False: fs.replace_in_file(
                    workspace, path, old, new, replace_all
                ),
            )
        )
        self.register(
            Tool(
                name="fetch_url",
                description="Fetch a http(s) URL and return its text body (up to 20000 chars).",
                parameters=_schema(
                    {
                        "url": {"type": "string", "description": "http:// or https:// URL"},
                        "max_chars": {
                            "type": "integer",
                            "description": "Maximum characters to return",
                        },
                    },
                    ["url"],
                ),
                handler=lambda url, max_chars=web.MAX_CHARS: web.fetch_url(url, max_chars),
            )
        )
        self.register(
            Tool(
                name="web_search",
                description=(
                    "Search the web with DuckDuckGo and return numbered titles, URLs and snippets."
                ),
                parameters=_schema(
                    {
                        "query": {"type": "string", "description": "Search query"},
                        "max_results": {
                            "type": "integer",
                            "description": "Number of results (1-10, default 5)",
                        },
                    },
                    ["query"],
                ),
                handler=lambda query, max_results=5: web.search_web(query, max_results),
            )
        )

    def _register_skills(self, skills: List[Any]) -> None:
        if not skills:
            return
        by_name = {skill.name: skill for skill in skills}

        def load_skill(name: str) -> str:
            skill = by_name.get(name)
            if skill is None:
                available = ", ".join(sorted(by_name)) or "none"
                raise fs.ToolError(
                    f"unknown skill: {name}. available skills: {available}"
                )
            return (
                f"SKILL: {skill.name}\n{skill.description}\n\n{skill.body}\n\n"
                "Follow this skill's process and its \"do not\" rules."
            )

        self.register(
            Tool(
                name="list_skills",
                description="List the skills available in this workspace and home.",
                parameters=_schema({}),
                handler=lambda: "\n".join(skill.summary() for skill in skills),
            )
        )
        self.register(
            Tool(
                name="load_skill",
                description=(
                    "Load the full instructions of a skill (agentskills.io SKILL.md). "
                    "Call it when a task matches the skill description in the SKILLS catalogue."
                ),
                parameters=_schema(
                    {
                        "name": {
                            "type": "string",
                            "description": "Skill name from the SKILLS catalogue",
                        }
                    },
                    ["name"],
                ),
                handler=load_skill,
            )
        )

    def _register_memory(self, memory) -> None:
        if memory is None:
            return
        self.register(
            Tool(
                name="remember",
                description=(
                    "Save a durable note for yourself (MEMORY.md) that is shown in "
                    "the system prompt of future sessions."
                ),
                parameters=_schema(
                    {
                        "text": {
                            "type": "string",
                            "description": "What to remember (one or two sentences)",
                        }
                    },
                    ["text"],
                ),
                handler=memory.remember,
            )
        )
        self.register(
            Tool(
                name="remember_user",
                description=(
                    "Save a durable fact about the user (USER.md): preferences, "
                    "stack, timezone, what they are building."
                ),
                parameters=_schema(
                    {
                        "text": {
                            "type": "string",
                            "description": "What to remember about the user",
                        }
                    },
                    ["text"],
                ),
                handler=memory.remember_user,
            )
        )

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self.tools.get(name)

    def names(self) -> List[str]:
        return sorted(self.tools)

    def specs(self) -> List[Dict[str, Any]]:
        return [self.tools[name].spec() for name in self.names()]

    def call(self, name: str, arguments: Dict[str, Any]) -> Tuple[str, bool]:
        """Run a tool and return ``(content, is_error)``; never raises."""
        tool = self.tools.get(name)
        if tool is None:
            return f"unknown tool: {name}", True
        allowed = tool.parameters.get("properties", {})
        args = {
            key: value
            for key, value in (arguments or {}).items()
            if key in allowed
        }
        try:
            return str(tool.handler(**args)), False
        except Exception as exc:  # noqa: BLE001 - model reads the message
            return f"{type(exc).__name__}: {exc}", True
