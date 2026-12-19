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

    def __init__(self, workspace: Path, allow_shell: bool = False):
        self.workspace = Path(workspace).resolve()
        self.tools: Dict[str, Tool] = {}
        self._register_defaults()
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
