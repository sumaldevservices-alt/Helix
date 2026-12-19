"""Minimal stdio MCP (Model Context Protocol) client with no dependencies.

MCP servers speak JSON-RPC 2.0 over stdin/stdout, one JSON message per line. Each
configured server is spawned once per Helix process; its ``tools/list`` result is
registered as regular Helix tools named ``mcp_<server>_<tool>``.

Config (``~/.helix/config.json``)::

    "mcp_servers": {
        "fs": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]}
    }
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROTOCOL_VERSION = "2024-11-05"
MAX_TOOL_CONTENT = 20000
_SAFE_RE = re.compile(r"[^A-Za-z0-9_]")


class MCPError(Exception):
    """Raised when an MCP server cannot be reached or returns an error."""


class MCPServer:
    """One stdio MCP server connection."""

    def __init__(
        self,
        name: str,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.command = command
        self.args = [str(arg) for arg in (args or [])]
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.cwd = cwd
        self.timeout = float(timeout)
        self.process: Optional[subprocess.Popen] = None
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self._next_id = 0
        self._write_lock = threading.Lock()
        self._initialized = False

    # -- process management -------------------------------------------------
    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        environment = dict(os.environ)
        environment.update(self.env)
        try:
            self.process = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=self.cwd or None,
                env=environment,
            )
        except OSError as exc:
            raise MCPError(f"could not start MCP server {self.name!r}: {exc}")
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        try:
            for line in self.process.stdout:
                self._lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._lines.put(None)

    def close(self) -> None:
        process, self.process = self.process, None
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except Exception:
            try:
                process.kill()
            except OSError:
                pass
        try:
            if process.stdout:
                process.stdout.close()
        except OSError:
            pass

    def __del__(self) -> None:  # best effort
        try:
            self.close()
        except Exception:
            pass

    # -- JSON-RPC -----------------------------------------------------------
    def _write(self, message: Dict[str, Any]) -> None:
        if self.process is None or self.process.stdin is None:
            raise MCPError(f"MCP server {self.name!r} is not running")
        line = json.dumps(message, ensure_ascii=False)
        with self._write_lock:
            try:
                self.process.stdin.write(line + "\n")
                self.process.stdin.flush()
            except (OSError, ValueError) as exc:
                raise MCPError(f"MCP server {self.name!r} pipe error: {exc}")

    def _notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        message: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._write(message)

    def _request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        self._next_id += 1
        request_id = self._next_id
        message: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            message["params"] = params
        self._write(message)
        deadline = self.timeout
        while True:
            try:
                raw = self._lines.get(timeout=deadline)
            except queue.Empty:
                raise MCPError(
                    f"MCP server {self.name!r} timed out after {self.timeout:.0f}s waiting for {method}"
                )
            if raw is None:
                raise MCPError(f"MCP server {self.name!r} exited before answering {method}")
            raw = raw.strip()
            if not raw:
                continue
            try:
                reply = json.loads(raw)
            except json.JSONDecodeError:
                continue  # ignore non-protocol log lines
            if not isinstance(reply, dict) or reply.get("id") != request_id:
                continue
            if "error" in reply:
                error = reply.get("error") or {}
                text = error.get("message") if isinstance(error, dict) else str(error)
                raise MCPError(f"MCP server {self.name!r} error on {method}: {text}")
            return reply.get("result")

    def initialize(self) -> Dict[str, Any]:
        if self._initialized:
            return {}
        self.start()
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "helix", "version": "1.0"},
            },
        )
        self._notify("notifications/initialized")
        self._initialized = True
        return result if isinstance(result, dict) else {}

    def list_tools(self) -> List[Dict[str, Any]]:
        self.initialize()
        result = self._request("tools/list", {})
        tools = result.get("tools") if isinstance(result, dict) else None
        return [tool for tool in (tools or []) if isinstance(tool, dict) and tool.get("name")]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Tuple[str, bool]:
        self.initialize()
        result = self._request(
            "tools/call", {"name": name, "arguments": arguments or {}}
        )
        if not isinstance(result, dict):
            return "(empty MCP result)", False
        pieces: List[str] = []
        for item in result.get("content") or []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                pieces.append(str(item.get("text") or ""))
            elif item.get("type") == "resource":
                resource = item.get("resource") or {}
                text = resource.get("text") if isinstance(resource, dict) else ""
                if text:
                    pieces.append(str(text))
            else:
                pieces.append(f"[{item.get('type', 'item')}]")
        text = "\n".join(piece for piece in pieces if piece).strip()
        if not text:
            text = json.dumps(result.get("structuredContent") or {}, ensure_ascii=False)[:MAX_TOOL_CONTENT]
        if len(text) > MAX_TOOL_CONTENT:
            text = text[:MAX_TOOL_CONTENT] + (
                f"\n[truncated: {len(text) - MAX_TOOL_CONTENT} more characters]"
            )
        return text, bool(result.get("isError"))


class MCPManager:
    """Owns the MCP servers configured for one Helix process."""

    def __init__(self, servers_config: Optional[Dict[str, Any]], timeout: float = 30.0):
        self.servers_config = servers_config if isinstance(servers_config, dict) else {}
        self.timeout = timeout
        self.servers: Dict[str, MCPServer] = {}
        self._closed = False

    def start_all(self) -> List[str]:
        errors: List[str] = []
        for name, spec in self.servers_config.items():
            try:
                server = self._build(name, spec)
                server.initialize()
                self.servers[name] = server
            except (MCPError, ValueError) as exc:
                errors.append(f"{name}: {exc}")
        return errors

    def _build(self, name: str, spec: Any) -> MCPServer:
        if not isinstance(spec, dict):
            raise ValueError("server config must be an object")
        if spec.get("enabled") is False:
            raise ValueError("disabled")
        command = str(spec.get("command") or "").strip()
        if not command:
            raise ValueError("missing 'command'")
        args = spec.get("args") or []
        if not isinstance(args, list):
            raise ValueError("'args' must be a list")
        return MCPServer(
            name=str(name),
            command=command,
            args=args,
            env=spec.get("env") if isinstance(spec.get("env"), dict) else None,
            cwd=spec.get("cwd"),
            timeout=float(spec.get("timeout") or self.timeout),
        )

    def tools(self, server_name: str) -> List[Dict[str, Any]]:
        server = self.servers.get(server_name)
        if server is None:
            raise MCPError(f"unknown MCP server {server_name!r}")
        return server.list_tools()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for server in self.servers.values():
            try:
                server.close()
            except Exception:
                pass


def _tool_name(server_name: str, tool_name: str) -> str:
    safe_server = _SAFE_RE.sub("_", server_name)
    safe_tool = _SAFE_RE.sub("_", tool_name)
    return f"mcp_{safe_server}_{safe_tool}"


class _MCPToolError(Exception):
    """Raised by a tool handler so the registry marks the result as an error."""


def register_mcp_tools(
    registry,
    servers_config: Optional[Dict[str, Any]],
    timeout: float = 30.0,
    register_cleanup: bool = True,
) -> Tuple[MCPManager, List[str]]:
    """Connect to configured MCP servers and register their tools in *registry*."""
    from helix.tools import Tool  # local import avoids a cycle

    manager = MCPManager(servers_config, timeout=timeout)
    errors = manager.start_all()
    for server_name, server in manager.servers.items():
        try:
            discovered = server.list_tools()
        except MCPError as exc:
            errors.append(f"{server_name}: {exc}")
            continue
        for spec in discovered:
            mcp_name = str(spec["name"])
            schema = spec.get("inputSchema")
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}}
            schema.setdefault("type", "object")
            schema.setdefault("properties", {})

            def handler(_server=server, _name=mcp_name, **arguments):
                content, is_error = _server.call_tool(_name, arguments)
                if is_error:
                    raise _MCPToolError(content)
                return content

            registry.register(
                Tool(
                    name=_tool_name(server_name, mcp_name),
                    description=(
                        f"[MCP:{server_name}] "
                        + str(spec.get("description") or f"Call {mcp_name} on the MCP server")
                    ),
                    parameters=schema,
                    handler=handler,
                )
            )
    if register_cleanup:
        atexit.register(manager.close)
    return manager, errors


def mcp_tool_summary(manager: MCPManager) -> List[str]:
    """Human-readable lines describing configured servers and their tools."""
    lines: List[str] = []
    for server_name, server in manager.servers.items():
        try:
            tools = server.list_tools()
        except MCPError as exc:
            lines.append(f"{server_name}: error: {exc}")
            continue
        names = ", ".join(str(tool["name"]) for tool in tools) or "(no tools)"
        lines.append(f"{server_name}: {names}")
    return lines
