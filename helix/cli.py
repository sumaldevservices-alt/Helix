"""Command-line interface for Helix, a multi-provider tool-using AI agent."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from helix import __version__, __release__, ui, update_check, webui
from helix.agent import Agent, AgentConfig, compact_history
from helix.config import (
    CONFIG_KEYS,
    DEFAULT_SYSTEM,
    Settings,
    _coerce,
    config_path,
    helix_home,
    load_settings,
    make_provider,
    mask_key,
    resolve,
    save_settings,
    sessions_dir,
)
from helix.gateway import ChatResponder, TelegramClient, TelegramError, run_telegram
from helix.images import load_images
from helix.jobs import JobError, JobRunner, JobStore, format_interval, parse_interval, run_scheduler
from helix.mcp import mcp_tool_summary, register_mcp_tools
from helix.memory import Memory
from helix.prompt import build_system
from helix.providers import PRESETS, Message, ProviderError, normalize_provider
from helix.sessions import SessionError, SessionStore, message_to_dict
from helix.job_tools import register_job_tools
from helix.subagents import register_delegate_tool
from helix.skill_library import SKILL_BUNDLES, SKILL_LIBRARY
from helix.skills import (
    approve_skill_draft,
    create_skill,
    discover,
    discard_skill_draft,
    install_library_skills,
    list_skill_drafts,
    read_skill_draft,
    save_skill_draft,
    validate_skill_text,
)
from helix.tools import ToolRegistry, fs, shell

HELP_LINES = [
    "/tools             list the tools the agent can call",
    "/skills            list installed skills (SKILL.md)",
    "/memory            show saved MEMORY.md and USER.md notes",
    "/search QUERY      search your saved sessions",
    "/compact           summarize older messages to free context",
    "/undo              remove the last prompt and its replies",
    "/retry             re-run the last prompt",
    "/provider NAME     switch provider (clears the conversation)",
    "/model NAME        switch model",
    "/shell on|off      enable or disable the shell tool",
    "/image PATH        queue an image for your next prompt (or /image clear)",
    "/save [NAME]       save the conversation as a session",
    "/load NAME         load a saved session",
    "/sessions          list saved sessions",
    "/clear             clear the conversation (alias: /new)",
    "/help              show this help",
    "/exit, /quit       quit",
]
CHAT_COMMANDS = tuple(dict.fromkeys(
    [line.split()[0].rstrip(",") for line in HELP_LINES] + ["/quit"]
))


def _strip_last_turn(messages: List[Message]):
    """Drop the last user prompt and everything after it.

    Returns ``(trimmed_messages, prompt_text, images)``; ``prompt_text`` is empty
    when there is no user prompt left to undo or retry.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role == "user" and message.content and not message.tool_results:
            return messages[:index], message.content, list(message.images)
    return [], "", []


def _successful_skill_workflow(messages: List[Message]) -> List[str]:
    """Return safe tool-name observations for a fully successful work turn."""
    if not messages or messages[-1].role != "assistant" or messages[-1].tool_calls:
        return []
    if any(
        message.role == "assistant" and message.content.startswith("[provider error]")
        for message in messages
    ):
        return []

    calls = [
        call
        for message in messages
        if message.role == "assistant"
        for call in message.tool_calls
    ]
    results = {
        result.get("tool_call_id"): result
        for message in messages
        for result in message.tool_results
    }
    if len(calls) < 2 or any(call.id not in results for call in calls):
        return []

    for call in calls:
        result = results[call.id]
        if result.get("is_error"):
            return []
        if call.name == "run_command":
            content = str(result.get("content") or "")
            if content.startswith(("command timed out", "could not start command")):
                return []
            if content.startswith("exit code "):
                try:
                    if int(content.split(None, 2)[2].split(",", 1)[0]) != 0:
                        return []
                except (IndexError, ValueError):
                    return []

    excluded = {"list_skills", "load_skill", "remember", "remember_user"}
    return [call.name for call in calls if call.name not in excluded]


def _skill_suggestion(provider, messages: List[Message]) -> Optional[str]:
    """Ask the configured model to generalize a workflow without task data."""
    tools = _successful_skill_workflow(messages)
    if len(tools) < 2:
        return None
    observed = "\n".join(f"{index}. {name} (succeeded)" for index, name in enumerate(tools, 1))
    prompt = (
        "A Helix task completed successfully. Its tool sequence was:\n"
        f"{observed}\n\n"
        "Decide whether this sequence suggests a reusable, general workflow. "
        "If not, reply exactly NO_SKILL. Otherwise return only a complete Agent "
        "Skills SKILL.md document: YAML front matter with a concise kebab-case "
        "name and a useful description, followed by reusable steps and safeguards. "
        "Do not invent task details. Do not include project names, paths, commands, "
        "credentials, user data, or image descriptions."
    )
    turn = provider.complete(
        [Message(role="user", content=prompt)],
        system=(
            "You convert successful tool sequences into concise reusable procedures. "
            "Only the sequence of tool names is available; do not infer private or "
            "task-specific information."
        ),
        tools=[],
        max_tokens=1200,
    )
    text = (turn.text or "").strip()
    if text == "NO_SKILL" or turn.tool_calls:
        return None
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    validate_skill_text(text)
    return text + "\n"


def _offer_skill_suggestion(agent: Agent, messages: List[Message]) -> None:
    try:
        with agent.thinking("Reviewing reusable steps"):
            suggestion = _skill_suggestion(agent.provider, messages)
    except Exception:
        ui.warn("could not prepare a skill suggestion; the completed task is unchanged")
        return
    if not suggestion:
        return

    print("\nPossible reusable skill (not active):")
    print(suggestion)
    try:
        answer = input("Save this as a reviewable draft? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if answer not in ("y", "yes"):
        ui.info("skill suggestion discarded")
        return
    try:
        path = save_skill_draft(suggestion, helix_home())
    except (OSError, ValueError) as exc:
        ui.error(f"could not save skill draft: {exc}")
        return
    ui.info(f"saved inactive draft: {path}")
    print(f"Review with `helix skills drafts {path.parent.name}`; activate only with `helix skills approve {path.parent.name}`.")


def _provider_flags(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--provider", default=None, help="Provider name (see `helix providers`)"
    )
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument(
        "--api-key", default=None, help="API key (overrides env and config)"
    )
    parser.add_argument("--base-url", default=None, help="Override the provider base URL")
    return parser


def _build_agent(
    settings: Settings,
    workspace: Path,
    *,
    auto_approve: bool = False,
    interactive: bool = False,
    quiet: bool = False,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
):
    resolved = resolve(
        settings,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )
    provider_obj = make_provider(resolved, settings)
    home = helix_home()
    memory = Memory(home)
    skills = discover(workspace, home)
    registry = ToolRegistry(
        workspace, allow_shell=settings.allow_shell, skills=skills, memory=memory
    )
    register_delegate_tool(
        registry,
        provider_obj,
        workspace,
        allow_shell=settings.allow_shell,
        max_steps=min(8, max(1, int(settings.max_steps or 8))),
    )
    register_job_tools(registry, JobStore(helix_home()))
    if settings.mcp_servers:
        _mcp_manager, mcp_errors = register_mcp_tools(registry, settings.mcp_servers)
        if mcp_errors and not quiet:
            for problem in mcp_errors:
                ui.warn(f"MCP server {problem}")
    config = AgentConfig(
        system=build_system(
            settings.system or DEFAULT_SYSTEM, workspace, memory, skills
        ),
        max_steps=settings.max_steps,
        max_tokens=settings.max_tokens,
        auto_approve=auto_approve,
    )
    agent = Agent(provider_obj, registry, config)
    if not quiet:
        theme = ui.Theme()
        if settings.stream:
            streamer = ui.StreamPrinter(theme)
            agent.on_stream_start = streamer.start
            agent.on_text_delta = streamer.on_delta
            agent.on_stream_end = streamer.finish
        agent.ask_approval = ui.confirm if interactive else None
        agent.on_text = lambda text: ui.print_assistant(
            text, animate=False, theme=theme
        )
        agent.on_tool_call = lambda call: ui.print_tool_call(
            call.name, call.arguments, theme, key=call.id
        )
        agent.on_tool_result = lambda call, content, is_error: ui.print_tool_result(
            content, is_error, theme, call.name,
            arguments=call.arguments, key=call.id,
        )
        agent.thinking = lambda label: ui.Spinner("Working", theme)
    return agent, resolved


def _workspace(raw: Optional[str]) -> Optional[Path]:
    workspace = Path(raw or os.getcwd()).resolve()
    if not workspace.is_dir():
        ui.error(f"workspace is not a directory: {workspace}")
        return None
    return workspace


_MENTION_RE = re.compile(r"(?<![\w@])@([^\s]+)")


def _expand_file_mentions(text: str, workspace: Path) -> str:
    """Inline ``@path`` mentions as attached file context for the model."""
    attachments = []
    seen = set()
    for match in _MENTION_RE.finditer(text):
        candidate = match.group(1).rstrip(".,;:!?)")
        if not candidate or candidate in seen:
            continue
        try:
            target = fs.safe_path(workspace, candidate)
            if not target.is_file():
                continue
            content = fs.read_file(workspace, candidate, 6000)
        except Exception:
            continue
        seen.add(candidate)
        attachments.append((candidate, content))
    if not attachments:
        return text
    blocks = [
        f"\n\nAttached file: {name}\n```\n{content}\n```"
        for name, content in attachments
    ]
    return text + "".join(blocks)


def _turn_stats(messages: List[Message]):
    """Return ``(tool_calls, errors)`` for one completed agent turn."""
    calls = sum(
        1
        for message in messages
        if message.role == "assistant"
        for _call in message.tool_calls
    )
    errors = sum(
        1
        for message in messages
        for result in message.tool_results
        if result.get("is_error")
    )
    return calls, errors


def cmd_ask(args) -> int:
    settings = load_settings()
    if args.allow_shell:
        settings.allow_shell = True
    if args.no_shell:
        settings.allow_shell = False
    if getattr(args, "max_steps", None):
        settings.max_steps = args.max_steps
    if getattr(args, "temperature", None) is not None:
        settings.temperature = args.temperature
    workspace = _workspace(args.workspace)
    if workspace is None:
        return 2
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        ui.error("empty prompt")
        return 2
    quiet = bool(args.json)
    interactive = (not quiet) and sys.stdin.isatty()
    try:
        images = load_images(args.image)
    except ValueError as exc:
        ui.error(str(exc))
        return 2

    try:
        agent, resolved = _build_agent(
            settings,
            workspace,
            auto_approve=args.yes,
            interactive=interactive,
            quiet=quiet,
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
        )
    except ValueError as exc:
        ui.error(str(exc))
        return 2

    store = SessionStore(sessions_dir())
    history: List[Message] = []
    if args.session and store.exists(args.session):
        try:
            history = store.load(args.session)["messages"]
        except SessionError as exc:
            ui.error(str(exc))
            return 2

    if not quiet:
        ui.info(
            f"{resolved.provider} · {resolved.model} · tools: {len(agent.registry.tools)}"
        )

    try:
        messages = agent.run(prompt, history=history, images=images)
    except KeyboardInterrupt:
        print()
        ui.warn("interrupted")
        return 130
    new_messages = messages[len(history):]
    failed = any(
        message.role == "assistant"
        and message.content.startswith("[provider error]")
        for message in new_messages
    )
    if interactive and not failed:
        _offer_skill_suggestion(agent, new_messages)
    if args.session:
        try:
            store.save(
                args.session,
                messages,
                meta={"provider": resolved.provider, "model": resolved.model},
            )
        except SessionError as exc:
            ui.error(f"could not save session: {exc}")
    if quiet:
        print(
            json.dumps(
                {
                    "session": args.session,
                    "provider": resolved.provider,
                    "model": resolved.model,
                    "ok": not failed,
                    "messages": [message_to_dict(m) for m in new_messages],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    return 1 if failed else 0


def cmd_chat(args) -> int:
    settings = load_settings()
    if args.allow_shell:
        settings.allow_shell = True
    if getattr(args, "max_steps", None):
        settings.max_steps = args.max_steps
    if getattr(args, "temperature", None) is not None:
        settings.temperature = args.temperature
    workspace = _workspace(args.workspace)
    if workspace is None:
        return 2
    update_check.prefetch()
    try:
        pending_images = load_images(args.image)
    except ValueError as exc:
        ui.error(str(exc))
        return 2

    store = SessionStore(sessions_dir())
    session = args.session
    messages: List[Message] = []
    if session and store.exists(session):
        try:
            messages = store.load(session)["messages"]
        except SessionError as exc:
            ui.error(str(exc))
            messages = []

    try:
        agent, resolved = _build_agent(
            settings,
            workspace,
            auto_approve=args.yes,
            interactive=True,
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
        )
    except ValueError as exc:
        ui.error(str(exc))
        return 2

    theme = ui.Theme()
    installed_skills = discover(workspace, helix_home())
    ui.welcome(
        resolved.provider,
        resolved.model,
        workspace,
        session,
        agent.registry.names(),
        [skill.name for skill in installed_skills],
        __version__,
        theme,
        commit=update_check.local_commit(),
        release=__release__,
        update=update_check.get_result(0.6),
    )
    if pending_images:
        ui.info(f"{len(pending_images)} image(s) queued for your next prompt")
    if messages:
        ui.info(f"resumed session {session} with {len(messages)} message(s)")

    chat_started = time.monotonic()
    while True:
        _turns = sum(1 for m in messages if m.role == "assistant")
        _chars = sum(len(m.content or "") for m in messages)
        _limit = max(1, int(settings.max_tokens or 2048)) * 50
        _tps = (_chars / 4.0) / max(1e-6, time.monotonic() - chat_started)
        print(ui.status_line(
            resolved.provider, resolved.model, _chars, _limit, _turns,
            time.monotonic() - chat_started, tokens_per_second=_tps,
            tool_calls=sum(len(m.tool_calls) for m in messages), theme=theme,
        ))
        print(ui.input_hint(theme))
        try:
            line = ui.prompt_input(
                theme.paint(ui.AMBER, "❯ ", bold=True), CHAT_COMMANDS
            )
        except (EOFError, KeyboardInterrupt):
            print()
            break
        line = line.strip()
        if not line:
            continue
        # Multi-line prompts: end a line with "\" to continue on the next one.
        while line.endswith("\\") and not line.startswith("/"):
            try:
                continuation = ui.prompt_input(theme.paint(ui.MUTED, "  … "))
            except (EOFError, KeyboardInterrupt):
                continuation = ""
            line = line[:-1].rstrip() + "\n" + continuation.strip()
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            print()
            ui.print_help(HELP_LINES, theme)
            print(theme.paint(
                ui.MUTED,
                "  Tab completes slash commands · ↑/↓ recalls prompts · @file attaches a file · !cmd runs shell",
            ))
            print()
            continue
        if line in ("/clear", "/new"):
            messages = []
            ui.info("conversation cleared")
            continue
        if line == "/tools":
            print(theme.paint(ui.AMBER, "Tools", bold=True))
            for name in agent.registry.names():
                tool = agent.registry.get(name)
                flag = theme.paint(ui.YELLOW, "  needs approval") if tool and tool.needs_approval else ""
                print(f"  {theme.paint(ui.AMBER, name)}{flag}  {theme.paint(ui.MUTED, tool.description if tool else '')}")
            continue
        if line == "/memory":
            print()
            cmd_memory(args)
            continue
        if line == "/compact":
            if len(messages) <= 5:
                ui.info("nothing to compact yet")
                continue
            ui.info(f"compacting {len(messages)} message(s)…")
            try:
                with agent.thinking("Compacting conversation"):
                    compacted = compact_history(
                        agent.provider, messages, keep_recent=4
                    )
            except Exception as exc:  # noqa: BLE001 - report and keep history
                ui.error(f"could not compact: {exc}")
                continue
            if len(compacted) >= len(messages):
                ui.info("nothing to compact yet")
                continue
            messages = compacted
            ui.info(f"compacted to {len(messages)} message(s)")
            continue
        if line == "/skills":
            found = discover(workspace, helix_home())
            if not found:
                print(theme.paint(ui.MUTED, "  no skills found (add .helix/skills/<name>/SKILL.md)"))
            else:
                print(theme.paint(ui.AMBER, "Skills", bold=True))
            for skill in found:
                print(f"  {theme.paint(ui.AMBER, skill.name)}  {theme.paint(ui.MUTED, skill.description)}")
            continue
        if line == "/undo":
            trimmed, prompt_text, _images = _strip_last_turn(messages)
            if not prompt_text:
                ui.warn("nothing to undo")
                continue
            messages = trimmed
            ui.info(f"removed last turn: {prompt_text[:80]}")
            continue
        if line == "/retry":
            trimmed, prompt_text, prompt_images = _strip_last_turn(messages)
            if not prompt_text:
                ui.warn("nothing to retry")
                continue
            messages = trimmed
            ui.info(f"retrying: {prompt_text[:80]}")
            turn_started = time.monotonic()
            try:
                retry_start = len(messages)
                messages = agent.run(
                    prompt_text, history=messages, images=prompt_images
                )
            except KeyboardInterrupt:
                print()
                ui.warn("interrupted")
            else:
                calls, errors = _turn_stats(messages[retry_start:])
                ui.turn_footer(time.monotonic() - turn_started, calls, errors, theme)
                _offer_skill_suggestion(agent, messages[retry_start:])
            continue
        if line == "/sessions":
            rows = store.list()
            if not rows:
                print(theme.paint(ui.MUTED, "  no saved sessions"))
            else:
                print(theme.paint(ui.AMBER, "Sessions", bold=True))
            for row in rows:
                print(
                    "  "
                    + theme.paint(ui.GOLD, f"{row['name']:<24}")
                    + f" {row['messages']:>4} "
                    + theme.paint(ui.MUTED, "messages  ")
                    + theme.paint(ui.TEXT, f"{row['provider']} {row['model']}".strip())
                )
            continue
        if line.startswith("/"):
            command, _, argument = line.partition(" ")
            argument = argument.strip()
            if command == "/image":
                if argument.lower() == "clear":
                    pending_images = []
                    ui.info("queued images cleared")
                    continue
                if not argument:
                    ui.warn("usage: /image PATH (or /image clear)")
                    continue
                try:
                    pending_images.extend(load_images([argument]))
                except ValueError as exc:
                    ui.error(str(exc))
                    continue
                ui.info(
                    f"queued {Path(argument).name} for your next prompt "
                    f"({len(pending_images)} image(s) total)"
                )
                continue
            if command == "/provider":
                if not argument:
                    ui.warn("usage: /provider NAME")
                    continue
                key = normalize_provider(argument)
                preset = PRESETS.get(key)
                if preset is None:
                    ui.error(
                        f"unknown provider {argument!r}; choose from: {', '.join(sorted(PRESETS))}"
                    )
                    continue
                try:
                    new_agent, new_resolved = _build_agent(
                        settings,
                        workspace,
                        auto_approve=args.yes,
                        interactive=True,
                        provider=key,
                        model=preset.get("model") or None,
                        api_key=args.api_key,
                        base_url=args.base_url,
                    )
                except ValueError as exc:
                    ui.error(str(exc))
                    continue
                agent, resolved = new_agent, new_resolved
                messages = []
                ui.info(
                    f"provider → {resolved.provider} · {resolved.model} · conversation cleared"
                )
                continue
            if command == "/model":
                if not argument:
                    ui.warn("usage: /model NAME")
                    continue
                try:
                    new_agent, new_resolved = _build_agent(
                        settings,
                        workspace,
                        auto_approve=args.yes,
                        interactive=True,
                        provider=resolved.provider,
                        model=argument,
                        api_key=args.api_key,
                        base_url=args.base_url,
                    )
                except ValueError as exc:
                    ui.error(str(exc))
                    continue
                agent, resolved = new_agent, new_resolved
                ui.info(f"model → {resolved.model}")
                continue
            if command == "/shell":
                if argument not in ("on", "off"):
                    ui.warn("usage: /shell on|off")
                    continue
                settings.allow_shell = argument == "on"
                try:
                    new_agent, _ = _build_agent(
                        settings,
                        workspace,
                        auto_approve=args.yes,
                        interactive=True,
                        provider=resolved.provider,
                        model=resolved.model,
                        api_key=args.api_key,
                        base_url=args.base_url,
                    )
                except ValueError as exc:
                    ui.error(str(exc))
                    continue
                agent = new_agent
                ui.info(f"shell tools {'enabled' if settings.allow_shell else 'disabled'}")
                continue
            if command == "/search":
                if not argument:
                    ui.warn("usage: /search QUERY")
                    continue
                hits = store.search(argument, limit=10)
                if not hits:
                    print(theme.paint(ui.MUTED, f"  no saved messages match {argument!r}"))
                    continue
                print(theme.paint(ui.AMBER, "Search results", bold=True))
                for hit in hits:
                    print(
                        "  "
                        + theme.paint(ui.GOLD, f"{hit['session']:<20}")
                        + theme.paint(ui.MUTED, f"[{hit['role']}] ")
                        + theme.paint(ui.TEXT, hit["snippet"])
                    )
                print(theme.paint(ui.MUTED, "  load one with /load NAME"))
                continue
            if command == "/save":
                name = argument or session or "default"
                try:
                    store.save(
                        name,
                        messages,
                        meta={"provider": resolved.provider, "model": resolved.model},
                    )
                    session = name
                    ui.info(f"saved session {name} ({len(messages)} message(s))")
                except SessionError as exc:
                    ui.error(str(exc))
                continue
            if command == "/load":
                name = argument
                if not name:
                    ui.warn("usage: /load NAME")
                    continue
                try:
                    data = store.load(name)
                except SessionError as exc:
                    ui.error(str(exc))
                    continue
                messages = data["messages"]
                session = name
                ui.info(f"loaded session {name} ({len(messages)} message(s))")
                continue
            ui.warn(f"unknown command {command} — try /help")
            continue

        if line.startswith("!") and not line.startswith("!="):
            command = line[1:].strip()
            if not command:
                ui.warn("usage: !command")
                continue
            started = time.monotonic()
            output = shell.run_command(workspace, command)
            is_error = output.startswith(
                ("exit code ", "command timed out", "could not start command")
            )
            ui.print_tool_result(
                output, is_error, theme, "run_command",
                {"command": command}, time.monotonic() - started,
            )
            lines = output.rstrip().splitlines()
            shown = lines if len(lines) <= 12 else lines[:12] + [f"… {len(lines) - 12} more line(s)"]
            for row in shown:
                print(theme.paint(ui.MUTED, "    │ " + row[:200]))
            continue

        started = time.monotonic()
        prompt = _expand_file_mentions(line, workspace)
        try:
            previous_length = len(messages)
            messages = agent.run(prompt, history=messages, images=pending_images)
            pending_images = []
        except KeyboardInterrupt:
            print()
            ui.warn("interrupted")
            continue
        calls, errors = _turn_stats(messages[previous_length:])
        ui.turn_footer(time.monotonic() - started, calls, errors, theme)
        _offer_skill_suggestion(agent, messages[previous_length:])
        if session:
            try:
                store.save(
                    session,
                    messages,
                    meta={"provider": resolved.provider, "model": resolved.model},
                )
            except SessionError as exc:
                ui.error(f"could not save session: {exc}")

    if session and messages:
        try:
            store.save(
                session,
                messages,
                meta={"provider": resolved.provider, "model": resolved.model},
            )
        except SessionError:
            pass
    print()
    ui.info("Goodbye.")
    return 0


def cmd_skills(args) -> int:
    workspace = _workspace(args.workspace)
    if workspace is None:
        return 2
    home = helix_home()
    action = args.skills_command or "list"
    if action == "list":
        found = discover(workspace, home)
        if not found:
            print("No skills found. Looked in .helix/skills, .claude/skills and ~/.helix/skills.")
            print("Browse built-in skills with: helix skills catalog")
            print('Create one with: helix skills new my-skill --description "Use when ..."')
            return 0
        for skill in found:
            print(f"◆ {skill.name}")
            print(f"  {skill.description}")
            print(f"  {skill.path}")
        return 0
    if action == "catalog":
        if args.name:
            template = SKILL_LIBRARY.get(args.name)
            if template is None:
                ui.error(f"no built-in skill named {args.name!r}; run `helix skills catalog`")
                return 1
            print(f"SKILL: {template.name}")
            print(f"description: {template.description}")
            print("prerequisites:")
            for prerequisite in template.prerequisites:
                print(f"  - {prerequisite}")
            bundles = [
                name for name, bundle in SKILL_BUNDLES.items()
                if template.name in bundle["skills"]
            ]
            print(f"bundles: {', '.join(bundles) or 'none'}")
            print("-" * 60)
            print(template.body)
            print(f"\nInstall with: helix skills install {template.name}")
            return 0

        print("Built-in Agent Skills:")
        for template in SKILL_LIBRARY.values():
            print(f"◆ {template.name} — {template.description}")
            print("  prerequisites: " + "; ".join(template.prerequisites))
        print("\nBundles:")
        for name, bundle in SKILL_BUNDLES.items():
            print(f"◆ {name} — {bundle['description']}")
            print("  skills: " + ", ".join(bundle["skills"]))
        print("\nInspect: helix skills catalog NAME")
        print("Install: helix skills install NAME | helix skills install --bundle NAME")
        return 0
    if action == "install":
        bundle_name = getattr(args, "bundle", None)
        if bool(args.name) == bool(bundle_name):
            ui.error("choose one skill name or --bundle NAME")
            return 2
        if bundle_name:
            bundle = SKILL_BUNDLES.get(bundle_name)
            if bundle is None:
                ui.error(f"unknown skill bundle {bundle_name!r}; run `helix skills catalog`")
                return 2
            names = list(bundle["skills"])
        else:
            names = [args.name]
        try:
            paths = install_library_skills(names, workspace, home)
        except (OSError, ValueError) as exc:
            ui.error(str(exc))
            return 1
        print("Installed built-in skills:")
        for path in paths:
            skill = SKILL_LIBRARY[path.parent.name]
            print(f"◆ {skill.name} — {skill.description}")
            print(f"  {path}")
        print("Use `helix skills list` to see installed local and shared skills.")
        return 0
    if action == "drafts":
        if args.name:
            try:
                text = read_skill_draft(args.name, home)
            except (OSError, ValueError) as exc:
                ui.error(str(exc))
                return 1
            print(text)
            return 0
        drafts = list_skill_drafts(home)
        if not drafts:
            print("No skill drafts. Successful tool workflows may offer one in interactive use.")
            return 0
        for name in drafts:
            try:
                text = read_skill_draft(name, home)
                _name, description, _body = validate_skill_text(text, expected_name=name)
                print(f"◆ {name} — {description}")
                print(f"  {home / 'skill-drafts' / name / 'SKILL.md'}")
            except (OSError, ValueError) as exc:
                print(f"◆ {name} — invalid draft: {exc}")
        return 0
    if action == "approve":
        if not args.name:
            ui.error("usage: helix skills approve NAME [--replace]")
            return 2
        try:
            path = approve_skill_draft(
                args.name, workspace, home, replace=getattr(args, "replace", False)
            )
        except (OSError, ValueError) as exc:
            ui.error(str(exc))
            return 1
        print(f"Activated approved skill: {path}")
        return 0
    if action == "discard":
        if not args.name:
            ui.error("usage: helix skills discard NAME")
            return 2
        try:
            discard_skill_draft(args.name, home)
        except (OSError, ValueError) as exc:
            ui.error(str(exc))
            return 1
        print(f"Discarded skill draft: {args.name}")
        return 0
    if not args.name:
        ui.error(f"usage: helix skills {action} NAME")
        return 2
    if action == "new":
        folder = workspace / ".helix" / "skills" / args.name
        try:
            path = create_skill(folder, args.name, args.description or "Use when ...")
        except ValueError as exc:
            ui.error(str(exc))
            return 2
        print(f"Created {path}")
        return 0
    if action == "show":
        found = {skill.name: skill for skill in discover(workspace, home)}
        skill = found.get(args.name)
        if skill is None:
            ui.error(f"no such skill: {args.name}")
            return 1
        print(f"SKILL: {skill.name}")
        print(f"description: {skill.description}")
        print(f"path: {skill.path}")
        print("-" * 60)
        print(skill.body)
        return 0
    return 0


def cmd_memory(args) -> int:
    memory = Memory(helix_home())
    print(f"memory file: {memory.memory_path}")
    print(f"user file:   {memory.user_path}")
    text = memory.prompt()
    if not text:
        print("No notes saved yet — ask the agent to remember something.")
        return 0
    print("-" * 60)
    print(text)
    return 0


def cmd_providers(args) -> int:
    print(f"{'PROVIDER':<12} {'ENV VAR':<22} {'DEFAULT MODEL':<26} NOTE")
    print("-" * 94)
    for name in sorted(PRESETS):
        preset = PRESETS[name]
        print(
            f"{name:<12} {preset.get('env', ''):<22} "
            f"{preset.get('model', ''):<26} {preset.get('note', '')}"
        )
    print()
    print("Aliases: " + ", ".join(f"{a}→{b}" for a, b in sorted(_aliases().items())))
    print("Use --provider NAME (and --model if you want a different model).")
    return 0


def _aliases():
    from helix.providers import ALIASES

    return ALIASES


def cmd_setup(args) -> int:
    """Guide a new user through provider setup and inspect local Helix state."""
    theme = ui.Theme()
    if not sys.stdin.isatty():
        ui.error("setup needs an interactive terminal; run `helix setup` from a terminal")
        return 2
    workspace = _workspace(getattr(args, "workspace", None))
    if workspace is None:
        return 2

    settings = load_settings()
    providers = sorted(PRESETS)
    ui.banner(theme)
    print(
        theme.paint(ui.AMBER, "  Setup", bold=True)
        + theme.paint(ui.MUTED, " · connect a model provider in four quick steps")
    )

    def step(number: int, title: str) -> None:
        print()
        print(
            theme.paint(ui.AMBER, f"  Step {number}/4", bold=True)
            + theme.paint(ui.MUTED, f" · {title}")
        )

    step(1, "Choose a provider")
    print(theme.paint(ui.MUTED, "    Enter a number or a provider name."))
    print()
    for index, name in enumerate(providers, 1):
        preset = PRESETS[name]
        current = theme.paint(ui.DARKGOLD, "  (current)") if name == settings.provider else ""
        print(
            f"  {theme.paint(ui.GOLD, f'{index:>2}')}  "
            f"{theme.paint(ui.TEXT, f'{name:<11}')} "
            f"{theme.paint(ui.MUTED, preset.get('note', ''))}{current}"
        )
    print()
    glyph = theme.paint(ui.AMBER, "  ❯ ", bold=True)

    try:
        choice = input(
            glyph + theme.paint(ui.TEXT, f"Provider [{settings.provider}]: ")
        ).strip()
        if not choice:
            provider_name = settings.provider
        elif choice.isdigit() and 1 <= int(choice) <= len(providers):
            provider_name = providers[int(choice) - 1]
        else:
            provider_name = normalize_provider(choice)
        if provider_name not in PRESETS:
            ui.error(f"unknown provider {choice!r}; choose from: {', '.join(providers)}")
            return 2

        preset = PRESETS[provider_name]
        same_provider = provider_name == settings.provider
        default_model = (settings.model if same_provider else None) or preset.get("model", "")
        step(2, "Pick a model")
        print(theme.paint(ui.MUTED, "    Press Enter to accept the default."))
        print()
        model_prompt = f"Model [{default_model}]: " if default_model else "Model: "
        model = input(glyph + theme.paint(ui.TEXT, model_prompt)).strip() or default_model
        if not model:
            ui.error("a model is required for this provider")
            return 2

        default_url = (
            settings.base_url if same_provider and settings.base_url
            else preset.get("base_url", "")
        )
        if provider_name == "custom":
            print()
            print(theme.paint(ui.MUTED, "    OpenAI-compatible endpoint base URL."))
            base_url = input(
                glyph + theme.paint(ui.TEXT, f"Base URL [{default_url}]: ")
            ).strip()
            base_url = base_url or default_url
        else:
            base_url = settings.base_url if same_provider else None

        candidate = Settings(**settings.__dict__)
        candidate.provider = provider_name
        candidate.model = model
        candidate.base_url = base_url or None
        saved_key = settings.api_key if same_provider else None
        # HELIX_API_KEY is loaded into Settings as an environment override; do
        # not copy an environment-provided secret into the config file.
        if os.getenv("HELIX_API_KEY") or provider_name == "ollama":
            saved_key = None
        candidate.api_key = saved_key

        step(3, "API key")
        if provider_name == "ollama":
            print(theme.paint(ui.MUTED, "    Ollama runs locally; no API key is needed."))
        else:
            print(theme.paint(ui.MUTED, "    Input is hidden. Leave empty to keep existing credentials."))
            entered_key = getpass.getpass(glyph + "API key: ").strip()
            if entered_key:
                candidate.api_key = entered_key

        resolved = resolve(candidate)
    except (EOFError, KeyboardInterrupt):
        print()
        ui.warn("setup cancelled; no settings were saved")
        return 130
    except ValueError as exc:
        ui.error(str(exc))
        return 2

    step(4, "Verify connection")
    provider_obj = make_provider(resolved, candidate)
    try:
        started = time.monotonic()
        with ui.Spinner(f"Checking {resolved.provider} · {resolved.model}", theme):
            provider_obj.complete(
                [Message(role="user", content="Reply with the single word: pong")],
                system="",
                tools=None,
                max_tokens=8,
            )
        elapsed = time.monotonic() - started
    except ProviderError as exc:
        status = f" (HTTP {exc.status})" if exc.status else ""
        ui.error(
            f"connection check failed for {resolved.provider}{status}; no settings were saved. "
            "Check the credentials, model, endpoint, and network, then run `helix setup` again."
        )
        return 1
    except (EOFError, KeyboardInterrupt):
        print()
        ui.warn("setup cancelled; no settings were saved")
        return 130

    print(theme.paint(ui.GREEN, f"  ✓ Connected in {elapsed:.1f}s"))
    try:
        path = save_settings(candidate)
    except OSError:
        ui.error("could not save Helix settings; no credentials were printed")
        return 1

    print()
    ui.panel(
        f"Helix Agent v{__version__}",
        [
            theme.paint(ui.MUTED, "Provider   ")
            + theme.paint(ui.AMBER, f"{resolved.provider} · {resolved.model}"),
            theme.paint(ui.MUTED, "Workspace  ") + theme.paint(ui.TEXT, str(workspace)),
            theme.paint(ui.MUTED, "Config     ") + theme.paint(ui.TEXT, str(path)),
        ],
        theme,
    )

    skills = discover(workspace, helix_home())
    print()
    print(theme.paint(ui.AMBER, "  Installed skills", bold=True))
    if skills:
        for skill in skills:
            print(
                "    "
                + theme.paint(ui.GOLD, skill.name)
                + "  "
                + theme.paint(ui.MUTED, skill.description)
            )
    else:
        print(theme.paint(ui.MUTED, "    none found in this workspace or ~/.helix/skills"))

    memory = Memory(helix_home())
    print()
    print(theme.paint(ui.AMBER, "  Persistent memory", bold=True))
    for label, memory_path in (("MEMORY.md", memory.memory_path), ("USER.md", memory.user_path)):
        state = "available" if memory_path.is_file() else "not created yet"
        print(
            "    "
            + theme.paint(ui.TEXT, f"{label}: {state}")
            + " "
            + theme.paint(ui.MUTED, f"({memory_path})")
        )
    print()
    ui.info("Setup complete — run `helix` to start chatting.")
    return 0

def cmd_tools(args) -> int:
    settings = load_settings()
    if args.allow_shell:
        settings.allow_shell = True
    workspace = Path.cwd().resolve()
    registry = ToolRegistry(workspace, allow_shell=settings.allow_shell)
    register_job_tools(registry, JobStore(helix_home()))
    print(f"workspace: {workspace}")
    print(f"shell: {'enabled' if settings.allow_shell else 'disabled (use --allow-shell or config allow_shell true)'}")
    print()
    for name in registry.names():
        tool = registry.get(name)
        flag = " [needs approval]" if tool and tool.needs_approval else ""
        print(f"◆ {name}{flag}")
        print(f"  {tool.description if tool else ''}")
    return 0


def cmd_config(args) -> int:
    action = args.config_command or "show"
    settings = load_settings()
    if action == "path":
        print(config_path())
        return 0
    if action == "show":
        theme = ui.Theme()
        print(theme.paint(ui.VIOLET, "helix config"))
        print(f"  file:         {config_path()}")
        preset = PRESETS.get(settings.provider) or {}
        env_name = preset.get("env", "")
        env_value = os.getenv(env_name, "") if env_name else ""
        if settings.api_key:
            key_value, source = settings.api_key, "config file"
        elif env_value:
            key_value, source = env_value, f"env:{env_name}"
        elif os.getenv("HELIX_API_KEY"):
            key_value, source = os.environ["HELIX_API_KEY"], "env:HELIX_API_KEY"
        else:
            key_value, source = "", "missing"
        print(f"  provider:     {settings.provider}")
        print(f"  api_key:      {mask_key(key_value)} ({source})")
        print(f"  base_url:     {settings.base_url or preset.get('base_url', '')} (default)")
        print(f"  max_steps:    {settings.max_steps}")
        print(f"  max_tokens:   {settings.max_tokens}")
        print(f"  temperature:  {settings.temperature}")
        print(f"  allow_shell:  {settings.allow_shell}")
        print(f"  typewriter:   {settings.typewriter}")
        print(f"  stream:       {settings.stream}")
        mcp_names = ", ".join(sorted(settings.mcp_servers or {})) or "(none)"
        print(f"  mcp_servers:  {mcp_names}")
        gateway_names = (
            ", ".join(sorted(settings.gateway or {})) if isinstance(settings.gateway, dict) else "(none)"
        ) or "(none)"
        print(f"  gateway:      {gateway_names}")
        print(f"  system:       {settings.system[:70]}{'…' if len(settings.system) > 70 else ''}")
        return 0
    if action == "set":
        if not args.key or args.value is None:
            ui.error("usage: helix config set KEY VALUE")
            return 2
        if args.key not in CONFIG_KEYS:
            ui.error(f"unknown setting {args.key!r}; choose from: {', '.join(CONFIG_KEYS)}")
            return 2
        try:
            value = _coerce(args.key, args.value)
        except ValueError as exc:
            ui.error(f"invalid value for {args.key}: {exc}")
            return 2
        if args.key == "provider":
            keyname = normalize_provider(value)
            if keyname not in PRESETS:
                ui.error(
                    f"unknown provider {value!r}; choose from: {', '.join(sorted(PRESETS))}"
                )
                return 2
            value = keyname
        setattr(settings, args.key, value)
        path = save_settings(settings)
        print(f"Saved {args.key} to {path}")
        return 0
    return 0


def cmd_sessions(args) -> int:
    store = SessionStore(sessions_dir())
    action = args.sessions_command or "list"
    if action == "list":
        rows = store.list()
        if not rows:
            print("No saved sessions.")
            return 0
        print(f"{'NAME':<24} {'MSGS':>5}  {'SAVED':<20} MODEL")
        print("-" * 78)
        for row in rows:
            saved = (
                datetime.fromtimestamp(row["saved_at"]).strftime("%Y-%m-%d %H:%M:%S")
                if row["saved_at"]
                else "-"
            )
            model = f"{row['provider']} · {row['model']}".strip(" ·")
            print(f"{row['name']:<24} {row['messages']:>5}  {saved:<20} {model}")
        return 0
    if not args.name:
        ui.error(f"usage: helix sessions {action} NAME")
        return 2
    if action == "show":
        try:
            data = store.load(args.name)
        except SessionError as exc:
            ui.error(str(exc))
            return 1
        meta = data.get("meta") or {}
        print(
            f"Session {args.name} — {len(data['messages'])} message(s) — "
            f"{meta.get('provider', '?')} · {meta.get('model', '?')}"
        )
        print("-" * 60)
        for message in data["messages"]:
            if message.role == "assistant":
                text = message.content or ""
                print(f"assistant: {text[:200]}{'…' if len(text) > 200 else ''}")
                for call in message.tool_calls:
                    print(f"  ◆ tool: {call.name}")
            else:
                if message.content:
                    print(f"user: {message.content[:200]}{'…' if len(message.content) > 200 else ''}")
                for result in message.tool_results:
                    print(
                        f"  ↳ result: {result.get('name', '?')} "
                        f"(error={bool(result.get('is_error'))})"
                    )
        return 0
    if action == "export":
        try:
            print(store.export_text(args.name))
        except SessionError as exc:
            ui.error(str(exc))
            return 1
        return 0
    if action == "delete":
        try:
            store.delete(args.name)
        except SessionError as exc:
            ui.error(str(exc))
            return 1
        print(f"Deleted session {args.name}")
        return 0
    return 0


def cmd_search(args) -> int:
    """Search saved sessions: ``helix search QUERY``."""
    query = " ".join(getattr(args, "query", []) or []).strip()
    if not query:
        ui.error("usage: helix search QUERY")
        return 2
    store = SessionStore(sessions_dir())
    hits = store.search(query, limit=getattr(args, "limit", 20) or 20)
    if getattr(args, "json", False):
        print(json.dumps(hits, indent=2, ensure_ascii=False))
        return 0
    if not hits:
        ui.info(f"no saved messages match {query!r}")
        return 0
    theme = ui.Theme()
    for hit in hits:
        print(
            theme.paint(ui.GOLD, f"{hit['session']:<20}")
            + theme.paint(ui.MUTED, f"[{hit['role']}] ")
            + theme.paint(ui.TEXT, hit["snippet"])
        )
    return 0


def cmd_mcp(args) -> int:
    """List MCP servers/tools, or add/remove a server in the config."""
    settings = load_settings()
    action = getattr(args, "mcp_command", None) or "list"
    servers = dict(settings.mcp_servers or {})
    if action == "add":
        name = getattr(args, "name", None)
        command = list(getattr(args, "command", None) or [])
        if not name or not command:
            ui.error("usage: helix mcp add NAME COMMAND [ARGS...]")
            return 2
        if name in servers:
            ui.error(f"MCP server {name!r} already exists; remove it first")
            return 2
        servers[name] = {"command": command[0], "args": command[1:]}
        settings.mcp_servers = servers
        path = save_settings(settings)
        print(f"Saved MCP server {name!r} to {path}")
        return 0
    if action == "remove":
        name = getattr(args, "name", None)
        if not name:
            ui.error("usage: helix mcp remove NAME")
            return 2
        if name not in servers:
            ui.error(f"no MCP server named {name!r}")
            return 1
        servers.pop(name)
        settings.mcp_servers = servers
        save_settings(settings)
        print(f"Removed MCP server {name!r}")
        return 0
    if not servers:
        print("No MCP servers configured. Add one with: helix mcp add NAME COMMAND [ARGS...]")
        return 0
    from helix.mcp import MCPManager

    manager = MCPManager(servers)
    errors = manager.start_all()
    for problem in errors:
        ui.warn(f"MCP server {problem}")
    lines = mcp_tool_summary(manager)
    manager.close()
    for line in lines:
        print(line)
    return 1 if errors else 0


def cmd_gateway(args) -> int:
    """Run a chat gateway (Telegram long polling) against Helix."""
    platform = (getattr(args, "platform", None) or "telegram").lower()
    if platform != "telegram":
        ui.error("only the telegram gateway is supported right now")
        return 2
    settings = load_settings()
    if getattr(args, "allow_shell", False):
        settings.allow_shell = True
    workspace = _workspace(getattr(args, "workspace", None))
    if workspace is None:
        return 2
    config = settings.gateway if isinstance(settings.gateway, dict) else {}
    telegram_conf = config.get("telegram")
    telegram = telegram_conf if isinstance(telegram_conf, dict) else {}
    env_name = str(telegram.get("token_env") or "TELEGRAM_BOT_TOKEN")
    token = (
        getattr(args, "token", None)
        or os.getenv(env_name)
        or telegram.get("token")
        or ""
    ).strip()
    if not token:
        ui.error(
            f"no Telegram bot token found: set {env_name} or pass --token TOKEN"
        )
        return 2
    try:
        client = TelegramClient(token)
    except ValueError as exc:
        ui.error(str(exc))
        return 2
    store = SessionStore(sessions_dir())
    cached = []

    def factory():
        if not cached:
            cached.append(
                _build_agent(settings, workspace, auto_approve=False, quiet=True)
            )
        return cached[0]

    responder = ChatResponder(factory, store)
    ui.info(f"Telegram gateway running for {workspace} — press Ctrl+C to stop")
    try:
        run_telegram(client, responder)
    except KeyboardInterrupt:
        print()
    ui.info("gateway stopped")
    return 0


def cmd_web(args) -> int:
    """Serve the local browser UI (``helix web``)."""
    settings = load_settings()
    if getattr(args, "allow_shell", False):
        settings.allow_shell = True
    if getattr(args, "max_steps", None):
        settings.max_steps = args.max_steps
    if getattr(args, "temperature", None) is not None:
        settings.temperature = args.temperature
    workspace = _workspace(getattr(args, "workspace", None))
    if workspace is None:
        return 2
    update_check.prefetch()
    store = SessionStore(sessions_dir())
    host = getattr(args, "host", None) or webui.DEFAULT_HOST
    port = getattr(args, "port", None)
    if port is None:
        port = webui.DEFAULT_PORT

    def factory():
        return _build_agent(
            settings,
            workspace,
            auto_approve=bool(getattr(args, "yes", False)),
            interactive=False,
            quiet=True,
            provider=getattr(args, "provider", None),
            model=getattr(args, "model", None),
            api_key=getattr(args, "api_key", None),
            base_url=getattr(args, "base_url", None),
        )

    app = webui.WebApp(factory, store, workspace, settings)
    theme = ui.Theme()

    def on_ready(url: str) -> None:
        print()
        print(theme.paint(ui.AMBER, f"  {ui.BRAND_GLYPH} Helix web UI  {theme.paint(ui.GOLD, url, bold=True)}"))
        print(theme.paint(ui.MUTED, f"  workspace: {workspace}"))
        print(theme.paint(ui.MUTED, "  press Ctrl+C to stop the server"))
        if settings.allow_shell and not getattr(args, "yes", False):
            print(theme.paint(
                ui.YELLOW,
                "  shell tool is enabled but not auto-approved; restart with --yes to allow commands in the browser",
            ))
        print()

    try:
        webui.serve(
            app,
            host=host,
            port=port,
            open_browser=not getattr(args, "no_open", False),
            on_ready=on_ready,
        )
    except OSError as exc:
        ui.error(f"could not start web UI on {host}:{port}: {exc}")
        return 1
    ui.info("web UI stopped")
    return 0


def cmd_jobs(args) -> int:
    store = JobStore(helix_home())
    action = args.jobs_command or "list"
    if action == "list":
        try:
            jobs = store.list_jobs()
        except JobError as exc:
            ui.error(str(exc))
            return 1
        if not jobs:
            print(
                "No scheduled jobs. Create a recurring job with `helix jobs add NAME "
                "--every 1h --prompt TEXT` or a one-time job with `helix jobs add-once NAME "
                "--at TIMESTAMP --prompt TEXT`."
            )
            return 0
        print(
            f"{'NAME':<20} {'INTERVAL':<10} {'RETRIES/BACKOFF':<16} "
            f"{'TIMEOUT':<10} {'STATE':<10} NEXT ACTION  LAST"
        )
        print("-" * 112)
        for job in jobs:
            one_time = bool(job.get("one_time"))
            if job.get("active_run_id"):
                state = "running"
                action = f"running attempt {job.get('active_attempt') or 1}"
                if one_time:
                    due = datetime.fromtimestamp(float(job["next_run_at"])).astimezone().strftime(
                        "%Y-%m-%d %H:%M:%S %Z"
                    )
                    action += f"; due at {due}"
            elif one_time:
                due = datetime.fromtimestamp(float(job["next_run_at"])).astimezone().strftime(
                    "%Y-%m-%d %H:%M:%S %Z"
                )
                if job.get("last_run_at") is not None:
                    state = "done"
                    action = f"completed {job.get('last_status') or 'unknown'}; due at {due}"
                else:
                    state = "enabled" if job.get("enabled") else "paused"
                    action = f"one-time due at {due}"
            else:
                state = "enabled" if job.get("enabled") else "paused"
                retry_at = job.get("next_retry_at")
                if retry_at is not None:
                    due = datetime.fromtimestamp(float(retry_at)).astimezone().strftime(
                        "%Y-%m-%d %H:%M:%S %Z"
                    )
                    action = f"retry attempt {job.get('retry_attempt') or 2} at {due}"
                else:
                    due = datetime.fromtimestamp(float(job["next_run_at"])).astimezone().strftime(
                        "%Y-%m-%d %H:%M:%S %Z"
                    )
                    action = f"regular schedule at {due}"
            retries = int(job.get("max_retries", 0))
            backoff = format_interval(int(job.get("retry_backoff_seconds", 60)))
            timeout_seconds = job.get("timeout_seconds")
            timeout = (
                format_interval(int(timeout_seconds)) if timeout_seconds is not None else "none"
            )
            interval = "once" if one_time else format_interval(int(job["every_seconds"]))
            print(
                f"{job['name']:<20} {interval:<10} "
                f"{retries} / {backoff:<12} {timeout:<10} {state:<10} {action}  "
                f"{job.get('last_status') or 'never'}"
            )
        return 0

    if action == "add":
        if not args.name or not args.every or not args.prompt:
            ui.error(
                "usage: helix jobs add NAME --every 15m --prompt TEXT "
                "[--workspace PATH] [--retries N] [--retry-backoff 1m] [--timeout 1h]"
            )
            return 2
        try:
            job = store.add_job(
                args.name,
                args.prompt,
                parse_interval(args.every),
                Path(args.workspace or os.getcwd()),
                args.retries if args.retries is not None else 0,
                parse_interval(
                    args.retry_backoff if args.retry_backoff is not None else "1m"
                ),
                timeout_seconds=(
                    parse_interval(args.timeout) if args.timeout is not None else None
                ),
            )
        except (OSError, JobError) as exc:
            ui.error(str(exc))
            return 2
        print(
            f"Scheduled {job['name']} every {format_interval(job['every_seconds'])}; "
            f"first run at {datetime.fromtimestamp(job['next_run_at']).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}"
        )
        if job["max_retries"]:
            print(
                f"Up to {job['max_retries']} retries after failures, "
                f"with {format_interval(job['retry_backoff_seconds'])} backoff."
            )
        if job.get("timeout_seconds") is not None:
            print(f"Maximum run duration: {format_interval(job['timeout_seconds'])}.")
        print("Keep it running with `helix scheduler`.")
        return 0

    if action == "add-once":
        if not args.name or not args.at or not args.prompt:
            ui.error(
                "usage: helix jobs add-once NAME --at TIMESTAMP --prompt TEXT "
                "[--workspace PATH]"
            )
            return 2
        try:
            job = store.add_one_time_job(
                args.name,
                args.prompt,
                args.at,
                Path(args.workspace or os.getcwd()),
            )
        except (OSError, JobError) as exc:
            ui.error(str(exc))
            return 2
        due = datetime.fromtimestamp(float(job["next_run_at"])).astimezone().strftime(
            "%Y-%m-%d %H:%M:%S %Z"
        )
        print(
            f"Scheduled one-time job {job['name']} for {job['one_time_at']} "
            f"({due} local time)."
        )
        print("It will run once when due; keep it running with `helix scheduler`.")
        return 0

    if action == "edit":
        changes = (
            args.prompt is not None
            or args.every is not None
            or args.workspace is not None
            or args.retries is not None
            or args.retry_backoff is not None
            or args.timeout is not None
            or args.paused
        )
        if not changes:
            ui.error(
                "usage: helix jobs edit NAME [--prompt TEXT] [--every 15m] "
                "[--workspace PATH] [--retries N] [--retry-backoff 1m] "
                "[--timeout 1h] [--paused]"
            )
            return 2
        try:
            job = store.edit_job(
                args.name,
                prompt=args.prompt,
                every_seconds=(
                    parse_interval(args.every) if args.every is not None else None
                ),
                workspace=Path(args.workspace) if args.workspace is not None else None,
                max_retries=args.retries,
                retry_backoff_seconds=(
                    parse_interval(args.retry_backoff)
                    if args.retry_backoff is not None else None
                ),
                timeout_seconds=(
                    parse_interval(args.timeout) if args.timeout is not None else None
                ),
                paused=args.paused,
            )
        except (OSError, JobError) as exc:
            ui.error(str(exc))
            return 1

        interval = (
            format_interval(int(job["every_seconds"]))
            if job.get("every_seconds") is not None else "one-time"
        )
        timeout = (
            format_interval(int(job["timeout_seconds"]))
            if job.get("timeout_seconds") is not None else "none"
        )
        next_run = datetime.fromtimestamp(float(job["next_run_at"])).astimezone().strftime(
            "%Y-%m-%d %H:%M:%S %Z"
        )
        print(f"Updated job {job['name']}:")
        print(f"  prompt: {job['prompt']}")
        print(f"  interval: {interval}")
        print(f"  workspace: {job['workspace']}")
        print(
            f"  retries: {job.get('max_retries', 0)}; backoff: "
            f"{format_interval(int(job.get('retry_backoff_seconds', 60)))}"
        )
        print(f"  timeout: {timeout}")
        print(f"  state: {'enabled' if job.get('enabled') else 'paused'}")
        print(f"  next run: {next_run}")
        return 0

    if action == "export":
        if not args.name:
            ui.error("usage: helix jobs export PATH.json")
            return 2
        path = Path(args.name).expanduser()
        created = False
        try:
            payload = store.export_definitions()
            serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
            descriptor = os.open(
                path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600 if os.name == "posix" else 0o666,
            )
            created = True
            with os.fdopen(descriptor, "w", encoding="utf-8") as export_file:
                export_file.write(serialized)
        except (OSError, TypeError, ValueError) as exc:
            if created:
                try:
                    path.unlink()
                except OSError:
                    pass
            ui.error(str(exc))
            return 1
        print(f"Exported {len(payload['jobs'])} job(s) to {path}")
        return 0

    if action == "import":
        if not args.name:
            ui.error("usage: helix jobs import PATH.json")
            return 2
        path = Path(args.name).expanduser()
        try:
            with path.open("r", encoding="utf-8") as import_file:
                payload = json.load(import_file)
            imported = store.import_definitions(payload)
        except (OSError, ValueError) as exc:
            ui.error(str(exc))
            return 1
        names = ", ".join(job["name"] for job in imported)
        print(f"Imported {len(imported)} job(s)" + (f": {names}" if names else "."))
        return 0

    if not args.name:
        ui.error(f"usage: helix jobs {action} NAME")
        return 2
    try:
        if action == "pause":
            store.set_enabled(args.name, False)
            print(f"Paused job {args.name}")
            return 0
        if action == "resume":
            store.set_enabled(args.name, True)
            print(f"Resumed job {args.name}")
            return 0
        if action == "remove":
            store.remove_job(args.name)
            print(f"Removed job {args.name}; its run history is retained.")
            return 0
        if action == "cancel":
            run_id = store.request_cancel(args.name)
            print(f"Cancellation requested for job {args.name} (run {run_id[:8]}).")
            return 0
        if action == "run":
            run = JobRunner(store).run_now(args.name)
            print(f"Job {args.name}: {run['status']}")
            if run.get("output"):
                print(run["output"])
            return 0 if run["status"] == "succeeded" else 1
        if action == "history":
            runs = store.history(args.name)
            if not runs:
                print(f"No run history for {args.name}.")
                return 0
            for run in runs:
                retry_of = run.get("retry_of")
                relationship = f"; retry of {str(retry_of)[:8]}" if retry_of else ""
                print(
                    f"{run.get('started_at', '?')}  {run.get('status', '?')}  "
                    f"attempt {run.get('attempt', 1)}{relationship}  "
                    f"run {str(run.get('run_id', ''))[:8]}"
                )
                if run.get("output"):
                    print(run["output"])
                print()
            return 0
    except KeyboardInterrupt:
        print()
        ui.warn("job run interrupted")
        return 130
    except (OSError, JobError) as exc:
        ui.error(str(exc))
        return 1
    ui.error(f"unknown jobs command: {action}")
    return 2


def cmd_scheduler(args) -> int:
    previous_handler = signal.getsignal(signal.SIGTERM)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        run_scheduler(JobStore(helix_home()), args.poll_interval, args.workers)
    except KeyboardInterrupt:
        ui.info("scheduler stopped")
        return 0
    except (OSError, JobError) as exc:
        ui.error(str(exc))
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    return 0


def cmd_doctor(args) -> int:
    settings = load_settings()
    problems = 0
    print(f"config file:  {config_path()} ({'exists' if config_path().exists() else 'not created yet — defaults in use'})")
    print(f"session dir:  {sessions_dir()} ({'exists' if sessions_dir().exists() else 'created on first save'})")
    try:
        resolved = resolve(
            settings,
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
        )
    except ValueError as exc:
        ui.error(str(exc))
        return 1
    print(f"provider:     {resolved.provider}")
    print(f"model:        {resolved.model}")
    print(f"base url:     {resolved.base_url}")
    print(f"api key:      {mask_key(resolved.api_key)} ({resolved.api_key_source})")
    if not resolved.api_key and resolved.provider not in ("ollama", "custom"):
        ui.warn(f"no API key set — export {resolved.api_key_env}")
        problems += 1
    workspace = Path.cwd().resolve()
    registry = ToolRegistry(workspace, allow_shell=settings.allow_shell)
    print(f"workspace:    {workspace}")
    print(
        f"tools:        {', '.join(registry.names())} "
        f"(shell {'on' if settings.allow_shell else 'off'})"
    )
    if args.ping:
        provider_obj = make_provider(resolved, settings)
        theme = ui.Theme()
        turn = None
        with ui.Spinner(f"pinging {resolved.provider} · {resolved.model}", theme):
            try:
                turn = provider_obj.complete(
                    [Message(role="user", content="Reply with the single word: pong")],
                    system="",
                    tools=None,
                    max_tokens=8,
                )
            except ProviderError as exc:
                ui.error(str(exc))
                problems += 1
        if turn is not None:
            print(f"ping:         {turn.text.strip() or '(empty reply)'}")
    return 1 if problems else 0


def cmd_update(args) -> int:
    """Update the installer checkout (``~/.helix/app``) or the current git checkout."""
    app_dir = helix_home() / "app"
    branch = getattr(args, "branch", None) or os.getenv("HELIX_BRANCH") or "main"
    managed = app_dir.is_dir()
    if managed:
        target = app_dir
    else:
        root = update_check.repo_root()
        if (root / ".git").is_dir() and shutil.which("git") is not None:
            target = root
        else:
            ui.error(
                f"no installer-managed Helix checkout found at {app_dir} "
                "and this is not a git checkout; reinstall with the one-line installer: "
                "curl -fsSL https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/install.sh | bash"
            )
            return 1
    if not (target / ".git").is_dir() or shutil.which("git") is None:
        ui.error(
            "this installation was downloaded as an archive; re-run the installer to update: "
            "curl -fsSL https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/install.sh | bash"
        )
        return 1

    def run(*arguments):
        return subprocess.run(
            ["git", "-C", str(target), *arguments],
            capture_output=True, text=True,
        )

    fetch = run("fetch", "--depth", "1", "origin", branch)
    if fetch.returncode != 0:
        ui.error(f"could not fetch {branch}: {(fetch.stderr or fetch.stdout).strip()[:300]}")
        return 1

    def short_head() -> str:
        completed = run("rev-parse", "--short=7", "HEAD")
        return completed.stdout.strip() if completed.returncode == 0 else ""

    before = short_head()
    count = run("rev-list", "--count", "HEAD..FETCH_HEAD")
    try:
        behind = int(count.stdout.strip() or "0") if count.returncode == 0 else 0
    except ValueError:
        behind = 0

    if managed:
        checkout = run("checkout", "--quiet", "-B", branch, "FETCH_HEAD")
        action = "checked out"
    else:
        if behind == 0:
            update_check.clear_cache()
            ui.info(f"Helix is already up to date ({before or 'local'} · {branch}).")
            return 0
        checkout = run("merge", "--ff-only", "FETCH_HEAD")
        action = "fast-forwarded"
    if checkout.returncode != 0:
        detail = (checkout.stderr or checkout.stdout).strip()[:300]
        ui.error(
            f"could not update {target} to {branch}: {detail}. "
            "Commit or stash local changes and run `git pull` manually."
        )
        return 1

    update_check.clear_cache()
    after = short_head()
    if managed:
        ui.info(f"Helix updated to the latest {branch}. Start a new session to use it.")
    else:
        commits = f" {behind} new commit{'s' if behind != 1 else ''}" if behind else ""
        changed = f" ({before} → {after}{commits})" if after and before != after else ""
        ui.info(
            f"Helix {action} to the latest {branch}{changed}. "
            "If you installed into a virtualenv, re-run `pip install .` and start a new session."
        )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="helix",
        description="Helix — a multi-provider tool-using AI agent for your shell",
    )
    parser.add_argument("--version", action="version", version=f"helix {__version__}")
    parser.add_argument(
        "--profile", default=None, metavar="NAME",
        help="Use a named profile (separate config, sessions, memory and skills)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask one question and exit")
    ask.add_argument("prompt", nargs="+")
    ask.add_argument("--session", default=None, help="Session name to load and save")
    ask.add_argument("--json", action="store_true", help="Print JSON (no animation)")
    ask.add_argument("--yes", action="store_true", help="Auto-approve shell commands")
    ask.add_argument("--allow-shell", action="store_true", help="Enable the shell tool")
    ask.add_argument("--no-shell", action="store_true", help="Disable the shell tool")
    ask.add_argument("--workspace", default=None, help="Workspace folder (default: cwd)")
    ask.add_argument(
        "--image", action="append", default=[], metavar="PATH",
        help="Attach an image (repeatable; model must support vision)",
    )
    ask.add_argument("--max-steps", type=int, default=None, help="Override max tool steps")
    ask.add_argument("--temperature", type=float, default=None, help="Override temperature")
    _provider_flags(ask)
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="Interactive chat with tools and sessions")
    chat.add_argument("--session", default=None, help="Session name (auto-saved)")
    chat.add_argument("--yes", action="store_true", help="Auto-approve shell commands")
    chat.add_argument("--allow-shell", action="store_true", help="Enable the shell tool")
    chat.add_argument("--workspace", default=None, help="Workspace folder (default: cwd)")
    chat.add_argument(
        "--image", action="append", default=[], metavar="PATH",
        help="Queue an image for your first prompt (repeatable)",
    )
    chat.add_argument("--max-steps", type=int, default=None, help="Override max tool steps")
    chat.add_argument("--temperature", type=float, default=None, help="Override temperature")
    _provider_flags(chat)
    chat.set_defaults(func=cmd_chat)

    providers = sub.add_parser("providers", help="List supported providers")
    providers.set_defaults(func=cmd_providers)

    skills = sub.add_parser("skills", help="Browse, install and manage Agent Skills")
    skills.add_argument(
        "skills_command",
        nargs="?",
        choices=["list", "show", "new", "catalog", "install", "drafts", "approve", "discard"],
        default="list",
    )
    skills.add_argument("name", nargs="?", default=None)
    skills.add_argument("--bundle", default=None, help="Install a built-in skill bundle")
    skills.add_argument("--description", default="", help="Description for `skills new`")
    skills.add_argument("--replace", action="store_true", help="Explicitly replace an installed skill when approving a draft")
    skills.add_argument("--workspace", default=None, help="Workspace folder (default: cwd)")
    skills.set_defaults(func=cmd_skills)

    memory = sub.add_parser("memory", help="Show the persistent MEMORY.md and USER.md notes")
    memory.set_defaults(func=cmd_memory)

    setup = sub.add_parser("setup", help="Guided first-run provider setup")
    setup.add_argument("--workspace", default=None, help="Workspace for installed-skill discovery")
    setup.set_defaults(func=cmd_setup)

    tools = sub.add_parser("tools", help="List available tools")
    tools.add_argument("--allow-shell", action="store_true", help="Include the shell tool")
    tools.set_defaults(func=cmd_tools)

    config = sub.add_parser("config", help="Show or change settings")
    config.add_argument(
        "config_command", nargs="?", choices=["show", "set", "path"], default="show"
    )
    config.add_argument("key", nargs="?", default=None)
    config.add_argument("value", nargs="?", default=None)
    config.set_defaults(func=cmd_config)

    sessions = sub.add_parser("sessions", help="Manage saved sessions")
    sessions.add_argument(
        "sessions_command",
        nargs="?",
        choices=["list", "show", "export", "delete"],
        default="list",
    )
    sessions.add_argument("name", nargs="?", default=None)
    sessions.set_defaults(func=cmd_sessions)

    search = sub.add_parser("search", help="Search all saved sessions")
    search.add_argument("query", nargs="+", help="Words or phrase to search for")
    search.add_argument("--limit", type=int, default=20, help="Maximum hits (default 20)")
    search.add_argument("--json", action="store_true", help="Print JSON hits")
    search.set_defaults(func=cmd_search)

    mcp = sub.add_parser("mcp", help="List, add or remove MCP servers")
    mcp.add_argument(
        "mcp_command",
        nargs="?",
        choices=["list", "add", "remove"],
        default="list",
    )
    mcp.add_argument("name", nargs="?", default=None)
    mcp.add_argument(
        "command", nargs=argparse.REMAINDER,
        help="Command and arguments for `mcp add`",
    )
    mcp.set_defaults(func=cmd_mcp)

    gateway = sub.add_parser("gateway", help="Run a chat gateway (Telegram)")
    gateway.add_argument(
        "platform", nargs="?", default="telegram",
        choices=["telegram"], help="Gateway platform (default: telegram)",
    )
    gateway.add_argument("--token", default=None, help="Bot token (overrides env/config)")
    gateway.add_argument("--workspace", default=None, help="Workspace folder (default: cwd)")
    gateway.add_argument(
        "--allow-shell", action="store_true", help="Enable the shell tool for chats"
    )
    gateway.set_defaults(func=cmd_gateway)

    web = sub.add_parser("web", help="Start the local browser UI for Helix")
    web.add_argument("--host", default=webui.DEFAULT_HOST, help="Bind address (default 127.0.0.1)")
    web.add_argument(
        "--port", type=int, default=webui.DEFAULT_PORT,
        help=f"Port (default {webui.DEFAULT_PORT}; 0 picks a free port)",
    )
    web.add_argument("--no-open", action="store_true", help="Do not open a browser automatically")
    web.add_argument("--yes", action="store_true", help="Auto-approve shell commands in the browser")
    web.add_argument("--allow-shell", action="store_true", help="Enable the shell tool")
    web.add_argument("--workspace", default=None, help="Workspace folder (default: cwd)")
    web.add_argument("--max-steps", type=int, default=None, help="Override max tool steps")
    web.add_argument("--temperature", type=float, default=None, help="Override temperature")
    _provider_flags(web)
    web.set_defaults(func=cmd_web)

    jobs = sub.add_parser("jobs", help="Create and manage scheduled agent jobs")
    jobs.add_argument(
        "jobs_command",
        nargs="?",
        choices=[
            "list", "add", "add-once", "edit", "pause", "resume", "run", "cancel", "remove", "history",
            "export", "import",
        ],
        default="list",
    )
    jobs.add_argument("name", nargs="?", default=None)
    jobs.add_argument("--every", default=None, help="Repeat interval (for example 15m or 2h)")
    jobs.add_argument(
        "--at", default=None,
        help="One-time run time as an ISO-8601 timestamp with a timezone",
    )
    jobs.add_argument("--prompt", default=None, help="Prompt to send to the configured agent")
    jobs.add_argument("--workspace", default=None, help="Job workspace (default: cwd)")
    jobs.add_argument(
        "--retries", type=int, default=None,
        help="Maximum retries after a failed run (0-10; default: 0)",
    )
    jobs.add_argument(
        "--retry-backoff", default=None,
        help="Delay before retrying (1s-30d; default: 1m)",
    )
    jobs.add_argument(
        "--timeout", default=None,
        help="Maximum run duration (1s-30d; no limit by default)",
    )
    jobs.add_argument(
        "--paused", action="store_true",
        help="Pause the job after editing it",
    )
    jobs.set_defaults(func=cmd_jobs)

    scheduler = sub.add_parser("scheduler", help="Run due recurring jobs in the foreground")
    scheduler.add_argument(
        "--poll-interval", type=float, default=2.0,
        help="Seconds between schedule checks (0.1-60; default: 2)",
    )
    scheduler.add_argument(
        "--workers", type=int, default=4,
        help="Maximum number of concurrent jobs (1-32; default: 4)",
    )
    scheduler.set_defaults(func=cmd_scheduler)

    doctor = sub.add_parser("doctor", help="Check configuration and API keys")
    doctor.add_argument("--ping", action="store_true", help="Send a tiny test request")
    _provider_flags(doctor)
    doctor.set_defaults(func=cmd_doctor)

    update = sub.add_parser("update", help="Update an installer-managed Helix checkout")
    update.add_argument("--branch", default=None, help="Branch or tag to switch to (default: main)")
    update.set_defaults(func=cmd_update)

    version = sub.add_parser("version", help="Print the Helix version")
    version.set_defaults(
        func=lambda _args: (print(f"helix {__version__}"), 0)[1]
    )

    if argv is None:
        argv = sys.argv[1:]
    else:
        argv = list(argv)
    if not argv:
        argv = ["chat" if config_path().is_file() else "setup"]

    args = parser.parse_args(argv)
    if getattr(args, "profile", None):
        os.environ["HELIX_PROFILE"] = args.profile
    return args.func(args)
