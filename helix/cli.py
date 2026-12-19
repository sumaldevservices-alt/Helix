"""Command-line interface for Helix, a multi-provider tool-using AI agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from helix import __version__, ui
from helix.agent import Agent, AgentConfig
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
from helix.memory import Memory
from helix.prompt import build_system
from helix.providers import PRESETS, Message, ProviderError, normalize_provider
from helix.sessions import SessionError, SessionStore, message_to_dict
from helix.skills import create_skill, discover
from helix.tools import ToolRegistry

HELP_LINES = [
    "/tools             list the tools the agent can call",
    "/skills            list installed skills (SKILL.md)",
    "/undo              remove the last prompt and its replies",
    "/retry             re-run the last prompt",
    "/provider NAME     switch provider (clears the conversation)",
    "/model NAME        switch model",
    "/shell on|off      enable or disable the shell tool",
    "/save [NAME]       save the conversation as a session",
    "/load NAME         load a saved session",
    "/sessions          list saved sessions",
    "/clear             clear the conversation",
    "/help              show this help",
    "/exit              quit",
]


def _strip_last_turn(messages: List[Message]):
    """Drop the last user prompt and everything after it.

    Returns ``(trimmed_messages, prompt_text)``; ``prompt_text`` is empty when
    there is no user prompt left to undo or retry.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role == "user" and message.content and not message.tool_results:
            return messages[:index], message.content
    return [], ""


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
        agent.ask_approval = ui.confirm if interactive else None
        agent.on_text = lambda text: ui.print_assistant(
            text, animate=settings.typewriter, theme=theme
        )
        agent.on_tool_call = lambda call: ui.print_tool_call(
            call.name, call.arguments, theme
        )
        agent.on_tool_result = lambda call, content, is_error: ui.print_tool_result(
            content, is_error, theme
        )
        agent.thinking = lambda label: ui.Spinner(label, theme)
    return agent, resolved


def _workspace(raw: Optional[str]) -> Optional[Path]:
    workspace = Path(raw or os.getcwd()).resolve()
    if not workspace.is_dir():
        ui.error(f"workspace is not a directory: {workspace}")
        return None
    return workspace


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
        messages = agent.run(prompt, history=history)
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

    ui.banner()
    theme = ui.Theme()

    def status() -> None:
        ui.info(
            f"{resolved.provider} · {resolved.model} · workspace {workspace} · "
            f"shell {'on' if settings.allow_shell else 'off'} · session {session or '(none)'}"
        )
        print(theme.paint(ui.MUTED, "  /help for commands and status commands"))

    status()
    if messages:
        ui.info(f"resumed session {session} with {len(messages)} message(s)")

    while True:
        try:
            line = input(theme.paint(ui.VIOLET, "you › "))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        line = line.strip()
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            print(theme.paint(ui.CYAN, "commands"))
            for row in HELP_LINES:
                print("  " + row)
            continue
        if line == "/clear":
            messages = []
            ui.info("conversation cleared")
            continue
        if line == "/tools":
            for name in agent.registry.names():
                tool = agent.registry.get(name)
                flag = " (needs approval)" if tool and tool.needs_approval else ""
                print(f"  {theme.paint(ui.CYAN, name)}{flag} — {tool.description if tool else ''}")
            continue
        if line == "/skills":
            found = discover(workspace, helix_home())
            if not found:
                print("  no skills found (add .helix/skills/<name>/SKILL.md)")
            for skill in found:
                print(f"  {theme.paint(ui.CYAN, skill.name)} — {skill.description}")
            continue
        if line == "/undo":
            trimmed, prompt_text = _strip_last_turn(messages)
            if not prompt_text:
                ui.warn("nothing to undo")
                continue
            messages = trimmed
            ui.info(f"removed last turn: {prompt_text[:80]}")
            continue
        if line == "/retry":
            trimmed, prompt_text = _strip_last_turn(messages)
            if not prompt_text:
                ui.warn("nothing to retry")
                continue
            messages = trimmed
            ui.info(f"retrying: {prompt_text[:80]}")
            try:
                messages = agent.run(prompt_text, history=messages)
            except KeyboardInterrupt:
                print()
                ui.warn("interrupted")
            continue
        if line == "/sessions":
            rows = store.list()
            if not rows:
                print("  no saved sessions")
            for row in rows:
                print(f"  {row['name']:<24} {row['messages']:>4} message(s)  {row['provider']} {row['model']}".rstrip())
            continue
        if line.startswith("/"):
            command, _, argument = line.partition(" ")
            argument = argument.strip()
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

        try:
            messages = agent.run(line, history=messages)
        except KeyboardInterrupt:
            print()
            ui.warn("interrupted")
            continue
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
    ui.info("bye ✦")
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
            print('Create one with: helix skills new my-skill --description "Use when ..."')
            return 0
        for skill in found:
            print(f"◆ {skill.name}")
            print(f"  {skill.description}")
            print(f"  {skill.path}")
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


def cmd_tools(args) -> int:
    settings = load_settings()
    if args.allow_shell:
        settings.allow_shell = True
    workspace = Path.cwd().resolve()
    registry = ToolRegistry(workspace, allow_shell=settings.allow_shell)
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="helix",
        description="Helix — a multi-provider tool-using AI agent for your shell",
    )
    parser.add_argument("--version", action="version", version=f"helix {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask one question and exit")
    ask.add_argument("prompt", nargs="+")
    ask.add_argument("--session", default=None, help="Session name to load and save")
    ask.add_argument("--json", action="store_true", help="Print JSON (no animation)")
    ask.add_argument("--yes", action="store_true", help="Auto-approve shell commands")
    ask.add_argument("--allow-shell", action="store_true", help="Enable the shell tool")
    ask.add_argument("--no-shell", action="store_true", help="Disable the shell tool")
    ask.add_argument("--workspace", default=None, help="Workspace folder (default: cwd)")
    ask.add_argument("--max-steps", type=int, default=None, help="Override max tool steps")
    ask.add_argument("--temperature", type=float, default=None, help="Override temperature")
    _provider_flags(ask)
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="Interactive chat with tools and sessions")
    chat.add_argument("--session", default=None, help="Session name (auto-saved)")
    chat.add_argument("--yes", action="store_true", help="Auto-approve shell commands")
    chat.add_argument("--allow-shell", action="store_true", help="Enable the shell tool")
    chat.add_argument("--workspace", default=None, help="Workspace folder (default: cwd)")
    chat.add_argument("--max-steps", type=int, default=None, help="Override max tool steps")
    chat.add_argument("--temperature", type=float, default=None, help="Override temperature")
    _provider_flags(chat)
    chat.set_defaults(func=cmd_chat)

    providers = sub.add_parser("providers", help="List supported providers")
    providers.set_defaults(func=cmd_providers)

    skills = sub.add_parser("skills", help="List, show or create Agent Skills (SKILL.md)")
    skills.add_argument(
        "skills_command", nargs="?", choices=["list", "show", "new"], default="list"
    )
    skills.add_argument("name", nargs="?", default=None)
    skills.add_argument("--description", default="", help="Description for `skills new`")
    skills.add_argument("--workspace", default=None, help="Workspace folder (default: cwd)")
    skills.set_defaults(func=cmd_skills)

    memory = sub.add_parser("memory", help="Show the persistent MEMORY.md and USER.md notes")
    memory.set_defaults(func=cmd_memory)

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

    doctor = sub.add_parser("doctor", help="Check configuration and API keys")
    doctor.add_argument("--ping", action="store_true", help="Send a tiny test request")
    _provider_flags(doctor)
    doctor.set_defaults(func=cmd_doctor)

    version = sub.add_parser("version", help="Print the Helix version")
    version.set_defaults(
        func=lambda _args: (print(f"helix {__version__}"), 0)[1]
    )

    args = parser.parse_args(argv)
    return args.func(args)
