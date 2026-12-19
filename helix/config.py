"""Settings, config file and environment resolution for Helix."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from helix.providers import PRESETS, build_provider, normalize_provider

CONFIG_KEYS = (
    "provider",
    "model",
    "api_key",
    "base_url",
    "max_steps",
    "max_tokens",
    "temperature",
    "system",
    "allow_shell",
    "typewriter",
    "stream",
    "mcp_servers",
    "gateway",
)

DEFAULT_SYSTEM = (
    "You are Helix, a careful, tool-using AI agent. "
    "Think briefly, use tools when they help, and give concise, accurate answers."
)


@dataclass
class Settings:
    provider: str = "anthropic"
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_steps: int = 12
    max_tokens: int = 2048
    temperature: float = 0.7
    system: str = DEFAULT_SYSTEM
    allow_shell: bool = False
    typewriter: bool = True
    stream: bool = True
    #: MCP servers keyed by name: {"name": {"command": "...", "args": [...], "env": {...}}}
    mcp_servers: Dict[str, Any] = field(default_factory=dict)
    #: Gateway settings, for example {"telegram": {"token_env": "TELEGRAM_BOT_TOKEN"}}
    gateway: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Resolved:
    provider: str
    model: str
    api_key: str
    base_url: str
    api_key_env: str
    api_key_source: str


def helix_home() -> Path:
    """Root data directory: ``HELIX_HOME``, or ``~/.helix``.

    Named profiles live under ``<root>/profiles/<name>`` and are selected with
    ``HELIX_PROFILE`` or ``helix --profile NAME``; each profile keeps its own
    config, sessions, memory and skills.
    """
    root = Path(os.path.expanduser(os.getenv("HELIX_HOME") or "~/.helix"))
    profile = (os.getenv("HELIX_PROFILE") or "").strip()
    if profile and profile != "default":
        root = root / "profiles" / profile
    return root


def config_path() -> Path:
    return helix_home() / "config.json"


def sessions_dir() -> Path:
    return helix_home() / "sessions"


def _coerce(key: str, value: str) -> Any:
    if key in ("max_steps", "max_tokens"):
        return int(value)
    if key == "temperature":
        return float(value)
    if key in ("allow_shell", "typewriter", "stream"):
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if key in ("mcp_servers", "gateway"):
        try:
            parsed = json.loads(value)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"expected a JSON object: {exc}")
        if not isinstance(parsed, dict):
            raise ValueError("expected a JSON object")
        return parsed
    return value


ENV_MAP = {
    "HELIX_PROVIDER": "provider",
    "HELIX_MODEL": "model",
    "HELIX_API_KEY": "api_key",
    "HELIX_BASE_URL": "base_url",
    "HELIX_MAX_STEPS": "max_steps",
    "HELIX_MAX_TOKENS": "max_tokens",
    "HELIX_TEMPERATURE": "temperature",
    "HELIX_SYSTEM": "system",
    "HELIX_ALLOW_SHELL": "allow_shell",
    "HELIX_TYPEWRITER": "typewriter",
    "HELIX_STREAM": "stream",
}


def load_settings() -> Settings:
    settings = Settings()
    path = config_path()
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            data = {}
        if isinstance(data, dict):
            for key in CONFIG_KEYS:
                if data.get(key) is not None:
                    setattr(settings, key, data[key])
    for env_name, key in ENV_MAP.items():
        raw = os.getenv(env_name)
        if raw not in (None, ""):
            try:
                setattr(settings, key, _coerce(key, raw))
            except ValueError:
                pass
    settings.provider = normalize_provider(settings.provider)
    return settings


def save_settings(settings: Settings) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    if os.name == "posix":
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(asdict(settings), f, indent=2)
                f.write("\n")
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(settings), f, indent=2)
            f.write("\n")
    return path


def resolve(
    settings: Settings,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Resolved:
    name = normalize_provider(provider or settings.provider)
    preset = PRESETS.get(name)
    if preset is None:
        known = ", ".join(sorted(PRESETS))
        raise ValueError(f"unknown provider {name!r}. Choose one of: {known}")
    resolved_model = model or settings.model or preset.get("model") or ""
    if not resolved_model:
        raise ValueError(
            f"no model set for provider {name!r}; pass --model or run "
            "`helix config set model NAME`"
        )
    resolved_base = base_url or settings.base_url or preset.get("base_url") or ""
    env_name = preset.get("env", "")
    env_value = os.getenv(env_name, "") if env_name else ""
    if api_key:
        key, source = api_key, "flag"
    elif settings.api_key:
        key, source = settings.api_key, "config"
    elif env_value:
        key, source = env_value, f"env:{env_name}"
    elif os.getenv("HELIX_API_KEY"):
        key, source = os.environ["HELIX_API_KEY"], "env:HELIX_API_KEY"
    else:
        key, source = "", "missing"
    return Resolved(name, resolved_model, key, resolved_base, env_name, source)


def make_provider(resolved: Resolved, settings: Settings):
    return build_provider(
        resolved.provider,
        resolved.model,
        api_key=resolved.api_key,
        base_url=resolved.base_url,
        max_tokens=settings.max_tokens,
        temperature=settings.temperature,
    )


def mask_key(key: Optional[str]) -> str:
    if not key:
        return "(not set)"
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}…{key[-4:]}"
