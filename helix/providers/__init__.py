"""Provider registry: presets for popular LLM APIs and a provider builder."""

from __future__ import annotations

from typing import Dict, Optional

from helix.providers.anthropic import AnthropicProvider
from helix.providers.base import (
    BaseProvider,
    ImageData,
    Message,
    ProviderError,
    ToolCall,
    Turn,
)
from helix.providers.gemini import GeminiProvider
from helix.providers.openai_compat import OpenAICompatProvider

PRESETS: Dict[str, Dict[str, str]] = {
    "anthropic": {
        "kind": "anthropic",
        "env": "ANTHROPIC_API_KEY",
        "base_url": "https://api.anthropic.com",
        "model": "claude-sonnet-5-5",
        "note": "Claude models via the Anthropic Messages API",
    },
    "openai": {
        "kind": "openai",
        "env": "OPENAI_API_KEY",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "note": "OpenAI models",
    },
    "openrouter": {
        "kind": "openai",
        "env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
        "note": "Hundreds of models behind one API key",
    },
    "groq": {
        "kind": "openai",
        "env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "note": "Fast open-weight inference",
    },
    "mistral": {
        "kind": "openai",
        "env": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
        "model": "mistral-large-latest",
        "note": "Mistral models",
    },
    "deepseek": {
        "kind": "openai",
        "env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "note": "DeepSeek models",
    },
    "xai": {
        "kind": "openai",
        "env": "XAI_API_KEY",
        "base_url": "https://api.x.ai/v1",
        "model": "grok-2-latest",
        "note": "Grok models",
    },
    "gemini": {
        "kind": "gemini",
        "env": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com",
        "model": "gemini-3.5-flash-lite",
        "note": "Google Gemini models",
    },
    "ollama": {
        "kind": "openai",
        "env": "OLLAMA_API_KEY",
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1",
        "note": "Local models, no API key needed",
    },
    "custom": {
        "kind": "openai",
        "env": "HELIX_API_KEY",
        "base_url": "http://localhost:8000/v1",
        "model": "",
        "note": "Any OpenAI-compatible endpoint (set --base-url and --model)",
    },
}

ALIASES = {
    "google": "gemini",
    "chatgpt": "openai",
    "claude": "anthropic",
    "local": "ollama",
}


def normalize_provider(name: str) -> str:
    key = (name or "").strip().lower()
    return ALIASES.get(key, key)


def build_provider(
    name: str,
    model: str,
    api_key: str = "",
    base_url: str = "",
    max_tokens: int = 2048,
    temperature: Optional[float] = 0.7,
    timeout: float = 120.0,
) -> BaseProvider:
    key = normalize_provider(name)
    preset = PRESETS.get(key)
    if preset is None:
        known = ", ".join(sorted(PRESETS))
        raise ValueError(f"unknown provider {name!r}. Choose one of: {known}")
    resolved_base = base_url or preset["base_url"]
    kind = preset["kind"]
    if kind == "anthropic":
        provider: BaseProvider = AnthropicProvider(
            model=model,
            api_key=api_key,
            base_url=resolved_base,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    elif kind == "gemini":
        provider = GeminiProvider(
            model=model,
            api_key=api_key,
            base_url=resolved_base,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    else:
        provider = OpenAICompatProvider(
            model=model,
            api_key=api_key,
            base_url=resolved_base,
            timeout=timeout,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        provider.name = key
    return provider


__all__ = [
    "PRESETS",
    "ALIASES",
    "BaseProvider",
    "ImageData",
    "Message",
    "ToolCall",
    "Turn",
    "ProviderError",
    "AnthropicProvider",
    "GeminiProvider",
    "OpenAICompatProvider",
    "normalize_provider",
    "build_provider",
]
