"""Provider for OpenAI-compatible chat completion APIs.

Works with OpenAI, OpenRouter, Groq, Mistral, DeepSeek, xAI, Ollama (/v1) and any
custom OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from helix.providers.base import (
    BaseProvider,
    Message,
    ProviderError,
    ToolCall,
    Turn,
)


class OpenAICompatProvider(BaseProvider):
    name = "openai-compatible"

    def _url(self) -> str:
        return (self.base_url or "https://api.openai.com/v1") + "/chat/completions"

    def _payload(
        self,
        messages: List[Message],
        system: str,
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: Optional[int],
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(messages, system),
            "max_tokens": max_tokens or self.max_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters")
                        or {"type": "object", "properties": {}},
                    },
                }
                for tool in tools
            ]
        return payload

    def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def complete(
        self,
        messages: List[Message],
        system: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> Turn:
        payload = self._payload(messages, system, tools, max_tokens)
        return self._parse(self._post_json(self._url(), self._headers(), payload))

    def stream(
        self,
        messages: List[Message],
        system: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        on_text=None,
    ) -> Turn:
        payload = self._payload(messages, system, tools, max_tokens)
        payload["stream"] = True
        text_parts: List[str] = []
        tool_calls: Dict[int, Dict[str, str]] = {}
        finish = None
        usage: Dict[str, Any] = {}

        def on_event(chunk: Dict[str, Any]) -> None:
            nonlocal finish
            if isinstance(chunk.get("usage"), dict):
                usage.update(chunk["usage"])
            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str) and content:
                    text_parts.append(content)
                    if on_text is not None:
                        on_text(content)
                for position, call in enumerate(delta.get("tool_calls") or []):
                    if not isinstance(call, dict):
                        continue
                    index = call.get("index", position)
                    entry = tool_calls.setdefault(
                        index, {"id": "", "name": "", "arguments": ""}
                    )
                    if call.get("id"):
                        entry["id"] = str(call["id"])
                    function = call.get("function") or {}
                    name = function.get("name")
                    if isinstance(name, str) and name:
                        if not entry["name"].endswith(name):
                            entry["name"] += name
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        entry["arguments"] += arguments
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]

        self._stream_sse(self._url(), self._headers(), payload, on_event)
        parsed_calls: List[ToolCall] = []
        for index in sorted(tool_calls):
            entry = tool_calls[index]
            try:
                args = json.loads(entry["arguments"]) if entry["arguments"] else {}
            except (json.JSONDecodeError, TypeError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            parsed_calls.append(
                ToolCall(
                    id=entry["id"] or f"call_{index}",
                    name=entry["name"],
                    arguments=args,
                )
            )
        if parsed_calls:
            stop = "tool_use"
        elif finish == "length":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        return Turn(
            text="".join(text_parts),
            tool_calls=parsed_calls,
            stop_reason=stop,
            usage=usage,
        )

    @staticmethod
    def _build_messages(
        messages: List[Message], system: str
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})
        for message in messages:
            if message.role == "assistant":
                entry: Dict[str, Any] = {
                    "role": "assistant",
                    "content": message.content or None,
                }
                if message.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                        for call in message.tool_calls
                    ]
                out.append(entry)
            else:
                for result in message.tool_results:
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": result.get("tool_call_id", ""),
                            "content": result.get("content", ""),
                        }
                    )
                if message.content or message.images:
                    if message.images:
                        content: Any = []
                        if message.content:
                            content.append({"type": "text", "text": message.content})
                        content.extend(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": (
                                        f"data:{image.media_type};base64,{image.data}"
                                    )
                                },
                            }
                            for image in message.images
                        )
                    else:
                        content = message.content
                    out.append({"role": "user", "content": content})
        return out

    @staticmethod
    def _parse(data: Dict[str, Any]) -> Turn:
        choices = data.get("choices")
        if not choices:
            raise ProviderError("openai-compatible response has no choices")
        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        tool_calls: List[ToolCall] = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            raw_args = function.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (json.JSONDecodeError, TypeError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            tool_calls.append(
                ToolCall(
                    id=call.get("id") or f"call_{len(tool_calls)}",
                    name=function.get("name", ""),
                    arguments=args,
                )
            )
        finish = choice.get("finish_reason")
        if tool_calls:
            stop = "tool_use"
        elif finish == "length":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        return Turn(
            text=text,
            tool_calls=tool_calls,
            stop_reason=stop,
            usage=data.get("usage") or {},
            raw=data,
        )
