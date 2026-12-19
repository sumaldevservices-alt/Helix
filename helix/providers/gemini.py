"""Provider for the Google Gemini generateContent API."""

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


class GeminiProvider(BaseProvider):
    name = "gemini"

    def _url(self, method: str = "generateContent") -> str:
        base = self.base_url or "https://generativelanguage.googleapis.com"
        return f"{base}/v1beta/models/{self.model}:{method}?key={self.api_key}"

    def _payload(
        self,
        messages: List[Message],
        system: str,
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: Optional[int],
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"contents": self._build_contents(messages)}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool["name"],
                            "description": tool.get("description", ""),
                            "parameters": tool.get("parameters")
                            or {"type": "object", "properties": {}},
                        }
                        for tool in tools
                    ]
                }
            ]
        generation: Dict[str, Any] = {
            "maxOutputTokens": max_tokens or self.max_tokens
        }
        if self.temperature is not None:
            generation["temperature"] = self.temperature
        payload["generationConfig"] = generation
        return payload

    def complete(
        self,
        messages: List[Message],
        system: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> Turn:
        payload = self._payload(messages, system, tools, max_tokens)
        return self._parse(self._post_json(self._url(), {}, payload))

    def stream(
        self,
        messages: List[Message],
        system: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        on_text=None,
    ) -> Turn:
        payload = self._payload(messages, system, tools, max_tokens)
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        finish = None
        usage: Dict[str, Any] = {}

        def on_event(chunk: Dict[str, Any]) -> None:
            nonlocal finish, usage
            if isinstance(chunk.get("usageMetadata"), dict):
                usage = dict(chunk["usageMetadata"])
            for candidate in chunk.get("candidates") or []:
                if not isinstance(candidate, dict):
                    continue
                parts = (candidate.get("content") or {}).get("parts") or []
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    text = part.get("text")
                    if isinstance(text, str) and text:
                        text_parts.append(text)
                        if on_text is not None:
                            on_text(text)
                    function_call = part.get("functionCall")
                    if isinstance(function_call, dict):
                        args = function_call.get("args") or {}
                        if not isinstance(args, dict):
                            args = {}
                        tool_calls.append(
                            ToolCall(
                                id=f"gemini_{len(tool_calls)}_{function_call.get('name', '')}",
                                name=str(function_call.get("name") or ""),
                                arguments=args,
                            )
                        )
                if candidate.get("finishReason"):
                    finish = candidate["finishReason"]

        self._stream_sse(self._url("streamGenerateContent") + "&alt=sse", {}, payload, on_event)
        if tool_calls:
            stop = "tool_use"
        elif finish == "MAX_TOKENS":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        return Turn(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=stop,
            usage=usage,
        )

    @staticmethod
    def _build_contents(messages: List[Message]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for message in messages:
            if message.role == "assistant":
                parts: List[Dict[str, Any]] = []
                if message.content:
                    parts.append({"text": message.content})
                for call in message.tool_calls:
                    parts.append(
                        {"functionCall": {"name": call.name, "args": call.arguments}}
                    )
                if parts:
                    out.append({"role": "model", "parts": parts})
            else:
                parts = []
                for result in message.tool_results:
                    try:
                        content = json.loads(result.get("content", ""))
                    except (json.JSONDecodeError, TypeError):
                        content = None
                    if not isinstance(content, dict):
                        content = {"result": result.get("content", "")}
                    parts.append(
                        {
                            "functionResponse": {
                                "name": result.get("name", ""),
                                "response": content,
                            }
                        }
                    )
                if message.content:
                    parts.append({"text": message.content})
                for image in message.images:
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": image.media_type,
                                "data": image.data,
                            }
                        }
                    )
                if parts:
                    out.append({"role": "user", "parts": parts})
        return out

    @staticmethod
    def _parse(data: Dict[str, Any]) -> Turn:
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            raise ProviderError(
                f"Gemini returned no candidates: {json.dumps(feedback)[:200]}"
            )
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "text" in part:
                text_parts.append(str(part.get("text", "")))
            function_call = part.get("functionCall")
            if isinstance(function_call, dict):
                args = function_call.get("args") or {}
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_{len(tool_calls)}_{function_call.get('name', '')}",
                        name=function_call.get("name", ""),
                        arguments=args,
                    )
                )
        finish = candidate.get("finishReason")
        if tool_calls:
            stop = "tool_use"
        elif finish == "MAX_TOKENS":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        return Turn(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=stop,
            usage=data.get("usageMetadata") or {},
            raw=data,
        )
