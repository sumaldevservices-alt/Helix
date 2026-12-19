"""Provider for the Anthropic Messages API (Claude models)."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from helix.providers.base import (
    BaseProvider,
    Message,
    ToolCall,
    Turn,
)


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def _url(self) -> str:
        return (self.base_url or "https://api.anthropic.com") + "/v1/messages"

    def _headers(self) -> Dict[str, str]:
        headers = {"anthropic-version": "2023-06-01"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _payload(
        self,
        messages: List[Message],
        system: str,
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: Optional[int],
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": self._build_messages(messages),
        }
        if system:
            payload["system"] = system
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if tools:
            payload["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("parameters")
                    or {"type": "object", "properties": {}},
                }
                for tool in tools
            ]
        return payload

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
        blocks: Dict[int, Dict[str, Any]] = {}
        stop_reason = None
        usage: Dict[str, Any] = {}

        def on_event(event: Dict[str, Any]) -> None:
            nonlocal stop_reason
            kind = event.get("type")
            if kind == "message_start":
                message = event.get("message") or {}
                if isinstance(message.get("usage"), dict):
                    usage.update(message["usage"])
            elif kind == "content_block_start":
                index = event.get("index", len(blocks))
                block = event.get("content_block") or {}
                if block.get("type") == "tool_use":
                    blocks[index] = {
                        "type": "tool_use",
                        "id": str(block.get("id") or ""),
                        "name": str(block.get("name") or ""),
                        "partial": "",
                    }
                else:
                    blocks[index] = {
                        "type": "text",
                        "text": str(block.get("text") or ""),
                    }
            elif kind == "content_block_delta":
                index = event.get("index", 0)
                delta = event.get("delta") or {}
                entry = blocks.setdefault(index, {"type": "text", "text": ""})
                if delta.get("type") == "text_delta":
                    piece = str(delta.get("text") or "")
                    entry["text"] = entry.get("text", "") + piece
                    if piece and on_text is not None:
                        on_text(piece)
                elif delta.get("type") == "input_json_delta":
                    entry["partial"] = entry.get("partial", "") + str(
                        delta.get("partial_json") or ""
                    )
            elif kind == "message_delta":
                delta = event.get("delta") or {}
                if delta.get("stop_reason"):
                    stop_reason = delta["stop_reason"]
                if isinstance(event.get("usage"), dict):
                    usage.update(event["usage"])

        self._stream_sse(self._url(), self._headers(), payload, on_event)
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        for index in sorted(blocks):
            block = blocks[index]
            if block.get("type") == "tool_use":
                partial = block.get("partial") or ""
                try:
                    args = json.loads(partial) if partial else {}
                except (json.JSONDecodeError, TypeError):
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(
                    ToolCall(
                        id=block.get("id") or f"toolu_{len(tool_calls)}",
                        name=block.get("name", ""),
                        arguments=args,
                    )
                )
            elif block.get("text"):
                text_parts.append(block["text"])
        if tool_calls or stop_reason == "tool_use":
            stop = "tool_use"
        elif stop_reason == "max_tokens":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        return Turn(
            text="\n".join(part for part in text_parts if part),
            tool_calls=tool_calls,
            stop_reason=stop,
            usage=usage,
        )

    @staticmethod
    def _build_messages(messages: List[Message]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for message in messages:
            if message.role == "assistant":
                blocks: List[Dict[str, Any]] = []
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                for call in message.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments,
                        }
                    )
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
            else:
                blocks = []
                for result in message.tool_results:
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": result.get("tool_call_id", ""),
                            "content": result.get("content", ""),
                            "is_error": bool(result.get("is_error")),
                        }
                    )
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                for image in message.images:
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": image.media_type,
                                "data": image.data,
                            },
                        }
                    )
                if blocks:
                    out.append({"role": "user", "content": blocks})
        return out

    @staticmethod
    def _parse(data: Dict[str, Any]) -> Turn:
        blocks = data.get("content") or []
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
            elif block.get("type") == "tool_use":
                args = block.get("input") or {}
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(
                    ToolCall(
                        id=block.get("id") or f"toolu_{len(tool_calls)}",
                        name=block.get("name", ""),
                        arguments=args,
                    )
                )
        stop_reason = data.get("stop_reason")
        if tool_calls or stop_reason == "tool_use":
            stop = "tool_use"
        elif stop_reason == "max_tokens":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        return Turn(
            text="\n".join(part for part in text_parts if part),
            tool_calls=tool_calls,
            stop_reason=stop,
            usage=data.get("usage") or {},
            raw=data,
        )
