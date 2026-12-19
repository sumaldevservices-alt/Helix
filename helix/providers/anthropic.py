"""Provider for the Anthropic Messages API (Claude models)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from helix.providers.base import (
    BaseProvider,
    Message,
    ToolCall,
    Turn,
)


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def complete(
        self,
        messages: List[Message],
        system: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> Turn:
        url = (self.base_url or "https://api.anthropic.com") + "/v1/messages"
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

        headers = {"anthropic-version": "2023-06-01"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return self._parse(self._post_json(url, headers, payload))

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
