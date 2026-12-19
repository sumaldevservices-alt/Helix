"""The Helix agent loop: call the model, run tools, repeat."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from typing import Callable, ContextManager, Dict, List, Optional, Tuple

from helix.providers.base import BaseProvider, ImageData, Message, ProviderError, ToolCall
from helix.tools import ToolRegistry


@dataclass
class AgentConfig:
    system: str = ""
    max_steps: int = 12
    max_tokens: int = 2048
    auto_approve: bool = False


class Agent:
    def __init__(
        self,
        provider: BaseProvider,
        registry: ToolRegistry,
        config: AgentConfig,
        ask_approval: Optional[Callable[[str], bool]] = None,
        on_text: Optional[Callable[[str], None]] = None,
        on_tool_call: Optional[Callable[[ToolCall], None]] = None,
        on_tool_result: Optional[Callable[[ToolCall, str, bool], None]] = None,
        thinking: Optional[Callable[[str], ContextManager]] = None,
    ):
        self.provider = provider
        self.registry = registry
        self.config = config
        self.ask_approval = ask_approval
        self.on_text = on_text
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.thinking = thinking or (lambda _label: contextlib.nullcontext())

    def run(
        self,
        prompt: str,
        history: Optional[List[Message]] = None,
        max_steps: Optional[int] = None,
        images: Optional[List[ImageData]] = None,
    ) -> List[Message]:
        """Run one turn of the agent and return the whole message list."""
        messages: List[Message] = list(history or [])
        messages.append(Message(role="user", content=prompt, images=list(images or [])))
        limit = max(1, int(max_steps or self.config.max_steps))

        for _ in range(limit):
            label = f"{self.provider.name} · {self.provider.model}"
            with self.thinking(label):
                try:
                    turn = self.provider.complete(
                        messages,
                        system=self.config.system,
                        tools=self.registry.specs(),
                        max_tokens=self.config.max_tokens,
                    )
                except ProviderError as exc:
                    text = f"[provider error] {exc}"
                    messages.append(Message(role="assistant", content=text))
                    if self.on_text:
                        self.on_text(text)
                    break

            assistant = Message(
                role="assistant",
                content=turn.text,
                tool_calls=list(turn.tool_calls),
            )
            messages.append(assistant)
            if turn.text and self.on_text:
                self.on_text(turn.text)
            if not turn.tool_calls:
                break

            results = []
            for call in turn.tool_calls:
                if self.on_tool_call:
                    self.on_tool_call(call)
                content, is_error = self._run_tool(call)
                if self.on_tool_result:
                    self.on_tool_result(call, content, is_error)
                results.append(
                    {
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": content,
                        "is_error": is_error,
                    }
                )
            messages.append(Message(role="user", tool_results=results))

        return messages

    def _run_tool(self, call: ToolCall) -> Tuple[str, bool]:
        tool = self.registry.get(call.name)
        if tool is not None and tool.needs_approval and not self.config.auto_approve:
            approved = False
            if self.ask_approval is not None:
                summary = json.dumps(call.arguments, ensure_ascii=False)
                if len(summary) > 200:
                    summary = summary[:197] + "..."
                approved = bool(self.ask_approval(f"run {call.name} {summary}?"))
            if not approved:
                return "User declined to run this tool.", True
        return self.registry.call(call.name, call.arguments)
