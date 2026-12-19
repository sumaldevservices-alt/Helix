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
    #: Compact older history automatically once it grows past this many characters.
    max_context_chars: int = 120000
    #: Number of recent messages kept verbatim when compacting.
    keep_recent: int = 4


def _message_chars(messages: List[Message]) -> int:
    total = 0
    for message in messages:
        total += len(message.content or "")
        for call in message.tool_calls:
            total += len(call.name) + len(json.dumps(call.arguments, ensure_ascii=False))
        for result in message.tool_results:
            total += len(str(result.get("content") or ""))
    return total


def compact_history(
    provider,
    messages: List[Message],
    keep_recent: int = 4,
    max_summary_tokens: int = 1200,
) -> List[Message]:
    """Summarize older messages with the model and keep the recent tail verbatim."""
    keep_recent = max(1, int(keep_recent))
    if len(messages) <= keep_recent + 1:
        return list(messages)
    older = messages[:-keep_recent]
    recent = messages[-keep_recent:]
    lines: List[str] = []
    for message in older:
        role = message.role.upper()
        if message.content:
            lines.append(f"{role}: {message.content[:1500]}")
        for call in message.tool_calls:
            lines.append(
                f"{role} called {call.name}({json.dumps(call.arguments, ensure_ascii=False)[:300]})"
            )
        for result in message.tool_results:
            lines.append(
                f"TOOL RESULT ({result.get('name', 'tool')}): "
                f"{str(result.get('content') or '')[:400]}"
            )
    transcript = "\n".join(lines)[-24000:]
    prompt = (
        "Summarize this conversation so work can continue without the full history. "
        "Keep concrete facts: decisions, file paths, commands, errors, pending tasks, "
        "user preferences and any constraints. Be concise and factual.\n\n" + transcript
    )
    turn = provider.complete(
        [Message(role="user", content=prompt)],
        system="You compress agent conversations into faithful, compact summaries.",
        tools=[],
        max_tokens=max_summary_tokens,
    )
    summary = (turn.text or "").strip()
    if not summary:
        return list(messages)
    compacted = [
        Message(
            role="user",
            content="Conversation summary (older messages compacted):\n" + summary,
        ),
        Message(
            role="assistant",
            content="Got it. I have the conversation summary and will continue from it.",
        ),
    ]
    return compacted + list(recent)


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
        on_text_delta: Optional[Callable[[str], None]] = None,
        on_stream_start: Optional[Callable[[], None]] = None,
        on_stream_end: Optional[Callable[[str], None]] = None,
    ):
        self.provider = provider
        self.registry = registry
        self.config = config
        self.ask_approval = ask_approval
        self.on_text = on_text
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.thinking = thinking or (lambda _label: contextlib.nullcontext())
        self.on_text_delta = on_text_delta
        self.on_stream_start = on_stream_start
        self.on_stream_end = on_stream_end

    def _use_streaming(self) -> bool:
        return self.on_text_delta is not None and callable(
            getattr(self.provider, "stream", None)
        )

    def run(
        self,
        prompt: str,
        history: Optional[List[Message]] = None,
        max_steps: Optional[int] = None,
        images: Optional[List[ImageData]] = None,
    ) -> List[Message]:
        """Run one turn of the agent and return the whole message list."""
        messages: List[Message] = list(history or [])
        if (
            self.config.max_context_chars
            and len(messages) > self.config.keep_recent + 2
            and _message_chars(messages) > self.config.max_context_chars
        ):
            try:
                messages = compact_history(
                    self.provider, messages, keep_recent=self.config.keep_recent
                )
            except Exception:
                pass  # never lose the conversation because compaction failed
        messages.append(Message(role="user", content=prompt, images=list(images or [])))
        limit = max(1, int(max_steps or self.config.max_steps))
        streaming = self._use_streaming()

        for _ in range(limit):
            label = f"{self.provider.name} · {self.provider.model}"
            with self.thinking(label):
                try:
                    if streaming:
                        if self.on_stream_start:
                            self.on_stream_start()
                        turn = self.provider.stream(
                            messages,
                            system=self.config.system,
                            tools=self.registry.specs(),
                            max_tokens=self.config.max_tokens,
                            on_text=self.on_text_delta,
                        )
                        if self.on_stream_end:
                            self.on_stream_end(turn.text or "")
                    else:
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
            if turn.text and self.on_text and not streaming:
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
